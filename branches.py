# -*- coding: utf-8 -*-
"""
Fusion 360 - Branches entre deux faces : points répartis par relaxation de Lloyd
(type Voronoï), appariés par l'intersection de deux cônes, puis branches lisses
construites par loft de sections elliptiques guidées par deux splines (haute / basse).

Usage : Utilitaires > Scripts et compléments > Créer un script (Python), remplacer
le contenu du .py par celui-ci, exécuter. Une boîte de dialogue s'ouvre.

Appariement
  Pour chaque point de départ P, les candidats Q de l'autre face sont dans
  l'intersection de deux cônes de sommet P :
    - cône "normal"     : axe = normale à la surface en P, demi-angle = ANGLE NORMAL
    - cône "impression" : axe = sens d'impression (arête + Flip), ouvert vers le haut,
                          demi-angle = ANGLE IMPRESSION
  Parmi les candidats, loi gaussienne (slider σ) centrée sur le plus proche.

Géométrie d'une branche P -> Q (repère e1 = axe, e2 = "haut" ⟂ e1 dans le plan (PQ, sens
d'impression), e3 = e1 x e2)
  Deux splines dans le plan (e1, e2) : "haute" (côté +e2) et "basse" (côté -e2).
  Chacune :
    - débute sur un point de contact C_P situé sur la droite (plan des e1,e2) ∩ (plan
      tangent à la face A, décalé de DELTA), TANGENTE à
      cette droite, à la distance  rho = (e/2)/|t.e2| + congé  de l'axe ;
    - passe par le col M = milieu de PQ +/- (e/2) e2, tangente à PQ ;
    - finit sur le point de contact C_Q (même construction sur la face B), tangente à la face.
  Chaque spline = deux Béziers cubiques raccordés en G1 (poignées = TENSION x étendue ;
  0.5523 donne des quarts d'ellipse).
  Sections : ellipses normales à PQ, passant par les points haut / bas des deux splines
  (demi-axe e2 = (h+ - h-)/2, demi-axe e3 = RATIO x demi-axe e2), plus deux ellipses
  d'empreinte dans les plans tangents aux faces (décalage DELTA = 0 par défaut : le pied
  s'appuie exactement sur le plan tangent, rien n'est enfoncé dans la matière). Loft par
  sections seules (les rails de loft échouent fréquemment avec "the selected rail does not
  touch all of the profiles").

Regroupement : les lofts et leurs sections guides sont supprimés après coup ; il ne reste
qu'UNE fonction de base "Branches" contenant soit un seul corps (multi-lobes), soit un corps
par branche. Pas de composant (un document Part Design n'en accepte qu'un). Aucune jointure
avec les faces A/B.

Unités internes de l'API : centimètres (longueurs), radians (angles).
"""
import adsk.core
import adsk.fusion
import traceback
import random
import math
import bisect

CMD_ID = 'voronoiBranchesCmd'
MAX_POINTS = 500          # plafond de points par face (Lloyd en Python pur)
SAMPLES_PER_POINT = 12    # échantillons par point pour estimer les cellules
MIN_SAMPLES = 1500
N_ITER = 30               # itérations max de Lloyd
TOL_CM = 1e-4             # arrêt si le plus grand déplacement < TOL_CM
MIN_COS = 0.2             # borne de |e1.n| (inclinaison max ~78 deg)
CURVE_PTS = 300           # échantillons par Bézier pour les profils

handlers = []             # références conservées pour éviter le ramasse-miettes
_preview = [None]         # groupe de graphiques temporaires (flèche du sens d'impression)


def log(msg):
    try:
        adsk.core.Application.get().log(msg)
    except Exception:
        pass


# ---------------------------------------------------------------- vecteurs
def tup(p):
    return (p.x, p.y, p.z)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def mul(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    if n < 1e-12:
        raise ValueError('Vecteur nul.')
    return (a[0] / n, a[1] / n, a[2] / n)


def neg(a):
    return (-a[0], -a[1], -a[2])


def P3(p):
    return adsk.core.Point3D.create(p[0], p[1], p[2])


def V3(v):
    return adsk.core.Vector3D.create(v[0], v[1], v[2])


# ---------------------------------------------------------------- géométrie des faces
def sample_face(face, n, rng):
    """n points aléatoires (x, y, z) sur la face, par rejet dans l'espace UV."""
    ev = face.evaluator
    rng_uv = ev.parametricRange()          # BoundingBox2D en (u, v)
    pmin, pmax = rng_uv.minPoint, rng_uv.maxPoint
    pts = []
    tries = 0
    while len(pts) < n and tries < n * 50:
        tries += 1
        p = adsk.core.Point2D.create(rng.uniform(pmin.x, pmax.x),
                                     rng.uniform(pmin.y, pmax.y))
        if not ev.isParameterOnFace(p):
            continue
        ok, q = ev.getPointAtParameter(p)
        if ok:
            pts.append((q.x, q.y, q.z))
    return pts


def project(face, p):
    """Projette p sur la face. Retourne (x, y, z) ou None si hors face."""
    ev = face.evaluator
    ok, par = ev.getParameterAtPoint(P3(p))
    if not ok or not ev.isParameterOnFace(par):
        return None
    ok, q = ev.getPointAtParameter(par)
    return (q.x, q.y, q.z) if ok else None


def lloyd(face, samples, k, n_iter, tol, rng):
    """Lloyd discret (Monte-Carlo) sur une face. Retourne k points."""
    k = min(k, len(samples))
    seeds = rng.sample(samples, k)
    for _ in range(n_iter):
        cells = [[] for _ in range(k)]
        for s in samples:
            x, y, z = s
            best = 0
            bd = float('inf')
            for i in range(k):
                sx, sy, sz = seeds[i]
                d = (x - sx) ** 2 + (y - sy) ** 2 + (z - sz) ** 2
                if d < bd:
                    bd = d
                    best = i
            cells[best].append(s)

        new = []
        move = 0.0
        for i, cell in enumerate(cells):
            if not cell:
                new.append(seeds[i])
                continue
            n = float(len(cell))
            c = (sum(p[0] for p in cell) / n,
                 sum(p[1] for p in cell) / n,
                 sum(p[2] for p in cell) / n)
            q = project(face, c)
            if q is None:  # centroïde hors face (face concave) -> échantillon le plus proche
                q = min(cell, key=lambda p: (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 + (p[2] - c[2]) ** 2)
            move = max(move, norm(sub(q, seeds[i])))
            new.append(q)
        seeds = new
        if move < tol:
            break
    return seeds


def make_points(face, other_centroid, density, rng):
    """Points de Lloyd sur la face + normales orientées vers l'autre face."""
    n = int(round(density * face.area))   # face.area en cm²
    capped = n > MAX_POINTS
    n = max(2, min(n, MAX_POINTS))
    samples = sample_face(face, max(MIN_SAMPLES, SAMPLES_PER_POINT * n), rng)
    pts = lloyd(face, samples, n, N_ITER, TOL_CM, rng)
    ev = face.evaluator
    normals = []
    for p in pts:
        ok, nv = ev.getNormalAtPoint(P3(p))
        if not ok:
            raise RuntimeError('Normale indisponible sur la face.')
        nn = unit(tup(nv))
        if dot(nn, sub(other_centroid, p)) < 0:
            nn = neg(nn)
        normals.append(nn)
    return pts, normals, capped


def pick(P, n, targets, u, cos_n, cos_p, sigma, rng):
    """Indice du point d'arrivée parmi les candidats de l'intersection des deux cônes.

    Loi : gaussienne isotrope (distance 3D sur la face cible, ~ normale 2D) centrée sur
    le candidat admissible le plus proche de P, tronquée à l'intersection des cônes :
        w_j = exp(-|Q_j - Q_0|^2 / (2 sigma^2)),   Q_0 = candidat le plus proche.
    sigma = 0 -> toujours le plus proche ; sigma grand -> uniforme sur les candidats."""
    cands = []
    for j, Q in enumerate(targets):
        d = sub(Q, P)
        L = norm(d)
        if L < 1e-6:
            continue
        if dot(d, n) < cos_n * L:      # hors du cône normal
            continue
        if dot(d, u) < cos_p * L:      # hors du cône d'impression (sommet en P, vers le haut)
            continue
        cands.append((L, j))
    if not cands:
        return None
    j0 = min(cands)[1]
    if sigma <= 1e-9 or len(cands) == 1:
        return j0
    c = targets[j0]
    inv = 1.0 / (2.0 * sigma * sigma)
    w = [math.exp(-dot(sub(targets[j], c), sub(targets[j], c)) * inv) for _, j in cands]
    r = rng.random() * sum(w)
    acc = 0.0
    for (_, j), wi in zip(cands, w):
        acc += wi
        if r <= acc:
            return j
    return cands[-1][1]


def compute_branches(faceA, faceB, u, density, ang_n, ang_p, sigma_rel, seed):
    """Branches = liste de (P, Q, nP, nQ) ; P = sommet du cône (extrémité basse).
    sigma_rel : écart-type de la loi d'arrivée, en multiples de l'espacement moyen h
    des points (h = sqrt(aire / nombre de points))."""
    rng = random.Random(seed)
    cA = tup(faceA.centroid)
    cB = tup(faceB.centroid)
    ptsA, nrmA, capA = make_points(faceA, cB, density, rng)
    ptsB, nrmB, capB = make_points(faceB, cA, density, rng)
    cos_n = math.cos(ang_n)
    cos_p = math.cos(ang_p)
    h = math.sqrt(0.5 * (faceA.area / len(ptsA) + faceB.area / len(ptsB)))
    sigma = sigma_rel * h

    branches = {}
    orphans = {'A': 0, 'B': 0}
    for tag, sP, sN, tag2, tP, tN in (('A', ptsA, nrmA, 'B', ptsB, nrmB),
                                      ('B', ptsB, nrmB, 'A', ptsA, nrmA)):
        for i in range(len(sP)):
            j = pick(sP[i], sN[i], tP, u, cos_n, cos_p, sigma, rng)
            if j is None:
                orphans[tag] += 1
                continue
            key = frozenset(((tag, i), (tag2, j)))
            if key not in branches:
                branches[key] = (sP[i], tP[j], sN[i], tN[j])
    return {'nA': len(ptsA), 'nB': len(ptsB), 'branches': list(branches.values()),
            'orphans': orphans, 'capped': capA or capB}


# ---------------------------------------------------------------- sens d'impression
def print_direction(edge, flip):
    """Vecteur unitaire (sens d'impression, "vers le haut") porté par l'arête."""
    p0 = tup(edge.startVertex.geometry)
    p1 = tup(edge.endVertex.geometry)
    d = sub(p1, p0)
    if norm(d) < 1e-9:
        raise ValueError('Arête fermée : choisir une arête à extrémités distinctes.')
    d = unit(d)
    return (neg(d) if flip else d), p0, p1


def clear_preview():
    g = _preview[0]
    _preview[0] = None
    if g is not None:
        try:
            g.deleteMe()
        except Exception:
            pass


def show_preview(root, edge, flip):
    """Flèche temporaire "sens d'impression (haut)", décalée de l'arête sélectionnée
    (sinon elle est masquée par la surbrillance de l'arête), avec une barre à la queue."""
    clear_preview()
    u, p0, p1 = print_direction(edge, flip)
    mid = tuple((p0[i] + p1[i]) / 2.0 for i in range(3))
    length = max(0.8 * norm(sub(p1, p0)), 1.0)
    d0 = unit(sub(p1, p0))                  # direction de l'arête NON inversée : le côté du
    ref = (1.0, 0.0, 0.0) if abs(d0[0]) < 0.9 else (0.0, 1.0, 0.0)   # décalage ne change pas avec Flip
    v1 = unit(cross(d0, ref))
    v2 = cross(d0, v1)
    base = add(mid, mul(v1, 0.25 * length))
    tail = add(base, mul(u, -0.5 * length))
    tip = add(base, mul(u, 0.5 * length))
    h = 0.2 * length
    back = add(tip, mul(u, -h))
    segs = [(tail, tip)]
    for v in (v1, neg(v1), v2, neg(v2)):
        segs.append((tip, add(back, mul(v, 0.5 * h))))
    segs.append((add(tail, mul(v2, -0.5 * h)), add(tail, mul(v2, 0.5 * h))))   # queue

    group = root.customGraphicsGroups.add()
    _preview[0] = group
    for a, b in segs:
        c = group.addCurve(adsk.core.Line3D.create(P3(a), P3(b)))
        try:
            c.color = adsk.fusion.CustomGraphicsSolidColorEffect.create(
                adsk.core.Color.create(255, 60, 0, 255))
            c.weight = 4
        except Exception:
            pass
    try:
        adsk.core.Application.get().activeViewport.refresh()
    except Exception:
        pass


# ---------------------------------------------------------------- sections d'une branche (pur Python)
def _frame(P, Q, nP, u):
    """e1 = axe P->Q, e2 = "haut" (composante de u ⟂ e1), e3 = e1 x e2."""
    e1 = unit(sub(Q, P))
    w = sub(u, mul(e1, dot(u, e1)))
    if norm(w) < 1e-6:                      # branche parallèle au sens d'impression
        w = sub(nP, mul(e1, dot(nP, e1)))
    if norm(w) < 1e-6:
        ref = (1.0, 0.0, 0.0) if abs(e1[0]) < 0.9 else (0.0, 1.0, 0.0)
        w = cross(e1, ref)
    e2 = unit(w)
    return e1, e2, cross(e1, e2)


def _foot(R, n, e1, e2, e3, L, th, f, delta):
    """Empreinte d'une extrémité : plan tangent décalé de delta dans la matière.
    n = normale de la face orientée vers le vide. Retourne un dict :
      X    : intersection de l'axe avec le plan d'empreinte
      s    : abscisse de X le long de e1, relative à R
      t    : direction (unitaire) de la droite plan d'empreinte ∩ plan (e1, e2), t.e2 > 0
      te1, te2 : composantes de t ;  rho : distance axe -> point de contact."""
    c = dot(e1, n)
    if abs(c) < MIN_COS:
        c = MIN_COS if c >= 0 else -MIN_COS
    s = -delta / c
    t = unit(cross(n, e3))
    if dot(t, e2) < 0:
        t = neg(t)
    te1, te2 = dot(t, e1), dot(t, e2)
    te2_abs = max(abs(te2), 0.05)
    rho = (th / 2.0) / te2_abs + f
    if abs(te1) > 1e-9:
        rho = min(rho, 0.3 * L / abs(te1))
    rho = max(rho, (th / 2.0) / te2_abs + 0.02)
    return {'X': add(R, mul(e1, s)), 's': s, 't': t, 'te1': te1, 'te2': te2, 'rho': rho, 'n': n}


def _bezier(p0, p1, p2, p3, n):
    out = []
    for i in range(n + 1):
        u_ = i / float(n)
        k0, k1, k2, k3 = (1 - u_) ** 3, 3 * u_ * (1 - u_) ** 2, 3 * u_ * u_ * (1 - u_), u_ ** 3
        out.append((k0 * p0[0] + k1 * p1[0] + k2 * p2[0] + k3 * p3[0],
                    k0 * p0[1] + k1 * p1[1] + k2 * p2[1] + k3 * p3[1]))
    return out


def side_outline(sigma, FP, FQ, L, th, tau, n=CURVE_PTS):
    """Spline (deux Béziers cubiques raccordés en G1) du côté sigma (+1 haut, -1 bas),
    en coordonnées 2D (a, b) = (composante e1, composante e2) depuis P.
    Retourne la liste de points de S (contact en P) à E (contact en Q)."""
    S = (FP['s'] + sigma * FP['rho'] * FP['te1'], sigma * FP['rho'] * FP['te2'])
    E = (L + FQ['s'] + sigma * FQ['rho'] * FQ['te1'], sigma * FQ['rho'] * FQ['te2'])
    M = (L / 2.0, sigma * th / 2.0)
    T0 = (-sigma * FP['te1'], -sigma * FP['te2'])      # vers l'axe, le long de la face A
    T1 = (sigma * FQ['te1'], sigma * FQ['te2'])        # s'éloigne de l'axe, le long de la face B
    # Congé de coin : K = intersection de la droite de la face (point de contact, direction T)
    # avec la droite du col (b = sigma*th/2, direction e1). Les poignées pointent vers K :
    #   P1 = S + tau (K - S),  P2 = M + tau (K - M)   (tau = 0.5523 -> arc circulaire pour un coin droit)
    # Valable pour tout angle de coin, aigu comme obtus.
    wall_b = sigma * th / 2.0
    lam0 = (wall_b - S[1]) / T0[1] if abs(T0[1]) > 1e-9 else 0.0
    K0 = (S[0] + lam0 * T0[0], wall_b)
    lam1 = (E[1] - wall_b) / T1[1] if abs(T1[1]) > 1e-9 else 0.0
    K1 = (E[0] - lam1 * T1[0], wall_b)
    seg1 = _bezier(S, (S[0] + tau * (K0[0] - S[0]), S[1] + tau * (K0[1] - S[1])),
                   (M[0] + tau * (K0[0] - M[0]), wall_b), M, n)
    seg2 = _bezier(M, (M[0] + tau * (K1[0] - M[0]), wall_b),
                   (E[0] + tau * (K1[0] - E[0]), E[1] + tau * (K1[1] - E[1])), E, n)
    return seg1 + seg2[1:]


def _monotone(pts):
    """Indices (i0, i1) de la portion a croissante : minimum de a dans les 60 % du début,
    maximum de a dans les 60 % de la fin (écarte les excursions "en arrière" près des faces)."""
    n = len(pts)
    half = int(0.6 * n)
    i0 = min(range(0, half), key=lambda i: pts[i][0])
    i1 = max(range(n - half, n), key=lambda i: pts[i][0])
    return i0, i1


def _b_at(pts, i0, i1, a):
    """b(a) par interpolation linéaire sur la portion monotone."""
    aa = []
    m = -1e30
    for i in range(i0, i1 + 1):
        m = max(m, pts[i][0])
        aa.append(m)
    k = bisect.bisect_left(aa, a)
    k = min(max(k, 1), len(aa) - 1)
    a0, a1 = aa[k - 1], aa[k]
    b0, b1 = pts[i0 + k - 1][1], pts[i0 + k][1]
    if a1 - a0 < 1e-12:
        return b1
    w = (a - a0) / (a1 - a0)
    return b0 + w * (b1 - b0)


def _ellipse_dict(center, normal, major, rmaj, rmin):
    if rmin > rmaj:                         # Ellipse3D : le grand axe doit porter le grand rayon
        major = cross(normal, major)
        rmaj, rmin = rmin, rmaj
    return {'c': center, 'n': normal, 'major': unit(major), 'rmaj': rmaj, 'rmin': rmin}


def branch_sections(P, Q, nP, nQ, u, prm):
    """Sections (ellipses) ordonnées de l'empreinte en P à l'empreinte en Q, + indicateurs.
    prm : th (épaisseur au col), q (largeur/hauteur), f_lo, f_hi (congés), tau, delta, nsec."""
    if dot(sub(Q, P), u) < 0:
        P, Q, nP, nQ = Q, P, nQ, nP
    L = norm(sub(Q, P))
    e1, e2, e3 = _frame(P, Q, nP, u)
    if dot(e1, nP) < 0:
        nP = neg(nP)
    if dot(e1, nQ) > 0:
        nQ = neg(nQ)
    th, q, tau, delta = prm['th'], prm['q'], prm['tau'], prm['delta']
    FP = _foot(P, nP, e1, e2, e3, L, th, prm['f_lo'], delta)
    FQ = _foot(Q, nQ, e1, e2, e3, L, th, prm['f_hi'], delta)

    up = side_outline(+1, FP, FQ, L, th, tau)
    dn = side_outline(-1, FP, FQ, L, th, tau)
    iu0, iu1 = _monotone(up)
    id0, id1 = _monotone(dn)
    margin = 0.01 * L
    a_lo = max(up[iu0][0], dn[id0][0], FP['s'] + FP['rho'] * abs(FP['te1']) + margin)
    a_hi = min(up[iu1][0], dn[id1][0], L + FQ['s'] - FQ['rho'] * abs(FQ['te1']) - margin)
    if a_hi - a_lo < 0.1 * L:
        raise ValueError('branche trop courte pour ces congés (réduire congés ou épaisseur)')

    K = max(3, int(prm['nsec']))
    stations = [a_lo + (a_hi - a_lo) * (1.0 - math.cos(math.pi * k / (K - 1))) / 2.0 for k in range(K)]
    if a_lo < L / 2.0 < a_hi:               # col exact
        stations.append(L / 2.0)
    stations.sort()
    kept = [stations[0]]
    for a in stations[1:]:
        if a - kept[-1] > 0.01 * L:
            kept.append(a)

    secs = []
    # empreinte en P : ellipse dans le plan tangent décalé
    for F, R, tag in ((FP, P, 'P'),):
        w = unit(cross(F['n'], F['t']))
        secs.append(_ellipse_dict(F['X'], F['n'], F['t'], F['rho'], q * F['rho'] * abs(F['te2'])))
    for a in kept:
        bp = _b_at(up, iu0, iu1, a)
        bm = _b_at(dn, id0, id1, a)
        A = (bp - bm) / 2.0
        if A < 1e-4:
            continue
        c = (bp + bm) / 2.0
        center = add(add(P, mul(e1, a)), mul(e2, c))
        secs.append(_ellipse_dict(center, e1, e2, A, q * A))
    secs.append(_ellipse_dict(FQ['X'], FQ['n'], FQ['t'], FQ['rho'], q * FQ['rho'] * abs(FQ['te2'])))
    return {'sections': secs, 'P': P, 'Q': Q, 'L': L, 'FP': FP, 'FQ': FQ,
            'frame': (e1, e2, e3), 'up': up, 'dn': dn, 'stations': kept}


# ---------------------------------------------------------------- corps Fusion
def _wire_body(bm, curves):
    r = bm.createWireFromCurves(curves)
    return r[0] if isinstance(r, (tuple, list)) else r


def section_body(bm, sec):
    """Face elliptique plane (corps temporaire) pour une section."""
    ell = adsk.core.Ellipse3D.create(P3(sec['c']), V3(sec['n']), V3(sec['major']),
                                     sec['rmaj'], sec['rmin'])
    wire = _wire_body(bm, [ell])
    if wire is None:
        raise RuntimeError('createWireFromCurves a échoué.')
    fb = bm.createFaceFromPlanarWires([wire])
    if fb is None:
        raise RuntimeError('createFaceFromPlanarWires a échoué.')
    return fb


def finish_edit_safe(base):
    try:
        base.finishEdit()                  # sort de l'environnement contextuel, même en cas d'erreur
    except Exception:
        log('finishEdit a échoué : ' + traceback.format_exc())
        try:
            base.deleteMe()                # fonction de base vide : on la retire
        except Exception:
            pass


def _delete_quiet(obj):
    try:
        obj.deleteMe()
        return True
    except Exception:
        return False


def merge_bodies(bm, bodies):
    """Union successive de corps temporaires (disjoints : un seul corps multi-lobes si le
    noyau l'accepte). Retourne (corps, liste des corps non fusionnés)."""
    acc = bodies[0]
    left = []
    for t in bodies[1:]:
        try:
            ok = bm.booleanOperation(acc, t, adsk.fusion.BooleanTypes.UnionBooleanType)
        except Exception:
            ok = False
        if not ok:
            left.append(t)
    return acc, left


def build_geometry(design, result, u, prm, with_points, single_body):
    """Sections guides (temporaires) -> un loft par branche -> copie temporaire du résultat ->
    suppression des lofts et des guides -> UNE fonction de base "Branches" (aucune dépendance
    de timeline, une seule entrée à supprimer pour recommencer)."""
    app = adsk.core.Application.get()
    ui = app.userInterface
    root = design.rootComponent
    tl = design.timeline
    start = tl.markerPosition
    bm = adsk.fusion.TemporaryBRepManager.get()
    stats = {'built': 0, 'failed': 0, 'error': '', 'single': None, 'cleaned': True, 'lumps': None}
    parametric = design.designType == adsk.fusion.DesignTypes.ParametricDesignType

    # --- 1) plans (pur Python)
    plans = []
    for (P, Q, nP, nQ) in result['branches']:
        try:
            plans.append(branch_sections(P, Q, nP, nQ, u, prm))
        except Exception as e:
            stats['failed'] += 1
            stats['error'] = stats['error'] or str(e)

    # --- 2) sections guides : corps-faces temporaires dans UNE fonction de base
    gbase = None
    if parametric:
        gbase = root.features.baseFeatures.add()
        gbase.name = 'Sections guides (temporaire)'
        gbase.startEdit()
    names = []
    try:
        for bi, plan in enumerate(plans):
            nm = []
            try:
                for si, sec in enumerate(plan['sections']):
                    fb = section_body(bm, sec)
                    b = root.bRepBodies.add(fb, gbase) if gbase is not None else root.bRepBodies.add(fb)
                    b.name = 'sec_%03d_%02d' % (bi, si)
                    nm.append(b.name)
            except Exception as e:
                stats['failed'] += 1
                stats['error'] = stats['error'] or str(e)
                nm = []
            names.append(nm)
    finally:
        if gbase is not None:
            finish_edit_safe(gbase)

    # --- 3) lofts (un par branche) ; copie temporaire de chaque résultat
    todo = [i for i, nm in enumerate(names) if nm]
    lofts = []
    finals = []                                   # (indice de branche, corps temporaire)
    pd = ui.createProgressDialog()
    pd.isBackgroundTranslucent = False
    pd.show('Branches Voronoï', 'Loft %v / %m', 0, max(1, len(todo)), 1)
    try:
        for k, bi in enumerate(todo):
            pd.progress = k
            adsk.doEvents()
            if pd.wasCancelled:
                break
            try:
                inp = root.features.loftFeatures.createInput(
                    adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
                for nm in names[bi]:
                    inp.loftSections.add(root.bRepBodies.itemByName(nm).faces.item(0))
                inp.isSolid = True
                lf = root.features.loftFeatures.add(inp)
                lofts.append(lf)
                finals.append((bi, bm.copy(lf.bodies.item(0))))
                stats['built'] += 1
            except Exception as e:
                stats['failed'] += 1
                stats['error'] = stats['error'] or ('loft : ' + str(e))
    finally:
        pd.hide()

    # --- 4) nettoyage : lofts d'abord (ils dépendent des guides), puis les guides
    clean_ok = True
    for lf in reversed(lofts):
        if not _delete_quiet(lf):
            try:
                for i in range(lf.bodies.count):
                    clean_ok &= _delete_quiet(lf.bodies.item(i))
            except Exception:
                clean_ok = False
    if gbase is not None:
        clean_ok &= _delete_quiet(gbase)
    else:
        for nm_list in names:
            for nm in nm_list:
                try:
                    clean_ok &= _delete_quiet(root.bRepBodies.itemByName(nm))
                except Exception:
                    clean_ok = False
    stats['cleaned'] = clean_ok

    # --- 5) fonction de base finale "Branches"
    if finals:
        base = None
        if parametric:
            base = root.features.baseFeatures.add()
            base.name = 'Branches'
            base.startEdit()
        try:
            bodies = [t for _, t in finals]
            if single_body:
                acc, left = merge_bodies(bm, bodies)
                idx = dict((id(t), bi) for bi, t in finals)       # nom des corps non fusionnés
                added = [(acc, 'Branches')] + [(t, 'Branche_%03d' % idx[id(t)]) for t in left]
                stats['single'] = (len(bodies) - len(left), len(left))
            else:
                added = [(t, 'Branche_%03d' % bi) for bi, t in finals]
            for t, name in added:
                b = root.bRepBodies.add(t, base) if base is not None else root.bRepBodies.add(t)
                b.name = name
                if name == 'Branches':
                    try:
                        stats['lumps'] = b.lumps.count
                    except Exception:
                        pass
        finally:
            if base is not None:
                finish_edit_safe(base)

    # --- 6) points de construction (optionnel)
    if with_points:
        seen = {}
        for P, Q, _, _ in result['branches']:
            for p in (P, Q):
                k = (round(p[0], 6), round(p[1], 6), round(p[2], 6))
                if k not in seen:
                    inp = root.constructionPoints.createInput()
                    inp.setByPoint(P3(p))
                    cp = root.constructionPoints.add(inp)
                    cp.name = 'Pt_%03d' % len(seen)
                    seen[k] = cp

    try:
        end = tl.markerPosition - 1
        if end >= start:
            tl.timelineGroups.add(start, end).name = 'Branches Voronoi'
    except Exception:
        pass
    return stats


# ---------------------------------------------------------------- interface
def get_design():
    return adsk.fusion.Design.cast(adsk.core.Application.get().activeProduct)


class CreatedHandler(adsk.core.CommandCreatedEventHandler):
    def notify(self, args):
        try:
            cmd = args.command
            cmd.okButtonText = 'Générer'
            inp = cmd.commandInputs
            VI = adsk.core.ValueInput

            for id_, label, tip, flt in (
                    ('faceA', 'Face A', 'Première face', 'Faces'),
                    ('faceB', 'Face B', 'Seconde face', 'Faces'),
                    ('edge', 'Arête (sens d\'impression)', 'Arête dont la direction donne le sens d\'impression', 'Edges')):
                s = inp.addSelectionInput(id_, label, tip)
                s.addSelectionFilter(flt)
                s.setSelectionLimits(1, 1)
            inp.itemById('faceA').hasFocus = True

            inp.addBoolValueInput('flip', 'Inverser le sens (Flip)', True, '', False)
            inp.addValueInput('density', 'Densité (points / cm²)', '', VI.createByReal(1.5))
            sl = inp.addFloatSliderCommandInput('sigma', 'Dispersion de l\'arrivée σ (× espacement)',
                                                '', 0.0, 5.0, True)
            sl.valueOne = 0.5          # 0 = point admissible le plus proche
            inp.addValueInput('angN', 'Cône normal : demi-angle', 'deg', VI.createByString('60 deg'))
            inp.addValueInput('angP', 'Cône impression : demi-angle', 'deg', VI.createByString('45 deg'))

            inp.addValueInput('th', 'Épaisseur au col (écart des deux splines)', 'mm', VI.createByString('2 mm'))
            inp.addValueInput('q', 'Rapport largeur / hauteur des sections', '', VI.createByReal(1.0))
            inp.addValueInput('flo', 'Congé BAS (au-delà du fût, sur la face)', 'mm', VI.createByString('3 mm'))
            inp.addValueInput('fhi', 'Congé HAUT (au-delà du fût, sur la face)', 'mm', VI.createByString('2 mm'))
            tl_ = inp.addFloatSliderCommandInput('tau', 'Tension des splines', '', 0.2, 0.9, True)
            tl_.valueOne = 0.55       # 0.5523 = quarts d'ellipse
            inp.addValueInput('delta', 'Décalage du plan de contact (0 = tangent exact à la face)', 'mm',
                              VI.createByString('0 mm'))
            inp.addIntegerSpinnerCommandInput('nsec', 'Sections intermédiaires', 3, 21, 1, 9)

            inp.addBoolValueInput('single', 'Regrouper en un seul corps (sinon un corps par branche)', True, '', True)
            inp.addBoolValueInput('cpoints', 'Créer les points de construction', True, '', False)
            inp.addIntegerSpinnerCommandInput('seed', 'Graine aléatoire', 0, 9999, 1, 1)

            h = ChangedHandler(); cmd.inputChanged.add(h); handlers.append(h)
            h = ValidateHandler(); cmd.validateInputs.add(h); handlers.append(h)
            h = PreviewHandler(); cmd.executePreview.add(h); handlers.append(h)
            h = ExecuteHandler(); cmd.execute.add(h); handlers.append(h)
            h = DestroyHandler(); cmd.destroy.add(h); handlers.append(h)
        except Exception:
            adsk.core.Application.get().userInterface.messageBox(traceback.format_exc())


class ChangedHandler(adsk.core.InputChangedEventHandler):
    def notify(self, args):
        try:
            if args.input.id not in ('edge', 'flip'):
                return
            inputs = args.inputs
            e = inputs.itemById('edge')
            if e.selectionCount == 1:
                edge = adsk.fusion.BRepEdge.cast(e.selection(0).entity)
                show_preview(get_design().rootComponent, edge, inputs.itemById('flip').value)
            else:
                clear_preview()
        except Exception:
            log('Voronoi branches / aperçu : ' + traceback.format_exc())


class PreviewHandler(adsk.core.CommandEventHandler):
    """Redessine la flèche à chaque rafraîchissement de l'aperçu (Fusion peut effacer les
    graphiques personnalisés créés hors de cet événement)."""
    def notify(self, args):
        try:
            inputs = args.command.commandInputs
            e = inputs.itemById('edge')
            if e.selectionCount == 1:
                edge = adsk.fusion.BRepEdge.cast(e.selection(0).entity)
                show_preview(get_design().rootComponent, edge, inputs.itemById('flip').value)
        except Exception:
            log('Voronoi branches / aperçu (preview) : ' + traceback.format_exc())


class ValidateHandler(adsk.core.ValidateInputsEventHandler):
    def notify(self, args):
        try:
            inputs = args.inputs
            ok = all(inputs.itemById(i).selectionCount == 1 for i in ('faceA', 'faceB', 'edge'))
            ok = ok and inputs.itemById('th').value > 0 and inputs.itemById('q').value > 0
            args.areInputsValid = ok
        except Exception:
            args.areInputsValid = False


class ExecuteHandler(adsk.core.CommandEventHandler):
    def notify(self, args):
        ui = adsk.core.Application.get().userInterface
        try:
            inputs = args.command.commandInputs
            design = get_design()
            faceA = adsk.fusion.BRepFace.cast(inputs.itemById('faceA').selection(0).entity)
            faceB = adsk.fusion.BRepFace.cast(inputs.itemById('faceB').selection(0).entity)
            edge = adsk.fusion.BRepEdge.cast(inputs.itemById('edge').selection(0).entity)
            u, _, _ = print_direction(edge, inputs.itemById('flip').value)

            result = compute_branches(
                faceA, faceB, u,
                inputs.itemById('density').value,
                inputs.itemById('angN').value,          # radians
                inputs.itemById('angP').value,          # radians
                inputs.itemById('sigma').valueOne,
                inputs.itemById('seed').value)

            prm = {'th': inputs.itemById('th').value,              # cm
                   'q': inputs.itemById('q').value,
                   'f_lo': inputs.itemById('flo').value,
                   'f_hi': inputs.itemById('fhi').value,
                   'tau': inputs.itemById('tau').valueOne,
                   'delta': inputs.itemById('delta').value,
                   'nsec': inputs.itemById('nsec').value}
            stats = build_geometry(design, result, u, prm, inputs.itemById('cpoints').value,
                                   inputs.itemById('single').value)

            msg = ('Points : %d (A), %d (B)\nBranches : %d (doublons fusionnés), loftées : %d, échecs : %d\n'
                   'Points sans candidat : %d (A), %d (B)'
                   % (result['nA'], result['nB'], len(result['branches']), stats['built'],
                      stats['failed'], result['orphans']['A'], result['orphans']['B']))
            if stats['error']:
                msg += '\nPremière erreur : ' + stats['error']
            if stats['single'] is not None:
                msg += '\nCorps unique « Branches » : %d branches fusionnées' % stats['single'][0]
                if stats['lumps'] is not None:
                    msg += ' (%d lobes)' % stats['lumps']
                if stats['single'][1]:
                    msg += ', %d laissées en corps séparés (fusion refusée)' % stats['single'][1]
            if not stats['cleaned']:
                msg += '\nGuides ou lofts non supprimés (suppression refusée) : à supprimer à la main.'
            if result['capped']:
                msg += '\nDensité plafonnée à %d points par face.' % MAX_POINTS
            if not result['branches']:
                msg += ('\nAucune branche : élargir les angles (intersection vide si '
                        'angle(normale, sens d\'impression) > somme des demi-angles) '
                        'ou vérifier le Flip.')
            ui.messageBox(msg)
        except Exception:
            ui.messageBox('Erreur :\n{}'.format(traceback.format_exc()))


class DestroyHandler(adsk.core.CommandEventHandler):
    def notify(self, args):
        clear_preview()
        adsk.terminate()


def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        if not get_design():
            ui.messageBox('Ouvre un document Design.')
            return
        cmdDef = ui.commandDefinitions.itemById(CMD_ID)
        if cmdDef:
            cmdDef.deleteMe()
        cmdDef = ui.commandDefinitions.addButtonDefinition(
            CMD_ID, 'Branches Voronoï', 'Branches entre deux faces')
        h = CreatedHandler()
        cmdDef.commandCreated.add(h)
        handlers.append(h)
        cmdDef.execute()
        adsk.autoTerminate(False)
    except Exception:
        if ui:
            ui.messageBox('Erreur :\n{}'.format(traceback.format_exc()))
