# -*- coding: utf-8 -*-
"""
Fusion 360 - Branches entre deux faces.
Points répartis par relaxation de Lloyd (type Voronoï), appariés par l'intersection de deux
cônes de sommet P (cône normal à la face, cône d'impression ouvert vers le haut), puis une
branche lisse par paire, construite par loft de sections elliptiques guidées par deux
splines (haute / basse, tangentes aux faces et au col).
Usage : Utilitaires > Scripts et compléments > Créer un script (Python), coller, exécuter.
Résultat : un seul corps « Branches » dans une fonction de base (aucune jointure avec A / B).
Unités internes de l'API : centimètres, radians.
"""
import adsk.core
import adsk.fusion
import traceback
import random
import math
import bisect
import time

CMD_ID = 'voronoiBranchesCmd'
MAX_POINTS = 500          # plafond de points par face
SAMPLES_PER_POINT = 40    # échantillons par point pour estimer les cellules (uniformité)
MIN_SAMPLES = 1500
NSEC = 5                  # sections intermédiaires par branche
RATIO = 1.0               # largeur / hauteur des sections
N_ITER = 50               # itérations max de Lloyd
TOL_CM = 5e-4             # arrêt si le plus grand déplacement < TOL_CM (5 µm)
CHUNK = 16                 # branches traitées par paquet (guides + lofts, puis suppression groupée)
CLEAR_MARGIN = 0.01       # cm : marge entre le bord de l'empreinte et le bord de la face (0,1 mm)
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


def _cell(p, cell):
    return (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)), int(math.floor(p[2] / cell)))


class Grid(object):
    """Hachage 3D de points : recherche du plus proche voisin par couronnes de cellules."""

    def __init__(self, pts, cell):
        self.cell = cell
        self.pts = pts
        self.g = {}
        for i, p in enumerate(pts):
            self.g.setdefault(_cell(p, cell), []).append(i)

    def nearest(self, s, max_r=3):
        """(indice, distance²) du point le plus proche ; exact si distance <= max_r * cell,
        sinon (-1, inf) ou une valeur approchée."""
        cx, cy, cz = _cell(s, self.cell)
        best, bd = -1, float('inf')
        for r in range(1, max_r + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    for dz in range(-r, r + 1):
                        if r > 1 and max(abs(dx), abs(dy), abs(dz)) != r:
                            continue                       # couronne seulement
                        for i in self.g.get((cx + dx, cy + dy, cz + dz), ()):
                            p = self.pts[i]
                            d = (p[0] - s[0]) ** 2 + (p[1] - s[1]) ** 2 + (p[2] - s[2]) ** 2
                            if d < bd:
                                bd = d
                                best = i
            if best >= 0 and bd <= (r * self.cell) ** 2:
                return best, bd
        return best, bd


def _items(coll):
    try:
        return [coll.item(i) for i in range(coll.count)]
    except Exception:
        return list(coll)


def face_boundary_points(face, spacing):
    """Points du bord de la face (toutes les boucles, trous compris), espacés de <= spacing."""
    pts = []
    for edge in _items(face.edges):
        try:
            ev = edge.evaluator
            ok, p0, p1 = ev.getParameterExtents()
            try:
                length = edge.length
            except Exception:
                length = norm(sub(tup(edge.startVertex.geometry), tup(edge.endVertex.geometry)))
            n = max(8, int(math.ceil(2.0 * length / spacing)) + 1)
            for i in range(n + 1):
                ok, p = ev.getPointAtParameter(p0 + (p1 - p0) * i / float(n))
                if ok:
                    pts.append((p.x, p.y, p.z))
        except Exception:
            a = tup(edge.startVertex.geometry)
            b = tup(edge.endVertex.geometry)
            n = max(8, int(math.ceil(norm(sub(b, a)) / spacing)) + 1)
            for i in range(n + 1):
                pts.append(add(a, mul(sub(b, a), i / float(n))))
    return pts


def make_clearance(face, cell):
    """Fonction p -> distance (3D) au bord de la face, plafonnée à 2 x cell
    (cell >= portée maximale d'une empreinte)."""
    pts = face_boundary_points(face, min(cell / 5.0, 0.1))
    if not pts:
        return lambda p: float('inf')
    grid = Grid(pts, cell)
    cap = 2.0 * cell

    def clearance(p):
        i, bd = grid.nearest(p, 2)
        return cap if i < 0 else min(math.sqrt(bd), cap)
    return clearance


def lloyd(face, samples, k, n_iter, tol, rng, h):
    """Lloyd discret (Monte-Carlo) sur une face ; affectation par grille. Retourne k points.
    h : espacement moyen attendu entre germes."""
    k = min(k, len(samples))
    seeds = rng.sample(samples, k)
    cell = 1.5 * h
    for _ in range(n_iter):
        grid = Grid(seeds, cell)
        cells = [[] for _ in range(k)]
        for s in samples:
            i, bd = grid.nearest(s, 3)
            if i < 0 or bd > (3.0 * cell) ** 2:            # germe trop éloigné : balayage complet
                i = min(range(k), key=lambda j: (seeds[j][0] - s[0]) ** 2 + (seeds[j][1] - s[1]) ** 2
                        + (seeds[j][2] - s[2]) ** 2)
            cells[i].append(s)

        new = []
        move = 0.0
        for i, cell_pts in enumerate(cells):
            if not cell_pts:
                new.append(seeds[i])
                continue
            n = float(len(cell_pts))
            c = (sum(p[0] for p in cell_pts) / n,
                 sum(p[1] for p in cell_pts) / n,
                 sum(p[2] for p in cell_pts) / n)
            q = project(face, c)
            if q is None:  # centroïde hors face (face concave) -> échantillon le plus proche
                q = min(cell_pts, key=lambda p: (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 + (p[2] - c[2]) ** 2)
            move = max(move, norm(sub(q, seeds[i])))
            new.append(q)
        seeds = new
        if move < tol:
            break
    return seeds


def make_points(face, other_centroid, density, rng, r_min, cell):
    """Points de Lloyd sur la zone de la face située à >= r_min du bord (r_min = plus petite
    empreinte possible : épaisseur/2 + plus petit congé), normales orientées vers l'autre
    face et distances au bord. n = densité x aire utilisable. La vérification exacte de
    l'empreinte de chaque branche se fait à l'appariement (pick)."""
    clearance = make_clearance(face, cell)
    n_full = density * face.area                               # face.area en cm²
    n_samples = max(MIN_SAMPLES, int(SAMPLES_PER_POINT * min(n_full, MAX_POINTS) / 0.6))
    samples = sample_face(face, n_samples, rng)
    kept = [s for s in samples if clearance(s) >= r_min]
    if len(kept) < 30:
        raise ValueError('face trop petite pour l\'empreinte des pieds (aucune zone à plus de %.1f mm '
                         'du bord) : réduire les congés ou l\'épaisseur' % (r_min * 10.0))
    frac = len(kept) / float(len(samples))
    n = int(round(n_full * frac))
    capped = n > MAX_POINTS
    n = max(2, min(n, MAX_POINTS, len(kept) // 3))
    h = math.sqrt(face.area * frac / n)
    pts = lloyd(face, kept, n, N_ITER, TOL_CM, rng, h)
    ev = face.evaluator
    normals = []
    clr = []
    for p in pts:
        ok, nv = ev.getNormalAtPoint(P3(p))
        if not ok:
            raise RuntimeError('Normale indisponible sur la face.')
        nn = unit(tup(nv))
        if dot(nn, sub(other_centroid, p)) < 0:
            nn = neg(nn)
        normals.append(nn)
        clr.append(clearance(p))
    return pts, normals, clr, capped


def pick(P, n, cP, targets, tN, tC, u, cos_n, cos_p, sigma, rng, prm):
    """Indice du point d'arrivée parmi les candidats de l'intersection des deux cônes.

    Loi : gaussienne isotrope (distance 3D sur la face cible, ~ normale 2D) centrée sur
    le candidat admissible le plus proche de P, tronquée à l'intersection des cônes :
        w_j = exp(-|Q_j - Q_0|^2 / (2 sigma^2)),   Q_0 = candidat le plus proche.
    sigma = 0 -> toujours le plus proche ; sigma grand -> uniforme sur les candidats.
    Un candidat n'est admissible que si les deux empreintes (calculées exactement pour cette
    branche : demi-épaisseur / cos(inclinaison) + congé) restent dans leur face."""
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
        feet = branch_feet(P, Q, n, tN[j], u, prm)
        if feet[0]['rho'] > cP - CLEAR_MARGIN or feet[1]['rho'] > tC[j] - CLEAR_MARGIN:
            continue                   # une empreinte dépasserait de sa face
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


def compute_branches(faceA, faceB, u, density, ang_n, ang_p, sigma_rel, seed, prm, cell):
    """Branches = liste de (P, Q, nP, nQ) ; P = sommet du cône (extrémité basse). sigma_rel : écart-type de la loi
    d'arrivée, en multiples de l'espacement moyen h des points."""
    rng = random.Random(seed)
    cA = tup(faceA.centroid)
    cB = tup(faceB.centroid)
    r_min = prm['th'] / 2.0 + min(prm['f_lo'], prm['f_hi']) + CLEAR_MARGIN
    ptsA, nrmA, clrA, capA = make_points(faceA, cB, density, rng, r_min, cell)
    ptsB, nrmB, clrB, capB = make_points(faceB, cA, density, rng, r_min, cell)
    cos_n = math.cos(ang_n)
    cos_p = math.cos(ang_p)
    h = math.sqrt(0.5 * (faceA.area / len(ptsA) + faceB.area / len(ptsB)))
    sigma = sigma_rel * h

    branches = {}
    orphans = {'A': 0, 'B': 0}
    for tag, sP, sN, sC, tag2, tP, tN, tC in (('A', ptsA, nrmA, clrA, 'B', ptsB, nrmB, clrB),
                                              ('B', ptsB, nrmB, clrB, 'A', ptsA, nrmA, clrA)):
        for i in range(len(sP)):
            j = pick(sP[i], sN[i], sC[i], tP, tN, tC, u, cos_n, cos_p, sigma, rng, prm)
            if j is None:
                orphans[tag] += 1
                continue
            key = frozenset(((tag, i), (tag2, j)))
            if key not in branches:
                branches[key] = (sP[i], tP[j], sN[i], tN[j])
    gaps = [min(norm(sub(p, q)) for q in ptsB) for p in ptsA]
    return {'nA': len(ptsA), 'nB': len(ptsB), 'branches': list(branches.values()), 'gap': (min(gaps), max(gaps)),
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
class BranchSkipped(ValueError):
    """Branche écartée pour une raison géométrique (pas une erreur)."""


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


def _foot(R, n, e1, e2, e3, L, th, f):
    """Empreinte d'une extrémité, dans le plan tangent à la face.
    n = normale de la face orientée vers le vide. Retourne un dict :
      X    : intersection de l'axe avec le plan d'empreinte
      s    : abscisse de X le long de e1, relative à R
      t    : direction (unitaire) de la droite plan d'empreinte ∩ plan (e1, e2), t.e2 > 0
      te1, te2 : composantes de t ;  rho : distance axe -> point de contact."""
    c = dot(e1, n)
    if abs(c) < MIN_COS:
        c = MIN_COS if c >= 0 else -MIN_COS
    t = unit(cross(n, e3))
    if dot(t, e2) < 0:
        t = neg(t)
    te1, te2 = dot(t, e1), dot(t, e2)
    te2_abs = max(abs(te2), 0.05)
    rho = (th / 2.0) / te2_abs + f
    if abs(te1) > 1e-9:
        rho = min(rho, 0.3 * L / abs(te1))
    rho_min = (th / 2.0) / te2_abs + 0.02
    rho = max(rho, rho_min)
    return {'X': R, 's': 0.0, 't': t, 'te1': te1, 'te2': te2, 'rho': rho, 'n': n}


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


def branch_feet(P, Q, nP, nQ, u, prm):
    """Empreintes (FP bas, FQ haut) d'une branche P (bas) -> Q (haut), + repère."""
    L = norm(sub(Q, P))
    e1, e2, e3 = _frame(P, Q, nP, u)
    if dot(e1, nP) < 0:
        nP = neg(nP)
    if dot(e1, nQ) > 0:
        nQ = neg(nQ)
    FP = _foot(P, nP, e1, e2, e3, L, prm['th'], prm['f_lo'])
    FQ = _foot(Q, nQ, e1, e2, e3, L, prm['th'], prm['f_hi'])
    return FP, FQ, L, (e1, e2, e3)


def branch_sections(P, Q, nP, nQ, u, prm):
    """Sections (ellipses) ordonnées de l'empreinte en P à l'empreinte en Q, + indicateurs.
    prm : th (épaisseur au col), f_lo, f_hi (congés), tau (tension)."""
    if dot(sub(Q, P), u) < 0:
        P, Q, nP, nQ = Q, P, nQ, nP
    FP, FQ, L, (e1, e2, e3) = branch_feet(P, Q, nP, nQ, u, prm)
    th, q, tau = prm['th'], RATIO, prm['tau']

    up = side_outline(+1, FP, FQ, L, th, tau)
    dn = side_outline(-1, FP, FQ, L, th, tau)
    iu0, iu1 = _monotone(up)
    id0, id1 = _monotone(dn)
    margin = 0.01 * L
    a_lo = max(up[iu0][0], dn[id0][0], FP['s'] + FP['rho'] * abs(FP['te1']) + margin)
    a_hi = min(up[iu1][0], dn[id1][0], L + FQ['s'] - FQ['rho'] * abs(FQ['te1']) - margin)
    if a_hi - a_lo < 0.1 * L:
        raise BranchSkipped('branche trop courte pour ces congés (réduire congés ou épaisseur)')

    K = NSEC
    stations = [a_lo + (a_hi - a_lo) * (1.0 - math.cos(math.pi * k / (K - 1))) / 2.0 for k in range(K)]
    if a_lo < L / 2.0 < a_hi:               # col exact
        stations.append(L / 2.0)
    stations.sort()
    kept = [stations[0]]
    for a in stations[1:]:
        if a - kept[-1] > 0.01 * L:
            kept.append(a)

    secs = []
    secs.append(_ellipse_dict(FP['X'], FP['n'], FP['t'], FP['rho'], q * FP['rho'] * abs(FP['te2'])))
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
    """Union par paires successives (arbre équilibré : bien plus rapide qu'une union
    séquentielle). Retourne (corps, liste des corps non fusionnés)."""
    level = list(bodies)
    left = []
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level) - 1, 2):
            try:
                ok = bm.booleanOperation(level[i], level[i + 1], adsk.fusion.BooleanTypes.UnionBooleanType)
            except Exception:
                ok = False
            nxt.append(level[i])
            if not ok:
                left.append(level[i + 1])
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return level[0], left


def _section_subsets(secs):
    """Listes de sections à essayer pour le loft : toutes, une sur deux, puis extrémités + col."""
    yield secs
    n = len(secs)
    if n > 4:
        yield [secs[i] for i in range(n) if i % 2 == 0 or i == n - 1]
        yield [secs[0], secs[n // 2], secs[-1]]


def bulk_delete(design, entities):
    """Suppression groupée (un seul recalcul) ; repli : suppression une par une."""
    coll = adsk.core.ObjectCollection.create()
    for e in entities:
        coll.add(e)
    try:
        if design.deleteEntities(coll):
            return True
    except Exception:
        pass
    ok = True
    for e in reversed(entities):
        ok &= _delete_quiet(e)
    return ok


def build_geometry(design, result, u, prm):
    """Par paquets de CHUNK branches : sections guides (corps-faces temporaires, une fonction
    de base) -> un loft par branche -> copie temporaire du résultat -> suppression GROUPÉE des
    lofts et des guides. Le document ne contient ainsi qu'une poignée de corps à la fois.
    Au final : UNE fonction de base "Branches" (aucune dépendance de timeline)."""
    app = adsk.core.Application.get()
    ui = app.userInterface
    root = design.rootComponent
    tl = design.timeline
    start = tl.markerPosition
    bm = adsk.fusion.TemporaryBRepManager.get()
    stats = {'built': 0, 'failed': 0, 'skipped': 0, 'retried': 0, 'error': '', 'single': None, 'cleaned': True,
             'lumps': None, 'times': {'plans': 0.0, 'guides': 0.0, 'finish': 0.0, 'lofts': 0.0, 'clean': 0.0, 'final': 0.0}}
    T = stats['times']
    parametric = design.designType == adsk.fusion.DesignTypes.ParametricDesignType

    # --- 1) plans (pur Python)
    t0 = time.perf_counter()
    plans = []
    for (P, Q, nP, nQ) in result['branches']:
        try:
            plans.append(branch_sections(P, Q, nP, nQ, u, prm))
        except BranchSkipped:
            stats['skipped'] += 1
        except Exception as e:
            stats['failed'] += 1
            stats['error'] = stats['error'] or str(e)
    T['plans'] = time.perf_counter() - t0

    # --- 2) paquets : guides -> lofts -> copies -> suppression groupée
    finals = []                                   # (indice de branche, corps temporaire)
    n_total = len(plans)
    pd = ui.createProgressDialog()
    pd.isBackgroundTranslucent = False
    pd.show('Branches Voronoï', 'Branche %v / %m', 0, max(1, n_total), 1)
    done = 0
    cancelled = False
    try:
        for c0 in range(0, n_total, CHUNK):
            if cancelled:
                break
            chunk = list(range(c0, min(c0 + CHUNK, n_total)))

            t0 = time.perf_counter()
            gbase = None
            guide_bodies = []
            if parametric:
                gbase = root.features.baseFeatures.add()
                gbase.name = 'Sections guides (temporaire)'
                gbase.startEdit()
            guides = {}                               # indice de branche -> corps-sections (dans l'ordre)
            try:
                for bi in chunk:
                    try:
                        bl = []
                        for sec in plans[bi]['sections']:
                            fb = section_body(bm, sec)
                            bl.append(root.bRepBodies.add(fb, gbase) if gbase is not None
                                      else root.bRepBodies.add(fb))
                        guides[bi] = bl
                        guide_bodies.extend(bl)
                    except Exception as e:
                        stats['failed'] += 1
                        stats['error'] = stats['error'] or str(e)
            finally:
                t1 = time.perf_counter()
                if gbase is not None:
                    finish_edit_safe(gbase)
                T['finish'] += time.perf_counter() - t1
            T['guides'] += time.perf_counter() - t0

            t0 = time.perf_counter()
            lofts = []
            loft_bodies = []
            for bi in chunk:
                if bi not in guides:
                    done += 1
                    continue
                pd.progress = done
                adsk.doEvents()
                if pd.wasCancelled:
                    cancelled = True
                    break
                lf, err = None, None
                for sub_ in _section_subsets(guides[bi]):   # repli : moins de sections si le loft s'auto-coupe
                    try:
                        inp = root.features.loftFeatures.createInput(
                            adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
                        for g in sub_:
                            inp.loftSections.add(g.faces.item(0))
                        inp.isSolid = True
                        lf = root.features.loftFeatures.add(inp)
                        break
                    except Exception as e:
                        err = err or str(e)
                if lf is not None:
                    lofts.append(lf)
                    body = lf.bodies.item(0)
                    loft_bodies.append(body)
                    finals.append((bi, bm.copy(body)))
                    stats['built'] += 1
                    if err:
                        stats['retried'] += 1
                else:
                    stats['failed'] += 1
                    stats['error'] = stats['error'] or ('loft : ' + err)
                done += 1
            T['lofts'] += time.perf_counter() - t0

            t0 = time.perf_counter()
            ents = (lofts + [gbase]) if gbase is not None else (loft_bodies + guide_bodies)
            if ents and not bulk_delete(design, ents):
                stats['cleaned'] = False
            T['clean'] += time.perf_counter() - t0
    finally:
        pd.hide()

    # --- 3) fonction de base finale "Branches"
    t0 = time.perf_counter()
    if finals:
        base = None
        if parametric:
            base = root.features.baseFeatures.add()
            base.name = 'Branches'
            base.startEdit()
        try:
            bodies = [t for _, t in finals]
            acc, left = merge_bodies(bm, bodies)
            idx = dict((id(t), bi) for bi, t in finals)           # nom des corps non fusionnés
            added = [(acc, 'Branches')] + [(t, 'Branche_%03d' % idx[id(t)]) for t in left]
            stats['single'] = (len(bodies) - len(left), len(left))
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

    T['final'] = time.perf_counter() - t0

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
            inp.addValueInput('density', 'Densité (points / cm²)', '', VI.createByReal(1.0))
            inp.addValueInput('sigma', 'Dispersion σ de l\'arrivée (× espacement, 0 = plus proche)', '',
                              VI.createByReal(1.0))
            inp.addValueInput('angN', 'Cône normal : demi-angle', 'deg', VI.createByString('60 deg'))
            inp.addValueInput('angP', 'Cône impression : demi-angle', 'deg', VI.createByString('45 deg'))
            inp.addValueInput('th', 'Épaisseur au col', 'mm', VI.createByString('3 mm'))
            inp.addValueInput('flo', 'Congé BAS (au-delà du fût, sur la face)', 'mm', VI.createByString('4 mm'))
            inp.addValueInput('fhi', 'Congé HAUT (au-delà du fût, sur la face)', 'mm', VI.createByString('6 mm'))
            inp.addValueInput('tau', 'Tension des splines (0.55 = arrondi, plus grand = plus carré)', '',
                              VI.createByReal(0.55))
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
            ok = ok and inputs.itemById('th').value > 0 and 0.1 <= inputs.itemById('tau').value <= 1.0 \
                and inputs.itemById('sigma').value >= 0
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

            prm = {'th': inputs.itemById('th').value,              # cm
                   'f_lo': inputs.itemById('flo').value,
                   'f_hi': inputs.itemById('fhi').value,
                   'tau': inputs.itemById('tau').value}
            ang_n = inputs.itemById('angN').value                  # radians
            # portée maximale d'une empreinte (inclinaison jusqu'à ang_n) : plafond du calcul de distance au bord
            cos_t = max(math.cos(min(ang_n, math.radians(75.0))), 0.26)
            cell = (prm['th'] / 2.0) / cos_t + max(prm['f_lo'], prm['f_hi']) + CLEAR_MARGIN

            t_calc = time.perf_counter()
            result = compute_branches(
                faceA, faceB, u,
                inputs.itemById('density').value,
                ang_n,
                inputs.itemById('angP').value,          # radians
                inputs.itemById('sigma').value,
                inputs.itemById('seed').value,
                prm, cell)
            t_calc = time.perf_counter() - t_calc
            stats = build_geometry(design, result, u, prm)

            msg = ('Points : %d (A), %d (B)\nBranches : %d (doublons fusionnés), loftées : %d, échecs : %d\n'
                   'Points sans candidat : %d (A), %d (B)'
                   % (result['nA'], result['nB'], len(result['branches']), stats['built'],
                      stats['failed'], result['orphans']['A'], result['orphans']['B']))
            if stats['skipped']:
                msg += ('\n%d branche(s) écartée(s) : branche trop courte '
                        'pour les congés.' % stats['skipped'])
            if stats['error']:
                msg += '\nPremière erreur : ' + stats['error']
            msg += '\nÉcart entre les faces : %.1f à %.1f mm' % (result['gap'][0] * 10.0, result['gap'][1] * 10.0)
            if stats['retried']:
                msg += '\n%d loft(s) refait(s) avec moins de sections (auto-intersection).' % stats['retried']
            tt = stats['times']
            timing = ('Temps (s) : points %.0f | plans %.0f | guides %.0f (dont finishEdit %.0f) | lofts %.0f | nettoyage %.0f | final %.0f'
                      % (t_calc, tt['plans'], tt['guides'], tt['finish'], tt['lofts'], tt['clean'], tt['final']))
            msg += '\n' + timing
            log(timing)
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
