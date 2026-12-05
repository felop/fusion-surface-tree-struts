# -*- coding: utf-8 -*-
"""
Fusion 360 - Branches entre deux faces : points répartis par relaxation de Lloyd
(type Voronoï), appariés par l'intersection de deux cônes, puis branches lisses
(surface de révolution à profil spline évasé, asymétrique bas / haut).

Usage : Utilitaires > Scripts et compléments > Créer un script (Python), remplacer
le contenu du .py par celui-ci, exécuter. Une boîte de dialogue s'ouvre.

Appariement
  Pour chaque point de départ P, les candidats Q de l'autre face sont dans
  l'intersection de deux cônes de sommet P :
    - cône "normal"     : axe = normale à la surface en P, demi-angle = ANGLE NORMAL
    - cône "impression" : axe = sens d'impression (arête + Flip), ouvert vers le haut,
                          demi-angle = ANGLE IMPRESSION

Géométrie d'une branche (axe = segment P-Q, révolution)
  Rayon r0 au milieu. À chaque extrémité, un évasement de profil elliptique
  (spline) de rayon supplémentaire dR et de longueur axiale L :
        s = L (1 - cos t),   r = r0 + dR (1 - sin t),   t dans [0, pi/2]
  L >> dR  -> évasement long et progressif ; L = dR -> congé circulaire.
  Bas (début d'impression) et haut ont chacun leurs (dR, L).
  Chaque évasement est prolongé dans la matière par un cylindre d'enfoncement,
  de profondeur R*tan(inclinaison par rapport à la normale) + enfoncement
  supplémentaire, pour que le disque de base traverse la face même si la
  branche est inclinée.

Unités internes de l'API : centimètres (longueurs), radians (angles).
"""
import adsk.core
import adsk.fusion
import traceback
import random
import math

CMD_ID = 'voronoiBranchesCmd'
MAX_POINTS = 500          # plafond de points par face (Lloyd en Python pur)
SAMPLES_PER_POINT = 12    # échantillons par point pour estimer les cellules
MIN_SAMPLES = 1500
N_ITER = 30               # itérations max de Lloyd
TOL_CM = 1e-4             # arrêt si le plus grand déplacement < TOL_CM
MIN_DR = 0.005            # cm : en dessous, pas d'évasement
MIN_L = 0.01              # cm
PROFILE_PTS = 16          # points de la spline de profil
MAX_TILT_COS = 0.2        # borne de l'inclinaison prise en compte (~78 deg)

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
    ref = (1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else (0.0, 1.0, 0.0)
    v1 = unit(cross(u, ref))
    v2 = cross(u, v1)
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


# ---------------------------------------------------------------- plan d'une branche (pur Python)
def flare_flags(prm):
    lo = prm['dR_lo'] > MIN_DR and prm['L_lo'] > MIN_L
    hi = prm['dR_hi'] > MIN_DR and prm['L_hi'] > MIN_L
    return lo, hi


def embed_depth(d, n, R, extra):
    """Profondeur d'enfoncement : le disque de base de rayon R, incliné de theta par
    rapport à la face, exige R*tan(theta) ; + marge utilisateur."""
    c = max(MAX_TILT_COS, abs(dot(d, n)))
    return R * math.sqrt(max(0.0, 1.0 - c * c)) / c + extra


def plan_branch(P, Q, nP, nQ, u, prm):
    """Liste ordonnée (chaînage par contact face-à-face) des pièces d'une branche :
         ('cyl', p0, p1, R)            cylindre
         ('flare', 'low'|'high', O, a) évasement, base en O, extrémité fine vers +a
       et indicateur 'short' si les évasements se chevauchent."""
    if dot(sub(Q, P), u) < 0:
        P, Q, nP, nQ = Q, P, nQ, nP
    v = sub(Q, P)
    L = norm(v)
    d = unit(v)
    r0 = prm['r0']
    extra = prm['extra']
    lo, hi = flare_flags(prm)
    parts = []

    if lo:
        R = r0 + prm['dR_lo']
        E = embed_depth(d, nP, R, extra)
        parts.append(('cyl', add(P, mul(d, -E)), P, R))
        parts.append(('flare', 'low', P, d))
        a = prm['L_lo']
    else:
        a = -embed_depth(d, nP, r0, extra)

    if hi:
        R = r0 + prm['dR_hi']
        E = embed_depth(d, nQ, R, extra)
        b = L - prm['L_hi']
    else:
        b = L + embed_depth(d, nQ, r0, extra)

    short = False
    if b - a > 1e-3:
        parts.append(('cyl', add(P, mul(d, a)), add(P, mul(d, b)), r0))
    else:
        short = True

    if hi:
        parts.append(('flare', 'high', Q, neg(d)))
        parts.append(('cyl', Q, add(Q, mul(d, E)), R))
    return {'parts': parts, 'short': short, 'P': P, 'Q': Q, 'L': L}


# ---------------------------------------------------------------- corps Fusion
def flare_profile(r0, dR, Lf, n=PROFILE_PTS):
    """Points (r, s) du profil : de (r0+dR, 0) [base, tangent à la face] à (r0, Lf)."""
    pts = []
    for k in range(n + 1):
        t = (math.pi / 2.0) * k / n
        pts.append((r0 + dR * (1.0 - math.sin(t)), Lf * (1.0 - math.cos(t))))
    return pts


def make_flare_template(root, bm, r0, dR, Lf):
    """Révolution (une seule fois) du profil spline ; copie temporaire du corps et
    repère canonique (origine, axe radial, axe de révolution) ; l'esquisse et la
    révolution sont ensuite supprimées de la timeline."""
    sk = root.sketches.add(root.xYConstructionPlane)
    sk.name = 'tmp_evasement'
    coll = adsk.core.ObjectCollection.create()
    for r, s in flare_profile(r0, dR, Lf):
        coll.add(adsk.core.Point3D.create(r, s, 0.0))     # sketch x = rayon, y = axe
    spl = sk.sketchCurves.sketchFittedSplines.add(coll)
    lines = sk.sketchCurves.sketchLines
    l1 = lines.addByTwoPoints(spl.endSketchPoint, adsk.core.Point3D.create(0.0, Lf, 0.0))
    l2 = lines.addByTwoPoints(l1.endSketchPoint, adsk.core.Point3D.create(0.0, 0.0, 0.0))   # axe
    lines.addByTwoPoints(l2.endSketchPoint, spl.startSketchPoint)

    revs = root.features.revolveFeatures
    ri = revs.createInput(sk.profiles.item(0), l2,
                          adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    ri.setAngleExtent(False, adsk.core.ValueInput.createByReal(2.0 * math.pi))
    rev = revs.add(ri)
    body = rev.bodies.item(0)
    tmp = bm.copy(body)

    o = sk.sketchToModelSpace(adsk.core.Point3D.create(0.0, 0.0, 0.0))
    px = sk.sketchToModelSpace(adsk.core.Point3D.create(1.0, 0.0, 0.0))
    py = sk.sketchToModelSpace(adsk.core.Point3D.create(0.0, 1.0, 0.0))
    xc = unit(sub(tup(px), tup(o)))
    zc = unit(sub(tup(py), tup(o)))
    frame = (o, xc, cross(zc, xc), zc)

    try:
        rev.deleteMe()
        sk.deleteMe()
    except Exception:
        try:
            body.isLightBulbOn = False
            sk.isLightBulbOn = False
        except Exception:
            pass
    return {'body': tmp, 'frame': frame}


def place_flare(bm, tpl, origin, axis):
    """Copie du gabarit, amenée dans le repère (origin, axis)."""
    o, xc, yc, zc = tpl['frame']
    ref = (1.0, 0.0, 0.0) if abs(axis[0]) < 0.9 else (0.0, 1.0, 0.0)
    x = unit(cross(axis, ref))
    y = cross(axis, x)
    m = adsk.core.Matrix3D.create()
    if not m.setToAlignCoordinateSystems(o, V3(xc), V3(yc), V3(zc),
                                         P3(origin), V3(x), V3(y), V3(axis)):
        raise RuntimeError('Matrice de placement invalide.')
    b = bm.copy(tpl['body'])
    if not bm.transform(b, m):
        raise RuntimeError('Transformation du gabarit impossible.')
    return b


def realize(bm, plan, tpls):
    """Corps temporaires dans l'ordre du chaînage ; union successive."""
    bodies = []
    for part in plan['parts']:
        if part[0] == 'cyl':
            _, p0, p1, R = part
            bodies.append(bm.createCylinderOrCone(P3(p0), R, P3(p1), R))
        else:
            _, kind, o, a = part
            bodies.append(place_flare(bm, tpls[kind], o, a))
    acc = bodies[0]
    left = []
    for tool in bodies[1:]:
        if not bm.booleanOperation(acc, tool, adsk.fusion.BooleanTypes.UnionBooleanType):
            left.append(tool)
    return acc, left


def build_geometry(design, result, u, prm, with_points):
    root = design.rootComponent
    tl = design.timeline
    start = tl.markerPosition
    bm = adsk.fusion.TemporaryBRepManager.get()
    stats = {'tubes': 0, 'short': 0, 'unite_fail': 0}
    r0 = prm['r0']

    if r0 > 0 and result['branches']:
        lo, hi = flare_flags(prm)
        tpls = {}
        if lo:
            tpls['low'] = make_flare_template(root, bm, r0, prm['dR_lo'], prm['L_lo'])
        if hi:
            tpls['high'] = make_flare_template(root, bm, r0, prm['dR_hi'], prm['L_hi'])

        base = None
        if design.designType == adsk.fusion.DesignTypes.ParametricDesignType:
            base = root.features.baseFeatures.add()
            base.name = 'Branches'
            base.startEdit()
        try:
            for (P, Q, nP, nQ) in result['branches']:
                plan = plan_branch(P, Q, nP, nQ, u, prm)
                if plan['short']:
                    stats['short'] += 1
                acc, left = realize(bm, plan, tpls)
                stats['unite_fail'] += len(left)
                for b in [acc] + left:
                    if base is not None:
                        root.bRepBodies.add(b, base)
                    else:
                        root.bRepBodies.add(b)
                stats['tubes'] += 1
        finally:
            if base is not None:
                try:
                    base.finishEdit()          # sort de l'environnement contextuel, même en cas d'erreur
                except Exception:
                    log('finishEdit a échoué : ' + traceback.format_exc())
                    try:
                        base.deleteMe()        # fonction de base vide : on la retire
                    except Exception:
                        pass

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

            inp.addValueInput('radius', 'Rayon de la branche (0 = aucune)', 'mm', VI.createByString('1 mm'))
            inp.addValueInput('dRlo', 'Évasement BAS : rayon supplémentaire', 'mm', VI.createByString('2 mm'))
            inp.addValueInput('Llo', 'Évasement BAS : longueur (progressivité)', 'mm', VI.createByString('6 mm'))
            inp.addValueInput('dRhi', 'Évasement HAUT : rayon supplémentaire', 'mm', VI.createByString('1.5 mm'))
            inp.addValueInput('Lhi', 'Évasement HAUT : longueur', 'mm', VI.createByString('3 mm'))
            inp.addValueInput('extra', 'Enfoncement supplémentaire dans les faces', 'mm', VI.createByString('0.5 mm'))

            inp.addBoolValueInput('cpoints', 'Créer les points de construction', True, '', False)
            inp.addIntegerSpinnerCommandInput('seed', 'Graine aléatoire', 0, 9999, 1, 1)

            h = ChangedHandler(); cmd.inputChanged.add(h); handlers.append(h)
            h = ValidateHandler(); cmd.validateInputs.add(h); handlers.append(h)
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


class ValidateHandler(adsk.core.ValidateInputsEventHandler):
    def notify(self, args):
        try:
            inputs = args.inputs
            args.areInputsValid = all(inputs.itemById(i).selectionCount == 1
                                      for i in ('faceA', 'faceB', 'edge'))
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

            prm = {'r0': inputs.itemById('radius').value,          # cm
                   'dR_lo': inputs.itemById('dRlo').value,
                   'L_lo': inputs.itemById('Llo').value,
                   'dR_hi': inputs.itemById('dRhi').value,
                   'L_hi': inputs.itemById('Lhi').value,
                   'extra': inputs.itemById('extra').value}
            stats = build_geometry(design, result, u, prm, inputs.itemById('cpoints').value)

            msg = ('Points : %d (A), %d (B)\nBranches : %d (doublons fusionnés), créées : %d\n'
                   'Points sans candidat : %d (A), %d (B)'
                   % (result['nA'], result['nB'], len(result['branches']), stats['tubes'],
                      result['orphans']['A'], result['orphans']['B']))
            if stats['short']:
                msg += ('\n%d branche(s) plus courte(s) que L bas + L haut : évasements '
                        'superposés, sans partie centrale.' % stats['short'])
            if stats['unite_fail']:
                msg += ('\n%d pièce(s) non fusionnée(s) (union refusée) : laissée(s) en corps '
                        'séparés, à combiner manuellement.' % stats['unite_fail'])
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
