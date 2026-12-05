# -*- coding: utf-8 -*-
"""
Fusion 360 - Branches entre deux faces : points répartis par relaxation de Lloyd
(type Voronoï), appariés par l'intersection de deux cônes.

Usage : Utilitaires > Scripts et compléments > Créer un script (Python), remplacer
le contenu du .py par celui-ci, exécuter. Une boîte de dialogue s'ouvre.

Principe
  1. Chaque face reçoit n = densité x aire points, répartis par Lloyd discret.
  2. Pour chaque point de départ P (sur A, puis sur B), les candidats Q sont les
     points de l'autre face situés dans l'intersection de deux cônes de sommet P :
       - cône "normal"  : axe = normale à la surface en P, orientée vers l'autre
                          face, demi-angle = ANGLE NORMAL ;
       - cône "impression" : axe = sens d'impression (arête sélectionnée, éventuel
                          Flip), sommet en bas donc ouvert vers le haut,
                          demi-angle = ANGLE IMPRESSION.
     Q est donc toujours au-dessus de P (pas de surplomb au-delà de l'angle).
  3. Un candidat est retenu (le plus proche, ou aléatoire). Les doublons A->B / B->A
     sont fusionnés ; un même point peut servir à plusieurs branches.
  4. Les branches sont créées en cylindres (provisoire) et, en option, en points de
     construction.

Les deux sens (A->B et B->A) sont toujours évalués : si les deux faces contiennent
le sens d'impression (parois verticales), des branches partent des deux côtés ;
sinon la contrainte "au-dessus de P" ne laisse que le sens montant.
Une intersection non vide exige : angle(normale, sens d'impression) <= somme des
deux demi-angles.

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
MODE_NEAREST = 'Plus proche'
MODE_RANDOM = 'Aléatoire'

handlers = []             # références conservées pour éviter le ramasse-miettes
_preview = [None]         # groupe de graphiques temporaires (flèche du sens d'impression)


# ---------------------------------------------------------------- vecteurs
def tup(p):
    return (p.x, p.y, p.z)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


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


# ---------------------------------------------------------------- géométrie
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


def pick(P, n, targets, u, cos_n, cos_p, mode, rng):
    """Indice du point d'arrivée dans l'intersection des deux cônes, ou None."""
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
    if mode == MODE_RANDOM:
        return rng.choice(cands)[1]
    return min(cands)[1]


def compute_branches(faceA, faceB, u, density, ang_n, ang_p, mode, seed):
    rng = random.Random(seed)
    cA = tup(faceA.centroid)
    cB = tup(faceB.centroid)
    ptsA, nrmA, capA = make_points(faceA, cB, density, rng)
    ptsB, nrmB, capB = make_points(faceB, cA, density, rng)
    cos_n = math.cos(ang_n)
    cos_p = math.cos(ang_p)

    branches = {}
    orphans = {'A': 0, 'B': 0}
    for tag, sP, sN, tag2, tP in (('A', ptsA, nrmA, 'B', ptsB),
                                  ('B', ptsB, nrmB, 'A', ptsA)):
        for i in range(len(sP)):
            j = pick(sP[i], sN[i], tP, u, cos_n, cos_p, mode, rng)
            if j is None:
                orphans[tag] += 1
                continue
            key = frozenset(((tag, i), (tag2, j)))
            if key not in branches:
                branches[key] = (sP[i], tP[j])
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
    try:
        if g is not None and g.isValid:
            g.deleteMe()
    except Exception:
        pass
    _preview[0] = None


def show_preview(root, edge, flip):
    """Flèche temporaire indiquant le sens d'impression (haut) retenu."""
    clear_preview()
    u, p0, p1 = print_direction(edge, flip)
    mid = tuple((p0[i] + p1[i]) / 2.0 for i in range(3))
    length = max(0.5 * norm(sub(p1, p0)), 1.0)
    tip = tuple(mid[i] + u[i] * length for i in range(3))
    h = 0.2 * length
    back = tuple(tip[i] - u[i] * h for i in range(3))
    ref = (1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else (0.0, 1.0, 0.0)
    v1 = unit(cross(u, ref))
    v2 = cross(u, v1)
    segs = [(mid, tip)]
    for v in (v1, neg(v1), v2, neg(v2)):
        segs.append((tip, tuple(back[i] + v[i] * 0.5 * h for i in range(3))))

    group = root.customGraphicsGroups.add()
    for a, b in segs:
        c = group.addCurve(adsk.core.Line3D.create(P3(a), P3(b)))
        try:
            c.color = adsk.fusion.CustomGraphicsSolidColorEffect.create(
                adsk.core.Color.create(255, 60, 0, 255))
            c.weight = 3
        except Exception:
            pass
    _preview[0] = group
    try:
        adsk.core.Application.get().activeViewport.refresh()
    except Exception:
        pass


# ---------------------------------------------------------------- création des corps
def build_geometry(design, result, radius, with_points):
    root = design.rootComponent
    tl = design.timeline
    start = tl.markerPosition
    n_tubes = 0

    if radius > 0 and result['branches']:
        bm = adsk.fusion.TemporaryBRepManager.get()
        base = None
        if design.designType == adsk.fusion.DesignTypes.ParametricDesignType:
            base = root.features.baseFeatures.add()
            base.name = 'Branches'
            base.startEdit()
        try:
            for P, Q in result['branches']:
                body = bm.createCylinderOrCone(P3(P), radius, P3(Q), radius)
                if base is not None:
                    root.bRepBodies.add(body, base)
                else:
                    root.bRepBodies.add(body)
                n_tubes += 1
        finally:
            if base is not None:
                base.finishEdit()

    if with_points:
        seen = {}
        for P, Q in result['branches']:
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
    return n_tubes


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
            dd = inp.addDropDownCommandInput('mode', 'Choix du point d\'arrivée',
                                             adsk.core.DropDownStyles.TextListDropDownStyle)
            dd.listItems.add(MODE_NEAREST, True)
            dd.listItems.add(MODE_RANDOM, False)
            inp.addValueInput('angN', 'Cône normal : demi-angle', 'deg', VI.createByString('60 deg'))
            inp.addValueInput('angP', 'Cône impression : demi-angle', 'deg', VI.createByString('45 deg'))
            inp.addValueInput('radius', 'Rayon des tubes (0 = aucun)', 'mm', VI.createByString('1 mm'))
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
            pass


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
                inputs.itemById('mode').selectedItem.name,
                inputs.itemById('seed').value)

            n_tubes = build_geometry(design, result,
                                     inputs.itemById('radius').value,   # cm
                                     inputs.itemById('cpoints').value)

            msg = ('Points : %d (A), %d (B)\nBranches : %d (doublons fusionnés), tubes créés : %d\n'
                   'Points sans candidat : %d (A), %d (B)'
                   % (result['nA'], result['nB'], len(result['branches']), n_tubes,
                      result['orphans']['A'], result['orphans']['B']))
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
