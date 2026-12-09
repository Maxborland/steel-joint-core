"""Quad meshes of the plate mid-surfaces (gmsh), with the weld lines and bolt circles on nodes.

Element size per plate after the IDEA defaults (references/cbfem-theory.md), see plate_sizes.
Weld lines: every weld puts its root line on each welded plate (on the face for a leg lying in the plate, on the
edge for a leg along the plate normal); the station reaches the throat centre from the root line by a rigid arm
(build.add_welds). A line gets the weld's station spacing, so a station normally has a node on both plates; where
two lines share an outline edge with different ends (outer and inner flange welds) the edge nodes fall elsewhere
and the station interpolates between the two line nodes around it.
A second line at the toe of an in-plane leg used to leave a strip one leg (4.2 mm) wide, which made gmsh grade the
whole plate down to it and left inverted quads where the strips of two welds met at a corner.
Away from the weld lines and bolt circles the element size grows by GRADING per unit distance up to the plate size
(_grade); gmsh's default spreads the boundary sizes over the whole plate instead.
Bolts: the hole is a circle of hole_nodes nodes. Where the washer circle (footprint_diameter) fits inside the plate,
the ring between hole and washer is meshed as four structured quarter patches, so the washer nodes are whole rings
at fixed radii and the same for every plate size; otherwise the washer nodes are the free-mesh nodes inside the
washer circle.
If gmsh leaves triangles or a quad whose Jacobian is not positive at the element's Gauss points, the plate is meshed
again in triangles at twice the size and every triangle split into three quads (gmsh's subdivision, convex by
construction); line and ring node counts are even, so the nodes land at the same places.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TOL = 1e-4  # mm
GRADING = 0.5  # element size growth per unit distance from a weld line or bolt circle (_grade)


@dataclass(frozen=True)
class Line:
    """A straight run of nodes on a plate: n equal intervals from p0 to p1 (plate-local 2D)."""
    p0: tuple
    p1: tuple
    n: int


@dataclass(frozen=True)
class Ring:
    bolt: str
    center: tuple
    r_hole: float
    r_washer: float
    n: int  # nodes on the hole circle, a multiple of 8


@dataclass
class PlateMesh:
    plate: object
    size: float
    uv: np.ndarray  # (N, 2) plate-local coordinates of the nodes
    quads: np.ndarray  # (E, 4) local node indices, counter-clockwise about the plate normal
    nodes: np.ndarray = None  # (N,) model node ids, set when the nodes are added to the model
    rings: dict = field(default_factory=dict)  # bolt id -> (hole node indices by angle, washer node indices, structured)
    subdivided: bool = False

    def on_segment(self, a, b) -> tuple[np.ndarray, np.ndarray]:
        """Local indices of the nodes on segment a-b and their distance from a, sorted."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a)
        e = (b - a) / L
        d = self.uv - a
        s = d @ e
        off = np.abs(d @ np.array([-e[1], e[0]]))
        k = np.flatnonzero((off < TOL) & (s > -TOL) & (s < L + TOL))
        order = np.argsort(s[k])
        return k[order], s[k][order]


def tidy_lines(plate, lines: list[Line], tol: float) -> tuple[list[Line], list[int]]:
    """Node lines a plate is meshed with, and for each input line the index of the line that carries its nodes.

    Detail finer than tol (the smallest element size) is not resolved: a line closer than tol to a parallel outline
    edge moves onto that edge, a line end closer than tol to the outline (along the line) moves onto it, and
    collinear lines that overlap become one line at the finest of their node spacings. Weld stations then reach
    their root by the rigid arm from the carrier line (build.add_welds). Without this the web weld of a half model
    (6 mm from the symmetry edge) and an inner flange weld starting 6 mm in from the edge left slivers that gmsh
    could only mesh by the triangle fallback, and the 5 % strain limit was reached in those slivers."""
    outline = [np.asarray(p, float) for p in plate.outline]
    edges = [(a, outline[(i + 1) % len(outline)]) for i, a in enumerate(outline)]
    work = []
    for ln in lines:
        p0, p1 = np.asarray(ln.p0, float), np.asarray(ln.p1, float)
        h = np.linalg.norm(p1 - p0) / ln.n
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        for a, b in edges:  # snap onto a parallel edge nearby
            e = (b - a) / np.linalg.norm(b - a)
            nrm = np.array([-e[1], e[0]])
            if abs(d @ nrm) < 1e-9 and max(abs((p - a) @ nrm) for p in (p0, p1)) < tol:
                off = ((p0 - a) @ nrm) * nrm
                if np.linalg.norm(off) > TOL:
                    p0, p1 = p0 - off, p1 - off
                break
        ends = []
        for p, out in ((p0, -d), (p1, d)):  # extend an end that stops just short of the outline
            best = None
            for a, b in edges:
                e = b - a
                den = out[0] * e[1] - out[1] * e[0]
                if abs(den) < 1e-12:
                    continue
                w = a - p
                t = (w[0] * e[1] - w[1] * e[0]) / den
                u = (w[0] * out[1] - w[1] * out[0]) / den
                if -TOL <= u <= 1 + TOL and t > -TOL and (best is None or t < best):
                    best = t
            ends.append(p + out * best if best is not None and TOL < best < tol else p)
        work.append([ends[0], ends[1], h])
    carrier = list(range(len(work)))
    merged = True
    while merged:  # collinear overlapping lines -> one
        merged = False
        for i in range(len(work)):
            for j in range(i + 1, len(work)):
                if carrier[i] != i or carrier[j] != j:
                    continue
                a0, a1, ha = work[i]
                b0, b1, hb = work[j]
                d = (a1 - a0) / np.linalg.norm(a1 - a0)
                nrm = np.array([-d[1], d[0]])
                if max(abs((b0 - a0) @ nrm), abs((b1 - a0) @ nrm)) > TOL:
                    continue
                sa = sorted([0.0, (a1 - a0) @ d])
                sb = sorted([(b0 - a0) @ d, (b1 - a0) @ d])
                if sb[0] > sa[1] + TOL or sa[0] > sb[1] + TOL:
                    continue
                lo, hi = min(sa[0], sb[0]), max(sa[1], sb[1])
                work[i] = [a0 + lo * d, a0 + hi * d, min(ha, hb)]
                carrier = [i if c == j else c for c in carrier]
                merged = True
    out, index = [], {}
    for i, (p0, p1, h) in enumerate(work):
        if carrier[i] == i:
            index[i] = len(out)
            n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / h - 1e-9)))
            n += n % 2 if n > 1 else 0
            out.append(Line(tuple(p0), tuple(p1), n))
    return out, [index[c] for c in carrier]


def plate_sizes(joint, st) -> dict:
    """Element size per plate (ShellSettings): member plates section_height / member_elements, plates welded to a
    member (end plates) the largest such section_height / plate_elements, others smaller side / elements_across;
    clipped to [min_size, max_size], times size_factor."""
    welded = {pid: [] for pid in joint.plates}
    for w in joint.welds:
        for p, q in (w.parts, w.parts[::-1]):
            mq = joint.member_of(q)
            if mq is not None and joint.member_of(p) is None:
                welded[p].append(mq.section_height)
    out = {}
    for pid, P in joint.plates.items():
        mb = joint.member_of(pid)
        if mb is not None:
            s = mb.section_height / st.member_elements
        elif welded[pid]:
            s = max(welded[pid]) / st.plate_elements
        else:
            s = float(np.ptp(np.asarray(P.outline), axis=0).min()) / st.elements_across
        out[pid] = float(np.clip(s, st.min_size, st.max_size)) * st.size_factor
    return out


def mesh_plate(plate, size: float, lines: list[Line], rings: list[Ring]) -> PlateMesh:
    import gmsh
    last = None
    for subdivide in (False, True):
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1 if subdivide else 0)
        try:
            uv, quads, tris, structured = _generate(plate, size * (2 if subdivide else 1), lines, rings,
                                                    2 if subdivide else 1)
        finally:
            gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
        bad = int(np.count_nonzero(gauss_jacobians(uv, quads).min(1) <= 0))
        last = (tris, bad)
        if not tris and not bad:
            pm = PlateMesh(plate, size, uv, quads, subdivided=subdivide)
            _find_rings(pm, rings, structured)
            return pm
    raise ValueError(f"пластина {plate.id}: gmsh оставил {last[0]} треугольников и {last[1]} вывернутых "
                     "четырёхугольников, четырёхугольная сетка не построена")


def gauss_jacobians(uv: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """(E, 4) Jacobian determinants of every bilinear quad at its 2 x 2 Gauss points, the points the shell element
    integrates at (shell.GP). Blossom keeps quads with a straight corner along embedded lines; they are positive here
    and fine for the element, an inverted quad is not."""
    c = uv[quads]
    g = 1 / np.sqrt(3.0)
    out = np.empty(c.shape[:2])
    for k, (xi, eta) in enumerate(((-g, -g), (g, -g), (g, g), (-g, g))):
        dxi = 0.25 * np.array([-(1 - eta), 1 - eta, 1 + eta, -(1 + eta)])
        deta = 0.25 * np.array([-(1 - xi), -(1 + xi), 1 + xi, 1 - xi])
        a, b = dxi @ c, deta @ c
        out[:, k] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


def _generate(plate, size, lines, rings, div):
    import gmsh

    gmsh.model.add(plate.id)
    geo = gmsh.model.geo
    pts: dict[tuple, int] = {}

    def point(p, h):
        key = (round(float(p[0]) / TOL), round(float(p[1]) / TOL))
        if key not in pts:
            pts[key] = geo.addPoint(float(p[0]), float(p[1]), 0.0, h)
        return pts[key]

    outline = [np.asarray(p, float) for p in plate.outline]
    # line ends on the outline become outline vertices, so lines on the edge are runs of boundary curves
    ends = [(np.asarray(ln.p0, float), np.linalg.norm(np.subtract(ln.p1, ln.p0)) / ln.n) for ln in lines]
    ends += [(np.asarray(ln.p1, float), np.linalg.norm(np.subtract(ln.p1, ln.p0)) / ln.n) for ln in lines]
    boundary = []  # (point, local size)
    for i, a in enumerate(outline):
        b = outline[(i + 1) % len(outline)]
        L = np.linalg.norm(b - a)
        e = (b - a) / L
        on = []
        for p, h in ends:
            s = (p - a) @ e
            if TOL < s < L - TOL and abs((p - a) @ np.array([-e[1], e[0]])) < TOL:
                on.append((s, p, h))
        boundary.append((a, size))
        boundary += [(p, h) for _, p, h in sorted(on, key=lambda t: t[0])]
    for p, h in ends:  # a line end at an outline corner refines it
        for k, (q, hq) in enumerate(boundary):
            if np.linalg.norm(p - q) < TOL:
                boundary[k] = (q, min(hq, h))
    btags = [point(p, h) for p, h in boundary]
    bcurves = [geo.addLine(btags[i], btags[(i + 1) % len(btags)]) for i in range(len(btags))]
    loops = [geo.addCurveLoop(bcurves)]
    for hole in plate.holes:
        hp = [point(p, size) for p in hole]
        loops.append(geo.addCurveLoop([geo.addLine(hp[i], hp[(i + 1) % len(hp)]) for i in range(len(hp))]))
    transfinite: list[tuple[int, int]] = []
    fine: list[tuple[int, float]] = []  # (curve, node spacing) of the weld lines and bolt circles
    patches, structured = [], {}
    for rg in rings:
        c = np.asarray(rg.center, float)
        h_arc = 2 * math.pi * rg.r_washer / rg.n
        # the structured washer ring needs clear plate around it: a weld or join line, or another bolt's ring, inside
        # it makes the patch overlap its neighbour and gmsh never returns. Such a hole is meshed free.
        reach = rg.r_washer + 0.5 * h_arc
        fits = (_inside(plate, c, reach)
                and all(_segment_distance(c, ln.p0, ln.p1) >= reach for ln in lines)
                and all(np.linalg.norm(c - np.asarray(o.center, float)) >= reach + o.r_washer
                        for o in rings if o is not rg))
        structured[rg.bolt] = fits
        q = rg.n // 4
        ang = np.arange(4) * math.pi / 2
        ctag = geo.addPoint(float(c[0]), float(c[1]), 0.0, h_arc)
        hp = [point(c + rg.r_hole * np.array([math.cos(t), math.sin(t)]), h_arc) for t in ang]
        harc = [geo.addCircleArc(hp[k], ctag, hp[(k + 1) % 4]) for k in range(4)]
        transfinite += [(t, q // div + 1) for t in harc]
        if not fits:
            fine += [(t, h_arc) for t in harc]
            loops.append(geo.addCurveLoop(harc))
            continue
        wp = [point(c + rg.r_washer * np.array([math.cos(t), math.sin(t)]), h_arc) for t in ang]
        warc = [geo.addCircleArc(wp[k], ctag, wp[(k + 1) % 4]) for k in range(4)]
        m = max(1, round((rg.r_washer - rg.r_hole) / (2 * math.pi * rg.r_hole / rg.n)))
        m = max(1, -(-m // div))
        rad = [geo.addLine(hp[k], wp[k]) for k in range(4)]
        transfinite += [(t, q // div + 1) for t in warc] + [(t, m + 1) for t in rad]
        fine += [(t, h_arc) for t in warc]
        for k in range(4):
            cl = geo.addCurveLoop([harc[k], rad[(k + 1) % 4], -warc[k], -rad[k]])
            patches.append(geo.addPlaneSurface([cl]))
        loops.append(geo.addCurveLoop(warc))
    surf = geo.addPlaneSurface(loops)
    inner = []
    for ln in lines:
        a, b = np.asarray(ln.p0, float), np.asarray(ln.p1, float)
        h = np.linalg.norm(b - a) / ln.n
        ta, tb = point(a, h), point(b, h)
        run = _boundary_run(boundary, bcurves, a, b)
        if run is None:
            t = geo.addLine(ta, tb)
            inner.append(t)
            transfinite.append((t, ln.n // div + 1))
            fine.append((t, h))
        else:
            for t, frac in run:
                transfinite.append((t, max(1, round(ln.n * frac)) // div + 1))
                fine.append((t, h))
    geo.synchronize()
    _grade(fine, size)
    for t, n in transfinite:
        gmsh.model.mesh.setTransfiniteCurve(t, n)
    for s in patches:
        gmsh.model.mesh.setTransfiniteSurface(s)
        gmsh.model.mesh.setRecombine(2, s)
    if inner:
        gmsh.model.mesh.embed(1, inner, 2, surf)
    # first pass: recombined quads. Fallback (div = 2): triangles at twice the size, each split into three quads by
    # the subdivision, which are convex by construction; a recombined quad can be inverted where weld lines meet.
    recombine = div == 1
    if recombine:
        gmsh.model.mesh.setRecombine(2, surf)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0 if GRADING else 1)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 8 if recombine else 6)
    gmsh.option.setNumber("Mesh.RecombineAll", 1 if recombine else 0)
    # Blossom rejects quads under quality 0.01 by default and leaves triangles where weld lines end inside a plate;
    # any quad it keeps is checked for a positive Jacobian afterwards (mesh_plate)
    gmsh.option.setNumber("Mesh.RecombineMinimumQuality", 0.0)
    gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    index = {int(t): i for i, t in enumerate(tags)}
    uv = xyz.reshape(-1, 3)[:, :2]
    quads, tris = [], 0
    for s in [surf] + patches:
        for etype, _, enodes in zip(*gmsh.model.mesh.getElements(2, s)):
            name, _, _, nper, *_ = gmsh.model.mesh.getElementProperties(etype)
            rows = np.asarray(enodes, int).reshape(-1, nper)
            if "Quadrilateral" in name:
                quads += [[index[int(t)] for t in r[:4]] for r in rows]
            else:
                tris += len(rows)
    gmsh.model.remove()
    quads = np.array(quads, int).reshape(-1, 4)
    used = np.unique(quads)
    new = -np.ones(len(uv), int)
    new[used] = np.arange(len(used))
    uv, quads = uv[used], new[quads]
    c = uv[quads]
    area = np.sum(c[..., 0] * np.roll(c[..., 1], -1, axis=1) - np.roll(c[..., 0], -1, axis=1) * c[..., 1], axis=1)
    quads[area < 0] = quads[area < 0][:, ::-1]
    return uv, quads, tris, structured


def _grade(fine, size):
    """Element size away from the weld lines and bolt circles: their spacing h, growing by GRADING per unit
    distance up to the plate size. gmsh's own extension of the boundary sizes interpolates them over the whole
    plate, so a cover welded on three sides was meshed at the station spacing everywhere."""
    import gmsh

    if not GRADING:
        return
    fld = gmsh.model.mesh.field
    groups: dict[float, list[int]] = {}
    for t, h in fine:
        if h < size * (1 - 1e-6):
            groups.setdefault(round(h, 6), []).append(t)
    if not groups:
        return
    out = []
    for h, tags in groups.items():
        length = sum(_curve_length(t) for t in tags)
        d = fld.add("Distance")
        fld.setNumbers(d, "CurvesList", tags)
        fld.setNumber(d, "Sampling", int(math.ceil(2 * length / h / len(tags))) + 2)
        th = fld.add("Threshold")
        fld.setNumber(th, "InField", d)
        fld.setNumber(th, "SizeMin", h)
        fld.setNumber(th, "SizeMax", size)
        fld.setNumber(th, "DistMin", 0.0)
        fld.setNumber(th, "DistMax", (size - h) / GRADING)
        out.append(th)
    mn = fld.add("Min")
    fld.setNumbers(mn, "FieldsList", out)
    fld.setAsBackgroundMesh(mn)


def _curve_length(tag) -> float:
    import gmsh

    a, b = gmsh.model.getParametrizationBounds(1, tag)
    n = 8
    pts = np.asarray(gmsh.model.getValue(1, tag, np.linspace(a[0], b[0], n + 1).tolist())).reshape(-1, 3)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def _boundary_run(boundary, bcurves, a, b):
    """The outline curves that make up segment a-b, with their share of its length; None if a-b is not on the
    outline."""
    P = [p for p, _ in boundary]
    ia = next((i for i, p in enumerate(P) if np.linalg.norm(p - a) < TOL), None)
    ib = next((i for i, p in enumerate(P) if np.linalg.norm(p - b) < TOL), None)
    if ia is None or ib is None:
        return None
    L = np.linalg.norm(b - a)
    n = len(P)
    for step in (1, -1):
        run, i, ok = [], ia, True
        while i != ib:
            j = (i + step) % n
            seg = P[j] - P[i]
            off = abs((P[j] - a) @ np.array([-(b - a)[1], (b - a)[0]]) / L)
            if off > TOL or (P[j] - a) @ (b - a) / L < -TOL:
                ok = False
                break
            run.append((bcurves[i if step == 1 else j], np.linalg.norm(seg) / L))
            i = j
        if ok and abs(sum(f for _, f in run) - 1) < 1e-6:
            return run
    return None


def _segment_distance(c, p0, p1) -> float:
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    t = np.clip((c - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return float(np.linalg.norm(a + t * (b - a) - c))


def _inside(plate, c, r) -> bool:
    """Circle (c, r) lies inside the outline and clear of the outline's own holes."""
    poly = [np.asarray(p, float) for p in plate.outline]
    if not _point_in(poly, c):
        return False
    for ring in [poly] + [[np.asarray(p, float) for p in h] for h in plate.holes]:
        for i, a in enumerate(ring):
            b = ring[(i + 1) % len(ring)]
            t = np.clip((c - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            if np.linalg.norm(a + t * (b - a) - c) < r:
                return False
    return True


def _point_in(poly, p) -> bool:
    inside = False
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            inside = not inside
    return inside


def _find_rings(pm: PlateMesh, rings: list[Ring], structured: dict):
    for rg in rings:
        d = pm.uv - np.asarray(rg.center, float)
        r = np.linalg.norm(d, axis=1)
        hole = np.flatnonzero(np.abs(r - rg.r_hole) < TOL)
        hole = hole[np.argsort(np.arctan2(d[hole, 1], d[hole, 0]))]
        washer = np.flatnonzero((r > rg.r_hole + TOL) & (r <= rg.r_washer + TOL))
        if len(hole) < 8:
            raise ValueError(f"болт {rg.bolt}: на пластине {pm.plate.id} не найдена кромка отверстия")
        if len(washer) < 3:
            raise ValueError(f"болт {rg.bolt}: на пластине {pm.plate.id} под шайбой меньше трёх узлов")
        pm.rings[rg.bolt] = (hole, washer, structured[rg.bolt])
