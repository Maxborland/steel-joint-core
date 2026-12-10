"""Stage 2: model assembly. Builds the solid FE mesh of plates, welds and bolts and writes the CalculiX .inp deck.

Plates: gmsh meshes the plate outline in 2D (quads, triangles where needed), the mesh is extruded through
the thickness in `plate_layers` layers: C3D20R hexahedra and C3D15 wedges (or C3D8I / C3D6 when linear).
Welds: structured solid prisms along the weld root, tied (*TIE) to the plate faces under both legs. The weld
leg nodes are the TIE slaves, so ccx reports at them the force each plate puts into the weld (RF).
Bolts: the CBFEM component model (see README): a nonlinear axial spring between two rigid washers, and
compression-only radial gap elements from a rigid shank to every hole-edge node for bearing. Bolt holes are cut here.
Contacts: frictionless contact as one compression-only gap per slave face node; with friction, ccx
surface-to-surface penalty contact with Coulomb friction.
ccx reports RF at a node as the sum of the internal forces of all elements there, constraints excluded, so
RF at washer nodes is the washer force on the plate and RF at shank nodes is the bearing force on the plate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .joint import Bolt, BoltType, Joint, Plate, Weld

HEX_FACES = ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0))
WEDGE_FACES = ((0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0))
GEOM_TOL = 1e-3  # mm, for selecting nodes on planes and in boxes


@dataclass
class WeldMesh:
    weld: Weld
    elset: str
    nodes_a: np.ndarray  # leg nodes tied to parts[0] (root line included)
    nodes_b: np.ndarray  # leg nodes tied to parts[1]
    segments: int
    section_area: float  # area of the cross-section carrying the weld force (throat area per unit length)


@dataclass
class BoltMesh:
    bolt: Bolt
    stiffness: float  # elastic axial stiffness k of the bolt spring, N/mm
    bearing_stiffness: dict[str, float]  # part -> k_el of the bearing links, N/mm
    curve: list[tuple[float, float]]  # (force, elongation) of the axial spring as written to the deck
    tension_set: str  # nset of the spring end node at the nut: RF there is the spring force
    tension_node: int
    washer_sets: list[tuple[str, str, np.ndarray]]  # (part, nset, nodes) for head and nut washers
    bearing_sets: list[tuple[str, str, np.ndarray]]  # (part, nset, shank nodes)
    pretension_node: int


@dataclass
class ContactGaps:
    nset: str  # the master-side gap nodes: RF there is the gap force, summed it is the force on the slave part
    nodes: np.ndarray
    areas: np.ndarray  # slave area each gap stands for, mm2
    normal: np.ndarray  # unit normal of the master face, pointing to the slave
    weights: list[tuple[np.ndarray, np.ndarray]]  # per gap: master face nodes and the shape-function weights of q
    slave_nset: str = ""  # the slave surface nodes of the gaps, in the order of `nodes`
    slaves: np.ndarray = field(default_factory=lambda: np.array([], int))
    clearance: np.ndarray = field(default_factory=lambda: np.array([]))  # initial opening of each gap, mm


@dataclass
class FeModel:
    """Everything later stages need to interpret the solver output; plain data, no solver state."""
    inp_path: Path
    coords: np.ndarray  # node id -> xyz (row 0 unused)
    node_part: np.ndarray  # node id -> plate id ("" for weld and auxiliary nodes)
    elem_part: dict[int, str]  # element id -> plate or weld id
    elem_centroid: dict[int, np.ndarray]
    plate_elsets: dict[str, str]
    welds: list[WeldMesh]
    support_nodes: dict[str, np.ndarray]
    support_names: dict[str, str]
    load_nodes: dict[str, tuple[int, int]]  # load point -> (ref node, rot node)
    load_sets: dict[str, tuple[str, np.ndarray]]  # load point -> (nset, linked plate nodes)
    weld_names: dict[str, tuple[str, str]]  # weld id -> nset names of the two legs
    bolts: list[BoltMesh] = field(default_factory=list)
    contact_names: dict[str, tuple[str, str]] = field(default_factory=dict)  # contact id -> (slave, master) surfaces
    contact_gaps: dict[str, "ContactGaps"] = field(default_factory=dict)  # frictionless contacts modelled by gaps
    load_start: float = 0.0  # solver time at which the load step starts (1 after a preload step)
    stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class _Builder:
    def __init__(self):
        self.coords: list[np.ndarray] = [np.zeros(3)]
        self.elements: list[tuple[str, str, list[int]]] = []  # (ccx type, elset, nodes)

    def add_nodes(self, xyz: np.ndarray) -> np.ndarray:
        first = len(self.coords)
        self.coords.extend(np.atleast_2d(xyz))
        return np.arange(first, first + len(np.atleast_2d(xyz)))

    def add_element(self, etype: str, elset: str, nodes) -> int:
        self.elements.append((etype, elset, [int(n) for n in nodes]))
        return len(self.elements)


# ---------------------------------------------------------------- plates

def _weld_refinement(plate: Plate, welds: list[Weld], fine: float) -> list:
    """Points on the weld root and leg toe lines that touch this plate, in plate-local 2D coordinates."""
    out = []
    for w in welds:
        if plate.id not in w.parts:
            continue
        leg = w.legs[w.parts.index(plate.id)] * w.leg_length
        size = w.mesh_size or fine
        reach = w.leg_length + size
        for a, b in ((w.start, w.end), (w.start + leg, w.end + leg)):
            a2, b2 = plate.to_local(a)[:2], plate.to_local(b)[:2]
            n = max(2, int(math.ceil(np.linalg.norm(b2 - a2) / (size / 2))) + 1)
            out.append((a2 + np.outer(np.linspace(0, 1, n), b2 - a2), size, reach))
    return out


def _circle(center, r: float, n: int) -> np.ndarray:
    t = 2 * np.pi * np.arange(n) / n
    return np.asarray(center) + r * np.stack([np.cos(t), np.sin(t)], axis=1)


def hole_segments(bt: BoltType, size: float) -> int:
    return max(8, 4 * int(math.ceil(math.pi * bt.hole_diameter / (4 * size))))


def _bolt_holes(plate: Plate, bolts: tuple[Bolt, ...], fine: float):
    """Hole polygons cut for the bolts through this plate, and mesh refinement around hole and washer."""
    holes, refine = [], []
    for bolt in bolts:
        if plate.id not in bolt.parts:
            continue
        bt = bolt.type
        c = plate.to_local(bolt.head)[:2]
        holes.append([tuple(p) for p in _circle(c, bt.hole_diameter / 2, hole_segments(bt, fine))])
        r_out = max(bt.footprint_diameter, bt.washer_outer) / 2
        pts = np.vstack([_circle(c, r, max(8, int(math.ceil(2 * math.pi * r / (fine / 2)))))
                         for r in (bt.hole_diameter / 2, r_out)])
        refine.append((pts, fine, fine))
    return holes, refine


def _mesh_outline_2d(plate: Plate, size: float, refine: list, order: int, extra_holes: list):
    """2D mesh of the plate outline with holes. Returns (uv nodes, list of (kind, node index lists))."""
    import gmsh

    gmsh.model.add(plate.id)
    geo = gmsh.model.geo

    def loop(pts):
        tags = [geo.addPoint(x, y, 0.0) for x, y in pts]
        curves = [geo.addLine(tags[i], tags[(i + 1) % len(tags)]) for i in range(len(tags))]
        return geo.addCurveLoop(curves)

    surf = geo.addPlaneSurface([loop(plate.outline)] + [loop(h) for h in list(plate.holes) + extra_holes])
    probes = [[geo.addPoint(x, y, 0.0) for x, y in pts] for pts, _, _ in refine]
    geo.synchronize()
    fields = []
    for probe, (_, fine, reach) in zip(probes, refine):
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "PointsList", probe)
        f_thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thr, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMin", fine)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMax", size)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMin", reach)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMax", reach + size)
        fields.append(f_thr)
    if fields:
        f_min = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(f_min)
    else:
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0 if fields else 1)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
    gmsh.model.mesh.setRecombine(2, surf)
    gmsh.model.mesh.generate(2)
    if order == 2:
        gmsh.model.mesh.setOrder(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    index = {int(t): i for i, t in enumerate(tags)}
    uv = xyz.reshape(-1, 3)[:, :2]
    cells = []
    for etype, _, enodes in zip(*gmsh.model.mesh.getElements(2, surf)):
        name, _, _, nper, *_ = gmsh.model.mesh.getElementProperties(etype)
        kind = "quad" if "Quadrilateral" in name else "tri"
        for row in np.asarray(enodes, int).reshape(-1, nper):
            cells.append((kind, [index[int(t)] for t in row]))
    gmsh.model.remove()
    used = sorted({n for _, ns in cells for n in ns})  # drops the free refinement probe points
    new = {n: i for i, n in enumerate(used)}
    return uv[used], [(kind, [new[n] for n in ns]) for kind, ns in cells]


def _ccw(kind: str, nodes: list[int], uv: np.ndarray) -> list[int]:
    nc = 4 if kind == "quad" else 3
    c = uv[nodes[:nc]]
    area = np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    if area > 0:
        return nodes
    corners = [nodes[0]] + nodes[1:nc][::-1]
    mids = nodes[nc:][::-1]
    return corners + mids


def _mesh_plate(b: _Builder, plate: Plate, layers: int, order: int, uv, cells, elset: str):
    """Extrude the 2D mesh through the thickness. Returns the element faces on the two big plate faces as
    (element, ccx face number, face nodes: corners counter-clockwise in the plate plane, then midside nodes)."""
    faces = {"bottom": [], "top": []}
    corner = sorted({n for kind, ns in cells for n in ns[:4 if kind == "quad" else 3]})
    levels = layers * order + 1
    ids = np.zeros((levels, len(uv)), int)
    for lev in range(levels):
        use = range(len(uv)) if (order == 1 or lev % 2 == 0) else corner
        use = np.asarray(list(use), int)
        w = plate.thickness * lev / (levels - 1)
        ids[lev, use] = b.add_nodes(plate.to_global(uv[use, 0], uv[use, 1], np.full(len(use), w)))
    for kind, ns in cells:
        ns = _ccw(kind, ns, uv)
        nc = 4 if kind == "quad" else 3
        c, m = ns[:nc], ns[nc:]
        for k in range(layers):
            lo, hi = k * order, (k + 1) * order
            if order == 1:
                conn = list(ids[lo, c]) + list(ids[hi, c])
                etype = "C3D8I" if kind == "quad" else "C3D6"
            else:
                conn = list(ids[lo, c]) + list(ids[hi, c]) + list(ids[lo, m]) + list(ids[hi, m]) + list(ids[lo + 1, c])
                etype = "C3D20R" if kind == "quad" else "C3D15"
            eid = b.add_element(etype, elset, conn)
            # ccx face 1 is the corner face at the lower level, face 2 the one at the upper level
            if k == 0:
                faces["bottom"].append((eid, 1, [int(n) for n in ids[0, ns]]))
            if k == layers - 1:
                faces["top"].append((eid, 2, [int(n) for n in ids[levels - 1, ns]]))
    return faces


# ---------------------------------------------------------------- welds

def _weld_stations(w: Weld, segments: int, weld_size: float, order: int) -> np.ndarray:
    per_seg = max(1, int(math.ceil(w.length / segments / weld_size)))
    return np.linspace(0.0, w.length, segments * per_seg * order + 1)


def _mesh_weld_prism(b: _Builder, w: Weld, n: int, stations: np.ndarray, order: int, elset: str):
    """Triangular prism: the real fillet cross-section, subdivided into n*n triangles."""
    e_l = w.axis
    z = w.leg_length
    grid = n * order
    pts = {(i, j): w.legs[0] * z * i / grid + w.legs[1] * z * j / grid
           for i in range(grid + 1) for j in range(grid + 1 - i)}
    ids = {}
    for k, s in enumerate(stations):
        for (i, j), p in pts.items():
            if order == 2 and k % 2 == 1 and (i % 2 or j % 2):
                continue
            ids[(i, j, k)] = int(b.add_nodes(w.start + e_l * s + p)[0])
    tris = []
    for a in range(n):
        for c in range(n - a):
            tris.append(((a, c), (a + 1, c), (a, c + 1)))
            if a + c < n - 1:
                tris.append(((a + 1, c), (a + 1, c + 1), (a, c + 1)))
    s = order
    for t in tris:
        p = [np.array(v) * s for v in t]
        if np.cross(pts[tuple(p[1])] - pts[tuple(p[0])], pts[tuple(p[2])] - pts[tuple(p[0])]) @ e_l < 0:
            p = [p[0], p[2], p[1]]
        for k in range(0, len(stations) - 1, order):
            corners = [tuple(q) for q in p]
            if order == 1:
                conn = [ids[(*q, k)] for q in corners] + [ids[(*q, k + 1)] for q in corners]
                b.add_element("C3D6", elset, conn)
            else:
                mids = [tuple((p[i] + p[(i + 1) % 3]) // 2) for i in range(3)]
                conn = ([ids[(*q, k)] for q in corners] + [ids[(*q, k + 2)] for q in corners]
                        + [ids[(*q, k)] for q in mids] + [ids[(*q, k + 2)] for q in mids]
                        + [ids[(*q, k + 1)] for q in corners])
                b.add_element("C3D15", elset, conn)
    leg_a = np.array(sorted(v for (i, j, k), v in ids.items() if j == 0))
    leg_b = np.array(sorted(v for (i, j, k), v in ids.items() if i == 0 and j > 0))
    return leg_a, leg_b, w.throat


def _mesh_weld_throat(b: _Builder, w: Weld, n: int, stations: np.ndarray, order: int, elset: str):
    """Equivalent throat solid: a slab whose mid-plane is the throat plane (root line and bisector).

    Its section parallel to the throat is a*L everywhere, so the throat-plane stresses are the governing ones.
    The two faces across the throat are tied to the plates (projected onto the plate surface, ADJUST=NO).
    """
    e_l, e_b, e_n = w.throat_axes()
    a = w.throat
    h = a  # thickness across the throat plane
    grid_b, grid_n = n * order, n * order
    ids = {}
    for k, s in enumerate(stations):
        for i in range(grid_b + 1):
            for j in range(grid_n + 1):
                if order == 2 and (k % 2 == 1) + (i % 2 == 1) + (j % 2 == 1) > 1:
                    continue
                p = w.start + e_l * s + e_b * (a * i / grid_b) + e_n * (h * (j / grid_n - 0.5))
                ids[(i, j, k)] = int(b.add_nodes(p)[0])
    o = order
    for i in range(0, grid_b, o):
        for j in range(0, grid_n, o):
            for k in range(0, len(stations) - 1, o):
                # bottom face (station k) counterclockwise seen along +e_l: e_n x e_b = -e_l, so order (b, n)
                q = [(i, j), (i, j + o), (i + o, j + o), (i + o, j)]
                if np.cross(e_n, e_b) @ e_l < 0:
                    q = [q[0], q[3], q[2], q[1]]
                if o == 1:
                    conn = [ids[(*c, k)] for c in q] + [ids[(*c, k + 1)] for c in q]
                    b.add_element("C3D8I", elset, conn)
                else:
                    mids = [((q[m][0] + q[(m + 1) % 4][0]) // 2, (q[m][1] + q[(m + 1) % 4][1]) // 2) for m in range(4)]
                    conn = ([ids[(*c, k)] for c in q] + [ids[(*c, k + 2)] for c in q]
                            + [ids[(*c, k)] for c in mids] + [ids[(*c, k + 2)] for c in mids]
                            + [ids[(*c, k + 1)] for c in q])
                    b.add_element("C3D20R", elset, conn)
    leg_a = np.array(sorted(v for (i, j, k), v in ids.items() if j == grid_n))  # +e_n face, towards parts[0]
    leg_b = np.array(sorted(v for (i, j, k), v in ids.items() if j == 0))
    return leg_a, leg_b, a


# ---------------------------------------------------------------- faces and selections

def _exterior_faces(b: _Builder, elem_ids: range):
    count: dict[tuple, int] = {}
    faces = []
    for eid in elem_ids:
        etype, _, conn = b.elements[eid - 1]
        table = HEX_FACES if etype.startswith("C3D8") or etype.startswith("C3D20") else WEDGE_FACES
        for f, loc in enumerate(table):
            corners = tuple(conn[i] for i in loc)
            key = tuple(sorted(corners))
            count[key] = count.get(key, 0) + 1
            faces.append((key, eid, f + 1, corners))
    return [(eid, f, corners) for key, eid, f, corners in faces if count[key] == 1]


def _master_faces(coords, faces, w: Weld, leg: np.ndarray, reach: float):
    """Exterior plate faces lying in the plane of one weld leg, near the weld."""
    normal = np.cross(w.axis, leg)
    normal /= np.linalg.norm(normal)
    out = []
    for eid, f, corners in faces:
        c = coords[list(corners)]
        if np.max(np.abs((c - w.start) @ normal)) > GEOM_TOL * 10:
            continue
        mid = c.mean(axis=0) - w.start
        s, t = mid @ w.axis, mid @ leg
        if -reach <= s <= w.length + reach and -reach <= t <= w.leg_length + reach:
            out.append((eid, f))
    return out


def _loaded_face_nodes(b: "_Builder", coords, faces, w: Weld, leg: np.ndarray, leg_nodes: np.ndarray) -> np.ndarray:
    """Plate nodes that carry the tie force of one weld leg: the in-plane nodes of the master faces onto which a
    weld node projects. The master surface of the *TIE is wider (it must cover the leg with a margin), and the
    faces of that margin receive no force."""
    normal = np.cross(w.axis, leg)
    normal /= np.linalg.norm(normal)
    st = np.column_stack([(coords[leg_nodes] - w.start) @ w.axis, (coords[leg_nodes] - w.start) @ leg])
    tol = GEOM_TOL * 10
    out = []
    for eid, f in faces:
        conn = b.elements[eid - 1][2]
        table = HEX_FACES if len(conn) in (8, 20) else WEDGE_FACES
        c = coords[[conn[i] for i in table[f - 1]]] - w.start
        cs, ct = c @ w.axis, c @ leg
        inside = ((st[:, 0] >= cs.min() - tol) & (st[:, 0] <= cs.max() + tol)
                  & (st[:, 1] >= ct.min() - tol) & (st[:, 1] <= ct.max() + tol))
        if inside.any():
            out += [n for n in conn if abs((coords[n] - w.start) @ normal) < tol]
    return np.unique(np.array(out, dtype=int))


def _in_box(coords: np.ndarray, ids: np.ndarray, box) -> np.ndarray:
    lo, hi = box
    c = coords[ids]
    mask = np.all((c >= lo - GEOM_TOL) & (c <= hi + GEOM_TOL), axis=1)
    return ids[mask]


# ---------------------------------------------------------------- writer

def _write_ids(lines: list[str], ids, per_line=12):
    ids = [int(i) for i in ids]
    for k in range(0, len(ids), per_line):
        lines.append(", ".join(str(i) for i in ids[k:k + per_line]) + ",")


def _equation(terms) -> list[str]:
    """One *EQUATION entry: sum of c * u(node, dof) = 0, the first term is the dependent one."""
    flat = [f"{nd}, {dof}, {c:.9g}" for nd, dof, c in terms]
    return [str(len(terms))] + [", ".join(flat[i:i + 4]) for i in range(0, len(flat), 4)]


def _rigid_link(coords: np.ndarray, ids: np.ndarray, ref: int, rot: int) -> list[str]:
    """u_i = u_ref + theta x (x_i - x_ref), linear in theta (the rot node's translations are the rotations).

    *RIGID BODY would add nonlinear (finite rotation) MPCs, which do not balance a small-strain solid model
    once plastic rotations become large.
    """
    out = ["*EQUATION"]
    for n in ids:
        r = coords[n] - coords[ref]
        # (theta x r)_d as coefficients of theta_1..3 for d = 1..3
        cross = ((0.0, r[2], -r[1]), (-r[2], 0.0, r[0]), (r[1], -r[0], 0.0))
        for d in range(3):
            terms = [(int(n), d + 1, 1.0), (ref, d + 1, -1.0)]
            terms += [(rot, k + 1, -c) for k, c in enumerate(cross[d]) if abs(c) > 1e-12]
            out += _equation(terms)
    return out


def _material_cards(m, name: str) -> list[str]:
    out = [f"*MATERIAL, NAME={name}", "*ELASTIC", f"{m.E:.6g}, {m.nu:.6g}", "*PLASTIC", f"{m.fy:.6g}, 0."]
    if m.hardening > 0:
        out.append(f"{m.fy + m.hardening:.6g}, 1.")
    return out


# ---------------------------------------------------------------- bolts (CBFEM component model)

D_M16 = 16.0  # mm, reference diameter in the CBFEM bearing stiffness


def bolt_axial_stiffness(bt: BoltType, grip: float) -> float:
    """k = 1/(D_LB + D_LW), CBFEM theory page (after VDI 2230 and Agerskov 1976).

    The grip length L_s is taken as the plate stack plus both washers (our reading of "bolt grip length").
    """
    d, E = bt.diameter, bt.E
    L_s = grip + bt.washer_thickness
    d_lb = (L_s + 0.4 * d) / (E * math.pi * d ** 2 / 4) + 0.85 * d / (E * bt.tensile_area)
    a_pp = 0.75 * bt.head_diameter * (bt.washer_thickness - bt.head_diameter) / (bt.washer_inner ** 2 - bt.washer_outer ** 2)
    a_p = (math.pi / 4 * (bt.head_diameter ** 2 - bt.washer_inner ** 2)
           + 0.5 * (bt.washer_outer ** 2 - bt.head_diameter ** 2) * math.atan(a_pp))
    d_lw = bt.washer_thickness / (E * a_p)
    return 1.0 / (d_lb + d_lw)


def bolt_curve(bt: BoltType, k: float, tension_limit: float | None, length: float) -> list[tuple[float, float]]:
    """(force, elongation) of the axial spring, ascending in elongation.

    Tension: the CBFEM bilinear diagram, F_t,el = F_t,Rd/(c1*c2 - c1 + 1), plastic slope c1*k up to
    u_t,Rd = c2*u_el where the force equals F_t,Rd; continued with the same slope beyond, because ccx keeps the
    force constant past the last point and a zero tangent makes the system singular. Without a tension limit the
    spring stays linear. Compression: k/1000, so the bolt carries practically no compression (the plates do,
    through contact) while the spring never loses its tangent.
    """
    pts = [(-0.5 * length * k * 1e-3, -0.5 * length), (0.0, 0.0)]
    if tension_limit is None:
        return pts + [(k * length, length)]
    c1 = (bt.fub - bt.fyb) / (bt.elongation * bt.E / 4 - bt.fyb)
    c2 = bt.elongation * bt.E / (4 * bt.fyb)
    f_el = tension_limit / (c1 * c2 - c1 + 1)
    u_el = f_el / k
    u_rd = c2 * u_el
    u_end = max(10 * u_rd, length)
    return pts + [(f_el, u_el), (tension_limit, u_rd), (tension_limit + c1 * k * (u_end - u_rd), u_end)]


def bearing_stiffness(bt: BoltType, thickness: float, fu_plate: float) -> float:
    """k_el = 1/(1/k11 + 1/k12) of one bolt in one plate, CBFEM theory page; t_min taken as this plate's thickness."""
    k11 = 8 * bt.diameter ** 2 * bt.fub / D_M16
    k_t = min(2.5, 1.5 * thickness / D_M16)
    k12 = 12 * k_t * bt.diameter * fu_plate
    return 1.0 / (1.0 / k11 + 1.0 / k12)


BEARING_SMOOTHING = 0.01  # mm


def _bearing_gaps(elset: str, direction: np.ndarray, k: float) -> list[str]:
    """Compression-only shank-to-hole links as GAPUNI elements with zero clearance.

    ccx models a gap with the linear contact law F = k e (1/2 + atan(e/eps)/pi) (manual §7.65, eq. 249), which is
    smooth: with a sharp kink, links near the neutral line of the hole flip between Newton iterations and the
    solution does not settle. eps = BEARING_SMOOTHING, set through the tensile force at infinity k*eps/pi, keeps the
    deviation from a compression-only link below about 0.05 mm of hole movement. A gap acts along a fixed direction,
    so, unlike a spring, it does not tilt and pull the plates along the axis when they move apart.
    """
    n = direction
    return [f"*GAP, ELSET={elset}", f"0., {n[0]:.9g}, {n[1]:.9g}, {n[2]:.9g}, 0., {k:.9g}, {k * BEARING_SMOOTHING / math.pi:.9g}"]


def _spring_curve(elset: str, pts) -> list[str]:
    # a blank line follows *SPRING for SPRINGA; ccx tells the data lines apart by the decimal points
    return [f"*SPRING, ELSET={elset}, NONLINEAR", ""] + [f"{f:.9e}, {u:.9e}" for f, u in pts]


def _bolt_model(b: "_Builder", bolt: Bolt, k_bolt: int, coords: np.ndarray, part_nodes: dict, joint: Joint,
                taken: np.ndarray, tied: dict) -> tuple[BoltMesh, list[str], list[str], list[str]]:
    """Nodes, springs and constraints of one bolt.

    Returns (bolt mesh, element-definition lines, constraint lines, warnings). tied: plate nodes a weld ties to, per
    plate; the washer leaves them out, because their RF also holds the weld force and the washer force would be wrong.
    """
    bt, axis = bolt.type, bolt.axis
    r_hole, r_fp = bt.hole_diameter / 2, bt.footprint_diameter / 2
    tol = GEOM_TOL * 10
    errors, notes = [], []

    def local(ids):
        d = coords[ids] - bolt.head
        s = d @ axis
        return s, np.linalg.norm(d - np.outer(s, axis), axis=1)

    def washer(pid, s_face, label):
        ids = part_nodes[pid]
        s, r = local(ids)
        sel = ids[(np.abs(s - s_face) < tol) & (r > r_hole + tol) & (r <= r_fp + tol)]
        under_weld = np.intersect1d(sel, tied.get(pid, []))
        if len(under_weld):
            notes.append(f"болт '{bolt.id}': шайба ({label}) заходит на привязку шва к детали '{pid}'; "
                         f"{len(under_weld)} узлов под швом в шайбу не входят")
            sel = np.setdiff1d(sel, under_weld)
        clash = np.intersect1d(sel, taken)
        if len(clash):
            errors.append(f"болт '{bolt.id}': шайба ({label}) захватывает узлы, уже занятые закреплением, нагрузкой "
                          f"или другим болтом ({len(clash)} шт.); отодвиньте болт или уменьшите footprint_diameter")
        if len(sel) < 3:
            errors.append(f"болт '{bolt.id}': под шайбой ({label}) на детали '{pid}' меньше трёх узлов")
        return sel

    tag = f"B{k_bolt}"
    head_ids = washer(bolt.parts[0], 0.0, "головка")
    nut_ids = washer(bolt.parts[-1], bolt.grip, "гайка")
    nut_xyz = bolt.head + axis * bolt.grip
    H, Hr, N, Nr, M, T = (int(n) for n in b.add_nodes(np.array([bolt.head, bolt.head, nut_xyz, nut_xyz, nut_xyz, nut_xyz])))
    k = bolt_axial_stiffness(bt, bolt.grip)
    limit = joint.limits.for_part(joint.limits.bolt_tension, bolt.id)
    curve = bolt_curve(bt, k, limit, bolt.grip)
    b.add_element("SPRINGA", f"{tag}T", [H, M])
    elements = _spring_curve(f"{tag}T", curve)

    shank, bearing_sets, k_el = {}, [], {}
    for j, pid in enumerate(bolt.parts):
        ids = part_nodes[pid]
        s, r = local(ids)
        hole = ids[r <= r_hole + tol]
        if len(hole) < 8:
            errors.append(f"болт '{bolt.id}': на кромке отверстия в детали '{pid}' не найдено узлов")
            continue
        plate = joint.plates[pid]
        k_el[pid] = bearing_stiffness(bt, plate.thickness, joint.materials[plate.material].fu)
        k_link = 4.0 * k_el[pid] / len(hole)  # half of the ring is in compression: sum of cos^2 over it is n/4
        hs, _ = local(hole)
        radial = coords[hole] - bolt.head - np.outer(hs, axis)
        radial /= np.linalg.norm(radial, axis=1)[:, None]
        directions = {}
        for n, e in zip(hole, radial):
            directions.setdefault(tuple(np.round(e, 6)), []).append(int(n))
        level_node = {lev: int(b.add_nodes(bolt.head + axis * lev)[0]) for lev in np.unique(np.round(hs, 6))}
        mine = list(level_node.values())
        node_level = dict(zip(hole.tolist(), np.round(hs, 6)))
        for g, (e, nodes) in enumerate(directions.items(), start=1):
            for n in nodes:
                b.add_element("GAPUNI", f"{tag}S{j + 1}G{g}", [level_node[node_level[n]], n])
            elements += _bearing_gaps(f"{tag}S{j + 1}G{g}", np.array(e), k_link)
        shank.update({node: lev for lev, node in level_node.items()})
        bearing_sets.append((pid, f"{tag}S{j + 1}N", np.array(mine)))
    if errors:
        raise ValueError("\n".join(errors))

    # rigid shank: a rigid body on the shank node farthest from the head, turning with the head washer. The bearing
    # forces on plates at different levels form a couple; the head takes it, as a bolt clamped under its head does.
    # A weak axial spring to the head node holds the shank along the axis, where bearing gives it no stiffness.
    s0 = max(shank, key=shank.get)
    s_rot = int(b.add_nodes(b.coords[s0][None, :])[0])
    b.add_element("SPRINGA", f"{tag}A", [H, s0])
    elements += [f"*SPRING, ELSET={tag}A", "", f"{k * 1e-3:.9e}"]
    coords_now = np.asarray(b.coords)
    eqs = _rigid_link(coords_now, np.array([n for n in shank if n != s0], int), s0, s_rot)
    for d in range(3):
        eqs += _equation([(s_rot, d + 1, 1.0), (Hr, d + 1, -1.0)])
    # spring end M follows the nut washer plus the pretension gap T along the axis: a force on T is the bolt tension
    for d in range(3):
        eqs += _equation([(M, d + 1, 1.0), (N, d + 1, -1.0)] + ([(T, 1, -float(axis[d]))] if abs(axis[d]) > 1e-12 else []))
    eqs += _rigid_link(coords_now, head_ids, H, Hr)[1:]
    eqs += _rigid_link(coords_now, nut_ids, N, Nr)[1:]
    bm = BoltMesh(bolt, k, k_el, curve, f"{tag}M", M,
                  [(bolt.parts[0], f"{tag}H", head_ids), (bolt.parts[-1], f"{tag}N", nut_ids)], bearing_sets, T)
    return bm, elements, eqs, notes


# ---------------------------------------------------------------- frictionless contact by gaps

def _shape(kind: str, n_nodes: int, xi: float, eta: float) -> np.ndarray:
    """Shape functions of a face: quad (natural coords -1..1) or triangle (area coords xi, eta), with or without
    midside nodes, in the node order corners counter-clockwise then midside nodes."""
    if kind == "quad":
        cx, cy = np.array([-1, 1, 1, -1]), np.array([-1, -1, 1, 1])
        if n_nodes == 4:
            return 0.25 * (1 + cx * xi) * (1 + cy * eta)
        corner = 0.25 * (1 + cx * xi) * (1 + cy * eta) * (cx * xi + cy * eta - 1)
        mid = 0.5 * np.array([(1 - xi ** 2) * (1 - eta), (1 + xi) * (1 - eta ** 2),
                              (1 - xi ** 2) * (1 + eta), (1 - xi) * (1 - eta ** 2)])
        return np.concatenate([corner, mid])
    L = np.array([1 - xi - eta, xi, eta])
    if n_nodes == 3:
        return L
    return np.concatenate([L * (2 * L - 1), 4 * np.array([L[0] * L[1], L[1] * L[2], L[2] * L[0]])])


def _natural(kind: str, c: np.ndarray, p: np.ndarray) -> tuple[float, float, bool]:
    """Natural coordinates of point p in a straight-sided face with corner points c (2D); inside flag."""
    if kind == "tri":
        m = np.column_stack([c[1] - c[0], c[2] - c[0]])
        xi, eta = np.linalg.solve(m, p - c[0])
        return xi, eta, min(xi, eta, 1 - xi - eta) > -1e-6
    xi = eta = 0.0
    for _ in range(20):
        n = _shape("quad", 4, xi, eta)
        r = n @ c - p
        cx, cy = np.array([-1, 1, 1, -1]), np.array([-1, -1, 1, 1])
        j = np.column_stack([(0.25 * cx * (1 + cy * eta)) @ c, (0.25 * cy * (1 + cx * xi)) @ c])
        d = np.linalg.solve(j, r)
        xi, eta = xi - d[0], eta - d[1]
        if np.abs(d).max() < 1e-12:
            break
    return xi, eta, max(abs(xi), abs(eta)) < 1 + 1e-6


CONTACT_TENSION = 1e-3  # N/mm2 of slave area: the tension an open gap still carries (ccx default for a gap: 1e-3 N)


def _contact_gaps(b: "_Builder", joint: Joint, c, k: int, plate_faces: dict, penalty: float):
    """Frictionless contact as one compression-only gap per slave surface node.

    The gap runs from the slave node to a new node that follows the master face at the node's projection
    (*EQUATION with the face shape functions), along the master face normal. Each gap has stiffness
    penalty x (slave area of the node). This is small-sliding node-to-surface contact: the projection is fixed.
    Unlike ccx surface-to-surface contact, which rebuilds its contact elements in every increment, a gap keeps
    its state from one increment to the next, so the solver needs a few iterations per increment instead of tens.
    Slave nodes over a hole or off the master face get no gap.
    """
    slave, master = joint.plates[c.slave.part], joint.plates[c.master.part]
    normal = master.normal if c.master.side == "top" else -master.normal
    coords = np.asarray(b.coords)
    area: dict[int, float] = {}
    for _, _, nodes in plate_faces[slave.id][c.slave.side]:
        nc = 4 if len(nodes) in (4, 8) else 3
        uv = slave.to_local(coords[nodes[:nc]])[:, :2]
        a = 0.5 * abs(np.sum(uv[:, 0] * np.roll(uv[:, 1], -1) - np.roll(uv[:, 0], -1) * uv[:, 1]))
        # positive lumping of a uniform pressure: quad8 corners 1/12, midsides 1/6; tri6 midsides 1/3; linear equal
        w = {4: [0.25] * 4, 3: [1 / 3] * 3, 8: [1 / 12] * 4 + [1 / 6] * 4, 6: [0.0] * 3 + [1 / 3] * 3}[len(nodes)]
        for n, wi in zip(nodes, w):
            area[n] = area.get(n, 0.0) + wi * a
    faces = plate_faces[master.id][c.master.side]
    corners = [master.to_local(coords[nodes[:4 if len(nodes) in (4, 8) else 3]])[:, :2] for _, _, nodes in faces]
    lo = np.array([cc.min(axis=0) for cc in corners]) - 1e-6
    hi = np.array([cc.max(axis=0) for cc in corners]) + 1e-6
    tag = f"C{k}"
    elements, eqs, gap_nodes, gap_areas, weights, slaves, opening0 = [], ["*EQUATION"], [], [], [], [], []
    for n, a in area.items():
        if a <= 0:
            continue
        p3 = master.to_local(coords[n])
        p = p3[:2]
        for f in np.flatnonzero(np.all((p >= lo) & (p <= hi), axis=1)):
            nodes = faces[f][2]
            kind = "quad" if len(nodes) in (4, 8) else "tri"
            xi, eta, inside = _natural(kind, corners[f], p)
            if inside:
                break
        else:
            continue
        nf = _shape(kind, len(nodes), xi, eta)
        xq = nf @ coords[nodes]
        q = int(b.add_nodes(xq)[0])
        for d in range(3):
            eqs += _equation([(q, d + 1, 1.0)] + [(m, d + 1, -float(w)) for m, w in zip(nodes, nf) if abs(w) > 1e-12])
        b.add_element("GAPUNI", f"{tag}G{len(gap_nodes) + 1}", [q, n])
        stiff = penalty * a
        # ccx treats a gap at exactly zero clearance as open (no stiffness); a 1e-9 mm overlap starts it closed
        clearance = float((coords[n] - xq) @ normal) - 1e-9
        elements += [f"*GAP, ELSET={tag}G{len(gap_nodes) + 1}",
                     f"{clearance:.9g}, {normal[0]:.9g}, {normal[1]:.9g}, {normal[2]:.9g}, 0., {stiff:.9g}, "
                     f"{CONTACT_TENSION * a:.9g}"]
        gap_nodes.append(q)
        gap_areas.append(a)
        slaves.append(n)
        opening0.append(float((coords[n] - xq) @ normal))
        weights.append((np.asarray(nodes), nf))
    if not gap_nodes:
        raise ValueError(f"контакт '{c.id}': ни один узел поверхности {c.slave.part} не лежит над поверхностью {c.master.part}")
    return ContactGaps(f"{tag}Q", np.array(gap_nodes), np.array(gap_areas), normal, weights, f"{tag}P",
                       np.array(slaves, int), np.array(opening0)), elements, eqs


# ---------------------------------------------------------------- deck

def assemble(joint: Joint, workdir: Path) -> FeModel:
    """Mesh the joint and write <workdir>/model.inp. Raises ValueError for geometry that cannot be meshed."""
    import gmsh

    workdir.mkdir(parents=True, exist_ok=True)
    an, mesh = joint.analysis, joint.analysis.mesh
    order = 1 if mesh.plate_element == "C3D8I" else 2
    b = _Builder()
    plate_ranges: dict[str, range] = {}
    plate_elsets, elem_part, plate_faces = {}, {}, {}

    gmsh.initialize(["-noenv"], readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        for k, plate in enumerate(joint.plates.values(), start=1):
            elset = f"P{k}"
            plate_elsets[plate.id] = elset
            holes, refine = _bolt_holes(plate, joint.bolts, mesh.bolt_size)
            refine += _weld_refinement(plate, list(joint.welds), mesh.weld_size)
            uv, cells = _mesh_outline_2d(plate, plate.mesh_size or mesh.size, refine, order, holes)
            first = len(b.elements) + 1
            plate_faces[plate.id] = _mesh_plate(b, plate, plate.layers or mesh.plate_layers, order, uv, cells, elset)
            plate_ranges[plate.id] = range(first, len(b.elements) + 1)
    finally:
        gmsh.finalize()

    welds = []
    for k, w in enumerate(joint.welds, start=1):
        elset = f"W{k}"
        segments = max(1, int(round(w.length / max(mesh.weld_segment, w.mesh_size or 0.0))))
        stations = _weld_stations(w, segments, w.mesh_size or mesh.weld_size, order)
        first = len(b.elements) + 1
        mesher = _mesh_weld_prism if an.weld_model == "prism" else _mesh_weld_throat
        leg_a, leg_b, area = mesher(b, w, mesh.weld_divisions, stations, order, elset)
        for eid in range(first, len(b.elements) + 1):
            elem_part[eid] = w.id
        welds.append(WeldMesh(w, elset, leg_a, leg_b, segments, area))

    coords = np.asarray(b.coords)
    node_part = np.full(len(coords), "", dtype=object)
    part_nodes = {}
    for pid, rng in plate_ranges.items():
        for eid in rng:
            elem_part[eid] = pid
        part_nodes[pid] = np.unique([n for eid in rng for n in b.elements[eid - 1][2]])
        node_part[part_nodes[pid]] = pid

    def region_nodes(region):
        return np.unique(np.concatenate([_in_box(coords, part_nodes[p], region.box) for p in region.parts]))

    errors = []
    weld_faces = {}  # (weld index, side) -> (master faces, plate nodes that carry the tie force of the leg)
    for k, wm in enumerate(welds, start=1):
        w = wm.weld
        for side, pid in enumerate(w.parts):
            reach = (joint.plates[pid].mesh_size or mesh.size) + w.leg_length
            faces = _master_faces(coords, _exterior_faces(b, plate_ranges[pid]), w, w.legs[side], reach)
            if not faces:
                errors.append(f"шов '{w.id}': катет {side + 1} не лежит на поверхности детали '{pid}' "
                              f"(нет граней детали в плоскости катета); проверьте start, end и legs")
                continue
            leg_nodes = (wm.nodes_a, wm.nodes_b)[side]
            weld_faces[(k, side)] = (faces, _loaded_face_nodes(b, coords, faces, w, w.legs[side], leg_nodes))
    tied = {}
    for (k, side), (_, nodes) in weld_faces.items():
        pid = welds[k - 1].weld.parts[side]
        tied[pid] = np.union1d(tied.get(pid, np.array([], int)), nodes)
    support_nodes, support_names = {}, {}
    for k, s in enumerate(joint.supports, start=1):
        ids = region_nodes(s.region)
        if len(ids) == 0:
            errors.append(f"закрепление '{s.id}': в box нет ни одного узла деталей {', '.join(s.region.parts)}")
        support_nodes[s.id], support_names[s.id] = ids, f"S{k}"
    fixed = np.unique(np.concatenate(list(support_nodes.values()))) if support_nodes else np.array([], int)

    load_nodes, load_sets = {}, {}
    for k, lp in enumerate(joint.load_points.values(), start=1):
        ids = np.setdiff1d(region_nodes(lp.region), fixed)
        if len(ids) < 3:
            errors.append(f"точка нагрузки '{lp.id}': в box меньше трёх свободных узлов деталей {', '.join(lp.region.parts)}")
        ref, rot = b.add_nodes(np.array([lp.point, lp.point]))
        load_nodes[lp.id] = (int(ref), int(rot))
        load_sets[lp.id] = (f"L{k}", ids)
    if errors:
        raise ValueError("\n".join(errors))

    bolts, bolt_elements, bolt_eqs, warnings = [], [], [], []
    taken = np.concatenate([fixed] + [ids for _, ids in load_sets.values()]).astype(int)
    for k, bolt in enumerate(joint.bolts, start=1):
        bm, el, eq, notes = _bolt_model(b, bolt, k, coords, part_nodes, joint, taken, tied)
        warnings += notes
        bolts.append(bm)
        bolt_elements += el
        bolt_eqs += eq
        taken = np.concatenate([taken] + [ids for _, _, ids in bm.washer_sets])
    contact_gaps, gap_elements, gap_eqs = {}, [], []
    for k, c in enumerate(joint.contacts, start=1):
        if c.friction == 0:
            # E/20 per mm: stiffer gaps make ccx cut back endlessly once gaps start opening (50E and E/7 diverged on the splice)
            penalty = c.penalty or joint.materials[joint.plates[c.slave.part].material].E / 20
            contact_gaps[c.id], el, eq = _contact_gaps(b, joint, c, k, plate_faces, penalty)
            gap_elements += el
            gap_eqs += eq
    coords = np.asarray(b.coords)
    node_part = np.concatenate([node_part, np.full(len(coords) - len(node_part), "", dtype=object)])
    elem_centroid = {eid: coords[[n for n in b.elements[eid - 1][2]]].mean(axis=0) for eid in range(1, len(b.elements) + 1)}

    lines = ["** generated by steeljoint", "*NODE, NSET=NALL"]
    lines += [f"{i}, {x:.9g}, {y:.9g}, {z:.9g}" for i, (x, y, z) in enumerate(coords) if i > 0]
    by_block: dict[tuple[str, str], list[int]] = {}
    for eid, (etype, elset, _) in enumerate(b.elements, start=1):
        by_block.setdefault((etype, elset), []).append(eid)
    for (etype, elset), eids in by_block.items():
        lines.append(f"*ELEMENT, TYPE={etype}, ELSET={elset}")
        for eid in eids:
            conn = b.elements[eid - 1][2]
            row = [str(eid)] + [str(n) for n in conn]
            lines.append(", ".join(row[:16]) + ("," if len(row) > 16 else ""))
            if len(row) > 16:
                lines.append(", ".join(row[16:]))
    lines.append("*ELSET, ELSET=PLATES")
    lines += [f"{e}," for e in plate_elsets.values()]
    if welds:
        lines.append("*ELSET, ELSET=WELDS")
        lines += [f"{wm.elset}," for wm in welds]

    mat_names = {mid: f"M{k}" for k, mid in enumerate(joint.materials, start=1)}
    for mid, m in joint.materials.items():
        lines += _material_cards(m, mat_names[mid])
    for pid, elset in plate_elsets.items():
        lines.append(f"*SOLID SECTION, ELSET={elset}, MATERIAL={mat_names[joint.plates[pid].material]}")
    for wm in welds:
        lines.append(f"*SOLID SECTION, ELSET={wm.elset}, MATERIAL={mat_names[wm.weld.material]}")
    lines += bolt_elements + gap_elements

    weld_names = {}
    for k, wm in enumerate(welds, start=1):
        w = wm.weld
        names = []
        for side, (pid, leg_nodes) in enumerate(zip(w.parts, (wm.nodes_a, wm.nodes_b))):
            tag = f"W{k}{'AB'[side]}"
            faces, face_nodes = weld_faces[(k, side)]
            for s in joint.supports:
                shared = np.intersect1d(support_nodes[s.id], face_nodes)
                if pid in s.region.parts and len(shared):
                    warnings.append(f"закрепление '{s.id}' содержит узлы рядом с привязкой шва '{w.id}' ({len(shared)} шт.); "
                                    "в этих узлах RF включает силу связи шва, реакция закрепления будет неточной")
            lines.append(f"*NSET, NSET={tag}")
            _write_ids(lines, leg_nodes)
            lines.append(f"*SURFACE, NAME={tag}S, TYPE=NODE")
            lines.append(f"{tag},")
            lines.append(f"*SURFACE, NAME={tag}M, TYPE=ELEMENT")
            lines += [f"{eid}, S{f}" for eid, f in faces]
            if an.weld_model == "prism":
                lines.append(f"*TIE, NAME=T{tag}, POSITION TOLERANCE={0.05 * w.throat:.4g}")
            else:
                lines.append(f"*TIE, NAME=T{tag}, POSITION TOLERANCE={2.0 * w.throat:.4g}, ADJUST=NO")
            lines.append(f"{tag}S, {tag}M")
            names.append(tag)
        weld_names[w.id] = tuple(names)
    if errors:
        raise ValueError("\n".join(errors))

    contact_names = {}
    for k, c in enumerate(joint.contacts, start=1):
        if c.id in contact_gaps:
            continue
        penalty = c.penalty or 50 * joint.materials[joint.plates[c.slave.part].material].E
        names = (f"C{k}S", f"C{k}M")
        for name, surf in zip(names, (c.slave, c.master)):
            lines.append(f"*SURFACE, NAME={name}, TYPE=ELEMENT")
            lines += [f"{eid}, S{f}" for eid, f, _ in plate_faces[surf.part][surf.side]]
        # stick slope default from the ccx manual: about 100 times smaller than the penalty
        lines += [f"*SURFACE INTERACTION, NAME=I{k}", "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR", f"{penalty:.6g}",
                  "*FRICTION", f"{c.friction:.6g}, {c.stick_slope or penalty / 100:.6g}",
                  f"*CONTACT PAIR, INTERACTION=I{k}, TYPE=SURFACE TO SURFACE", f"{names[0]}, {names[1]}"]
        contact_names[c.id] = names

    for s in joint.supports:
        lines.append(f"*NSET, NSET={support_names[s.id]}")
        _write_ids(lines, support_nodes[s.id])
    for lid, (name, ids) in load_sets.items():
        lines.append(f"*NSET, NSET={name}")
        _write_ids(lines, ids)
        lines += _rigid_link(coords, ids, *load_nodes[lid])
    for bm in bolts:
        for name, ids in [(bm.tension_set, [bm.tension_node])] + [(n, ids) for _, n, ids in bm.washer_sets + bm.bearing_sets]:
            lines.append(f"*NSET, NSET={name}")
            _write_ids(lines, ids)
    for cg in contact_gaps.values():
        lines.append(f"*NSET, NSET={cg.nset}")
        _write_ids(lines, cg.nodes)
        lines.append(f"*NSET, NSET={cg.slave_nset}")
        _write_ids(lines, cg.slaves)
    lines += bolt_eqs + gap_eqs
    lines.append("*BOUNDARY")
    for s in joint.supports:
        for d in s.dofs:
            lines.append(f"{support_names[s.id]}, {d}, {d}")
    preloaded = [bm for bm in bolts if bm.bolt.preload is not None]
    lines += [f"{bm.pretension_node}, 1, 1" for bm in bolts if bm.bolt.preload is None]

    output = []
    for s in joint.supports:
        output += [f"*NODE PRINT, NSET={support_names[s.id]}", "RF"]
    for name, _ in load_sets.values():
        output += [f"*NODE PRINT, NSET={name}", "RF"]
    for names in weld_names.values():
        for tag in names:
            output += [f"*NODE PRINT, NSET={tag}", "RF"]
    for bm in bolts:
        for name in [bm.tension_set] + [n for _, n, _ in bm.washer_sets + bm.bearing_sets]:
            output += [f"*NODE PRINT, NSET={name}", "RF"]
    for cg in contact_gaps.values():
        output += [f"*NODE PRINT, NSET={cg.nset}", "RF"]
        # displacements of both ends of every gap: the opening of the joint
        output += [f"*NODE PRINT, NSET={cg.nset}", "U", f"*NODE PRINT, NSET={cg.slave_nset}", "U"]
    for slave, master in contact_names.values():
        output += [f"*CONTACT PRINT, SLAVE={slave}, MASTER={master}", "CF"]
    output += ["*EL PRINT, ELSET=PLATES", "S, PEEQ"]
    if welds:
        output += ["*EL PRINT, ELSET=WELDS", "PEEQ"]

    # gaps (bolt bearing, contact) change state between Newton iterations; with ccx's default of judging the
    # convergence rate after 4 iterations it cuts every increment back (splice: 51 s, with these values 18 s)
    step = ["*STEP, INC=100000"] + (["*CONTROLS, PARAMETERS=TIME INCREMENTATION", "12, 24, 9, 40, 10, 4, 12, 10"]
                                    if joint.bolts or contact_gaps else [])
    if preloaded:
        lines += step + ["*STATIC", "0.25, 1., 2.5e-05, 0.25", "*CLOAD"]
        lines += [f"{bm.pretension_node}, 1, {bm.bolt.preload:.9g}" for bm in preloaded]
        lines += output + ["*END STEP"]

    comb = joint.combinations[an.combination]
    scale = an.max_multiplier
    dt = 1.0 / an.increments
    lines += step + ["*STATIC", f"{dt:.6g}, 1., {dt * 1e-4:.6g}, {dt:.6g}"]
    if preloaded:
        lines += ["*BOUNDARY, FIXED"] + [f"{bm.pretension_node}, 1, 1" for bm in preloaded]
    ramp = ""
    if an.refine_from:
        # step time 0..0.5 carries the load to refine_from, 0.5..1 from there to max_multiplier
        first_step = next(i for i, ln in enumerate(lines) if ln.upper().startswith("*STEP"))
        lines[first_step:first_step] = ["*AMPLITUDE, NAME=LOADRAMP",
                                        f"0., 0., 0.5, {an.refine_from / scale:.9g}, 1., 1."]
        ramp = ", AMPLITUDE=LOADRAMP"
    lines.append(("*CLOAD, OP=NEW" if preloaded else "*CLOAD") + ramp)
    for act in comb.actions:
        ref, rot = load_nodes[act.at]
        for d in range(3):
            if act.force[d]:
                lines.append(f"{ref}, {d + 1}, {act.force[d] * scale:.9g}")
            if act.moment[d]:
                lines.append(f"{rot}, {d + 1}, {act.moment[d] * scale:.9g}")
    lines += output + ["*END STEP"]

    inp = workdir / "model.inp"
    inp.write_text("\n".join(lines) + "\n", encoding="ascii")
    types: dict[str, int] = {}
    for etype, _, _ in b.elements:
        types[etype] = types.get(etype, 0) + 1
    stats = {"nodes": len(coords) - 1, "elements": len(b.elements), "element_types": types,
             "plate_elements": sum(len(r) for r in plate_ranges.values()),
             "weld_elements": sum(1 for e in elem_part if elem_part[e] not in joint.plates)}
    return FeModel(inp, coords, node_part, elem_part, elem_centroid, plate_elsets, welds, support_nodes, support_names,
                   load_nodes, load_sets, weld_names, bolts, contact_names, contact_gaps, 1.0 if preloaded else 0.0,
                   stats, warnings)
