"""Joint description -> shell model: plates, supports, loads, bolts, contact pairs and welds.

Plates: mid-surface shells (shell.ShellSet) on the quad meshes of mesh.py. The input describes a plate by its bottom
face (outline plane) and thickness along the normal, so the mid-surface is the outline plane + t/2.
A point on a face of a plate moves with the node under it: u + theta x (z n), z = -/+ t/2 (point_block).
Supports and loads act where the input box meets a plate: for every node the segment mid -/+ t/2 along the normal
is cut by the box. If only a face point is inside, that point is held (or tied to the load node); if a finite piece
of the thickness is inside, the whole section is (u and the in-plane rotations).
Bolts: the CBFEM component model the solid core uses (assemble._bolt_model): axial spring per bolt_curve between
head node H and nut node N with the pretension dof, washer links (rigid or distributing, analysis.shell.washer),
a rigid shank turning with the head, compression-only smooth bearing links on the hole edge nodes
(bearing_stiffness, 4 k_el / n per node, BEARING_SMOOTHING).
Contact: node-to-surface pairs found once (small sliding), the penalty per slave area as the solid core
(E/20 without friction; 50 E and stick slope penalty/100 with friction).
Members (joint.members): where an outline edge of one member plate lies on a face of another plate of the same member
(web on flange), the edge nodes of the mid-surface follow the other plate's mid-surface rigidly (add_joins), as the
section plates of a member are joined in CBFEM. Welds between two plates of one member (the root fillets of a rolled
section, which the solid model needs) are not built: in a mid-surface model the joint itself stands for them.
Welds: one station per node of the weld root line on each welded plate, see add_welds.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..assemble import BEARING_SMOOTHING, bearing_stiffness, bolt_axial_stiffness, bolt_curve
from .links import Contact, LinkGroup, Linear, SmoothGap, Table, Weld
from .material import ModalLaw
from .mesh import Line, Ring, mesh_plate, plate_sizes, tidy_lines
from .shell import ShellSet
from .system import Model

TOL = 1e-2  # mm, node selection in boxes
ROT_PENALTY = 1e3  # shank-to-head rotational link with the distributing washer, relative to k_bolt grip^2
AXIAL_HOLD = 1e-3  # axial link of the shank to the head, relative to k_bolt (the shank has no other axial support)

def _skew(r):
    return np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])


def point_block(r):
    """Displacement of the point node + r in terms of the node's 6 dofs: [I, -[r]x] (3 x 6)."""
    return np.hstack([np.eye(3), -_skew(r)])


def node_dofs(n):
    return 6 * int(n) + np.arange(6)


@dataclass
class WeldModel:
    weld: object
    group: LinkGroup
    law: Weld
    Q: np.ndarray  # rows e_n, e_b, e_l
    s: np.ndarray  # station positions along the weld
    seg_weight: np.ndarray  # (stations, segments) share of each station's force in each segment
    segments: int


@dataclass
class BoltModel:
    bolt: object
    H: int
    N: int
    T: int  # pretension dof
    spring: LinkGroup
    bearing: list  # (part, LinkGroup, radial unit vectors)
    k: float
    k_bearing: dict
    washer_nodes: list
    hole_nodes: list


@dataclass(frozen=True)
class Join:
    """Edge p0-p1 (plate-local 2D) of plate a lies on a face of plate b of the same member."""
    a: str
    b: str
    p0: tuple
    p1: tuple


@dataclass
class Built:
    joint: object
    settings: object
    model: Model
    plates: dict  # part id -> PlateMesh
    joins: list = field(default_factory=list)
    joined_nodes: int = 0
    skipped_welds: list = field(default_factory=list)  # weld ids replaced by member joins
    carriers: dict = field(default_factory=dict)  # (weld id, part id) -> the mesh Line its stations attach to
    refs: dict = field(default_factory=dict)  # load point -> node
    support_nodes: dict = field(default_factory=dict)  # support id -> (node ids, face offsets (n, 3))
    bolts: list = field(default_factory=list)
    contacts: list = field(default_factory=list)  # (Contact input, LinkGroup, Q)
    welds: list = field(default_factory=list)
    seconds: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    sizes: dict = field(default_factory=dict)  # part id -> element size


# ------------------------------------------------------------------ welds on plates

def _weld_sides(w, joint):
    """Per weld part: ("face", root z, toe offset) or ("edge", root z, attachment z) in plate-local terms."""
    out = []
    for k, pid in enumerate(w.parts):
        P = joint.plates[pid]
        L = w.legs[k]
        c = float(L @ P.normal)
        z0, z1 = float(P.to_local(w.start)[2]), float(P.to_local(w.end)[2])
        if abs(z0 - z1) > 1e-6 or min(abs(z0), abs(z0 - P.thickness)) > 1e-6:
            raise ValueError(f"шов {w.id}: корень не лежит на грани пластины {pid}")
        if abs(c) < 1e-6:
            out.append(("face", z0))
        elif abs(abs(c) - 1) < 1e-6:
            out.append(("edge", z0 + c * w.leg_length / 2))
        else:
            raise ValueError(f"шов {w.id}: катет на пластине {pid} не лежит ни в её плоскости, ни по её нормали; "
                             "оболочечный решатель такие швы не строит")
    return out


def _weld_grid(w, mesh, settings, sizes):
    """(output segments, station intervals). Stations are as dense as the finer of the welded plates' elements
    (CBFEM-style density: the weld follows the plate mesh), at least one per output segment and no sparser than
    settings.weld_size; the interval count is even, for the subdivision fallback of mesh_plate."""
    segments = max(1, int(round(w.length / max(mesh.weld_segment, w.mesh_size or 0.0))))
    segments += segments % 2 if segments > 1 else 0
    spacing = min([settings.weld_size, w.mesh_size or math.inf] + [sizes[p] for p in w.parts])
    per_seg = max(1, int(math.ceil(w.length / segments / spacing)))
    per_seg += (segments * per_seg) % 2
    return segments, segments * per_seg


def shell_welds(joint) -> list:
    """The welds the shell model builds: all but those between two plates of one member (see the module doc)."""
    return [w for w in joint.welds
            if not (joint.member_of(w.parts[0]) is not None and joint.member_of(w.parts[0]) is joint.member_of(w.parts[1]))]


def weld_lines(joint, settings, sizes: dict) -> dict:
    """part id -> [(weld id, Line)] the welds need on that plate: the root line, one node per weld station."""
    out = {pid: [] for pid in joint.plates}
    for w in shell_welds(joint):
        _, n = _weld_grid(w, joint.analysis.mesh, settings, sizes)
        _weld_sides(w, joint)
        for pid in w.parts:
            P = joint.plates[pid]
            out[P.id].append((w.id, Line(tuple(P.to_local(w.start)[:2]), tuple(P.to_local(w.end)[:2]), n)))
    return out


def _station_nodes(sl: np.ndarray, s: float):
    """Line nodes a station at s draws on: (index, weight) of the point at s and (lo, hi) of the membrane spin
    difference. A station on a node takes that node and spins over its neighbours (one-sided at the line ends);
    between nodes it interpolates linearly and spins over the two nodes around it."""
    last = len(sl) - 1
    j = np.flatnonzero(np.abs(sl - s) < 1e-3)
    if len(j):
        j = int(j[0])
        return [(j, 1.0)], (max(j - 1, 0), min(j + 1, last))
    k = int(np.searchsorted(sl, s))
    if k == 0 or k > last:
        raise ValueError(f"точка s = {s:.3f} мм вне линии узлов шва")
    n0 = (sl[k] - s) / (sl[k] - sl[k - 1])
    return [(k - 1, n0), (k, 1.0 - n0)], (k - 1, k)


def add_welds(b: Built):
    joint, m = b.joint, b.model
    X = m.coords
    built = shell_welds(joint)
    kept = {w.id for w in built}
    b.skipped_welds = [w.id for w in joint.welds if w.id not in kept]
    for w in built:
        segments, n = _weld_grid(w, joint.analysis.mesh, b.settings, b.sizes)
        s = np.linspace(0.0, w.length, n + 1)
        e_l, e_b, e_n = w.throat_axes()
        Q = np.array([e_n, e_b, e_l])
        rows_d, rows_c = [], []
        side_rows = []
        for k, pid in enumerate(w.parts):
            pm = b.plates[pid]
            P = pm.plate
            cl = b.carriers[(w.id, pid)]
            c0 = np.asarray(cl.p0, float)
            dc = np.subtract(cl.p1, cl.p0) / np.hypot(*np.subtract(cl.p1, cl.p0))
            loc, sl = pm.on_segment(cl.p0, cl.p1)
            root = (P.to_local(w.start + np.outer(s, e_l))[:, :2] - c0) @ dc  # stations along the carrier line
            if len(sl) < 2 or root.min() < sl[0] - 1e-3 or root.max() > sl[-1] + 1e-3:
                raise ValueError(f"шов {w.id}: на пластине {P.id} нет узлов по всей длине корня шва")
            e_c = P.to_global(*dc, 0.0) - P.to_global(0.0, 0.0, 0.0)
            side_rows.append((pm.nodes[loc], sl, root, e_c, np.asarray(P.normal, float)))
        for i in range(n + 1):
            # both sides are carried rigidly from their root line to one point, the centre of the throat section, so
            # a station transmits a force through that point and no spurious couple (rigid motions give delta = 0).
            # The arm turns with the line's bending rotations, but its turn about the plate normal is taken from the
            # membrane field, d(u . e_t)/ds along the weld line, not from the drilling dof: that dof is only a soft
            # penalty (Hughes-Brezzi), and a lengthwise weld force on an in-plane arm otherwise spun it freely.
            pc = w.start + s[i] * e_l + 0.5 * w.throat * e_b
            dofs, blocks = [], []
            for k, (line, sl, root, e_c, nrm) in enumerate(side_rows):
                sign = 1.0 if k == 0 else -1.0
                e_t = np.cross(nrm, e_c)
                drill = np.eye(3) - np.outer(nrm, nrm)
                at, (lo, hi) = _station_nodes(sl, root[i])
                xp = sum(wt * X[line[j]] for j, wt in at)
                r = pc - xp
                spin = np.outer(np.cross(nrm, r), e_t) / (sl[hi] - sl[lo])
                near = sorted({j for j, _ in at} | {lo, hi})
                near += [near[0]] * (3 - len(near))  # every station row the same length; the padding block is zero
                weight = dict(at)
                for c, j in enumerate(near):
                    blk = np.zeros((3, 6))
                    if c == near.index(j):
                        if j in weight:
                            blk[:, :3] = weight[j] * np.eye(3)
                            blk[:, 3:] = weight[j] * (-_skew(r) @ drill)
                        if j == lo:
                            blk[:, :3] -= spin
                        if j == hi:
                            blk[:, :3] += spin
                    dofs.append(node_dofs(line[j]))
                    blocks.append(sign * blk)
            rows_d.append(np.concatenate(dofs))
            rows_c.append(Q @ np.hstack(blocks))
        length = np.full(n + 1, w.length / n)
        length[[0, -1]] /= 2
        mat = joint.materials[w.material]
        law = Weld(ModalLaw.weld(mat.E, mat.nu, mat.fy, mat.hardening), w.throat * length,
                   w.throat * b.settings.weld_slab)
        g = LinkGroup(f"weld.{w.id}", np.array(rows_d), np.array(rows_c), law)
        m.links.append(g)
        ls = w.length / segments
        p = s / ls
        wt = np.zeros((n + 1, segments))
        for i, pi in enumerate(p):
            r = round(pi)
            if abs(pi - r) < 1e-9 and 0 < r < segments:
                wt[i, r - 1] = wt[i, r] = 0.5
            else:
                wt[i, min(int(math.floor(pi)), segments - 1)] = 1.0
        b.welds.append(WeldModel(w, g, law, Q, s, wt, segments))
        X = m.coords


# ------------------------------------------------------------------ plates

def _in_outline(poly, p, tol=1e-6) -> bool:
    a = np.asarray(poly, float)
    e = np.roll(a, -1, axis=0) - a
    t = np.clip(((p - a) * e).sum(axis=1) / (e * e).sum(axis=1), 0, 1)
    if np.min(np.linalg.norm(a + e * t[:, None] - p, axis=1)) < tol:
        return True
    from .mesh import _point_in
    return _point_in(list(a), p)


def member_joins(joint) -> list[Join]:
    """Every outline edge of a member plate a whose side face lies on a face of another plate b of the same member,
    a on the outer side of that face, and whose mid-surface edge projects into b's outline."""
    out = []
    for mb in joint.members:
        for a in mb.parts:
            A = joint.plates[a]
            ol = np.asarray(A.outline, float)
            inner = A.to_global(*ol.mean(0), 0.0)
            for i in range(len(ol)):
                p0, p1 = ol[i], ol[(i + 1) % len(ol)]
                for bp in mb.parts:
                    B = joint.plates[bp]
                    if bp == a or abs(float(A.normal @ B.normal)) > 1e-6:
                        continue
                    z = [float(B.to_local(A.to_global(*p, 0.0))[2]) for p in (p0, p1)]
                    if max(abs(v) for v in z) < TOL:
                        side = -1.0
                    elif max(abs(v - B.thickness) for v in z) < TOL:
                        side = 1.0
                    else:
                        continue
                    if side * float((inner - A.to_global(*(0.5 * (p0 + p1)), 0.0)) @ B.normal) <= 0:
                        continue  # a lies inside b, not against its face
                    if all(_in_outline(B.outline, B.to_local(A.to_global(*p, A.thickness / 2))[:2]) for p in (p0, p1)):
                        out.append(Join(a, bp, tuple(p0), tuple(p1)))
    return out


def add_joins(b: Built):
    """Rigid joint of each joined edge node of a to the point under it on b's mid-surface (interpolated in b's quad):
    u_a = u_p + theta_p x (x_a - x_p), theta_a = theta_p. A node that is already constrained is left as it is.
    b gets no node line under the edge: in the half models the web mid-surface lies half a web thickness off the
    symmetry edge of the flange, and a line there left slivers that thin along the whole flange."""
    m = b.model
    X = m.coords
    for j in b.joins:
        pa, pb = b.plates[j.a], b.plates[j.b]
        B = pb.plate
        loc, _ = pa.on_segment(j.p0, j.p1)
        quv = pb.uv[pb.quads]
        lo, hi = quv.min(1) - 1e-6, quv.max(1) + 1e-6
        for node in pa.nodes[loc]:
            if not all(m.free_dof(int(d)) for d in node_dofs(node)):
                continue
            x = X[node]
            p = x - (float(B.to_local(x)[2]) - B.thickness / 2) * B.normal
            uv = B.to_local(p)[:2]
            for e in np.flatnonzero(np.all((uv >= lo) & (uv <= hi), axis=1)):
                xi, inside = _natural(quv[e], uv)
                if inside:
                    break
            else:
                raise ValueError(f"стык {j.a}-{j.b}: узел {node} не попал на пластину {j.b}")
            N = _shape4(xi)
            q = pb.nodes[pb.quads[e]]
            cr = -_skew(x - p)  # theta x r = -[r]x theta
            for d in range(3):
                terms = {}
                for Ni, qi in zip(N, q):
                    if abs(Ni) < 1e-12:
                        continue
                    terms[6 * qi + d] = terms.get(6 * qi + d, 0.0) + Ni
                    for k in range(3):
                        if abs(cr[d, k]) > 1e-12:
                            terms[6 * qi + 3 + k] = terms.get(6 * qi + 3 + k, 0.0) + Ni * cr[d, k]
                m.constrain(6 * node + d, terms)
                m.constrain(6 * node + 3 + d, {6 * qi + 3 + d: Ni for Ni, qi in zip(N, q) if abs(Ni) >= 1e-12})
            b.joined_nodes += 1


def mesh_plates(b: Built):
    import gmsh
    joint, st, m = b.joint, b.settings, b.model
    b.sizes = sizes = plate_sizes(joint, st)
    b.joins = member_joins(joint)
    lines = {}
    for pid, keyed in weld_lines(joint, st, sizes).items():
        tidy, carrier = tidy_lines(joint.plates[pid], [ln for _, ln in keyed], st.min_size)
        lines[pid] = tidy
        for (wid, _), c in zip(keyed, carrier):
            b.carriers[(wid, pid)] = tidy[c]
    gmsh.initialize(["-noenv"], readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        for P in joint.plates.values():
            size = sizes[P.id]
            rings = []
            for bolt in joint.bolts:
                if P.id in bolt.parts:
                    bt = bolt.type
                    rings.append(Ring(bolt.id, tuple(P.to_local(bolt.head)[:2]), bt.hole_diameter / 2,
                                      bt.footprint_diameter / 2, st.hole_nodes))
            pm = mesh_plate(P, size, lines[P.id], rings)
            pm.nodes = m.add_nodes(P.to_global(pm.uv[:, 0], pm.uv[:, 1], np.full(len(pm.uv), P.thickness / 2)))
            mat = joint.materials[P.material]
            law = ModalLaw.plane(mat.E, mat.nu, mat.fy, mat.hardening)
            pm.shells = ShellSet(pm.nodes[pm.quads], m.coords, P.normal, P.thickness, law)
            pm.shells.set_strain_patch(math.sqrt(st.strain_patch / math.pi) * size / st.size_factor)
            m.shells.append(pm.shells)
            b.plates[P.id] = pm
    finally:
        gmsh.finalize()


# ------------------------------------------------------------------ supports and loads

def region_points(b: Built, region):
    """(node, normal, z_lo, z_hi) for every shell node whose through-thickness segment meets the box."""
    lo, hi = region.box[0] - TOL, region.box[1] + TOL
    X = b.model.coords
    out = []
    for pid in region.parts:
        pm = b.plates[pid]
        n, t = pm.plate.normal, pm.plate.thickness
        P = X[pm.nodes]
        zl = np.full(len(P), -t / 2)
        zh = np.full(len(P), t / 2)
        for a in range(3):
            if abs(n[a]) < 1e-12:
                bad = (P[:, a] < lo[a]) | (P[:, a] > hi[a])
                zl[bad], zh[bad] = 1.0, -1.0
            else:
                z1, z2 = (lo[a] - P[:, a]) / n[a], (hi[a] - P[:, a]) / n[a]
                zl = np.maximum(zl, np.minimum(z1, z2))
                zh = np.minimum(zh, np.maximum(z1, z2))
        for node, a_, c_ in zip(pm.nodes[zl <= zh + 1e-9], zl[zl <= zh + 1e-9], zh[zl <= zh + 1e-9]):
            out.append((int(node), n, float(a_), float(c_)))
    return out


def _theta_dep(m: Model, node: int, w: np.ndarray):
    """theta . w = 0 on node: express the free rotation component with the largest |w_k| through the others."""
    for k in np.argsort(-np.abs(w)):
        if abs(w[k]) < 1e-9:
            return
        dep = 6 * node + 3 + k
        if m.free_dof(dep):
            m.constrain(dep, {6 * node + 3 + j: -w[j] / w[k] for j in range(3) if j != k})
            return


def add_supports(b: Built):
    m = b.model
    for sup in b.joint.supports:
        nodes, offs = [], []
        pts = region_points(b, sup.region)
        if not pts:
            raise ValueError(f"опора {sup.id}: область не задевает ни одной пластины")
        for node, n, zl, zh in pts:
            used = False
            for d in (dd - 1 for dd in sup.dofs):
                dof = 6 * node + d
                if not m.free_dof(dof):
                    continue
                used = True
                w = np.cross(n, np.eye(3)[d])  # (theta x n)_d = theta . (n x e_d)
                if zh - zl > 1e-9:
                    m.fixed.add(dof)
                    _theta_dep(m, node, w)
                elif np.abs(w).max() < 1e-12:
                    m.fixed.add(dof)
                else:
                    m.constrain(dof, {6 * node + 3 + k: -zl * w[k] for k in range(3)})
            if used:
                nodes.append(node)
                offs.append((0.0 if zh - zl > 1e-9 else zl) * n)
        if not nodes:
            b.warnings.append(f"опора {sup.id}: все её степени свободы уже связаны с точкой нагрузки или шайбой, "
                              "опора не действует")
        b.support_nodes[sup.id] = (np.array(nodes, int), np.array(offs).reshape(-1, 3))


def add_loads(b: Built):
    m = b.model
    for lid, lp in b.joint.load_points.items():
        ref = int(m.add_nodes(lp.point)[0])
        b.refs[lid] = ref
        pts = region_points(b, lp.region)
        if not pts:
            raise ValueError(f"точка нагрузки {lid}: область не задевает ни одной пластины")
        X = m.coords
        face = np.array([X[node] + 0.5 * (zl + zh) * n for node, n, zl, zh in pts])
        collinear = np.linalg.matrix_rank(face - face.mean(0), tol=1e-6) < 2
        for node, n, zl, zh in pts:
            if not m.free_dof(6 * node):
                continue  # joined to a member plate whose nodes here are tied to the load point themselves
            whole = zh - zl > 1e-9
            z = 0.0 if whole else zl
            cr = -_skew(X[node] + z * n - X[ref])  # theta_ref x r = -[r]x theta_ref
            for d in range(3):
                terms = {6 * ref + d: 1.0}
                terms.update({6 * ref + 3 + k: cr[d, k] for k in range(3) if abs(cr[d, k]) > 1e-12})
                if not whole and z != 0.0:
                    w = np.cross(n, np.eye(3)[d])
                    for k in range(3):
                        if abs(w[k]) > 1e-12:
                            terms[6 * node + 3 + k] = terms.get(6 * node + 3 + k, 0.0) - z * w[k]
                m.constrain(6 * node + d, terms)
            if whole or collinear:
                for d in range(3):
                    m.constrain(6 * node + 3 + d, {6 * ref + 3 + d: 1.0})


# ------------------------------------------------------------------ bolts

def add_bolts(b: Built):
    m, joint, washer = b.model, b.joint, b.settings.washer
    for bolt in joint.bolts:
        bt, axis = bolt.type, bolt.axis
        X = m.coords
        H, N, TN = (int(v) for v in m.add_nodes([bolt.head, bolt.head + axis * bolt.grip, bolt.head + axis * bolt.grip]))
        T = 6 * TN  # pretension gap: the first dof of an otherwise unused node
        ends = []
        for pid, ref in ((bolt.parts[0], H), (bolt.parts[-1], N)):
            pm = b.plates[pid]
            ids = pm.nodes[pm.rings[bolt.id][1]]
            ends.append(ids)
            if washer == "rigid":
                m.rigid(ids, ref)
            else:
                m.distributing(ref, ids)
        k = bolt_axial_stiffness(bt, bolt.grip)
        curve = bolt_curve(bt, k, joint.limits.for_part(joint.limits.bolt_tension, bolt.id), bolt.grip)
        spring = LinkGroup(f"{bolt.id}.tension", np.concatenate([node_dofs(H)[:3], node_dofs(N)[:3], [T]])[None],
                           np.concatenate([-axis, axis, [1.0]])[None, None, :], Table([curve]))
        m.links.append(spring)
        levels, bearing, kb = [], [], {}
        for pid in bolt.parts:
            pm = b.plates[pid]
            hole = pm.nodes[pm.rings[bolt.id][0]]
            d = X[hole] - bolt.head
            sa = d @ axis
            lev = float(sa.mean())
            S = int(m.add_nodes(bolt.head + axis * lev)[0])
            P = joint.plates[pid]
            kb[pid] = bearing_stiffness(bt, P.thickness, joint.materials[P.material].fu)
            radial = d - np.outer(sa, axis)
            radial /= np.linalg.norm(radial, axis=1)[:, None]
            dofs = np.array([np.concatenate([node_dofs(S)[:3], node_dofs(nn)[:3]]) for nn in hole])
            C = np.concatenate([radial, -radial], axis=1)[:, None, :]  # closure (u_S - u_n) . e
            g = LinkGroup(f"{bolt.id}.bearing.{pid}", dofs, C,
                          SmoothGap(np.full(len(hole), 4.0 * kb[pid] / len(hole)), BEARING_SMOOTHING))
            m.links.append(g)
            levels.append((lev, S))
            bearing.append((pid, g, radial))
        # rigid shank on s0 (farthest from the head), turning with the head. With a rigid washer theta_H is an
        # independent dof and this is a constraint; with the distributing washer theta_H is a dense combination of
        # all washer dofs, so the same condition is a stiff rotational link instead.
        _, s0 = max(levels)
        Xn = m.coords
        for _, S in levels:
            if S == s0:
                continue
            cr = -_skew(Xn[S] - Xn[s0])
            for d in range(3):
                terms = {6 * s0 + d: 1.0}
                terms.update({6 * s0 + 3 + kk: cr[d, kk] for kk in range(3) if abs(cr[d, kk]) > 1e-12})
                m.constrain(6 * S + d, terms)
        if washer == "rigid":
            for d in range(3):
                m.constrain(6 * s0 + 3 + d, {6 * H + 3 + d: 1.0})
        else:
            Cr = np.zeros((1, 3, 6))
            Cr[0, :, :3], Cr[0, :, 3:] = -np.eye(3), np.eye(3)
            m.links.append(LinkGroup(f"{bolt.id}.shank_turn", np.concatenate([node_dofs(H)[3:], node_dofs(s0)[3:]])[None],
                                     Cr, Linear(ROT_PENALTY * k * bolt.grip ** 2)))
        m.links.append(LinkGroup(f"{bolt.id}.axial_hold", np.concatenate([node_dofs(H)[:3], node_dofs(s0)[:3]])[None],
                                 np.concatenate([-axis, axis])[None, None, :], Linear(k * AXIAL_HOLD)))
        b.bolts.append(BoltModel(bolt, H, N, T, spring, bearing, k, kb, [len(e) for e in ends],
                                 [len(g.dofs) for _, g, _ in bearing]))


# ------------------------------------------------------------------ contact

def _natural(xc, p):
    """Natural coordinates of point p in the bilinear quad xc (4, 2) by Newton; (xi, inside)."""
    xi = np.zeros(2)
    for _ in range(30):
        a, c = xi
        dN = 0.25 * np.array([[-(1 - c), -(1 - a)], [1 - c, -(1 + a)], [1 + c, 1 + a], [-(1 + c), 1 - a]])
        r = _shape4(xi) @ xc - p
        if np.abs(r).max() < 1e-9:
            return xi, bool(np.all(np.abs(xi) <= 1 + 1e-6))
        xi = xi - np.linalg.solve(xc.T @ dN, r)
    return xi, False


def _shape4(xi):
    a, c = xi
    return 0.25 * np.array([(1 - a) * (1 - c), (1 + a) * (1 - c), (1 + a) * (1 + c), (1 - a) * (1 + c)])


def add_contacts(b: Built):
    m, joint = b.model, b.joint
    for c in joint.contacts:
        sp, mp = b.plates[c.slave.part], b.plates[c.master.part]
        mat = joint.materials[sp.plate.material]
        kn = c.penalty or (mat.E / 20 if c.friction == 0 else 50 * mat.E)
        kt = c.stick_slope or kn / 100
        zs = (sp.plate.thickness if c.slave.side == "top" else -sp.plate.thickness) / 2
        zm = (mp.plate.thickness if c.master.side == "top" else -mp.plate.thickness) / 2
        ns, nm = sp.plate.normal, mp.plate.normal
        n_c = nm if c.master.side == "top" else -nm
        t1 = mp.plate.x_axis
        Q = np.array([n_c, t1, np.cross(n_c, t1)])
        X = m.coords
        quv = mp.uv[mp.quads]  # (E, 4, 2)
        lo, hi = quv.min(1) - 1e-6, quv.max(1) + 1e-6
        areas = np.zeros(len(sp.nodes))
        np.add.at(areas, sp.quads, sp.shells.area[:, None] / 4)
        Bs, Bm = point_block(zs * ns), point_block(zm * nm)
        dofs, Cs, d0, A, points = [], [], [], [], []
        for node, a in zip(sp.nodes, areas):
            p = mp.plate.to_local(X[node] + zs * ns)[:2]
            for e in np.flatnonzero(np.all((p >= lo) & (p <= hi), axis=1)):
                xi, inside = _natural(quv[e], p)
                if inside:
                    break
            else:
                continue
            N = _shape4(xi)
            q = mp.nodes[mp.quads[e]]
            Cs.append(Q @ np.hstack([Bs] + [-Ni * Bm for Ni in N]))
            dofs.append(np.concatenate([node_dofs(node)] + [node_dofs(v) for v in q]))
            d0.append([n_c @ (X[node] + zs * ns - N @ X[q] - zm * nm), 0.0, 0.0])
            A.append(a)
            points.append(X[node] + zs * ns)
        if not A:
            raise ValueError(f"контакт {c.id}: грани пластин не перекрываются")
        A = np.array(A)
        g = LinkGroup(f"contact.{c.id}", np.array(dofs), np.array(Cs), Contact(kn * A, kt * A, c.friction), np.array(d0))
        g.area = A
        g.points = np.array(points)  # slave face points of the pairs
        m.links.append(g)
        b.contacts.append((c, g, Q))


def build(joint, settings) -> Built:
    t0 = time.perf_counter()
    b = Built(joint, settings, Model(), {})
    mesh_plates(b)
    t1 = time.perf_counter()
    add_joins(b)
    add_loads(b)
    add_supports(b)
    add_bolts(b)
    add_contacts(b)
    add_welds(b)
    b.seconds = {"mesh": t1 - t0, "model": time.perf_counter() - t1}
    return b
