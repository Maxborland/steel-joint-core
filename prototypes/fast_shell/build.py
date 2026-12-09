"""Joint document -> fast shell model, solution and checks (the probe's counterpart of steeljoint.assemble +
pipeline for the cases D, E, F).

Plates: mid-surface shells (shell.ShellSet), meshed by the core's gmsh routine (_mesh_outline_2d, holes and
refinement from _bolt_holes / _weld_refinement) with linear quads.
Supports and loads act where the input box meets a plate: for every shell node the segment mid -/+ t/2 along the
normal is cut by the box. If only one face point is inside, that point (u + theta x z n) is held or tied to the load
node; if a finite piece of the thickness is inside, the whole section is (u and the in-plane rotations).
Bolts: the core's component model (assemble._bolt_model) on shell nodes: axial spring per bolt_curve between head
node H and nut node N with the pretension dof T (elongation = (u_N - u_H).a + T), washer links (distributing by
default, rigid as a variant), rigid shank turning with the head, compression-only smooth bearing links
(bearing_stiffness, 4 k_el / n per hole node, BEARING_SMOOTHING).
Contact: node-to-surface pairs found once (small sliding), faces at -/+ t/2 through the nodal rotations, penalty per
slave area as the core (E/20 without friction, 50 E and stick slope penalty/100 with friction).
Welds: line stations (links.Weld) between the plate edge and the other plate's surface, see add_welds.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from fastcommon import Model, ShellSet, System, plate_law, run_step
from links import Contact, LinkGroup, Linear, SmoothGap, Table, Weld
from material import ModalLaw
from model import NewtonError
from steeljoint.assemble import (BEARING_SMOOTHING, _bolt_holes, _ccw, _mesh_outline_2d, _weld_refinement,
                                 bearing_stiffness, bolt_axial_stiffness, bolt_curve)
from steeljoint.checks import attach_checks, crossings

TOL = 1e-2  # mm, node selection
ROT_PENALTY = 1e3  # shank-to-head rotational link with the distributing washer, relative to k_bolt grip^2


def skew(r):
    return np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])


def point_block(r):
    """Displacement of the point node + r as a function of the node's 6 dofs: [I, -[r]x] (3 x 6)."""
    return np.hstack([np.eye(3), -skew(r)])


@dataclass
class PlateMesh:
    pid: str
    plate: object
    nodes: np.ndarray
    shells: ShellSet
    uv: np.ndarray


@dataclass
class Built:
    joint: object
    model: Model
    plates: dict
    refs: dict = field(default_factory=dict)
    bolts: list = field(default_factory=list)
    contacts: list = field(default_factory=list)
    welds: list = field(default_factory=list)
    seconds: dict = field(default_factory=dict)


# ------------------------------------------------------------------ plates

def mesh_plates(joint, model: Model, rule: str, size_factor: float = 1.0) -> dict:
    import gmsh
    mesh = joint.analysis.mesh
    out = {}
    gmsh.initialize(["-noenv"], readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        for plate in joint.plates.values():
            size = (plate.mesh_size or mesh.size) * size_factor
            cells = None
            for subdivide in (False, True):
                k = 2.0 if subdivide else 1.0  # subdivision halves every edge
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1 if subdivide else 0)
                holes, refine = _bolt_holes(plate, joint.bolts, mesh.bolt_size * size_factor * k)
                refine += _weld_refinement(plate, list(joint.welds), mesh.weld_size * size_factor * k)
                uv, cells = _mesh_outline_2d(plate, size * k, refine, 1, holes)
                if all(kind == "quad" for kind, _ in cells):
                    break
            gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
            if not all(kind == "quad" for kind, _ in cells):
                raise ValueError(f"plate {plate.id}: gmsh left triangles")
            ids = model.add_nodes(plate.to_global(uv[:, 0], uv[:, 1], np.full(len(uv), plate.thickness / 2)))
            conn = np.array([ids[_ccw("quad", ns, uv)] for _, ns in cells])
            mat = joint.materials[plate.material]
            s = ShellSet(conn, model.coords, plate.normal, plate.thickness, plate_law(mat.E, mat.nu, mat.fy, mat.hardening), mat.nu, rule)
            model.shells.append(s)
            out[plate.id] = PlateMesh(plate.id, plate, ids, s, uv)
    finally:
        gmsh.finalize()
    return out


def node_areas(pm: PlateMesh) -> np.ndarray:
    a = np.zeros(len(pm.nodes))
    loc = {n: i for i, n in enumerate(pm.nodes)}
    for e, conn in enumerate(pm.shells.conn):
        for n in conn:
            a[loc[n]] += pm.shells.area[e] / 4
    return a


# ------------------------------------------------------------------ regions: supports and loads

def region_points(b: Built, region):
    """(node, normal, z_lo, z_hi) for every shell node whose through-thickness segment meets the box."""
    lo, hi = region.box[0] - TOL, region.box[1] + TOL
    X = b.model.coords
    out = []
    for pid in region.parts:
        pm = b.plates[pid]
        n, t = pm.plate.normal, pm.plate.thickness
        for node in pm.nodes:
            zl, zh = -t / 2, t / 2
            for a in range(3):
                if abs(n[a]) < 1e-12:
                    if not lo[a] <= X[node, a] <= hi[a]:
                        zl, zh = 1.0, -1.0
                        break
                else:
                    z1, z2 = sorted(((lo[a] - X[node, a]) / n[a], (hi[a] - X[node, a]) / n[a]))
                    zl, zh = max(zl, z1), min(zh, z2)
            if zl <= zh + 1e-9:
                out.append((int(node), n, zl, zh))
    return out


def _theta_dep(model: Model, node: int, w: np.ndarray):
    """theta . w = 0 on node: express the free rotation component with the largest |w_k| through the others."""
    for k in np.argsort(-np.abs(w)):
        if abs(w[k]) < 1e-9:
            return
        dep = 6 * node + 3 + k
        if dep in model.cons or dep in model.fixed:
            continue
        model.constrain(dep, {6 * node + 3 + j: -w[j] / w[k] for j in range(3) if j != k})
        return


def add_supports(b: Built):
    m = b.model
    for sup in b.joint.supports:
        for node, n, zl, zh in region_points(b, sup.region):
            for d in (dd - 1 for dd in sup.dofs):
                dof = 6 * node + d
                if dof in m.cons or dof in m.fixed:
                    continue
                w = np.cross(n, np.eye(3)[d])  # (theta x n)_d = theta . (n x e_d)
                if zh - zl > 1e-9:
                    m.fixed.add(dof)
                    _theta_dep(m, node, w)
                elif np.abs(w).max() < 1e-12:
                    m.fixed.add(dof)
                else:
                    m.constrain(dof, {6 * node + 3 + k: -zl * w[k] for k in range(3)})


def add_loads(b: Built):
    m = b.model
    for lid, lp in b.joint.load_points.items():
        ref = int(m.add_nodes(lp.point)[0])
        b.refs[lid] = ref
        pts = region_points(b, lp.region)
        X = m.coords
        face = np.array([X[node] + 0.5 * (zl + zh) * n for node, n, zl, zh in pts])
        collinear = np.linalg.matrix_rank(face - face.mean(0), tol=1e-6) < 2
        for node, n, zl, zh in pts:
            whole = zh - zl > 1e-9
            z = 0.0 if whole else zl
            r = X[node] + z * n - X[ref]
            cr = -skew(r)  # theta_ref x r = -[r]x theta_ref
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

def add_bolts(b: Built, washer: str = "distributing"):
    m, joint = b.model, b.joint
    for bolt in joint.bolts:
        bt, axis = bolt.type, bolt.axis
        r_hole, r_fp = bt.hole_diameter / 2, bt.footprint_diameter / 2
        X = m.coords

        def local(ids):
            d = X[ids] - bolt.head
            s = d @ axis
            return s, np.linalg.norm(d - np.outer(s, axis), axis=1)

        def washer_nodes(pid):
            ids = b.plates[pid].nodes
            _, r = local(ids)
            sel = ids[(r > r_hole + TOL) & (r <= r_fp + TOL)]
            if len(sel) < 3:
                raise ValueError(f"bolt {bolt.id}: fewer than 3 washer nodes on {pid}")
            return sel

        head_ids, nut_ids = washer_nodes(bolt.parts[0]), washer_nodes(bolt.parts[-1])
        H, N, TN = (int(v) for v in m.add_nodes([bolt.head, bolt.head + axis * bolt.grip, bolt.head + axis * bolt.grip]))
        T = 6 * TN  # pretension gap: the first dof of an otherwise unused node (keeps dof numbers stable)
        if washer == "rigid":
            m.rigid(head_ids, H)
            m.rigid(nut_ids, N)
        else:
            m.distributing(H, head_ids)
            m.distributing(N, nut_ids)
        k = bolt_axial_stiffness(bt, bolt.grip)
        limit = joint.limits.for_part(joint.limits.bolt_tension, bolt.id)
        curve = bolt_curve(bt, k, limit, bolt.grip)
        spring = LinkGroup(f"{bolt.id}.tension", np.array([[6 * H, 6 * H + 1, 6 * H + 2, 6 * N, 6 * N + 1, 6 * N + 2, T]]),
                           np.concatenate([-axis, axis, [1.0]])[None, None, :], Table([curve]))
        m.links.append(spring)
        levels, bearing = [], []
        for j, pid in enumerate(bolt.parts):
            ids = b.plates[pid].nodes
            s, r = local(ids)
            hole = ids[r <= r_hole + TOL]
            if len(hole) < 8:
                raise ValueError(f"bolt {bolt.id}: hole edge of {pid} not found")
            lev = float(s[r <= r_hole + TOL].mean())
            S = int(m.add_nodes(bolt.head + axis * lev)[0])
            plate = joint.plates[pid]
            k_el = bearing_stiffness(bt, plate.thickness, joint.materials[plate.material].fu)
            radial = X[hole] - bolt.head - np.outer(s[r <= r_hole + TOL], axis)
            radial /= np.linalg.norm(radial, axis=1)[:, None]
            dofs = np.array([[6 * S, 6 * S + 1, 6 * S + 2, 6 * n, 6 * n + 1, 6 * n + 2] for n in hole])
            C = np.concatenate([radial, -radial], axis=1)[:, None, :]  # closure (u_S - u_n) . e
            g = LinkGroup(f"{bolt.id}.bearing.{pid}", dofs, C, SmoothGap(np.full(len(hole), 4.0 * k_el / len(hole)), BEARING_SMOOTHING),
                          meta={"radial": radial})
            m.links.append(g)
            levels.append((lev, S))
            bearing.append(g)
        # rigid shank on node s0 (farthest from the head), turning with the head: theta_s0 = theta_H. With a rigid
        # washer theta_H is an independent dof and this is a constraint. With the distributing washer theta_H is a
        # dense combination of all washer dofs, and eliminating it into every bearing link would fill the matrix, so
        # the same condition is a stiff rotational link (ROT_PENALTY x k_bolt x grip^2).
        lev0, s0 = max(levels)
        Xn = m.coords
        for lev, S in levels:
            if S == s0:
                continue
            cr = -skew(Xn[S] - Xn[s0])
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
            m.links.append(LinkGroup(f"{bolt.id}.shank_turn", np.array([[6 * H + 3, 6 * H + 4, 6 * H + 5, 6 * s0 + 3, 6 * s0 + 4, 6 * s0 + 5]]),
                                     Cr, Linear(ROT_PENALTY * k * bolt.grip ** 2)))
        m.links.append(LinkGroup(f"{bolt.id}.axial_hold", np.array([[6 * H, 6 * H + 1, 6 * H + 2, 6 * s0, 6 * s0 + 1, 6 * s0 + 2]]),
                                 np.concatenate([-axis, axis])[None, None, :], Linear(k * 1e-3)))
        b.bolts.append({"bolt": bolt, "T": T, "spring": spring, "bearing": bearing, "k": k, "curve": curve,
                        "washer_nodes": [len(head_ids), len(nut_ids)], "hole_nodes": [len(g.dofs) for g in bearing]})


# ------------------------------------------------------------------ contact

def _natural(xc, p):
    """Natural coordinates of point p in the bilinear quad xc (4, 2), by Newton; (xi, eta, inside)."""
    xi = np.zeros(2)
    for _ in range(20):
        a, c = xi
        N = 0.25 * np.array([(1 - a) * (1 - c), (1 + a) * (1 - c), (1 + a) * (1 + c), (1 - a) * (1 + c)])
        dN = 0.25 * np.array([[-(1 - c), -(1 - a)], [1 - c, -(1 + a)], [1 + c, 1 + a], [-(1 + c), 1 - a]])
        r = N @ xc - p
        J = xc.T @ dN
        step = np.linalg.solve(J, r)
        xi -= step
        if np.abs(step).max() < 1e-10:
            break
    return xi, bool(np.all(np.abs(xi) <= 1 + 1e-6))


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
        t2 = np.cross(n_c, t1)
        Q = np.array([n_c, t1, t2])
        X = m.coords
        conn = mp.shells.conn
        loc = {n: i for i, n in enumerate(mp.nodes)}
        quv = np.array([[mp.uv[loc[n]] for n in row] for row in conn])  # (E, 4, 2)
        lo, hi = quv.min(1) - 1e-6, quv.max(1) + 1e-6
        areas = node_areas(sp)
        Bs, Bm = point_block(zs * ns), point_block(zm * nm)
        dofs, Cs, d0, A = [], [], [], []
        for node, a in zip(sp.nodes, areas):
            p = mp.plate.to_local(X[node] + zs * ns)[:2]
            for e in np.flatnonzero(np.all((p >= lo) & (p <= hi), axis=1)):
                xi, inside = _natural(quv[e], p)
                if inside:
                    break
            else:
                continue
            a_, c_ = xi
            N = 0.25 * np.array([(1 - a_) * (1 - c_), (1 + a_) * (1 - c_), (1 + a_) * (1 + c_), (1 - a_) * (1 + c_)])
            row = np.hstack([Bs] + [-Ni * Bm for Ni in N])
            Cs.append(Q @ row)
            dofs.append(np.concatenate([6 * node + np.arange(6)] + [6 * q + np.arange(6) for q in conn[e]]))
            xq = N @ X[conn[e]]
            d0.append([n_c @ (X[node] + zs * ns - xq - zm * nm), 0.0, 0.0])
            A.append(a)
        A = np.array(A)
        g = LinkGroup(f"contact.{c.id}", np.array(dofs), np.array(Cs), Contact(kn * A, kt * A, c.friction), np.array(d0),
                      meta={"pairs": len(A), "Q": Q})
        m.links.append(g)
        b.contacts.append({"contact": c, "group": g})


# ------------------------------------------------------------------ welds (filled in for check F)

def add_welds(b: Built):
    if b.joint.welds:
        raise NotImplementedError("welds: see add_welds in build_weld.py")


# ------------------------------------------------------------------ build, state, run

def build(joint, washer="distributing", rule="L2G2", size_factor=1.0, weld_builder=None) -> Built:
    t0 = time.perf_counter()
    model = Model()
    plates = mesh_plates(joint, model, rule, size_factor)
    t1 = time.perf_counter()
    b = Built(joint, model, plates)
    add_loads(b)
    add_supports(b)
    add_bolts(b, washer)
    add_contacts(b)
    (weld_builder or add_welds)(b)
    b.seconds = {"mesh": t1 - t0, "model": time.perf_counter() - t1}
    return b


def load_vector(b: Built, multiplier=1.0) -> np.ndarray:
    f = np.zeros(b.model.n_full)
    comb = b.joint.combinations[b.joint.analysis.combination]
    for act in comb.actions:
        ref = b.refs[act.at]
        f[6 * ref:6 * ref + 3] += multiplier * act.force
        f[6 * ref + 3:6 * ref + 6] += multiplier * act.moment
    return f


def bolt_forces(bm: dict):
    bolt = bm["bolt"]
    tension = float(bm["spring"].F[0, 0])
    g = bm["bearing"][0]
    Fv = (g.meta["radial"] * g.F[:, :1]).sum(0)  # force of the shank on part 0 (pushes the hole edge outward)
    lateral = Fv - (Fv @ bolt.axis) * bolt.axis
    return tension, float(np.linalg.norm(lateral)), lateral


def state(b: Built, multiplier: float) -> dict:
    joint, X = b.joint, b.model.coords
    plates = []
    for pid, pm in b.plates.items():
        val, e = pm.shells.peeq_max()
        plates.append({"id": pid, "max_plastic_strain": {"value": val, "location": X[pm.shells.conn[e]].mean(0).round(2).tolist()}})
    bolts = []
    for bm in b.bolts:
        bolt = bm["bolt"]
        t, v, vv = bolt_forces(bm)
        lim = joint.limits
        bolts.append({"id": bolt.id, "tension": t, "shear": v, "shear_vector": vv.tolist(), "position": bolt.head.tolist(),
                      "limits": {"tension": lim.for_part(lim.bolt_tension, bolt.id), "shear": lim.for_part(lim.bolt_shear, bolt.id),
                                 "interaction": lim.for_part(lim.bolt_interaction, bolt.id)},
                      "utilization": {}})
    welds = [w["state"]() for w in b.welds]
    contacts = []
    for c in b.contacts:
        law, Q = c["group"].law, c["group"].meta["Q"]
        # force of the master on the slave: N along n_c, minus the tangential traction (it resists the slip s)
        fv = Q[0] * law.N.sum() - (law.t[:, :1] * Q[1] + law.t[:, 1:] * Q[2]).sum(0)
        contacts.append({"id": c["contact"].id, "normal_force": float(law.N.sum()), "force_vector": fv.tolist(),
                         "sliding_pairs": int(np.count_nonzero(law.slip & (law.N > 0))) if law.mu > 0 else 0})
    st = {"multiplier": multiplier, "plates": plates, "welds": welds, "bolts": bolts, "contacts": contacts}
    attach_checks(st, joint)
    return st


def analyze(joint, washer="distributing", rule="L2G2", size_factor=1.0, weld_builder=None, stop_after_all=True,
            pre_increments=4, log=None) -> dict:
    t_start = time.perf_counter()
    b = build(joint, washer, rule, size_factor, weld_builder)
    m = b.model
    an = joint.analysis
    T_dofs = [bm["T"] for bm in b.bolts]
    pre = [bm for bm in b.bolts if bm["bolt"].preload]
    u = np.zeros(m.n_full)
    stats = {"preload_increments": 0, "load_increments": 0, "newton_iterations": 0}
    setup = 0.0
    if pre:
        t_sys = time.perf_counter()
        sys_pre = System(m, extra_fixed=[bm["T"] for bm in b.bolts if not bm["bolt"].preload])
        f_pre = np.zeros(m.n_full)
        for bm in pre:
            f_pre[bm["T"]] = bm["bolt"].preload
        setup += time.perf_counter() - t_sys
        u, incs = run_step(m, sys_pre, u, f_pre, 0.0, 1.0, 1.0 / pre_increments, log=log)
        sys_pre.release()
        stats["preload_increments"] = len(incs)
        stats["newton_iterations"] += sum(i.iterations for i in incs)
        stats["after_preload"] = state(b, 0.0)
    t_sys = time.perf_counter()
    sysm = System(m, extra_fixed=T_dofs)
    setup += time.perf_counter() - t_sys
    f1 = load_vector(b)
    states = []

    def on(lam, uu):
        st = state(b, lam)
        states.append(st)
        if not stop_after_all:
            return False
        cr = crossings(states)
        return all(v is not None for v in cr.values())

    stop = "max multiplier reached"
    try:
        u, incs = run_step(m, sysm, u, f1, 0.0, an.max_multiplier, an.max_multiplier / an.increments, on_converged=on, log=log)
        if states and stop_after_all and all(v is not None for v in crossings(states).values()):
            stop = "every limit crossed"
        stats["load_increments"] = len(incs)
        stats["newton_iterations"] += sum(i.iterations for i in incs)
    except NewtonError as e:
        stop = f"Newton: {e}"
    sysm.release()
    total = time.perf_counter() - t_start
    tm = dict(m.timer.t)
    assembly = tm.get("shell_material", 0) + tm.get("links", 0) + tm.get("assembly", 0)
    lin = tm.get("linear_solve", 0)
    timing = {"mesh": b.seconds["mesh"], "model_build": b.seconds["model"] + setup, "assembly": assembly,
              "assembly_detail": tm, "linear_solve": lin}
    timing["other"] = total - timing["mesh"] - timing["model_build"] - assembly - lin
    timing["total"] = total
    return {"built": b, "states": states, "crossings": crossings(states), "stop": stop, "stats": stats, "timing": timing,
            "nodes": len(m.xyz), "shell_elements": sum(len(s.conn) for s in m.shells), "equations": sysm.n_red, "u": u}
