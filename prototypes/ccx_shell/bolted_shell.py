"""Item 4: contact and bolts on shells. The functional checks of examples/bolted/functional.py, splice of
examples/bolted/joints.py, with the plates as S8R/S6 COMPOSITE (2 layers) shells on their mid-surfaces.

Plates: meshed by the core's own gmsh routine (steeljoint.assemble._mesh_outline_2d, holes and refinement from
_bolt_holes), quadratic quads -> S8R, triangles -> S6, nodes on the mid-surface.
Bolt: the core's component model, rebuilt for shell nodes: nonlinear axial spring (bolt_axial_stiffness, bolt_curve)
between a head node and a nut node, each linked rigidly (linear *EQUATION) to the plate nodes under the washer
footprint; pretension gap node T; bearing by GAPUNI from a rigid shank to the hole-edge nodes with the core's
k_el per plate (bearing_stiffness), split 4 k_el / n over the n hole nodes (only the mid-surface ring here).
Contact: frictionless = one GAPUNI per node of B over A (node-to-surface, *EQUATION to A's face by its shape
functions, penalty E/20 per mm, as the core); with friction = ccx surface-to-surface penalty contact between the
shell faces B S1 (bottom) and A S2 (top), penalty 50 E, stick slope penalty/100, as the core.
Ends: A clamped at x = 0 and B loaded at x = 160 through stiff blocks TIE-d to the shell edges (load point
[160, 40, 10] in the contact plane, as in the solid splice).

Run: .venv/Scripts/python.exe prototypes/ccx_shell/bolted_shell.py [--solid]
     --solid also runs examples/bolted/functional.py into runs/proto_shell/bolted/solid (solid reference).
"""
import argparse
import json
import subprocess
import sys

import numpy as np

from common import (REPO, RUNS, Elements, Nodes, hex_grid, material, nset, parse_dat, run_deck, save, shell_edge_faces)

sys.path.insert(0, str(REPO / "examples" / "bolted"))
from joints import splice  # noqa: E402
from steeljoint.assemble import (_bearing_gaps, _bolt_holes, _ccw, _equation, _mesh_outline_2d, _natural, _rigid_link,  # noqa: E402
                                 _shape, _spring_curve, bearing_stiffness, bolt_axial_stiffness, bolt_curve)
from steeljoint.joint import parse_joint  # noqa: E402

PRELOAD = 0.7 * 800 * 157
MU = 0.3


def mesh_plates(joint, nodes: Nodes, els: Elements) -> dict:
    import gmsh
    mesh = joint.analysis.mesh
    info = {}
    gmsh.initialize(["-noenv"], readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        for k, plate in enumerate(joint.plates.values(), start=1):
            holes, refine = _bolt_holes(plate, joint.bolts, mesh.bolt_size)
            uv, cells = _mesh_outline_2d(plate, plate.mesh_size or mesh.size, refine, 2, holes)
            xyz = plate.to_global(uv[:, 0], uv[:, 1], np.full(len(uv), plate.thickness / 2))
            ids = np.array([nodes.add(p, group=plate.id) for p in xyz])
            elset = f"P{plate.id}"
            for kind, ns in cells:
                ns = _ccw(kind, ns, uv)
                els.add("S8R" if kind == "quad" else "S6", elset, ids[ns])
            info[plate.id] = {"elset": elset, "nodes": np.unique(ids), "z": float(xyz[0][2])}
    finally:
        gmsh.finalize()
    return info


def node_areas(els: Elements, xyz, elset) -> dict[int, float]:
    out: dict[int, float] = {}
    for eid in els.of(elset):
        conn = els.rows[eid - 1][2]
        nc = 4 if len(conn) == 8 else 3
        c = xyz[conn[:nc]][:, :2]
        a = 0.5 * abs(np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]))
        w = [1 / 12] * 4 + [1 / 6] * 4 if nc == 4 else [0.0] * 3 + [1 / 3] * 3
        for n, wi in zip(conn, w):
            out[n] = out.get(n, 0.0) + wi * a
    return out


def contact_gaps(els, nodes, xyz, slave, master, gap0: float):
    """Node-to-surface GAPUNI from each slave node to the point of the master mid-surface below it (normal +z)."""
    faces = [(eid, els.rows[eid - 1][2]) for eid in els.of(master["elset"])]
    corners = [xyz[c[:4 if len(c) == 8 else 3]][:, :2] for _, c in faces]
    lo = np.array([cc.min(axis=0) for cc in corners]) - 1e-6
    hi = np.array([cc.max(axis=0) for cc in corners]) + 1e-6
    area = node_areas(els, xyz, slave["elset"])
    cards, eqs, qs, gaps = [], ["*EQUATION"], [], 0
    for n, a in area.items():
        if a <= 0:
            continue
        p = xyz[n][:2]
        for f in np.flatnonzero(np.all((p >= lo) & (p <= hi), axis=1)):
            conn = faces[f][1]
            kind = "quad" if len(conn) == 8 else "tri"
            xi, eta, inside = _natural(kind, corners[f], p)
            if inside:
                break
        else:
            continue
        w = _shape(kind, len(conn), xi, eta)
        q = nodes.add(w @ xyz[conn], merge=False)
        for d in range(3):
            eqs += _equation([(q, d + 1, 1.0)] + [(m, d + 1, -float(c)) for m, c in zip(conn, w) if abs(c) > 1e-12])
        gaps += 1
        eid = els.add("GAPUNI", f"CG{gaps}", [q, n])
        cards += [f"*GAP, ELSET=CG{gaps}", f"{gap0:.9g}, 0., 0., 1., 0., {210000.0 / 20 * a:.9g}, {1e-3 * a:.9g}"]
        qs.append(q)
    return cards, eqs, qs


def bolt_model(bolt, k_bolt, joint, plates, nodes: Nodes, els: Elements):
    """Shell variant of steeljoint.assemble._bolt_model. Returns (element cards, equations, output sets, meta)."""
    bt, axis = bolt.type, bolt.axis
    r_hole, r_fp = bt.hole_diameter / 2, bt.footprint_diameter / 2
    tol = 1e-2
    xyz = nodes.coords()

    def local(ids):
        d = xyz[ids] - bolt.head
        s = d @ axis
        return s, np.linalg.norm(d - np.outer(s, axis), axis=1)

    def washer(pid):
        ids = plates[pid]["nodes"]
        _, r = local(ids)
        return ids[(r > r_hole + tol) & (r <= r_fp + tol)]

    tag = f"B{k_bolt}"
    head_ids, nut_ids = washer(bolt.parts[0]), washer(bolt.parts[-1])
    nut_xyz = bolt.head + axis * bolt.grip
    H, Hr = nodes.add(bolt.head, merge=False), nodes.add(bolt.head, merge=False)
    N, Nr, M, T = (nodes.add(nut_xyz, merge=False) for _ in range(4))
    k = bolt_axial_stiffness(bt, bolt.grip)
    curve = bolt_curve(bt, k, joint.limits.for_part(joint.limits.bolt_tension, bolt.id), bolt.grip)
    els.add("SPRINGA", f"{tag}T", [H, M])
    cards = _spring_curve(f"{tag}T", curve)
    shank, bearing_sets = {}, []
    for j, pid in enumerate(bolt.parts):
        ids = plates[pid]["nodes"]
        s, r = local(ids)
        hole = ids[r <= r_hole + tol]
        plate = joint.plates[pid]
        k_el = bearing_stiffness(bt, plate.thickness, joint.materials[plate.material].fu)
        k_link = 4.0 * k_el / len(hole)
        lev = float(np.round(s[r <= r_hole + tol][0], 6))
        sn = nodes.add(bolt.head + axis * lev, merge=False)
        xyz = nodes.coords()
        radial = xyz[hole] - bolt.head - np.outer(local(hole)[0], axis)
        radial /= np.linalg.norm(radial, axis=1)[:, None]
        groups: dict[tuple, list[int]] = {}
        for n, e in zip(hole, radial):
            groups.setdefault(tuple(np.round(e, 6)), []).append(int(n))
        for g, (e, ns) in enumerate(groups.items(), start=1):
            for n in ns:
                els.add("GAPUNI", f"{tag}S{j + 1}G{g}", [sn, n])
            cards += _bearing_gaps(f"{tag}S{j + 1}G{g}", np.array(e), k_link)
        shank[sn] = lev
        bearing_sets.append((pid, f"{tag}S{j + 1}N", [sn]))
    s0 = max(shank, key=shank.get)
    s_rot = nodes.add(nodes.xyz[s0], merge=False)
    els.add("SPRINGA", f"{tag}A", [H, s0])
    cards += [f"*SPRING, ELSET={tag}A", "", f"{k * 1e-3:.9e}"]
    xyz = nodes.coords()
    eqs = _rigid_link(xyz, np.array([n for n in shank if n != s0], int), s0, s_rot)
    for d in range(3):
        eqs += _equation([(s_rot, d + 1, 1.0), (Hr, d + 1, -1.0)])
    for d in range(3):
        eqs += _equation([(M, d + 1, 1.0), (N, d + 1, -1.0)] + ([(T, 1, -float(axis[d]))] if abs(axis[d]) > 1e-12 else []))
    eqs += _rigid_link(xyz, head_ids, H, Hr)[1:]
    eqs += _rigid_link(xyz, nut_ids, N, Nr)[1:]
    sets = [(f"{tag}M", [M])] + [(f"{tag}H", head_ids), (f"{tag}N", nut_ids)] + [(n, ids) for _, n, ids in bearing_sets]
    meta = {"id": bolt.id, "tag": tag, "T": T, "axis": axis, "k": k, "preload": bolt.preload,
            "washer_sets": [f"{tag}H", f"{tag}N"], "bearing_sets": [n for _, n, _ in bearing_sets],
            "washer_nodes": [len(head_ids), len(nut_ids)], "hole_nodes": None}
    return cards, eqs, sets, meta


def build(force, preload=None, friction=0.0, increments=4, pre_dt=0.25):
    joint = parse_joint(splice(force=force, preload=preload, friction=friction, increments=increments))
    nodes, els = Nodes(), Elements()
    plates = mesh_plates(joint, nodes, els)
    n_shell = len(nodes.xyz) - 1
    tA, tB = joint.plates["A"].thickness, joint.plates["B"].thickness
    clamp = hex_grid(nodes, els, "CLB", [-10, 0], np.linspace(0, 80, 9), [0, tA], group="clamp")
    load = hex_grid(nodes, els, "LDB", [160, 170], np.linspace(0, 80, 9), [tA, tA + tB], group="load")
    ref, rot = nodes.add([160, 40, tA], merge=False), nodes.add([160, 40, tA], merge=False)
    cards, eqs, sets, metas = [], ["*EQUATION"], [], []
    for k, bolt in enumerate(joint.bolts, start=1):
        c, e, s, m = bolt_model(bolt, k, joint, plates, nodes, els)
        cards += c
        eqs += e
        sets += s
        metas.append(m)
    gap_cards, gap_eqs, qs = ([], [], [])
    if friction == 0:
        gap_cards, gap_eqs, qs = contact_gaps(els, nodes, nodes.coords(), plates["B"], plates["A"], -1e-9)
    xyz = nodes.coords()
    s355 = joint.materials["S355"]
    lines = nodes.cards() + els.cards()
    lines += material("S355", s355.E, s355.nu, s355.fy, s355.hardening) + material("RIGID", 100 * s355.E, 0.0, None)
    for pid, pl in plates.items():
        t = joint.plates[pid].thickness
        lines += [f"*SHELL SECTION, ELSET={pl['elset']}, COMPOSITE"] + [f"{t / 2:.9g}, , S355"] * 2
    lines += ["*SOLID SECTION, ELSET=CLB, MATERIAL=RIGID", "*SOLID SECTION, ELSET=LDB, MATERIAL=RIGID"]
    lines += cards + gap_cards
    for name, ids in sets:
        lines += nset(name, ids)
    if qs:
        lines += nset("CQ", qs)
    lines += nset("REF", [ref])
    for name, blk, x_near, pid in (("CL", clamp, 0.0, "A"), ("LD", load, 160.0, "B")):
        near = [n for n in blk if abs(xyz[n][0] - x_near) < 1e-9]
        faces = shell_edge_faces(els, xyz, plates[pid]["elset"], lambda p, x=x_near: abs(p[0] - x) < 1e-9)
        lines += nset(f"{name}N", near) + [f"*SURFACE, NAME={name}S, TYPE=NODE", f"{name}N,", f"*SURFACE, NAME={name}M, TYPE=ELEMENT"]
        lines += [f"{e}, S{f}" for e, f in faces] + [f"*TIE, NAME=T{name}, POSITION TOLERANCE=1.0", f"{name}S, {name}M"]
    if friction > 0:
        pen = 50 * s355.E
        lines += ["*SURFACE, NAME=CBS, TYPE=ELEMENT"] + [f"{e}, S1" for e in els.of(plates["B"]["elset"])]
        lines += ["*SURFACE, NAME=CAM, TYPE=ELEMENT"] + [f"{e}, S2" for e in els.of(plates["A"]["elset"])]
        lines += ["*SURFACE INTERACTION, NAME=I1", "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR", f"{pen:.6g}",
                  "*FRICTION", f"{friction:.6g}, {pen / 100:.6g}",
                  "*CONTACT PAIR, INTERACTION=I1, TYPE=SURFACE TO SURFACE", "CBS, CAM"]
    lines += eqs + gap_eqs[1:]
    far = np.array([n for n in load if abs(xyz[n][0] - 170) < 1e-9])
    lines += _rigid_link(xyz, far, ref, rot)
    lines += ["*BOUNDARY"] + [f"{n}, 1, 3" for n in clamp if abs(xyz[n][0] + 10) < 1e-9]
    lines += [f"{m['T']}, 1, 1" for m in metas if m["preload"] is None]
    out = []
    for name, _ in sets:
        out += [f"*NODE PRINT, NSET={name}", "RF"]
    if qs:
        out += ["*NODE PRINT, NSET=CQ", "RF"]
    if friction > 0:
        out += ["*CONTACT PRINT, SLAVE=CBS, MASTER=CAM", "CF"]
    out += ["*EL PRINT, ELSET=PA", "PEEQ", "*EL PRINT, ELSET=PB", "PEEQ"]
    step = ["*STEP, INC=100000", "*CONTROLS, PARAMETERS=TIME INCREMENTATION", "12, 24, 9, 40, 10, 4, 12, 10"]
    if preload:
        lines += step + ["*STATIC", f"{pre_dt:.6g}, 1., {pre_dt * 1e-4:.6g}, {pre_dt:.6g}", "*CLOAD"] + [f"{m['T']}, 1, {preload:.9g}" for m in metas]
        lines += out + ["*END STEP"]
    dt = 1.0 / increments
    lines += step + ["*STATIC", f"{dt:.6g}, 1., {dt * 1e-4:.6g}, {dt:.6g}"]
    if preload:
        lines += ["*BOUNDARY, FIXED"] + [f"{m['T']}, 1, 1" for m in metas]
    lines += ["*CLOAD, OP=NEW" if preload else "*CLOAD", f"{ref}, 1, {force:.9g}"] + out + ["*END STEP"]
    return lines, metas, n_shell, bool(qs), len(qs)


def bolt_state(d, metas):
    """Tension (spring force at M along the axis) and shear (lateral part of head washer + bearing on A) per bolt."""
    out = []
    for m in metas:
        ax = m["axis"]
        tension = float(d[("forces", f"{m['tag']}M")][0][1:4] @ ax)
        head = d[("forces", m["washer_sets"][0])][:, 1:4].sum(axis=0)
        bear_a = d[("forces", m["bearing_sets"][0].upper())][:, 1:4].sum(axis=0)
        # as the core: lateral part of head washer + bearing on A. The shell washer nodes are also contact nodes
        # (one mid-surface), so their RF holds the contact force too: harmless for gaps (normal +z only), but with
        # friction the head washer RF would include the friction under the washer
        acc = head + bear_a
        shear = acc - (acc @ ax) * ax
        out.append({"id": m["id"], "tension": tension, "shear_vector": shear.tolist(),
                    "bearing_only_x": float(bear_a[0]),
                    "head_axial_minus_tension": float(head @ ax) - tension})
    return out


def run_case(name, force, preload=None, friction=0.0, increments=4, pre_dt=0.25):
    lines, metas, n_shell, gaps, n_gaps = build(force, preload, friction, increments, pre_dt)
    r = run_deck("bolted", name, lines)
    res = {"case": name, "force": force, "preload": preload, "friction": friction, "finished": r.finished,
           "message": r.message, "seconds": round(r.seconds, 1), "timed_out": r.timed_out, "shell_nodes": n_shell,
           "contact_gaps": n_gaps, "log": r.log_tail[-300:]}
    import re
    m = re.search(r"number of equations\s+(\d+)", r.inp.with_suffix(".log").read_text(errors="replace"))
    res["equations"] = int(m.group(1)) if m else None
    data = parse_dat(r.dat)
    t0 = 1.0 if preload else 0.0
    rows = []
    for t, d in data.items():
        if (("forces", f"{metas[0]['tag']}M")) not in d:
            continue
        bolts = bolt_state(d, metas)
        if gaps:
            cf = d[("forces", "CQ")][:, 1:4].sum(axis=0)
        else:
            c = [v for k, v in d.items() if k[0] == "contact"]
            cf = c[0][0][:3] if c else np.zeros(3)
        rows.append({"time": t, "F": max(t - t0, 0.0) * force, "bolts": bolts, "contact_force": np.asarray(cf).tolist(),
                     "contact_normal": float(cf[2])})
    res["states"] = rows
    return res


def report(results):
    lines = []
    for res in results:
        lines.append(f"{res['case']}: finished={res['finished']} {res['message']} {res['seconds']} s, shell nodes "
                     f"{res['shell_nodes']}, equations {res['equations']}")
        if not res["states"]:
            lines.append("  нет результатов: " + res["log"])
            continue
        if res["preload"] is None:
            s = res["states"][-1]
            v = [b["shear_vector"][0] for b in s["bolts"]]
            t = [b["tension"] for b in s["bolts"]]
            lines.append(f"  F = {s['F']:.0f}: срез {v[0]:.2f} + {v[1]:.2f} = {sum(v):.2f} Н (F = {res['force']:.0f}); "
                         f"N контакта {s['contact_normal']:.1f} Н, сумма натяжений {sum(t):.1f} Н; трение x "
                         f"{s['contact_force'][0]:.2f} Н; |головка - натяжение| {max(abs(b['head_axial_minus_tension']) for b in s['bolts']):.2e} Н")
        else:
            pre = next((s for s in res["states"] if abs(s["time"] - 1.0) < 1e-6), None)
            if pre is None:
                lines.append(f"  преднатяг не завершён: последнее время {res['states'][-1]['time']:.4g}")
                continue
            lines.append(f"  конец преднатяга: натяжения {', '.join(format(b['tension'], '.1f') for b in pre['bolts'])} Н "
                         f"(P = {res['preload']:.1f}); N контакта {pre['contact_normal']:.1f} Н (сумма P = {2 * res['preload']:.1f})")
            lines.append("  | F, Н | срез болтов, Н | трение, Н | срез + трение, Н | N, Н | mu N, Н | доля приращения на болты |")
            prev_f = prev_v = 0.0
            slip = None
            for s in res["states"]:
                if s["time"] <= 1.0 + 1e-9:
                    continue
                v = sum(b["shear_vector"][0] for b in s["bolts"])
                fr = -s["contact_force"][0]
                share = (v - prev_v) / (s["F"] - prev_f)
                if slip is None and share > 0.25:
                    slip = (prev_f, s["F"])
                lines.append(f"  | {s['F']:.0f} | {v:.1f} | {fr:.1f} | {v + fr:.1f} | {s['contact_normal']:.1f} | "
                             f"{MU * s['contact_normal']:.1f} | {share:.2f} |")
                prev_f, prev_v = s["F"], v
            if slip:
                lines.append(f"  проскальзывание между F = {slip[0]:.0f} и {slip[1]:.0f} Н; mu x сумма P = {MU * 2 * res['preload']:.0f} Н")
    return lines


CASES = {"plain_60000": dict(force=60000.0), "plain_6000": dict(force=6000.0),
         "friction": dict(force=90000.0, preload=PRELOAD, friction=MU, increments=18),
         # same, preload step started at 0.05 instead of the core's 0.25 (does the shell model converge then?)
         "friction_dt005": dict(force=90000.0, preload=PRELOAD, friction=MU, increments=18, pre_dt=0.05),
         # preload with the frictionless gap contact: separates the preload from ccx surface-to-surface contact
         "preload_gaps": dict(force=60000.0, preload=PRELOAD, increments=4)}


def solid_reference(names):
    """The core's own functional checks (examples/bolted/functional.py) on the solid model, each ccx run capped at
    TIME_CAP; a capped run is re-read from its .dat (functional.py --reuse logic) so its converged part still shows."""
    import functional
    from steeljoint.solver import run_ccx
    from common import TIME_CAP
    functional.run_ccx = lambda inp, threads=4: run_ccx(inp, threads=threads, timeout=TIME_CAP)
    out = RUNS / "bolted" / "solid"
    lines = []
    for fn, wanted in ((functional.no_preload, {"plain_60000", "plain_6000"}), (functional.friction, {"friction"})):
        if not wanted & set(names):
            continue
        try:
            lines += fn(out, False)
        except (subprocess.TimeoutExpired, RuntimeError) as e:
            lines.append(f"{fn.__name__}: {type(e).__name__}: {e}"[:300])
            try:
                lines += fn(out, True)
            except Exception as e2:  # noqa: BLE001 - the partial re-read may itself fail; record it
                lines.append(f"{fn.__name__} (повторное чтение .dat): {type(e2).__name__}: {e2}"[:300])
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solid", action="store_true")
    ap.add_argument("--only", nargs="*", default=list(CASES), choices=list(CASES))
    ap.add_argument("--no-shell", action="store_true", help="only the solid reference (with --solid)")
    args = ap.parse_args()
    path = RUNS / "bolted" / "summary.json"
    old = {r["case"]: r for r in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}
    for name in ([] if args.no_shell else args.only):
        old[name] = run_case(name, **CASES[name])
    results = [old[n] for n in CASES if n in old]
    save(path, results)
    text = report(results)
    print("\n".join(text))
    save(RUNS / "bolted" / "report.json", text)
    if args.solid:
        solid = solid_reference(args.only)
        print("\n".join(solid))
        save(RUNS / "bolted" / "solid_report.json", solid)


if __name__ == "__main__":
    main()
