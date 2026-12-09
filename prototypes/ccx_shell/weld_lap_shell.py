"""Item 3: weld between shells. Lap joint T100 (examples/lap_joint/lap_T100.json) with S8R COMPOSITE plates.

Plates: main t = 10 (half model, mid-surface z = 5, u_z = 0 on all its nodes for the symmetry plane z = 0), cover
t = 20 (mid-surface z = 20); 2 composite layers each, S235 with E/1000 hardening, as in the solid case.
Weld: the core's own throat solid (steeljoint.assemble._mesh_weld_throat, same stations and divisions), its two
leg faces *TIE-d to the shell faces exactly as the core ties them to solids (POSITION TOLERANCE 2a, ADJUST=NO):
leg A to the top face (S2) of the main plate shells, leg B to the edge faces of the cover plate shells at x = 50.
Contact cover/main: frictionless, one GAPUNI per cover node over the main plate (penalty E/20 per mm times the
node's area, as the core), node-to-node because both grids share stations over the overlap.
Cover end x = -150 clamped through a stiff block TIE-d to the shell edge; main end x = 250 loaded by a linear
rigid link. Weld forces: RF at the weld leg nodes (TIE slaves), per 10 mm segment, then the core's own checks
(steeljoint.checks) for the first limit and per criterion.

Run: .venv/Scripts/python.exe prototypes/ccx_shell/weld_lap_shell.py [--solid]
     --solid also runs the same case through the core (solid plates) into runs/proto_shell/lap/solid.
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np

from common import (REPO, RUNS, Elements, Nodes, hex_grid, material, nset, parse_dat, run_deck, save, shell_edge_faces,
                    shell_grid)
from steeljoint import analyze
from steeljoint.assemble import _equation, _mesh_weld_throat, _rigid_link, _weld_stations
from steeljoint.checks import attach_checks, crossings
from steeljoint.joint import parse_joint
from steeljoint.results import _segment_forces

CASE = REPO / "examples" / "lap_joint" / "lap_T100.json"
X_COVER = [-150, -125, -100, -75, -50, -30, -15, 0, 10, 20, 30, 38, 42, 46, 50]
X_MAIN = [0, 10, 20, 30, 38, 42, 46, 50, 54, 58, 62, 70, 80, 100, 125, 150, 175, 200, 225, 250]
Y_FINE = list(np.linspace(-50, 50, 25))
Y_MAIN = [-150, -125, -100, -80, -65, -55] + Y_FINE + [55, 65, 80, 100, 125, 150]
PENALTY = 210000.0 / 20  # N/mm per mm2, the core's frictionless contact default (E/20)


class _Adapter:
    """The two methods _mesh_weld_throat needs from the core's _Builder, on top of our registries."""

    def __init__(self, nodes: Nodes, els: Elements):
        self.nodes, self.els = nodes, els

    def add_nodes(self, xyz):
        return np.array([self.nodes.add(p, merge=False) for p in np.atleast_2d(xyz)])

    def add_element(self, etype, elset, conn):
        return self.els.add(etype, elset, conn)


def lumped_areas(els: Elements, xyz: np.ndarray, elset: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for eid in els.of(elset):
        conn = els.rows[eid - 1][2]
        c = xyz[conn[:4]][:, :2]
        a = 0.5 * abs(np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]))
        for n, w in zip(conn, [1 / 12] * 4 + [1 / 6] * 4):
            out[n] = out.get(n, 0.0) + w * a
    return out


def build(joint, increments: int):
    w = joint.welds[0]
    an = joint.analysis
    nodes, els = Nodes(), Elements()
    gm = shell_grid(nodes, els, "MAIN", [0, -150, 5], [1, 0, 0], [0, 1, 0], X_MAIN, np.array(Y_MAIN) + 150)
    gc = shell_grid(nodes, els, "COVER", [0, -50, 20], [1, 0, 0], [0, 1, 0], X_COVER, np.array(Y_FINE) + 50)
    n_shell = len(nodes.xyz) - 1
    segments = max(1, int(round(w.length / max(an.mesh.weld_segment, w.mesh_size or 0.0))))
    stations = _weld_stations(w, segments, w.mesh_size or an.mesh.weld_size, 2)
    leg_a, leg_b, area = _mesh_weld_throat(_Adapter(nodes, els), w, an.mesh.weld_divisions, stations, 2, "W1")
    clamp = hex_grid(nodes, els, "CLB", [-160, -150], Y_FINE, [10, 30], group="clamp")
    ref = nodes.add([250, 0, 5], merge=False)
    rot = nodes.add([250, 0, 5], merge=False)
    xyz = nodes.coords()
    main_nodes = sorted(set(gm.values()))
    cover_nodes = sorted(set(gc.values()))

    # contact gaps: cover node over the main plate -> q node following the main node below it
    cov_area = lumped_areas(els, xyz, "COVER")
    by_xy = {(round(xyz[n][0], 6), round(xyz[n][1], 6)): n for n in main_nodes}
    gaps = []
    for n in cover_nodes:
        m = by_xy.get((round(xyz[n][0], 6), round(xyz[n][1], 6)))
        if m is not None:
            gaps.append((n, m, cov_area[n]))
    q_nodes = [nodes.add(xyz[m], merge=False) for _, m, _ in gaps]
    xyz = nodes.coords()
    gap_el = [els.add("GAPUNI", f"G{k + 1}", [q, n]) for k, ((n, m, a), q) in enumerate(zip(gaps, q_nodes))]

    mats = joint.materials
    s235, wm = mats["S235"], mats["weld"]
    lines = nodes.cards() + els.cards()
    lines += material("S235", s235.E, s235.nu, s235.fy, s235.hardening) + material("WELD", wm.E, wm.nu, wm.fy, wm.hardening)
    lines += material("RIGID", 100 * s235.E, 0.0, None)
    lines += ["*SHELL SECTION, ELSET=MAIN, COMPOSITE"] + ["5., , S235"] * 2
    lines += ["*SHELL SECTION, ELSET=COVER, COMPOSITE"] + ["10., , S235"] * 2
    lines += ["*SOLID SECTION, ELSET=W1, MATERIAL=WELD", "*SOLID SECTION, ELSET=CLB, MATERIAL=RIGID"]
    for k, (n, m, a) in enumerate(gaps):
        lines += [f"*GAP, ELSET=G{k + 1}", f"-1e-9, 0., 0., 1., 0., {PENALTY * a:.9g}, {1e-3 * a:.9g}"]
    lines += nset("W1A", leg_a) + nset("W1B", leg_b) + nset("GQ", q_nodes) + nset("REF", [ref])
    # leg A -> main top faces near the weld; leg B -> cover edge faces at x = 50
    near = [e for e in els.of("MAIN") if 38 <= xyz[els.rows[e - 1][2][:4]][:, 0].mean() <= 70
            and abs(xyz[els.rows[e - 1][2][:4]][:, 1].mean()) <= 60]
    edge = shell_edge_faces(els, xyz, "COVER", lambda p: abs(p[0] - 50) < 1e-9)
    tol = 2.0 * w.throat
    lines += ["*SURFACE, NAME=W1AS, TYPE=NODE", "W1A,", "*SURFACE, NAME=W1AM, TYPE=ELEMENT"] + [f"{e}, S2" for e in near]
    lines += [f"*TIE, NAME=TW1A, POSITION TOLERANCE={tol:.4g}, ADJUST=NO", "W1AS, W1AM"]
    lines += ["*SURFACE, NAME=W1BS, TYPE=NODE", "W1B,", "*SURFACE, NAME=W1BM, TYPE=ELEMENT"] + [f"{e}, S{f}" for e, f in edge]
    lines += [f"*TIE, NAME=TW1B, POSITION TOLERANCE={tol:.4g}, ADJUST=NO", "W1BS, W1BM"]
    clamp_near = [n for n in clamp if abs(xyz[n][0] + 150) < 1e-9]
    clamp_far = [n for n in clamp if abs(xyz[n][0] + 160) < 1e-9]
    cedge = shell_edge_faces(els, xyz, "COVER", lambda p: abs(p[0] + 150) < 1e-9)
    lines += nset("CLN", clamp_near) + ["*SURFACE, NAME=CLS, TYPE=NODE", "CLN,", "*SURFACE, NAME=CLM, TYPE=ELEMENT"]
    lines += [f"{e}, S{f}" for e, f in cedge] + ["*TIE, NAME=TCL, POSITION TOLERANCE=1.0", "CLS, CLM"]
    eqs = ["*EQUATION"]
    for (n, m, a), q in zip(gaps, q_nodes):
        for d in range(3):
            eqs += _equation([(q, d + 1, 1.0), (m, d + 1, -1.0)])
    lines += eqs
    end = np.array([n for n in main_nodes if abs(xyz[n][0] - 250) < 1e-9])
    lines += _rigid_link(xyz, end, ref, rot)
    linked = set(end.tolist())
    lines += ["*BOUNDARY"] + [f"{n}, 3, 3" for n in main_nodes if n not in linked] + [f"{n}, 1, 3" for n in clamp_far]
    # the end link is a line of nodes at z = 5: rotations about x and y have no stiffness; u_z of the end = ref u_z
    lines += [f"{rot}, 1, 2", f"{ref}, 3, 3"]
    comb = joint.combinations[an.combination]
    fx = comb.actions[0].force[0] * an.max_multiplier
    dt = 1.0 / increments
    out = ["*NODE PRINT, NSET=W1A", "RF", "*NODE PRINT, NSET=W1B", "RF", "*NODE PRINT, NSET=GQ", "RF",
           "*NODE PRINT, NSET=REF", "U", "*EL PRINT, ELSET=W1", "PEEQ", "*EL PRINT, ELSET=MAIN", "PEEQ",
           "*EL PRINT, ELSET=COVER", "PEEQ"]
    lines += ["*STEP, INC=100000", "*CONTROLS, PARAMETERS=TIME INCREMENTATION", "12, 24, 9, 40, 10, 4, 12, 10",
              "*STATIC", f"{dt:.6g}, 1., {dt * 1e-4:.6g}, {dt:.6g}", "*CLOAD", f"{ref}, 1, {fx:.9g}"] + out + ["*END STEP"]
    info = SimpleNamespace(weld=w, leg_a=np.asarray(leg_a), leg_b=np.asarray(leg_b), area=area, segments=segments,
                           xyz=xyz, els=els, n_shell=n_shell, gaps=len(gaps), fx=fx)
    return lines, info


def states_from(dat, info, joint):
    w = info.weld
    e_l, e_b, e_n = w.throat_axes()
    fe = SimpleNamespace(coords=info.xyz)
    wm = SimpleNamespace(weld=w, segments=info.segments)
    ls = w.length / info.segments
    out = []
    data = parse_dat(dat)
    for t, d in data.items():
        if ("forces", "W1A") not in d:
            continue
        ra, rb = d[("forces", "W1A")], d[("forces", "W1B")]
        seg = _segment_forces(fe, wm, ra[:, 0].astype(int), ra[:, 1:4])
        segments = []
        for k, f in enumerate(seg):
            sp, tp, tl = f @ e_n / (info.area * ls), f @ e_b / (info.area * ls), f @ e_l / (info.area * ls)
            segments.append({"index": k, "force": f.tolist(), "sigma_perp": float(sp), "tau_perp": float(tp),
                             "tau_par": float(tl), "sigma_eq": float(np.sqrt(sp ** 2 + 3 * (tp ** 2 + tl ** 2)))})
        pw = d[("equivalent plastic strain", "W1")]
        cen = np.array([info.xyz[info.els.rows[int(e) - 1][2]].mean(axis=0) for e in pw[:, 0]])
        seg_of = np.floor(((cen - w.start) @ w.axis) / ls).astype(int).clip(0, info.segments - 1)
        peak = np.zeros(info.segments)
        np.maximum.at(peak, seg_of, pw[:, 2])
        for s, p in zip(segments, peak):
            s["plastic_strain"] = float(p)
        plates = []
        for pid, elset in (("main", "MAIN"), ("cover", "COVER")):
            pe = d[("equivalent plastic strain", elset)]
            plates.append({"id": pid, "max_plastic_strain": {"value": float(np.nanmax(pe[:, 2])), "location": None}})
        st = {"time": t, "multiplier": t * joint.analysis.max_multiplier, "plates": plates, "bolts": [],
              "welds": [{"id": w.id, "segments": segments, "force": ra[:, 1:4].sum(axis=0).tolist()}],
              "weld_balance": float(np.linalg.norm(ra[:, 1:4].sum(axis=0) + rb[:, 1:4].sum(axis=0))),
              "contact_normal": float(d[("forces", "GQ")][:, 3].sum()),
              "applied": t * info.fx}
        attach_checks(st, joint)
        out.append(st)
    return out


def solid_reference(case: dict) -> dict:
    out = RUNS / "lap" / "solid"
    doc = analyze(case, out)
    (out / "result.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solid", action="store_true")
    args = ap.parse_args()
    case = json.loads(CASE.read_text(encoding="utf-8"))
    joint = parse_joint(case)
    unit = case["combinations"][0]["loads"][0]["F"][0] * case["benchmark"]["symmetry_factor"] / 1000  # kN per multiplier
    lines, info = build(joint, joint.analysis.increments)
    run = run_deck("lap", "T100_shell", lines)
    states = states_from(run.dat, info, joint)
    cross = crossings(states)
    hits = {k: m for k, m in cross.items() if m is not None}
    first = min(hits, key=hits.get) if hits else None
    res = {"finished": run.finished, "message": run.message, "seconds": round(run.seconds, 1), "timed_out": run.timed_out,
           "shell_nodes": info.n_shell, "deck_nodes": len(info.xyz) - 1, "contact_gaps": info.gaps,
           "first_limit": first, "first_limit_kN": hits[first] * unit if first else None,
           "by_criterion_kN": {k: (m * unit if m is not None else None) for k, m in cross.items()},
           "last_multiplier": states[-1]["multiplier"] if states else None, "log": run.log_tail[-400:]}
    import re
    m = re.search(r"number of equations\s+(\d+)", run.inp.with_suffix(".log").read_text(errors="replace"))
    res["equations"] = int(m.group(1)) if m else None
    if states:
        k = next((i for i, st in enumerate(states) if first and st["utilization_by_criterion"][first] >= 1.0), len(states) - 1)
        st = states[k]
        res["state_at_first_limit_increment"] = {
            "multiplier": st["multiplier"], "applied_N": st["applied"], "weld_force_N": st["welds"][0]["force"],
            "weld_balance_N": st["weld_balance"], "contact_normal_N": st["contact_normal"],
            "segments": [{"index": s["index"], "Fx_N": round(s["force"][0], 1), "Fz_N": round(s["force"][2], 1),
                          "sigma_perp": round(s["sigma_perp"], 1), "tau_perp": round(s["tau_perp"], 1),
                          "tau_par": round(s["tau_par"], 1), "sigma_eq": round(s["sigma_eq"], 1),
                          "plastic_strain": round(s["plastic_strain"], 4)} for s in st["welds"][0]["segments"]]}
    if args.solid:
        doc = solid_reference(case)
        lim = doc.get("limit", {})
        res["solid"] = {"first_limit_kN": lim.get("multiplier") and lim["multiplier"] * unit,
                        "by_criterion_kN": {k: (v * unit if v is not None else None) for k, v in lim.get("by_criterion", {}).items()},
                        "nodes": doc["solver"]["mesh"]["nodes"], "seconds": doc["solver"]["seconds"],
                        "segments_at_limit": [{"index": s["index"], "Fx_N": round(s["force"][0], 1), "sigma_eq": round(s["sigma_eq"], 1)}
                                              for s in doc["welds"][0]["segments"]]}
        m = re.search(r"number of equations\s+(\d+)", (RUNS / "lap" / "solid" / "model.log").read_text(errors="replace"))
        res["solid"]["equations"] = int(m.group(1)) if m else None
    save(RUNS / "lap" / "summary.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "state_at_first_limit_increment"}, ensure_ascii=False, indent=1, default=float))
    if "state_at_first_limit_increment" in res:
        s = res["state_at_first_limit_increment"]
        print("at", s["multiplier"], "applied", s["applied_N"], "weld force", s["weld_force_N"], "balance", s["weld_balance_N"],
              "contact N", s["contact_normal_N"])
        for row in s["segments"]:
            print(row)


if __name__ == "__main__":
    main()
