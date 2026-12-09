"""Fillet welds in a lap joint, series P (parallel welds), on OpenSees: shells with layered plasticity, weld stations.

Run: .tools/opensees-env/Scripts/python.exe prototypes/opensees/lap_p.py [--cases P100 P200 P300] [--json out.json]

Model (the scheme of examples/lap_joint/cases.py with SCHEME_SHELL, half of the symmetric double lap):
- plates: ShellMITC4 (4 nodes, 6 dof per node) with section PlateFiber, 5 Lobatto points through the thickness, J2
  plasticity (fy 235 MPa, hardening E/1000). Main half plate 10 mm at z = 5 with uz, rx, ry fixed (symmetry plane of
  the 20 mm plate), cover 20 mm at z = 20, clamped at its far end;
- weld: a station at every node along the weld line, a zeroLengthSection with one J2 fiber that carries the normal
  stress and the two shear stresses of the throat section, sigma^2 + 3 tau^2 = fy^2 with fy = 360 MPa and hardening
  10 MPa; fiber area = throat x tributary length, strain = relative displacement / throat. Its two nodes sit at the
  middle of the throat and follow the cover edge node and the main plate node through rigidLink beam;
- load: the main plate end moves as a rigid edge (equalDOF ux), displacement control; the resistance is the joint
  force (two halves) at which the equivalent plastic strain of the most strained station reaches 5 %.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import openseespy.opensees as ops

E, NU = 210000.0, 0.3
K, G = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
FY_PLATE, H_PLATE = 235.0, 210.0
FY_WELD, H_WELD = 360.0, 10.0
STRAIN_LIMIT = 0.05
PENALTY = 1e12  # N/mm and N mm/rad on the constraints; plate stiffness per node is of the order of 1e7
COVER_WIDTH, MAIN_MARGIN, COVER_FREE, MAIN_FREE = 500.0, 100.0, 150.0, 200.0
IDEA = {"P100": 234.0, "P200": 480.0, "P300": 738.0}
CASES = {"P100": (100.0, 3.0, 20.0), "P200": (200.0, 3.0, 20.0), "P300": (300.0, 3.0, 20.0),
         "P200a4": (200.0, 4.0, 20.0), "P200a6": (200.0, 6.0, 20.0), "P200t10": (200.0, 3.0, 10.0)}


def lines(points, fine, coarse, dense):
    """Grid lines through the given points: spacing fine inside the dense intervals, at most coarse elsewhere."""
    out = [points[0]]
    for a, b in zip(points, points[1:]):
        h = fine if any(lo - 1e-9 <= a and b <= hi + 1e-9 for lo, hi in dense) else coarse
        n = max(1, math.ceil((b - a) / h - 1e-9))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)


class Grid:
    """A rectangular plate at height z, meshed on a tensor grid."""

    def __init__(self, xs, ys, z, section, first_node, first_element):
        self.xs, self.ys = xs, ys
        self.tag = first_node + np.arange(len(xs) * len(ys)).reshape(len(xs), len(ys))
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                ops.node(int(self.tag[i, j]), float(x), float(y), z)
        e = first_element
        self.elements = []
        for i in range(len(xs) - 1):
            for j in range(len(ys) - 1):
                ops.element("ShellMITC4", e, *map(int, (self.tag[i, j], self.tag[i + 1, j], self.tag[i + 1, j + 1],
                                                         self.tag[i, j + 1])), section)
                self.elements.append(e)
                e += 1
        self.next_node, self.next_element = int(self.tag.max()) + 1, e

    def at(self, x, y):
        return int(self.tag[int(np.argmin(np.abs(self.xs - x))), int(np.argmin(np.abs(self.ys - y)))])


def build(length, throat, thickness, fine=10.0, coarse=30.0):
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    half_c, half_m, zm = COVER_WIDTH / 2, COVER_WIDTH / 2 + MAIN_MARGIN, thickness / 2
    ops.nDMaterial("J2Plasticity", 1, K, G, FY_PLATE, FY_PLATE, 0.0, H_PLATE)
    ops.section("PlateFiber", 1, 1, zm)
    ops.section("PlateFiber", 2, 1, thickness)
    near = [(-half_c - 3 * fine, -half_c + 3 * fine), (half_c - 3 * fine, half_c + 3 * fine)]
    ys_main = lines([-half_m, -half_c - 3 * fine, -half_c, -half_c + 3 * fine, half_c - 3 * fine, half_c,
                     half_c + 3 * fine, half_m], fine, coarse, near)
    ys_cover = lines([-half_c, -half_c + 3 * fine, half_c - 3 * fine, half_c], fine, coarse, near)
    main = Grid(lines([0.0, length, length + MAIN_FREE], fine, coarse, [(0.0, length)]), ys_main, zm / 2, 1, 1, 1)
    cover = Grid(lines([-COVER_FREE, 0.0, length], fine, coarse, [(0.0, length)]), ys_cover, zm + thickness / 2, 2,
                 main.next_node, main.next_element)
    for t in main.tag.ravel():
        ops.fix(int(t), 0, 0, 1, 1, 1, 0)
    for t in cover.tag[0]:
        ops.fix(int(t), 1, 1, 1, 1, 1, 1)
    master = int(main.tag[-1, len(ys_main) // 2])
    for t in main.tag[-1]:
        if int(t) != master:
            ops.equalDOF(master, int(t), 1)

    # weld stations: local x = normal of the throat plane, local y = across the throat, local z = along the weld
    node, element = cover.next_node, cover.next_element
    stations = []
    xs = main.xs[main.xs <= length + 1e-9]
    trib = np.gradient(xs)
    trib[[0, -1]] /= 2
    off = throat / (2 * math.sqrt(2))
    for side in (1.0, -1.0):
        ops.nDMaterial("J2BeamFiber", 10 + int(side), E / throat, NU, FY_WELD, H_WELD / throat, 0.0)
        for k, x in enumerate(xs):
            sec = 100 + len(stations)
            ops.section("NDFiber", sec)
            ops.fiber(0.0, 0.0, float(throat * trib[k]), 10 + int(side))
            p = (float(x), side * (half_c + off), zm + off)
            ops.node(node, *p)
            ops.node(node + 1, *p)
            ops.rigidLink("beam", cover.at(x, side * half_c), node)
            ops.rigidLink("beam", main.at(x, side * half_c), node + 1)
            n = (0.0, -side / math.sqrt(2), 1 / math.sqrt(2))
            t = (0.0, side / math.sqrt(2), 1 / math.sqrt(2))
            ops.element("zeroLengthSection", element, node + 1, node, sec, "-orient", *n, *t)
            stations.append({"element": element, "weld": "parallel_1" if side > 0 else "parallel_2", "x": float(x),
                             "area": float(throat * trib[k]), "axes": (n, t)})
            node, element = node + 2, element + 1
    return {"master": master, "stations": stations, "plates": [(main.elements, zm), (cover.elements, thickness)],
            "nodes": node - 1, "throat": throat, "thickness": thickness}


def station_state(m):
    """Per station: traction (normal, across, along) in MPa and the plastic part of the relative displacement."""
    a = m["throat"]
    out = []
    for s in m["stations"]:
        f = np.array(ops.eleResponse(s["element"], "force")[6:9])
        n, t = (np.array(v) for v in s["axes"])
        sig = np.array([f @ n, f @ t, f @ np.cross(n, t)]) / s["area"]
        d = np.array(ops.eleResponse(s["element"], "deformation"))[[0, 3, 4]]
        out.append((sig, d - sig * a / np.array([E, G, G])))
    return out


def run(case, step=0.01, coarse=5.0, max_steps=600):
    """step: displacement step of the loaded end near the limit, mm; coarse: how many times larger the step is while
    the largest weld plastic strain is below a fifth of the limit."""
    length, throat, thickness = CASES[case]
    t0 = time.perf_counter()
    m = build(length, throat, thickness)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(m["master"], 1000.0, 0, 0, 0, 0, 0)  # load factor = force on the half joint, kN
    # Penalty, not Transformation: with rigidLink on nodes that also carry fixed dofs the Transformation handler
    # kept equilibrium but let the displacements drift from the second load step on (same model, Penalty and
    # Lagrange agree with each other and with the linear solution)
    ops.constraints("Penalty", PENALTY, PENALTY)
    ops.numberer("RCM")
    ops.system("SparseSYM")  # 0.27 s per iteration on P300 against 0.75 s with UmfPack
    ops.test("NormDispIncr", 1e-8, 40)
    ops.algorithm("Newton")
    ops.integrator("DisplacementControl", m["master"], 1, step * coarse)
    ops.analysis("Static")
    fine, iterations = False, 0
    t_build = time.perf_counter() - t0
    peeq = np.zeros(len(m["stations"]))
    prev_plastic = [np.zeros(3) for _ in m["stations"]]
    history, result = [(0.0, 0.0)], None
    for k in range(max_steps):
        if ops.analyze(1) != 0:
            result = {"status": "not_converged", "step": k, "F_kN": history[-1][0]}
            break
        iterations += ops.testIter()
        state = station_state(m)
        for i, (_, plastic) in enumerate(state):
            d = plastic - prev_plastic[i]
            peeq[i] += math.sqrt(d[0] ** 2 + (d[1] ** 2 + d[2] ** 2) / 3) / throat
            prev_plastic[i] = plastic
        force = 2 * ops.getLoadFactor(1)
        history.append((force, float(peeq.max())))
        if not fine and peeq.max() >= STRAIN_LIMIT / 5:
            fine = True
            ops.integrator("DisplacementControl", m["master"], 1, step)
        if peeq.max() >= STRAIN_LIMIT:
            (f0, e0), (f1, e1) = history[-2], history[-1]
            i = int(np.argmax(peeq))
            s = m["stations"][i]
            result = {"status": "limit_reached", "F_Rd_kN": f0 + (f1 - f0) * (STRAIN_LIMIT - e0) / (e1 - e0),
                      "bracket_kN": [f0, f1], "governing": f"{s['weld']} x = {s['x']:g}", "steps": k + 1,
                      "displacement_mm": ops.nodeDisp(m["master"], 1)}
            break
    else:
        result = {"status": "no_limit", "F_max_kN": max(h[0] for h in history), "max_weld_strain": float(peeq.max())}
    state = station_state(m)
    stations = [{"weld": s["weld"], "x": s["x"], "force_along_kN": float(abs(sig[2]) * s["area"] / 1000),
                 "tau_par_MPa": float(abs(sig[2])), "sigma_perp_MPa": float(sig[0]), "tau_perp_MPa": float(sig[1]),
                 "plastic_strain": float(peeq[i])}
                for i, (s, (sig, _)) in enumerate(zip(m["stations"], state))]
    # plates: the largest von Mises stress of the membrane forces, MPa (bending is small in this joint)
    worst = 0.0
    for elements, t in m["plates"]:
        for e in elements:
            r = np.array(ops.eleResponse(e, "stresses")).reshape(4, -1)
            vm = np.sqrt(r[:, 0] ** 2 + r[:, 1] ** 2 - r[:, 0] * r[:, 1] + 3 * r[:, 2] ** 2).max() / t
            worst = max(worst, float(vm))
    weld_sum = sum(s["force_along_kN"] for s in stations)
    return {"case": case, "length": length, "throat": throat, "thickness": thickness, **result,
            "IDEA_kN": IDEA.get(case), "CM_kN": 4 * throat * length * FY_WELD / math.sqrt(3) / 1000,
            "weld_force_sum_kN": weld_sum, "joint_force_at_end_kN": history[-1][0],
            "max_plate_membrane_stress_MPa": worst, "nodes": m["nodes"],
            "plate_elements": sum(len(e) for e, _ in m["plates"]),
            "weld_stations": len(stations), "iterations": iterations, "seconds": time.perf_counter() - t0,
            "seconds_build": t_build,
            "stations": stations}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", nargs="*", default=["P100", "P200", "P300"], choices=list(CASES))
    ap.add_argument("--step", type=float, default=0.01, help="displacement step of the loaded end, mm")
    ap.add_argument("--coarse", type=float, default=5.0, help="step multiplier before the welds yield")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    rows = []
    print("| Случай | IDEA, кН | Формула EN, кН | OpenSees, кН | Отклонение | Критический участок | Узлов | Шагов | Время, с |")
    print("|---|---|---|---|---|---|---|---|---|")
    for case in args.cases:
        r = run(case, args.step, args.coarse)
        rows.append(r)
        f = r.get("F_Rd_kN")
        dev = f"{100 * (f / r['IDEA_kN'] - 1):+.1f} %" if f and r["IDEA_kN"] else "—"
        print(f"| {case} | {r['IDEA_kN'] or '—'} | {r['CM_kN']:.0f} | {f and round(f, 1)} | {dev} | "
              f"{r.get('governing', r['status'])} | {r['nodes']} | {r.get('steps', '—')} | {r['seconds']:.1f} |", flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
