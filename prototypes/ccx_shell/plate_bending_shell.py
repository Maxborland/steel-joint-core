"""Item 1: plastic bending of a plate strip with S8R / S6 shells, plain and COMPOSITE with 1..5 layers.

Same strip as examples/plate_bending.py: t = 20, b = 40, L = 200 mm, in-plane element 10 mm, S235.
Pure moment: stiff elastic blocks TIE-d to both shell edges; the far face of the x = 0 block is held in x
(symmetry), the far face of the x = L block is linked rigidly (linear *EQUATION, as the core does) to a node pair
carrying the moment. Load control, as in examples/plate_bending.py.

Two materials:
  perfect   elastic-perfectly plastic (as examples/plate_bending.py): limit = last converged moment, exact Mp = fy b t^2/4.
  hardening bilinear, plastic slope E/1000 = 210 MPa per unit plastic strain: moment at the curvature where the
            surface plastic strain is 5 % (the CBFEM limit), against the exact uniaxial M(kappa) of the section.

Run: .venv/Scripts/python.exe prototypes/ccx_shell/plate_bending_shell.py [--solid-ref]
     --solid-ref also reruns examples/plate_bending.py into runs/proto_shell/plate_bending_ref (solid reference, ~1 min).
"""
import argparse
import subprocess
import sys

import numpy as np

from common import (REPO, RUNS, Elements, Nodes, hex_block, material, nset, parse_dat, run_deck, save, shell_edge_faces,
                    shell_grid)
from steeljoint.assemble import _rigid_link

T, B, L, FY, E, NU = 20.0, 40.0, 200.0, 235.0, 210000.0, 0.3
H = E / 1000
MP = FY * B * T ** 2 / 4
EPS_LIMIT = 0.05
CASES = [("S8R", 0)] + [("S8R", n) for n in range(1, 6)] + [("S6", 0)] + [("S6", n) for n in range(1, 6)]


def m_exact(kappa: float, h: float) -> float:
    """Moment of the strip section at curvature kappa, uniaxial bilinear stress-strain (plastic slope h per unit
    plastic strain, i.e. tangent E h/(E + h)), integrated numerically through the thickness."""
    z = np.linspace(-T / 2, T / 2, 4001)
    eps = kappa * z
    ey = FY / E
    et = E * h / (E + h)
    sig = np.where(np.abs(eps) <= ey, E * eps, np.sign(eps) * (FY + et * (np.abs(eps) - ey)))
    return B * np.trapezoid(sig * z, z)


def kappa_at_surface_plastic(eps_p: float, h: float) -> float:
    sig = FY + h * eps_p
    return (sig / E + eps_p) / (T / 2)


def deck(kind: str, layers: int, hardening: float, scale: float, increments: int):
    """Shell strip with two stiff elastic end blocks (E x 100) TIE-d to its edge faces. Rotational shell loads and
    rotational SPCs are not used: ccx turns them into mean-rotation MPCs, which failed in plasticity
    ('*ERROR in umpc_mean_rot', runs/proto_shell/plate_bending/meanrot_attempt/*.log)."""
    nodes, els = Nodes(), Elements()
    g = shell_grid(nodes, els, "PL", [0, 0, 0], [1, 0, 0], [0, 1, 0], np.arange(0, L + 1, 10.0), np.arange(0, B + 1, 10.0), kind)
    sym_blk = hex_block(nodes, els, "BS", [-10, 0, -T / 2], [0, B, T / 2], (1, 4, 1), "bs")
    end_blk = hex_block(nodes, els, "BE", [L, 0, -T / 2], [L + 10, B, T / 2], (1, 4, 1), "be")
    ref = nodes.add([L, B / 2, 0], merge=False)
    rot = nodes.add([L, B / 2, 0], merge=False)
    xyz = nodes.coords()
    line = sorted([n for n in g.values() if abs(xyz[n][1] - B / 2) < 1e-9], key=lambda n: xyz[n][0])
    sym_near = [n for n in sym_blk if abs(xyz[n][0]) < 1e-9]
    sym_far = [n for n in sym_blk if abs(xyz[n][0] + 10) < 1e-9]
    end_near = [n for n in end_blk if abs(xyz[n][0] - L) < 1e-9]
    end_far = np.array([n for n in end_blk if abs(xyz[n][0] - L - 10) < 1e-9])
    lines = nodes.cards() + els.cards() + material("S235", E, NU, FY, hardening) + material("RIGID", 100 * E, 0.0, None)
    if layers == 0:
        lines += ["*SHELL SECTION, ELSET=PL, MATERIAL=S235", f"{T}"]
    else:
        lines += ["*SHELL SECTION, ELSET=PL, COMPOSITE"] + [f"{T / layers:.9g}, , S235"] * layers
    lines += ["*SOLID SECTION, ELSET=BS, MATERIAL=RIGID", "*SOLID SECTION, ELSET=BE, MATERIAL=RIGID"]
    lines += nset("LINE", line) + nset("SYMN", sym_near) + nset("ENDN", end_near)
    for name, x0 in (("SYM", 0.0), ("END", L)):
        faces = shell_edge_faces(els, xyz, "PL", lambda p, x0=x0: abs(p[0] - x0) < 1e-9)
        lines += [f"*SURFACE, NAME={name}S, TYPE=NODE", f"{name}N,", f"*SURFACE, NAME={name}M, TYPE=ELEMENT"]
        lines += [f"{e}, S{f}" for e, f in faces] + [f"*TIE, NAME=T{name}, POSITION TOLERANCE=0.5", f"{name}S, {name}M"]
    lines += _rigid_link(xyz, end_far, ref, rot)
    pin_a = next(n for n in sym_far if abs(xyz[n][1]) < 1e-9 and abs(xyz[n][2]) < 1e-9)
    pin_b = next(n for n in sym_far if abs(xyz[n][1] - B) < 1e-9 and abs(xyz[n][2]) < 1e-9)
    lines += ["*BOUNDARY"] + [f"{n}, 1, 1" for n in sym_far] + [f"{pin_a}, 2, 3", f"{pin_b}, 3, 3"]
    dt = 1.0 / increments
    lines += ["*STEP, INC=1000", "*STATIC", f"{dt:.6g}, 1., {dt * 1e-4:.6g}, {dt:.6g}", "*CLOAD", f"{rot}, 2, {MP * scale:.9g}"]
    lines += ["*NODE PRINT, NSET=LINE", "U", "*EL PRINT, ELSET=PL", "PEEQ", "*END STEP"]
    return lines, line, xyz, nodes, els


def curvature(u: np.ndarray, xyz: np.ndarray) -> float:
    ids = u[:, 0].astype(int)
    x = xyz[ids][:, 0]
    w = u[:, 3]
    # uz = w0 + w1 x + kappa x^2 / 2 for uniform curvature
    a = np.column_stack([np.ones_like(x), x, x ** 2 / 2])
    return float(abs(np.linalg.lstsq(a, w, rcond=None)[0][2]))


def run_case(kind: str, layers: int, material_kind: str) -> dict:
    hardening = 0.0 if material_kind == "perfect" else H
    scale, increments = (1.2, 24) if material_kind == "perfect" else (1.06, 106)
    lines, line, xyz, nodes, els = deck(kind, layers, hardening, scale, increments)
    name = f"{material_kind}_{kind}_{'plain' if layers == 0 else f'L{layers}'}"
    run = run_deck("plate_bending", name, lines)
    res = {"element": kind, "composite_layers": layers, "material": material_kind,
           "integration_points_through_thickness": None, "shell_nodes": len({n for e in els.of("PL") for n in els.rows[e - 1][2]}),
           "elements": len(els.of("PL")), "finished": run.finished, "seconds": round(run.seconds, 2),
           "message": run.message, "timed_out": run.timed_out}
    data = parse_dat(run.dat)
    if not data:
        res["error"] = run.log_tail[-400:]
        return res
    times = sorted(data)
    rows = []
    for t in times:
        d = data[t]
        if ("displacements", "LINE") not in d:
            continue
        pe = d.get(("equivalent plastic strain", "PL"))
        rows.append((t, curvature(d[("displacements", "LINE")], xyz), float(np.nanmax(pe[:, 2])) if pe is not None else 0.0))
    pe_last = data[times[-1]].get(("equivalent plastic strain", "PL"))
    if pe_last is not None:
        per_elem = np.bincount(pe_last[:, 0].astype(int))
        res["integration_points_through_thickness"] = int(per_elem.max() // (4 if kind == "S8R" else 3))
    t_last, k_last, pe_max = rows[-1]
    res["last_time"] = t_last
    if material_kind == "perfect":
        m = t_last * scale
        res.update({"M_FE_over_Mp": m, "error_percent": 100 * (m - 1), "peeq_at_stop": pe_max})
    else:
        k5 = kappa_at_surface_plastic(EPS_LIMIT, H)
        ks = np.array([r[1] for r in rows])
        ms = np.array([r[0] * scale * MP for r in rows])
        res["kappa_at_5pct_surface"] = k5
        if ks.max() >= k5:
            m5 = float(np.interp(k5, ks, ms))
            ex = m_exact(k5, H)
            res.update({"M_FE_at_5pct": m5, "M_exact_at_5pct": ex, "error_percent": 100 * (m5 / ex - 1),
                        "M_exact_over_Mp": ex / MP})
        else:
            res["error"] = f"кривизна {ks.max():.4g} не дошла до {k5:.4g}"
        # elastic check: initial stiffness against E I (plate strip, uniaxial)
        t1, k1, _ = rows[0]
        res["elastic_kappa_ratio"] = k1 / (t1 * scale * MP / (E * B * T ** 3 / 12))
    return res


def solid_reference():
    out = RUNS / "plate_bending_ref"
    cmd = [str(REPO / ".venv" / "Scripts" / "python.exe"), str(REPO / "examples" / "plate_bending.py"), "--out", str(out)]
    env = dict(**__import__("os").environ, PYTHONPATH=str(REPO / "src"), PYTHONIOENCODING="utf-8")
    subprocess.run(cmd, cwd=REPO, env=env, check=True, timeout=900)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solid-ref", action="store_true")
    ap.add_argument("--only", help="run one case, e.g. perfect:S8R:2 (layers 0 = plain)")
    args = ap.parse_args()
    if args.solid_ref:
        solid_reference()
    if args.only:
        mk, k, n = args.only.split(":")
        print(run_case(k, int(n), mk))
        return
    rows = [run_case(k, n, mk) for mk in ("perfect", "hardening") for k, n in CASES]
    save(RUNS / "plate_bending" / "summary.json", rows)
    print(f"strip t={T:g} b={B:g} L={L:g}, in-plane 10 mm, Mp = {MP / 1e6:.3f} kN*m")
    print("material | element | layers | IP through t | elements | nodes | result | error, % | s | status")
    for r in rows:
        val = r.get("M_FE_over_Mp", r.get("M_FE_at_5pct", float("nan")) / MP if "M_FE_at_5pct" in r else float("nan"))
        print(f"{r['material']} | {r['element']} | {r['composite_layers'] or 'plain'} | {r['integration_points_through_thickness']} | "
              f"{r['elements']} | {r['shell_nodes']} | {val:.4f} | {r.get('error_percent', float('nan')):+.2f} | {r['seconds']} | "
              f"{'ok' if r['finished'] else r['message']} {r.get('error', '')}")
    if args.solid_ref:
        ref = __import__("json").loads((RUNS / "plate_bending_ref" / "summary.json").read_text(encoding="utf-8"))
        for r in ref:
            print(f"solid {r['element']} {r['layers']} layers: {r['error_percent']:+.2f} %, {r['seconds']} s, {r['elements']} el")


if __name__ == "__main__":
    main()
