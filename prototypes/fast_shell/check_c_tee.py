"""Check C: tee of two plates meeting at a right angle (prototypes/ccx_shell/tee_knot.py, same geometry, mesh,
supports and load control). Flange 150 x 12, web 8, S235 elastic-perfectly plastic. The plates share the nodes of
the junction line (6 dofs each, no knot needed).

  beam     T cantilever L 300, web 200 below the flange; clamped at x = 0, tip load -z through a rigid end.
  tstub    flange on rollers (u_z = 0) along y = +-60, length 100, web 100 x 8 pulled -z at its free edge.
  lateral  same tee, web edge pushed +y (extra case, also in the ccx prototype).
Limit = load when the deflection reaches 50 x the elastic deflection at the reference load (see cap(); ccx's
last converged load is within 0.4 % of that on its flat plateau), stiffness = load / displacement of the first
increment. Reference: the C3D20R solid runs of the ccx prototype (runs/proto_shell/tee), plus the same solid with
refined meshes (ccx_tee_solid_refine.py, runs/proto_fast/ccx_tee). Variant web_zone: rigid offset of the web width.

Run: .venv/Scripts/python.exe prototypes/fast_shell/check_c_tee.py
"""
from __future__ import annotations

import json
import time

import numpy as np

from fastcommon import REPO, RUNS, Model, ShellSet, System, grid, plate_law, run_step, save
from model import NewtonError

E, NU, FY = 210000.0, 0.3, 235.0
BF, TF, TW = 150.0, 12.0, 8.0
Y_SHELL = np.array([-75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75], float)
CASES = {"beam": {"L": 300.0, "hw": 200.0, "dx": 20.0, "nw": 10, "scale": 1.3, "increments": 26, "p_ref": 133741.11111111112},
         "tstub": {"L": 100.0, "hw": 100.0, "dx": 20.0, "nw": 5, "scale": 2.0, "increments": 40, "p_ref": 30214.285714285714},
         "lateral": {"L": 100.0, "hw": 100.0, "dx": 20.0, "nw": 5, "scale": 2.0, "increments": 40, "p_ref": 3760.0}}


def build(case: str, density: int = 1, zone: bool = False):
    """zone: flange nodes within the web thickness (|y| <= TW/2) follow the junction node rigidly (a rigid offset
    of the web width, so the flange hinges form at the web faces as in the solid)."""
    c = CASES[case]
    L, hw = c["L"], c["hw"]
    xs = np.linspace(0, L, int(round(L / c["dx"])) * density + 1)
    yf = np.interp(np.linspace(0, len(Y_SHELL) - 1, (len(Y_SHELL) - 1) * density + 1), np.arange(len(Y_SHELL)), Y_SHELL)
    if zone:
        yf = np.unique(np.concatenate([yf, [-TW / 2, TW / 2]]))
    m = Model()
    share = {}
    law = plate_law(E, NU, FY, 0.0)
    fid, fconn = grid(m, [0, 0, 0], [1, 0, 0], [0, 1, 0], xs, yf, share)
    wid, wconn = grid(m, [0, 0, -(hw + TF / 2)], [1, 0, 0], [0, 0, 1], xs, np.linspace(0, hw + TF / 2, c["nw"] * density + 1), share)
    m.shells += [ShellSet(fconn, m.coords, [0, 0, 1], TF, law, NU), ShellSet(wconn, m.coords, [0, -1, 0], TW, law, NU)]
    X = m.coords
    zone_nodes = set()
    if zone:
        j0 = int(np.argmin(np.abs(yf)))
        for j in np.flatnonzero((np.abs(yf) <= TW / 2 + 1e-9) & (np.abs(yf) > 1e-9)):
            for i in range(len(xs)):
                m.rigid([fid[j, i]], fid[j0, i])
                zone_nodes.add(int(fid[j, i]))
    if case == "beam":
        for n in np.flatnonzero(np.abs(X[:, 0]) < 1e-9):
            if n not in zone_nodes:
                m.fixed |= {6 * n + d for d in range(6)}
        ref = m.add_nodes([L, 0, 0])[0]
        m.rigid([n for n in np.flatnonzero(np.abs(X[:, 0] - L) < 1e-9) if n not in zone_nodes], ref)
        dof = 6 * ref + 2
        sign = -1.0
    else:
        sup = fid[np.abs(np.abs(yf) - 60) < 1e-9].ravel()
        m.fixed |= {6 * n + 2 for n in sup}
        m.fixed |= {6 * n for n in sup if abs(X[n, 0]) < 1e-9}
        if case == "lateral":
            m.fixed |= {6 * n + 1 for n in sup}
        ref = m.add_nodes([L / 2, 0, -(hw + TF / 2)])[0]
        m.rigid(wid[0], ref, rotations=False)  # as the ccx prototype: translations only, edge free to turn
        m.fixed.add(6 * ref + 3)
        if case == "tstub":
            m.fixed.add(6 * ref + 1)
        dof = 6 * ref + (1 if case == "lateral" else 2)
        sign = 1.0 if case == "lateral" else -1.0
    return m, dof, sign


def cap(case: str) -> float:
    """Deflection at which the load counts as the plastic limit: 50 x the elastic deflection at the reference load
    (beam 36 mm, tstub 17 mm, lateral 76 mm). The ccx solid curves are flat there (within 0.4 % of their last load)."""
    return 50 * CASES[case]["p_ref"] / ELASTIC_SOLID[case]


ELASTIC_SOLID = {"beam": 188061.48, "tstub": 86808.54, "lateral": 2462.81}  # N/mm, runs/proto_shell/tee/summary.json


def at_cap(curve, d_cap):
    """Load where the monotone deflection history first reaches d_cap (linear interpolation); None if it never does."""
    for (p0, d0), (p1, d1) in zip(curve[:-1], curve[1:]):
        if d1 >= d_cap:
            return p0 + (p1 - p0) * (d_cap - d0) / (d1 - d0)
    return None


def ccx_curve(dat, case: str) -> list:
    import sys
    sys.path.insert(0, str(REPO / "prototypes" / "ccx_shell"))
    from common import parse_dat
    c = CASES[case]
    P = c["p_ref"] * c["scale"]
    d = parse_dat(dat)
    k = 2 if case == "lateral" else 3
    return [(t * P, abs(float(d[t][("displacements", "REF")][0][k]))) for t in sorted(d)]


def run(case: str, density: int = 1, zone: bool = False) -> dict:
    c = CASES[case]
    t0 = time.perf_counter()
    m, dof, sign = build(case, density, zone)
    sysm = System(m)
    P = c["p_ref"] * c["scale"]
    f = np.zeros(m.n_full)
    f[dof] = sign * P
    hist = []
    d_cap = cap(case)

    def done(lam, uu):
        hist.append((lam * P, sign * uu[dof]))
        return hist[-1][1] >= d_cap

    stop = "deflection cap reached"
    try:
        run_step(m, sysm, np.zeros(m.n_full), f, 0.0, 1.0, 1.0 / c["increments"], dt_min=1e-4, on_converged=done)
    except NewtonError:
        stop = "Newton stopped before the cap"
    sysm.release()
    sec = time.perf_counter() - t0
    return {"case": case, "density": density, "web_zone": zone, "limit_N": at_cap(hist, d_cap) or hist[-1][0], "stop": stop,
            "deflection_cap_mm": d_cap, "stiffness_N_per_mm": hist[0][0] / hist[0][1],
            "equations": sysm.n_red, "nodes": len(m.xyz), "elements": sum(len(s.conn) for s in m.shells),
            "increments": len(hist), "seconds": round(sec, 2), "timer": {k: round(v, 3) for k, v in m.timer.t.items()}}


def main():
    ref = {(r["case"], r["model"]): r for r in json.loads((REPO / "runs" / "proto_shell" / "tee" / "summary.json").read_text(encoding="utf-8"))}
    ccx = {}
    for case in CASES:
        for kind in ("solid", "shell"):
            ccx[(case, kind)] = at_cap(ccx_curve(REPO / "runs" / "proto_shell" / "tee" / f"{case}_{kind}.dat", case), cap(case))
        for tag in ("L1x1", "L2x0"):
            dat = RUNS / "ccx_tee" / (tag if tag != "L1x1" else "") / "tee" / f"{case}_solid.dat"
            if dat.exists():
                curve = ccx_curve(dat, case)
                ccx[(case, f"solid_{tag}")] = {"at_cap": at_cap(curve, cap(case)), "last": curve[-1][0]}
    rows = []
    for case in CASES:
        for density, zone in ((1, False), (2, False), (1, True), (2, True)):
            r = run(case, density, zone)
            s = ref[(case, "solid")]
            r["ccx_solid_last_converged_N"] = s["limit_load_N"]
            r["ccx_solid_at_cap_N"] = ccx[(case, "solid")]
            r["ccx_shell_at_cap_N"] = ccx[(case, "shell")]
            r["ccx_solid_refined"] = {k[1]: v for k, v in ccx.items() if k[0] == case and k[1].startswith("solid_")}
            r["ccx_solid_stiffness"] = s["elastic_stiffness_N_per_mm"]
            r["limit_vs_solid_percent"] = 100 * (r["limit_N"] / s["limit_load_N"] - 1)
            r["stiffness_vs_solid_percent"] = 100 * (r["stiffness_N_per_mm"] / s["elastic_stiffness_N_per_mm"] - 1)
            r["ccx_seconds_shell_solid"] = [ref[(case, "shell")]["seconds"], s["seconds"]]
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    save(RUNS / "check_c" / "summary.json", rows)


if __name__ == "__main__":
    main()
