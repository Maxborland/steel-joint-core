"""Mesh check of the C3D20R solid reference of check C (tstub): the solid of prototypes/ccx_shell/tee_knot.py
rebuilt with every station interval halved (x, y, layers through each plate, web height), run by the same
tee_knot.run (load control, last converged load = limit). Output goes to runs/proto_fast/ccx_tee, not to the
reference folder.

Run (ccx on PATH): .venv/Scripts/python.exe prototypes/fast_shell/ccx_tee_solid_refine.py [tstub|lateral|beam]
"""
from __future__ import annotations

import sys

import numpy as np

from fastcommon import REPO, RUNS, save

sys.path.insert(0, str(REPO / "prototypes" / "ccx_shell"))
import common as ccx_common  # noqa: E402
import tee_knot as tk  # noqa: E402
from common import Elements, Nodes, hex_grid, material  # noqa: E402
from steeljoint.assemble import _rigid_link  # noqa: E402


def halve(st):
    st = np.asarray(st, float)
    return np.sort(np.concatenate([st, 0.5 * (st[:-1] + st[1:])]))


def refine(st, level):
    for _ in range(level):
        st = halve(st)
    return np.asarray(st, float)


def solid_refined(case: str, level: int = 1, x_level: int = 1):
    """level: halvings of the y and z stations (flange width, layers, web height); x_level: halvings along x."""
    c = tk.CASES[case]
    L, hw = c["L"], c["hw"]
    xs = refine(np.arange(0, L + 1e-9, c["dx"]), x_level)
    nodes, els = Nodes(), Elements()
    tf, tw = tk.TF, tk.TW
    hex_grid(nodes, els, "FL", xs, refine(tk.Y_SOLID, level), refine([-tf / 2, 0, tf / 2], level), group="s")
    hex_grid(nodes, els, "WB", xs, refine([-tw / 2, 0, tw / 2], level), refine(np.linspace(-(hw + tf / 2), -tf / 2, c["nw"] + 1), level), group="s")
    ref = nodes.add([L if case == "beam" else L / 2, 0, 0 if case == "beam" else -(hw + tf / 2)], merge=False)
    rot = nodes.add(nodes.xyz[ref], merge=False)
    xyz = nodes.coords()
    allids = np.arange(1, len(xyz) - 2)
    lines = nodes.cards() + els.cards() + material("S235", tk.E, tk.NU, tk.FY)
    lines += ["*SOLID SECTION, ELSET=FL, MATERIAL=S235", "*SOLID SECTION, ELSET=WB, MATERIAL=S235"]
    bc = ["*BOUNDARY"]
    if case == "beam":
        bc += [f"{n}, 1, 3" for n in allids if abs(xyz[n][0]) < 1e-9]
        lines += _rigid_link(xyz, np.array([n for n in allids if abs(xyz[n][0] - L) < 1e-9]), ref, rot)
    else:
        sup = [n for n in allids if abs(abs(xyz[n][1]) - 60) < 1e-9 and abs(xyz[n][2] + tf / 2) < 1e-9]
        bc += [f"{n}, 3, 3" for n in sup] + [f"{n}, 1, 1" for n in sup if abs(xyz[n][0]) < 1e-9]
        if case == "lateral":
            bc += [f"{n}, 2, 2" for n in allids if abs(abs(xyz[n][1]) - 60) < 1e-9 and abs(xyz[n][2]) < 1e-9]
        lines += _rigid_link(xyz, np.array([n for n in allids if abs(xyz[n][2] + hw + tf / 2) < 1e-9]), ref, rot)
        bc += [f"{ref}, 2, 2"] if case == "tstub" else []
    return lines + bc, ref, xyz, els, len(xyz) - 3


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else "tstub"
    level = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    x_level = int(sys.argv[3]) if len(sys.argv) > 3 else level
    ccx_common.RUNS = RUNS / "ccx_tee" / f"L{level}x{x_level}"
    tk.solid_model = lambda cs: solid_refined(cs, level, x_level)
    p_ref = {"beam": tk.analytic("beam")["P_from_Mp"], "tstub": tk.analytic("tstub")["hinge_at_web_face_m56"],
             "lateral": tk.analytic("lateral")["F_hinge_at_flange_face_lever_100"]}[case]
    r = tk.run(case, "solid", p_ref)
    r["mesh"] = f"tee_knot solid, y/z station intervals halved {level} times, x intervals halved {x_level} times"
    print({k: v for k, v in r.items()})
    save(RUNS / "ccx_tee" / f"{case}_solid_L{level}x{x_level}.json", r)


if __name__ == "__main__":
    main()
