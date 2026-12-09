"""Verification D: back-to-back T-stub on two M16 bolts, mesh dependence of the shell solver.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe examples/bolted/tstub_shell.py [--washer rigid distributing]

Joint (the one of prototypes/ccx_shell/tstub_bolted.py): two flanges 160 x 60 x 12 S355 (hardening E/1000) on each
other, M16 8.8 at x = 30 and 130, y = 30; webs as 8 mm strips across the width at x = 76..84, the lower one held
on the bottom face, the upper one pulled +z on the top face; frictionless contact between the flanges, so prying
shows up as contact force Q = sum of bolt tensions - F. Limits: plate plastic strain 5 %, bolt tension
F_t,Rd = 0.9 fub As / 1.25 = 90 432 N.
Solid reference (the core on CalculiX, C3D20R, runs/proto_shell/tstub/summary.json): first limit 90.5 kN
(5 % plastic strain in F2), bolt tension limit 92.9 kN; at F = 50 kN bolt tensions 48 486 + 47 944 N, contact
46 430 N.
Mesh rules varied: elements across the flange width (8 gives the IDEA default size, clipped to 10 mm; 16 per half
width is IDEA's T-stub recommendation, here 32 across), hole circle nodes, washer link.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

from joints import _box, _doc, _plate  # noqa: E402
from steeljoint.pipeline import analyze  # noqa: E402

UNIT = 100000.0
FT_RD = 0.9 * 800 * 157 / 1.25
T = 12.0
SOLID = {"first_kN": 90.5, "bolt_kN": 92.9, "bolts_50": 96430.0, "contact_50": 46430.0}


def tstub_doc(shell: dict, max_multiplier=1.2, increments=24) -> dict:
    parts = [_plate("F1", 0, 160, 0, 60, 0, T), _plate("F2", 0, 160, 0, 60, T, T)]
    bolts = [{"id": f"B{k}", "type": "M16", "parts": ["F1", "F2"], "position": [x, 30, 0]}
             for k, x in ((1, 30.0), (2, 130.0))]
    contacts = [{"id": "FF", "slave": {"part": "F2", "side": "bottom"}, "master": {"part": "F1", "side": "top"}}]
    supports = [{"id": "web1", "region": _box("F1", [76, 0, 0], [84, 60, 0]), "dofs": ["ux", "uy", "uz"]}]
    load_points = [{"id": "web2", "region": _box("F2", [76, 0, 2 * T], [84, 60, 2 * T]), "point": [80, 30, 2 * T]}]
    doc = _doc("tstub", parts, bolts, contacts, supports, load_points, [{"at": "web2", "F": [0, 0, UNIT]}],
               mode="limit", increments=increments, limits={"bolt_tension": FT_RD})
    doc["analysis"].update({"max_multiplier": max_multiplier, "solver": "shell", "shell": shell})
    return doc


def at(hist, mult, f):
    ms = np.array([0.0] + [h["multiplier"] for h in hist])
    vs = np.array([0.0] + [f(h) for h in hist])
    return float(np.interp(mult, ms, vs)) if ms[-1] >= mult else float("nan")


VARIANTS = [  # (label, shell settings)
    ("8 поперёк, отв. 16", {"elements_across": 8}),
    ("16 поперёк, отв. 16", {"elements_across": 16, "min_size": 1}),
    ("32 поперёк, отв. 16", {"elements_across": 32, "min_size": 1}),
    ("8 поперёк, отв. 32", {"elements_across": 8, "hole_nodes": 32}),
    ("32 поперёк, отв. 32", {"elements_across": 32, "min_size": 1, "hole_nodes": 32}),
]


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--washer", nargs="*", default=["rigid", "distributing"])
    args = ap.parse_args(argv)
    print(f"Объёмная модель: первый предел {SOLID['first_kN']} кН (пластина 5 %), предел болта {SOLID['bolt_kN']} кН, "
          f"при 50 кН сумма натяжений {SOLID['bolts_50']:.0f} Н, контакт {SOLID['contact_50']:.0f} Н")
    print("| шайба | сетка | узлов | первый предел, кН | определяет | к объёмной | сумма натяжений при 50 кН, Н | "
          "контакт при 50 кН, Н | max натяжение на пределе, Н | итераций | с |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for washer in args.washer:
        for label, sh in VARIANTS:
            doc = tstub_doc({**sh, "washer": washer})
            t0 = time.perf_counter()
            res = analyze(doc, Path("."), solver="shell")
            sec = time.perf_counter() - t0
            lim = res.get("limit") or {}
            m = lim.get("multiplier")
            g = lim.get("governing") or {}
            hist = res["history"]
            b50 = at(hist, 0.5, lambda h: sum(b["tension"] for b in h["bolts"]))
            c50 = at(hist, 0.5, lambda h: h["contacts"][0]["normal_force"])
            first = m * UNIT / 1000 if m else float("nan")
            print(f"| {washer} | {label} ({res['solver']['mesh']['size']:g} мм) | {res['solver']['mesh']['nodes']} | "
                  f"{first:.1f} | {g.get('component')} {g.get('id')} {g.get('criterion')} | "
                  f"{100 * (first / SOLID['first_kN'] - 1):+.1f} % | {b50:.0f} | {c50:.0f} | "
                  f"{max(b['tension'] for b in res['bolts']):.0f} | {res['solver']['shell']['stats']['newton_iterations']} | "
                  f"{sec:.2f} |")


if __name__ == "__main__":
    main()
