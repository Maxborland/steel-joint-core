"""Where the end plate yields: plastic strain of one combination at its published CBFEM moment.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe examples/end_plate/plate_strain.py 35 [--top 12] [--set KEY=VALUE]

Applies M_cbfem (forces mode) on the shell solver and prints the end plate elements with the largest plastic strain,
with three measures per element: the peak over all points (what the limit check uses), the largest face value
averaged over the element's four in-plane points, and the largest mid-layer value. The published utilisation of the
plates at the same moment (plates_ut, per cent of strain) is printed next to them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from verify_shell import _value, shell_doc  # noqa: E402
from steeljoint.joint import parse_joint  # noqa: E402
from steeljoint.shellfe.run import run  # noqa: E402


def measures(pm, xyz) -> dict:
    """Per element of one plate: peak, face mean and mid-layer plastic strain, and the centroid."""
    sh = pm.shells
    a = sh.a_n.reshape(len(sh.conn), 4, -1)  # element, in-plane point, thickness point (4 Gauss + 2 faces)
    return {"peak": a.max((1, 2)), "face_mean": a[:, :, 4:].mean(1).max(1), "mid": a[:, :, 1:3].max((1, 2)),
            "centroid": np.asarray(xyz)[np.asarray(pm.nodes)[pm.quads]].mean(1)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("combo", type=int, nargs="+")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--plate", default="end_plate")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="analysis.shell settings")
    args = ap.parse_args()
    shell = {k: _value(v) for k, v in (s.split("=", 1) for s in args.set)}
    for combo in args.combo:
        doc = shell_doc(combo, shell, mode="forces")
        ref = doc["benchmark"]["reference"]
        joint = parse_joint(doc)
        r = run(joint, joint.analysis.shell)
        b = r.built
        pm = b.plates[args.plate]
        m = measures(pm, b.model.xyz)
        bolts = {bo["id"]: [round(v, 1) for v in bo["position"]] for bo in doc["bolts"]}
        print(f"комбинация {combo}: t = {ref['t']:g}, M{ref['d']}, M_cbfem = {ref['M_cbfem']:g} кНм, сошлось: {r.converged}; "
              f"IDEA: пластины {ref['plates_ut']:g} %, болты {ref['bolts_ut']:g} %")
        print(f"  наш максимум в пластине {args.plate}: пик {100 * m['peak'].max():.2f} %, среднее по грани элемента "
              f"{100 * m['face_mean'].max():.2f} %, средний слой {100 * m['mid'].max():.2f} %; размер элемента {pm.size:g} мм")
        print(f"  болты (x, y, z): {json.dumps(bolts)}")
        print("  элементы с наибольшей деформацией: x, z центра; пик / грань / средний слой, %")
        for e in np.argsort(-m["peak"])[:args.top]:
            c = m["centroid"][e]
            print(f"    x {c[0]:6.1f}  z {c[2]:6.1f}   {100 * m['peak'][e]:6.2f} / {100 * m['face_mean'][e]:6.2f} / "
                  f"{100 * m['mid'][e]:6.2f}")


if __name__ == "__main__":
    main()
