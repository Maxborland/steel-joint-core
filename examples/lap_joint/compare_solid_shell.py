"""Verification B: weld segment forces of the shell solver against the solid model (CalculiX, C3D20R, contact).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe examples/lap_joint/compare_solid_shell.py [T100 L100 ...]

The solid results are runs/verify_contact/lap_<case>/result.json (computed from examples/lap_joint/lap_<case>.json).
The shell solver gets the same input in force mode, with the loads scaled to the multiplier at which the solid run
stopped, so both report the weld segment forces under the same load. Printed per weld: the segment force
magnitudes (kN) of both models, the largest segment difference relative to the largest solid segment force, and the
difference of the weld resultants.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from steeljoint.pipeline import analyze  # noqa: E402

CASES = ["T100", "L100", "T100L100", "T200"]


def shell_doc(case: str, multiplier: float) -> dict:
    doc = json.loads((REPO / f"examples/lap_joint/lap_{case}.json").read_text(encoding="utf-8"))
    an = doc["analysis"]
    for comb in doc["combinations"]:
        if comb["id"] == an["combination"]:
            for ld in comb["loads"]:
                for key in ("F", "M"):
                    if key in ld:
                        ld[key] = [multiplier * v for v in ld[key]]
    an.update({"mode": "forces", "solver": "shell", "max_multiplier": 1.0})
    return doc


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    cases = (argv if argv is not None else sys.argv[1:]) or CASES
    for case in cases:
        solid = json.loads((REPO / f"runs/verify_contact/lap_{case}/result.json").read_text(encoding="utf-8"))
        m = solid["multiplier"]
        t0 = time.perf_counter()
        ours = analyze(shell_doc(case, m), REPO)
        sec = time.perf_counter() - t0
        n_s = solid["contacts"][0]["normal_force"] if solid["contacts"] else 0.0
        n_o = ours["contacts"][0]["normal_force"] if ours["contacts"] else 0.0
        print(f"{case}: нагрузка = {m:.4f} x номинал (на ней остановился объёмный расчёт), оболочки {sec:.2f} с; "
              f"контакт N: объём {n_s / 1e3:.1f} кН, оболочки {n_o / 1e3:.1f} кН")
        by_id = {w["id"]: w for w in ours["welds"]}
        for ws in solid["welds"]:
            wo = by_id[ws["id"]]
            fs = np.array([sg["force"] for sg in ws["segments"]])
            fo = np.array([sg["force"] for sg in wo["segments"]])
            if fs.shape != fo.shape:
                print(f"  {ws['id']}: разное число сегментов ({len(fs)} и {len(fo)}), сравнение пропущено")
                continue
            worst = np.linalg.norm(fo - fs, axis=1).max() / np.linalg.norm(fs, axis=1).max()
            rs, ro = fs.sum(0), fo.sum(0)
            print(f"  {ws['id']}: |F| сегментов, кН, объём  " + " ".join(f"{v:6.1f}" for v in np.linalg.norm(fs, axis=1) / 1e3))
            print(f"  {' ' * len(ws['id'])}                 оболочки " + " ".join(f"{v:6.1f}" for v in np.linalg.norm(fo, axis=1) / 1e3))
            print(f"  {' ' * len(ws['id'])}  наибольшая разница сегмента {100 * worst:.1f} % от наибольшего; "
                  f"равнодействующая объём {np.round(rs / 1e3, 1).tolist()} кН, оболочки {np.round(ro / 1e3, 1).tolist()} кН")


if __name__ == "__main__":
    main()
