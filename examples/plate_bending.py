"""Experiment 1: plastic moment of a plate strip, solid elements against M_p = fy*b*t^2/4.

Pure moment on a free strip (symmetry plane at x = 0, linear rigid link at x = L), elastic-perfectly
plastic S235. The moment is ramped by load control; ccx stops when the tangent stiffness vanishes, and the
last converged moment is the plastic moment of the discretised strip (a lower bound of it).

Run: .venv/Scripts/python.exe examples/plate_bending.py [--out runs/plate_bending]
"""
import argparse
import json
from pathlib import Path

from steeljoint import analyze

T, B, L, FY = 20.0, 40.0, 200.0, 235.0
MP = FY * B * T ** 2 / 4
CASES = [("C3D20R", 1), ("C3D20R", 2), ("C3D20R", 3), ("C3D20R", 4), ("C3D8I", 2), ("C3D8I", 4), ("C3D8I", 6)]


def strip(element: str, layers: int, size: float) -> dict:
    mid = T / 2
    return {
        "name": f"strip_{element}_{layers}",
        "materials": {"S235": {"E": 210000, "nu": 0.3, "fy": FY, "hardening": 0}},
        "parts": [{"id": "strip", "material": "S235", "thickness": T,
                   "outline": [[0, 0], [L, 0], [L, B], [0, B]]}],
        "welds": [],
        "supports": [
            {"id": "symmetry", "region": {"part": "strip", "box": [[0, 0, 0], [0, B, T]]}, "dofs": ["ux"]},
            {"id": "pin_a", "region": {"part": "strip", "box": [[0, 0, mid], [0, 0, mid]]}, "dofs": ["uy", "uz"]},
            {"id": "pin_b", "region": {"part": "strip", "box": [[0, B, mid], [0, B, mid]]}, "dofs": ["uz"]},
        ],
        "load_points": [{"id": "end", "region": {"part": "strip", "box": [[L, 0, 0], [L, B, T]]},
                         "point": [L, B / 2, mid]}],
        "combinations": [{"id": "Mp", "loads": [{"at": "end", "M": [0, MP, 0]}]}],
        "limits": {"plate_plastic_strain": 100.0},
        "analysis": {"mode": "limit", "combination": "Mp", "max_multiplier": 1.2, "increments": 24,
                     "mesh": {"size": size, "plate_layers": layers, "plate_element": element}},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("runs/plate_bending"))
    ap.add_argument("--size", type=float, default=10.0, help="in-plane element size, mm")
    args = ap.parse_args()
    rows = []
    for element, layers in CASES:
        doc = analyze(strip(element, layers, args.size), args.out / f"{element}_{layers}")
        m = doc["limit"]["last_converged_multiplier"] if doc["status"] == "solver_stopped" else doc["multiplier"]
        peeq = max(p["max_plastic_strain"]["value"] for p in doc["plates"])
        rows.append({"element": element, "layers": layers, "elements": doc["solver"]["mesh"]["elements"],
                     "M_FE_over_Mp": m, "error_percent": 100 * (m - 1), "peeq_at_stop": peeq,
                     "status": doc["status"], "equilibrium_error": doc["equilibrium"]["max_error"],
                     "seconds": doc["solver"]["seconds"]})
    (args.out / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"strip t={T:g} b={B:g} L={L:g} mm, in-plane size {args.size:g} mm, Mp = {MP / 1e6:.3f} kN*m")
    print("element | layers | elements | M_FE/Mp | error, % | PEEQ at stop | equilibrium err | s")
    for r in rows:
        print(f"{r['element']} | {r['layers']} | {r['elements']} | {r['M_FE_over_Mp']:.4f} | {r['error_percent']:+.2f} | "
              f"{r['peeq_at_stop']:.3f} | {r['equilibrium_error']:.1e} | {r['seconds']:.0f}")


if __name__ == "__main__":
    main()
