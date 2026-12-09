"""Experiment 2: which solid weld model. Both candidates on the same lap-joint cases.

prism  : the real fillet cross-section (triangular prism) tied to both plates, von Mises yield = sigma_w,Rd.
throat : equivalent throat solid, a slab whose mid-plane is the throat plane, section a*L parallel to the
         throat, faces across the throat tied to the plates; von Mises yield = sigma_w,Rd.
The limit is the same in both: sigma_w,Ed of the most loaded weld segment reaches sigma_w,Rd.

Run: .venv/Scripts/python.exe examples/lap_joint/weld_models.py [--out runs/weld_models] [--workers 3]
"""
import argparse
import json
from pathlib import Path

from cases import lap_joint
from runner import emit, row, run_all, table

CASES = [(100, 0), (0, 100), (100, 100), (0, 400)]
MODELS = ("prism", "throat")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("runs/weld_models"))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    jobs, cases = [], []
    for model in MODELS:
        for t, p in CASES:
            case = lap_joint(t, p, weld_model=model, contact=False)
            cases.append(case)
            jobs.append((case, args.out / f"{case['name']}_{model}"))
    rows = [row(c, d) for c, d in zip(cases, run_all(jobs, args.workers))]
    (args.out / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    emit(table(rows))


if __name__ == "__main__":
    main()
