"""Sensitivity of the lap-joint result to the dimensions we had to assume (the source gives no numbers).

Run: .venv/Scripts/python.exe examples/lap_joint/sensitivity.py [--out runs/sensitivity] [--workers 4]
"""
import argparse
import json
from pathlib import Path

from cases import COVER_FREE, COVER_WIDTH_PARALLEL, MAIN_MARGIN, OVERLAP_TRANSVERSE_ONLY, lap_joint
from runner import emit, fmt, row, run_all

VARIANTS = [
    ("L100, базовые размеры", (0, 100), {}),
    (f"L100, накладка выступает на {2 * COVER_FREE:g} мм вместо {COVER_FREE:g}", (0, 100), {"cover_free": 2 * COVER_FREE}),
    (f"L100, запас основной пластины {MAIN_MARGIN / 2:g} мм вместо {MAIN_MARGIN:g}", (0, 100), {"main_margin": MAIN_MARGIN / 2}),
    (f"L100, ширина накладки 300 мм вместо {COVER_WIDTH_PARALLEL:g}", (0, 100), {"cover_width": 300.0}),
    ("T100, базовые размеры", (100, 0), {}),
    (f"T100, нахлёст 100 мм вместо {OVERLAP_TRANSVERSE_ONLY:g}", (100, 0), {"overlap": 100.0}),
    (f"T100, накладка выступает на {2 * COVER_FREE:g} мм вместо {COVER_FREE:g}", (100, 0), {"cover_free": 2 * COVER_FREE}),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("runs/sensitivity"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--weld-model", default="throat")
    args = ap.parse_args()
    cases = [lap_joint(*tl, weld_model=args.weld_model, contact=False, **kw) for _, tl, kw in VARIANTS]
    jobs = [(c, args.out / f"v{k}") for k, c in enumerate(cases)]
    rows = [row(c, d) for c, d in zip(cases, run_all(jobs, args.workers))]
    for r, (label, _, _) in zip(rows, VARIANTS):
        r["variant"] = label
    (args.out / "sensitivity.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    emit("| Вариант | F по первому пределу, кН | Первый предел | F по εpl шва 5 %, кН |\n|---|---|---|---|\n" + "\n".join(
        f"| {r['variant']} | {fmt(r['ours_kN'], '.1f')} | {r['governing']} | {fmt(r['strain_kN'], '.1f')} |" for r in rows))


if __name__ == "__main__":
    main()
