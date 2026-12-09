"""Sensitivity of the end-plate result (combination 164) to what we had to assume or choose.

Each variant changes one thing against the base model of verify.py. Reported: bolt-row forces at M = M_CBFEM and
the moment at which the first bolt reaches Ft,Rd.

Run: .venv/Scripts/python.exe examples/end_plate/sensitivity.py [--out runs/ep_sensitivity] [--workers 3]
     [--only name ...] [--reuse]   (--reuse takes result.json of a variant already run in --out)
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cases import end_plate
from verify import _run, f, row

COMBO = 164
STEPS = {"max_multiplier": 1.2, "increments": 12}
# HEB 300 (EN 10365): the same flange width as HEB 400, flange 19 mm instead of 24
HEB300 = {"h": 300.0, "b": 300.0, "tw": 11.0, "tf": 19.0, "r": 27.0}
VARIANTS = {
    "base": ("база: HEB 400 без рёбер, сетка 40/12, пятно = шайба 37 мм, penalty E/20", {}),
    "heb300": ("колонна HEB 300: полка 19 мм вместо 24", {"column": HEB300}),
    "stiffeners": ("рёбра колонны напротив полок балки", {"stiffeners": True}),
    "footprint30": ("пятно шайбы 30 мм вместо 37 (размер головки)", {"footprint": 30.0}),
    "footprint44": ("пятно шайбы 44 мм вместо 37", {"footprint": 44.0}),
    "penalty5": ("жёсткость контакта E/5 вместо E/20", {"penalty": 210000.0 / 5}),
    "long": ("балка 1200 мм вместо 600, колонна +800 мм вместо +400", {"beam_stub": 1200.0, "column_extra": 800.0}),
    "fine": ("сетка торцевой пластины и полки колонны 8 мм вместо 12, болт 4 вместо 5", {"plate_size": 8.0, "bolt_size": 4.0}),
}


def variant(name: str) -> dict:
    kw = dict(VARIANTS[name][1])
    penalty = kw.pop("penalty", None)
    case = end_plate(COMBO, **STEPS, **kw)
    if penalty:
        case["contacts"][0]["penalty"] = penalty
    case["name"] = f"ep_{COMBO}_{name}"
    return case


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("runs/ep_sensitivity"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", nargs="*", choices=list(VARIANTS), default=list(VARIANTS))
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    cases = [variant(n) for n in args.only]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        docs = list(pool.map(_run, [(c, args.out / c["name"], args.threads, args.reuse) for c in cases]))
    rows = [{"variant": n, **row(c, d)} for n, c, d in zip(args.only, cases, docs)]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sensitivity.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("| Вариант | Силы в рядах при M_CBFEM, кН | M по первому болту, кНм | Узлов | с |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {VARIANTS[r['variant']][0]} | {' / '.join(f(v, '.0f') for v in r['rows_at_M_cbfem'])} | "
              f"{f(r['M_bolt'])} | {r['nodes']} | {f(r['seconds'], '.0f')} |")


if __name__ == "__main__":
    main()
