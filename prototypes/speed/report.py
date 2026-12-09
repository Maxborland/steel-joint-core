"""Table of every run in runs/proto_speed (run.json) with timing and deviation from its reference.

Usage: .venv/Scripts/python.exe prototypes/speed/report.py [--json runs/proto_speed/table.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import metrics

OUT = metrics.REPO / "runs" / "proto_speed"


def fmt(v, spec=".1f"):
    return "n/a" if v is None else format(v, spec)


def rows():
    out = []
    for rj in sorted(OUT.glob("*/run.json"), key=lambda p: p.stat().st_mtime):
        d = json.loads(rj.read_text(encoding="utf-8"))
        s, dev, t, ph = d["summary"], d["deviation"], d["timings"], d["ccx"]["phases"]
        out.append({
            "name": d["name"], "note": d["note"], "reference": d.get("reference", d["case"]),
            "nodes": s["nodes"], "equations": ph.get("equations"), "iterations": ph.get("iterations"),
            "iteration_s": ph.get("iteration_s"), "ccx_s": t["ccx"], "total_s": t["total"],
            "assemble_s": t["assemble"], "parse_s": t["parse_dat"], "extract_s": t["extract"],
            "dat_MB": round(d["file_bytes"].get(".dat", 0) / 2 ** 20, 1), "stopped": d["ccx"]["stopped"],
            "multiplier": s["multiplier"], "governing": s["governing"], "mult_dev_pct": dev["multiplier_pct"],
            "rows_dev_pct": dev["rows_pct"], "rows_kN": s["rows_at_1_kN"], "threads": d["variant"]["threads"],
            "other_ccx": bool(d.get("other_ccx_at_start") or d.get("other_ccx_at_end")),
        })
    return out


def table(rs) -> str:
    lines = ["| Прогон | Что изменено | Опора | Узлов | Итераций | с/итер | ccx, с | всего, с | Множитель | Откл., % | "
             "Ряды 1-3 при m=1, откл. % | Определяет | Остановка |", "|" + "---|" * 13]
    for r in rs:
        rd = " / ".join(fmt(x, "+.2f") for x in r["rows_dev_pct"][:3])
        lines.append(f"| {r['name']} | {r['note']} | {r['reference']} | {r['nodes']} | {r['iterations']} | "
                     f"{fmt(r['iteration_s'])} | {fmt(r['ccx_s'], '.0f')} | {fmt(r['total_s'], '.0f')} | "
                     f"{fmt(r['multiplier'], '.4f')} | {fmt(r['mult_dev_pct'], '+.2f')} | {rd} | {r['governing']} | "
                     f"{r['stopped'] or ''}{' (чужой ccx)' if r['other_ccx'] else ''} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    rs = rows()
    sys.stdout.reconfigure(encoding="utf-8")
    print(table(rs))
    if args.json:
        args.json.write_text(json.dumps(rs, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
