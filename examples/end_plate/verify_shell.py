"""Verification of the bolted end plate (benchmark 2) on the shell solver: the 13 combinations with published IDEA
bolt-row forces (references/data/end_plates_row_forces.json).

Run:  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/Scripts/python.exe examples/end_plate/verify_shell.py
      (options: --cases 164 3 ..., --set washer=distributing size_factor=0.5 ..., --column HEB300,
       --json runs/ep_shell/table.json, -h)

Per combination: the joint file of cases.end_plate (the one the CalculiX solver reads) with analysis.solver = "shell"
and the shell settings of --set; limit mode up to the first limit state of the description (bolt Ft,Rd, plate 5 %,
weld stresses and strain). Moment = multiplier x M_CBFEM (the half model carries M_CBFEM / 2). Row forces at the
published moment: from the limit run when it passes M_CBFEM, otherwise from a second run in forces mode at M_CBFEM
(time reported separately). Row force = 2 x bolt tension (half model).
The result file is rewritten after every combination, so an interrupted or failing run keeps the rows done so far; a
combination that raises is recorded with its error and the run goes on.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from cases import _load, end_plate  # noqa: E402
from steeljoint.pipeline import analyze  # noqa: E402

ORDER = [164, 3, 182, 94, 19, 124, 195, 175, 42, 178, 186, 298, 147]
COLUMNS = {  # EN 10365
    "HEB400": {"h": 400.0, "b": 300.0, "tw": 13.5, "tf": 24.0, "r": 27.0},
    "HEB300": {"h": 300.0, "b": 300.0, "tw": 11.0, "tf": 19.0, "r": 27.0},
    "HEB500": {"h": 500.0, "b": 300.0, "tw": 14.5, "tf": 28.0, "r": 27.0},
    "HEA400": {"h": 390.0, "b": 300.0, "tw": 11.0, "tf": 19.0, "r": 27.0},
}


def _value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def shell_doc(combo: int, shell: dict | None = None, mode="limit", penalty=None, **case_kw) -> dict:
    doc = end_plate(combo, mode=mode, **case_kw)
    if mode == "forces":
        doc["analysis"].pop("max_multiplier", None)
    doc["analysis"].update({"solver": "shell", "shell": dict(shell or {})})
    if penalty:
        doc["contacts"][0]["penalty"] = penalty
    return doc


def _rows_at(hist: list[dict], m: float):
    prev_m, prev = 0.0, [0.0] * len(hist[0]["bolts"])
    for h in hist:
        cur = [2 * b["tension"] / 1000 for b in h["bolts"]]
        if h["multiplier"] >= m - 1e-9:
            t = (m - prev_m) / (h["multiplier"] - prev_m)
            return [a + t * (c - a) for a, c in zip(prev, cur)]
        prev_m, prev = h["multiplier"], cur
    return None


def run_case(combo: int, shell: dict | None = None, **case_kw) -> dict:
    t0 = time.perf_counter()
    doc = shell_doc(combo, shell, **case_kw)
    res = analyze(doc, Path("."))
    sec = time.perf_counter() - t0
    ref = doc["benchmark"]["reference"]
    lim = res.get("limit") or {}
    m = lim.get("multiplier")
    g = lim.get("governing") or {}
    st = res["solver"]["shell"]
    out = {
        "combo": combo, "group": ref["mode3_row_cm"], "t": ref["t"], "d": ref["d"], "M_cbfem": ref["M_cbfem"],
        "M_cm": ref["M_cm"], "idea_collapse": ref["idea_collapse"], "status": res["status"],
        "M_first": m * ref["M_cbfem"] if m else None,
        "governing": f"{g.get('component')} {g.get('id')} {g.get('criterion')}" if g else None,
        "by_criterion": {k: (v * ref["M_cbfem"] if v else None) for k, v in lim.get("by_criterion", {}).items()},
        "rows_idea": ref["idea_row_forces_kN"],
        "rows_at_first": [2 * b["tension"] / 1000 for b in res["bolts"]] if m else None,
        "nodes": res["solver"]["mesh"]["nodes"], "equations": st["stats"].get("equations"),
        "increments": st["stats"]["load_increments"], "probes": st["stats"]["limit_probes"],
        "iterations": st["stats"]["newton_iterations"], "cutbacks": st["stats"]["cutbacks"],
        "seconds": sec, "seconds_by_stage": st["seconds"], "equilibrium": res.get("equilibrium", {}).get("max_error"),
        "plate_sizes": st["plate_sizes"],
    }
    rows = _rows_at(res["history"], 1.0) if res["history"] else None
    out["rows_from"] = "limit run"
    if rows is None:
        t1 = time.perf_counter()
        fr = analyze(shell_doc(combo, shell, mode="forces", **case_kw), Path("."))
        out["seconds_forces_run"] = time.perf_counter() - t1
        rows = [2 * b["tension"] / 1000 for b in fr["bolts"]] if fr["status"] == "ok" else None
        out["rows_from"] = f"forces run ({fr['status']})"
    out["rows_at_M_cbfem"] = rows
    return out


def fmt(v, spec=".0f"):
    return "—" if v is None else format(v, spec)


def line(r: dict) -> str:
    if "error" in r:
        return f"| {r['combo']} | ошибка: {r['error']} |"
    dev = None if r["M_first"] is None else 100 * (r["M_first"] / r["M_cbfem"] - 1)
    rows = " / ".join(fmt(v) for v in r["rows_at_M_cbfem"]) if r["rows_at_M_cbfem"] else "—"
    idea = " / ".join(fmt(v) for v in r["rows_idea"])
    return (f"| {r['combo']} | {r['group']} | {r['t']:g}, M{r['d']} | {fmt(r['M_first'], '.1f')} | {r['M_cbfem']:g} | "
            f"{r['M_cm']:g} | {fmt(dev, '+.1f')} | {r['governing']} | {r['idea_collapse']} | {rows} | {idea} | "
            f"{r['seconds']:.1f} | {r['nodes']} | {r['equations']} | {r['increments']}+{r['probes']} | "
            f"{r['iterations']} |")


HEADER = ("| Комб. | Группа CM | t, болт | M первого предела, кНм | M CBFEM | M CM | к CBFEM, % | Критерий | IDEA | "
          "Ряды при M CBFEM, кН: наши | IDEA | с | Узлов | Уравнений | Шагов+проб | Итераций |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def summary(out: list[dict]) -> list[str]:
    ok = [r for r in out if "error" not in r and r["M_first"]]
    if not ok:
        return []
    devs = [100 * (r["M_first"] / r["M_cbfem"] - 1) for r in ok]
    within = sum(abs(d) <= 5 for d in devs)
    secs = [r["seconds"] for r in ok]
    return [f"Посчитано {len(ok)} из {len(out)}; в пределах ±5 % от CBFEM: {within}; отклонение от "
            f"{min(devs):+.1f} до {max(devs):+.1f} %, среднее {sum(devs) / len(devs):+.1f} %, среднее |.| "
            f"{sum(abs(d) for d in devs) / len(devs):.1f} %; время на случай {min(secs):.1f}–{max(secs):.1f} с"]


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", type=int, nargs="*", default=ORDER)
    ap.add_argument("--all", action="store_true", help="every combination of the published table (300)")
    ap.add_argument("--resume", action="store_true", help="keep the rows already in --json, run the rest")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="analysis.shell settings")
    ap.add_argument("--column", choices=list(COLUMNS), default=None)
    ap.add_argument("--case", nargs="*", default=[], metavar="KEY=VALUE",
                    help="cases.end_plate options (beam_stub, column_extra, footprint, stiffeners) and penalty")
    ap.add_argument("--json", type=Path, default=REPO / "runs/ep_shell/table.json")
    args = ap.parse_args(argv)
    known = {c["combo"] for c in _load("end_plates_cases.json")["cases"]}
    if args.all:
        args.cases = sorted(known)
    if unknown := set(args.cases) - known:
        sys.exit(f"нет таких комбинаций: {sorted(unknown)}")
    shell = {k: _value(v) for k, v in (s.split("=", 1) for s in args.set)}
    case_kw = {k: _value(v) for k, v in (s.split("=", 1) for s in args.case)}
    if args.column:
        case_kw["column"] = COLUMNS[args.column]
    params = {"shell": shell, "column": args.column or "HEB400 (cases.COLUMN)", "case": case_kw}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    out = []
    if args.resume and args.json.exists():
        out = [r for r in json.loads(args.json.read_text(encoding="utf-8"))["rows"] if "error" not in r]
    done = {r["combo"] for r in out}
    print(HEADER)
    for combo in args.cases:
        if combo in done:
            continue
        try:
            rec = run_case(combo, shell, **case_kw)
        except Exception as e:  # noqa: BLE001 - one failing combination must not lose the table
            rec = {"combo": combo, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        out.append(rec)
        print(line(rec), flush=True)
        args.json.write_text(json.dumps({"params": params, "rows": out}, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print("\n".join(summary(out)))


if __name__ == "__main__":
    main()
