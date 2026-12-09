"""Series P of the lap joint benchmark (parallel fillet welds) on CalculiX and on the shell solver.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe examples/lap_joint/p_series.py [--solver ccx shell]
         [--only P100 P200 P300 P200a4 P200t10] [--forces-at KN]

One joint description per case, the same for both solvers: geometry and weld law of verify_shell.case_doc
(distance between the parallel welds 500 mm, weld hardening 10 MPa, no contact), limit state = 5 % plastic strain
in the weld or in a plate. F_Rd = limit multiplier x F_Rd(CM), because the half model carries F_Rd(CM)/2.
Every run keeps its files in runs/p_series/<case>_<solver>/ (joint.json, result.json; for CalculiX also the input
deck and the solver output); the table is rewritten after every run in runs/p_series/table.json.

P100, P200, P300 are the published rows. P200a4, P200a6 (throat 4 and 6 mm) and P200t10 (plates 10 mm) are the
variants for the control runs in IDEA StatiCa; they have no published value, the component method value is computed here.
--forces-at applies the given joint force instead of searching the limit and prints the weld segment forces.
--report copies the small calculation files of every run to results/p_series/ and writes the comparison tables
there (comparison.md); values measured in IDEA StatiCa are read from examples/lap_joint/idea_control.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from verify_shell import REF, case_doc  # noqa: E402
from steeljoint.pipeline import analyze  # noqa: E402

PUBLISHED = {r["L"]: (r["CM"], r["CBFEM"]) for r in REF["table_4_1_1_parallel"]}
SIGMA_W_RD = 360.0  # fu / (beta_w gamma_M2), MPa
# name: (weld length, throat, plate thickness), mm
CASES = {"P100": (100, 3.0, 20.0), "P200": (200, 3.0, 20.0), "P300": (300, 3.0, 20.0),
         "P200a4": (200, 4.0, 20.0), "P200a6": (200, 6.0, 20.0), "P200t10": (200, 3.0, 10.0)}
# CalculiX: 20 increments up to 0.95 of the component method value, 20 more of 0.003 up to 1.01, so the limit is
# bracketed within 0.3 %. With one uniform ramp of 0.05 the weld strain jumps from 0.7 % to 20 % in one increment
# and the interpolated limit comes out about 4 % too low. The shell solver narrows the bracket on its own.
CCX_LOAD = {"max_multiplier": 1.01, "increments": 40, "refine_from": 0.95}


def component_method_kN(length, throat) -> float:
    """Four parallel welds loaded along their axis: F = 4 a L sigma_w,Rd / sqrt(3)."""
    return 4 * throat * length * SIGMA_W_RD / 3 ** 0.5 / 1000


def run(name: str, solver: str, out: Path, forces_at: float | None = None) -> dict:
    length, throat, thickness = CASES[name]
    published = (throat, thickness) == (3.0, 20.0)
    cm, idea = PUBLISHED[length] if published else (round(component_method_kN(length, throat), 1), None)
    doc = case_doc(0, length, geometry={"throat": throat, "thickness": thickness, "unit_load_kN": forces_at or cm})
    doc["analysis"]["solver"] = solver
    if forces_at:
        doc["analysis"].update({"mode": "forces", "max_multiplier": 1.0, "increments": 10})
    elif solver == "ccx":
        doc["analysis"].update(CCX_LOAD)
    work = out / (f"{name}_{solver}" + (f"_forces{forces_at:g}" if forces_at else ""))
    work.mkdir(parents=True, exist_ok=True)
    (work / "joint.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    res = analyze(doc, work)
    seconds = time.perf_counter() - t0
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if forces_at:
        return {"case": name, "solver": solver, "forces_at_kN": forces_at, "status": res["status"],
                "seconds": round(seconds, 1),
                "welds": {w["id"]: [round(sum(c * c for c in sg["force"]) ** 0.5 / 1000, 2) for sg in w["segments"]]
                          for w in res["welds"]}}
    lim = res.get("limit") or {}
    m = lim.get("multiplier")
    g = lim.get("governing") or {}
    return {"case": name, "solver": solver, "CM_kN": cm, "IDEA_kN": idea, "status": res["status"],
            "ours_kN": m * cm if m is not None else None,
            "last_converged_kN": (res.get("multiplier") or 0.0) * cm,
            "governing": f"{g.get('component')} {g.get('id')} {g.get('criterion')}" if g else None,
            "nodes": res["solver"]["mesh"]["nodes"], "seconds": round(seconds, 1),
            "equilibrium_error": (res.get("equilibrium") or {}).get("max_error")}


def line(r: dict) -> str:
    if "welds" in r:
        head = f"{r['case']} {r['solver']} при F = {r['forces_at_kN']:g} кН ({r['status']}, {r['seconds']} с), |F| участков, кН:"
        return "\n".join([head] + [f"  {wid}: " + " ".join(f"{v:6.2f}" for v in seg) for wid, seg in r["welds"].items()])
    f, idea = r["ours_kN"], r["IDEA_kN"]
    ref = f"IDEA {idea:.0f} кН" if idea else "IDEA нет"
    if f:
        ours = f"{f:.1f} кН" + (f", {100 * (f / idea - 1):+.1f} % к IDEA" if idea else "") + f", {100 * f / r['CM_kN']:.1f} % от CM"
    else:
        ours = f"предел не достигнут, последняя сошедшаяся нагрузка {r['last_converged_kN']:.1f} кН ({r['status']})"
    return (f"{r['case']:8} {r['solver']:5} {ref}, CM {r['CM_kN']:.0f} кН; наш {ours}; "
            f"{r['governing']}; узлов {r['nodes']}, {r['seconds']} с")


KEEP = ("joint.json", "result.json", "model.inp", "model.sta")  # model.dat and model.frd are rebuilt by a rerun


def _dev(value, ref) -> str:
    return f"{100 * (value / ref - 1):+.1f} %" if value and ref else "—"


def report(out: Path, dest: Path) -> Path:
    """Comparison tables in Markdown plus the calculation files, from what the runs left in `out`."""
    control = json.loads((HERE / "idea_control.json").read_text(encoding="utf-8"))
    dest.mkdir(parents=True, exist_ok=True)
    for work in sorted(d for d in out.iterdir() if d.is_dir()):
        (dest / work.name).mkdir(exist_ok=True)
        for name in KEEP:
            if (work / name).exists():
                shutil.copyfile(work / name, dest / work.name / name)
    rows = {(r["case"], r["solver"]): r for r in json.loads((out / "table.json").read_text(encoding="utf-8"))}
    md = ["# Серия P: сравнение с IDEA StatiCa", "",
          "Файл собран командой `examples/lap_joint/p_series.py --report`, вручную не правится.", "",
          "| Случай | L, мм | a, мм | t, мм | CM, кН | IDEA, кН | CalculiX, кН | к IDEA | с | Свой решатель, кН | к IDEA | с |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, (length, throat, thickness) in CASES.items():
        c, sh = rows.get((name, "ccx")), rows.get((name, "shell"))
        if not (c or sh):
            continue
        any_row = c or sh
        idea = any_row["IDEA_kN"] or (control.get(name) or {}).get("F_Rd_kN")
        cell = lambda r: (f"{r['ours_kN']:.1f} | {_dev(r['ours_kN'], idea)} | {r['seconds']:.0f}" if r and r["ours_kN"]
                          else "— | — | —")
        md.append(f"| {name} | {length} | {throat:g} | {thickness:g} | {any_row['CM_kN']:.0f} | "
                  f"{format(idea, '.0f') if idea else 'не измерено'} | {cell(c)} | {cell(sh)} |")
    forces_path = out / "forces.json"
    for r0 in (json.loads(forces_path.read_text(encoding="utf-8")) if forces_path.exists() else []):
        if r0["solver"] != "ccx":
            continue
        name, load = r0["case"], r0["forces_at_kN"]
        sides = {"ccx": json.loads((out / f"{name}_ccx_forces{load:g}" / "result.json").read_text(encoding="utf-8"))}
        shell_path = out / f"{name}_shell_forces{load:g}" / "result.json"
        if shell_path.exists():
            sides["shell"] = json.loads(shell_path.read_text(encoding="utf-8"))
        idea_tau = ((control.get(name) or {}).get("forces") or {}).get("tau_par_MPa") or {}
        md += ["", f"## {name}: шов по участкам при F = {load:g} кН", "",
               "F — модуль силы участка длиной 10 мм, τ∥ — касательное напряжение вдоль шва на расчётном сечении. "
               "Первый участок лежит у торца основной пластины, последний у торца накладки, ближе к нагрузке.", ""]
        for weld in sides["ccx"]["welds"]:
            wid = weld["id"]
            md += [f"Шов `{wid}`:", "",
                   "| Участок, мм | CalculiX F, кН | τ∥, МПа | Свой решатель F, кН | τ∥, МПа | IDEA τ∥, МПа |", "|---|---|---|---|---|---|"]
            other = {w["id"]: w for w in sides.get("shell", {}).get("welds", [])}.get(wid)
            for k, sg in enumerate(weld["segments"]):
                mag = lambda g: sum(v * v for v in g["force"]) ** 0.5 / 1000
                so = other["segments"][k] if other else None
                it = (idea_tau.get(wid) or [None] * (k + 1))[k]
                md.append(f"| {sg['s_from']:g}–{sg['s_to']:g} | {mag(sg):.2f} | {abs(sg['tau_par']):.0f} | "
                          + (f"{mag(so):.2f} | {abs(so['tau_par']):.0f}" if so else "— | —")
                          + f" | {format(it, '.0f') if it is not None else 'не измерено'} |")
            md.append("")
    path = dest / "comparison.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--solver", nargs="+", choices=("ccx", "shell"), default=["shell", "ccx"])
    ap.add_argument("--only", nargs="+", choices=list(CASES), default=["P100", "P200", "P300"])
    ap.add_argument("--forces-at", type=float, help="joint force in kN: report weld segment forces at this load")
    ap.add_argument("--out", type=Path, default=REPO / "runs/p_series")
    ap.add_argument("--report", action="store_true", help="collect files and tables of the finished runs, run nothing")
    args = ap.parse_args()
    if args.report:
        print(report(args.out, REPO / "results/p_series"))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    table_path = args.out / ("forces.json" if args.forces_at else "table.json")
    rows = json.loads(table_path.read_text(encoding="utf-8")) if table_path.exists() else []
    for solver in args.solver:
        for name in args.only:
            r = run(name, solver, args.out, args.forces_at)
            rows = [x for x in rows if (x["case"], x["solver"]) != (r["case"], r["solver"])] + [r]
            table_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            print(line(r), flush=True)


if __name__ == "__main__":
    main()
