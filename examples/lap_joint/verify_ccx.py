"""Rows of the IDEA lap-joint tables 4.1.1, 4.1.2 and 4.1.3 on CalculiX, in the formulation of the P series.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe examples/lap_joint/verify_ccx.py --only T100 T100L100 ...
         [--out runs/lap_ccx] [--resume] [--report results/lap_joint_ccx]

The joint description is the one of verify_shell.case_doc, the same for every row: no contact, weld yield
fu / (beta_w gamma_M2) = 360 MPa with hardening 10 MPa, limit state = 5 % plastic strain in the weld or in a plate.
F_Rd = limit multiplier x F_Rd(CM): the half model carries F_Rd(CM) / 2.

Load ramp. CalculiX needs small load steps around the limit: with steps of 0.05 the weld strain jumps from under
1 % to 20 % in one increment. The shell solver of this repository runs the same description first (about a second)
and its multiplier m only places the fine part of the ramp: 34 increments up to m - 0.05, 34 more up to m + 0.07.
If the CalculiX limit falls outside the fine part, the ramp is moved and the row is run again. The shell result
does not enter the CalculiX model or its result in any other way.

Rows P100, P200 and P300 were run by p_series.py with the same description; --report takes them from
runs/p_series/table.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from verify_shell import case_doc, name, rows  # noqa: E402
from steeljoint.pipeline import analyze  # noqa: E402

FINE_BELOW, FINE_ABOVE, FINE_STEP = 0.05, 0.07, 0.12 / 34  # fine part of the ramp around the predicted multiplier


def run_row(tab, t, p, cm, idea, out: Path, threads: int) -> dict:
    case = name(t, p)
    rec = {"table": tab, "case": case, "CM": cm, "IDEA": idea, "ours": None}
    doc = case_doc(t, p)
    t0 = time.perf_counter()
    shell = analyze(copy.deepcopy(doc), Path("."), solver="shell")
    m_shell = (shell.get("limit") or {}).get("multiplier")
    rec["shell"] = m_shell * cm if m_shell else None
    lo, hi = (m_shell or 1.0) - FINE_BELOW, (m_shell or 1.0) + FINE_ABOVE
    work = out / case
    work.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        doc["analysis"].update({"solver": "ccx", "threads": threads, "max_multiplier": round(hi, 4),
                                "refine_from": round(lo, 4), "increments": 68})
        (work / "joint.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        res = analyze(doc, work)
        lim = res.get("limit") or {}
        m, bracket = lim.get("multiplier"), lim.get("bracket") or []
        rec.update(attempts=attempt, ramp=[round(lo, 4), round(hi, 4)], status=res["status"])
        if m is not None and len(bracket) == 2 and bracket[1] - bracket[0] <= 2 * FINE_STEP:
            break
        if m is None and res["status"] != "limit_not_reached":
            break  # the solver stopped: nothing to refine
        if m is None:  # limit above the ramp
            lo, hi = hi - FINE_STEP, hi + FINE_BELOW + FINE_ABOVE
        else:  # limit inside the coarse part
            lo, hi = max(bracket[0] - FINE_STEP, 0.05), bracket[1] + FINE_STEP
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for big in ("model.dat", "model.frd"):  # raw solver output, tens of MB per run
        (work / big).unlink(missing_ok=True)
    g = lim.get("governing") or {}
    rec.update(ours=m * cm if m is not None else None, bracket=[b * cm for b in bracket] or None,
               last_converged=(res.get("multiplier") or 0.0) * cm,
               governing=f"{g.get('component')} {g.get('id')} {g.get('criterion')}" if g else None,
               nodes=res["solver"]["mesh"]["nodes"], seconds=round(time.perf_counter() - t0, 1),
               equilibrium_error=(res.get("equilibrium") or {}).get("max_error"))
    return rec


def line(r: dict) -> str:
    head = f"{r['table']:6} {r['case']:10} CM {r['CM']:5.0f} IDEA {r['IDEA']:5.0f}"
    if r["ours"] is None:
        return f"{head}  предел не достигнут ({r['status']}), последняя нагрузка {r['last_converged']:.1f} кН, {r['seconds']} с"
    return (f"{head}  CalculiX {r['ours']:7.1f} кН {100 * (r['ours'] / r['IDEA'] - 1):+5.1f} %  "
            f"(свой решатель {r['shell']:.1f})  {r['governing']}; узлов {r['nodes']}, {r['seconds']} с, "
            f"запусков {r['attempts']}")


def dev(v, ref) -> str:
    return f"{100 * (v / ref - 1):+.1f} %"


def report(out: Path, dest: Path) -> Path:
    order = {(tab, name(t, p)): i for i, (tab, t, p, *_rest) in enumerate(rows())}
    table = json.loads((out / "table.json").read_text(encoding="utf-8"))
    p_table = REPO / "runs/p_series/table.json"
    if p_table.exists():  # the three rows of the P series, same description
        for r in json.loads(p_table.read_text(encoding="utf-8")):
            case = "L" + r["case"][1:]
            if r["solver"] == "ccx" and r["IDEA_kN"] and ("4.1.1", case) not in {(x["table"], x["case"]) for x in table}:
                table.append({"table": "4.1.1", "case": case, "CM": r["CM_kN"], "IDEA": r["IDEA_kN"],
                              "ours": r["ours_kN"], "governing": r["governing"], "nodes": r["nodes"],
                              "seconds": r["seconds"], "status": r["status"], "source": "p_series.py"})
    table.sort(key=lambda r: order[(r["table"], r["case"])])
    dest.mkdir(parents=True, exist_ok=True)
    for work in sorted(d for d in out.iterdir() if d.is_dir()):  # calculation files of each row
        (dest / work.name).mkdir(exist_ok=True)
        for keep in ("joint.json", "model.inp", "model.sta", "result.json"):
            if (work / keep).exists():
                shutil.copyfile(work / keep, dest / work.name / keep)
    (dest / "table.json").write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    titles = {"4.1.1": "продольные швы", "4.1.2": "поперечные швы", "4.1.3": "поперечные и продольные швы вместе"}
    md = ["# Швы в нахлёсте на CalculiX: сравнение с IDEA StatiCa", "",
          "Файл собран командой `examples/lap_joint/verify_ccx.py --report`, вручную не правится.", "",
          "Одно описание узла на все строки: без контакта, предел текучести шва 360 МПа, упрочнение 10 МПа, "
          "предельное состояние 5 % пластической деформации шва или пластины. "
          "Обозначения случаев: T поперечный шов, L продольный, число задаёт длину в мм.", ""]
    done = [r for r in table if r["ours"] is not None]
    d = [100 * (r["ours"] / r["IDEA"] - 1) for r in done]
    md += [f"Посчитано строк: {len(done)} из {len(order)} опубликованных. Отклонение от {min(d):+.1f} до {max(d):+.1f} %, "
           f"среднее по модулю {sum(map(abs, d)) / len(d):.1f} %, в пределах 5 %: {sum(abs(x) <= 5 for x in d)}, "
           f"в пределах 10 %: {sum(abs(x) <= 10 for x in d)}.", ""]
    for tab, title in titles.items():
        part = [r for r in table if r["table"] == tab]
        if not part:
            continue
        md += [f"## Таблица {tab}: {title}", "",
               "| Случай | Формула EN, кН | IDEA, кН | CalculiX, кН | к IDEA | Определяет | Узлов | Время, с |",
               "|---|---|---|---|---|---|---|---|"]
        for r in part:
            if r["ours"] is None:
                md.append(f"| {r['case']} | {r['CM']:.0f} | {r['IDEA']:.0f} | предел не достигнут | | {r['status']} | "
                          f"{r['nodes']} | {r['seconds']:.0f} |")
            else:
                md.append(f"| {r['case']} | {r['CM']:.0f} | {r['IDEA']:.0f} | {r['ours']:.1f} | {dev(r['ours'], r['IDEA'])} | "
                          f"{r['governing']} | {r['nodes']} | {r['seconds']:.0f} |")
        md.append("")
    path = dest / "comparison.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=[], help="случаи: T100, L50, T100L200 ...")
    ap.add_argument("--out", type=Path, default=REPO / "runs/lap_ccx")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="не пересчитывать строки, которые уже есть в table.json")
    ap.add_argument("--report", type=Path, help="собрать таблицу сравнения в эту папку и выйти")
    args = ap.parse_args(argv)
    if args.report:
        print(report(args.out, args.report))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "table.json"
    table = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    known = {name(t, p): (tab, t, p, cm, idea) for tab, t, p, cm, idea in rows()}
    if unknown := [c for c in args.only if c not in known]:
        sys.exit(f"нет таких строк в таблицах эталона: {unknown}")
    for case in args.only:
        if args.resume and any(r["case"] == case for r in table):
            continue
        rec = run_row(*known[case], args.out, args.threads)
        table = [r for r in table if r["case"] != case] + [rec]
        path.write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
        print(line(rec), flush=True)


if __name__ == "__main__":
    main()
