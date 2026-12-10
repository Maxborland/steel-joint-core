"""Verification table for benchmark 2 (bolted end plate) from actual runs of the example files.

For each case: our resistance (the first limit state reached: bolt Ft,Rd, plate and weld strain 5 %) and
the moment at which the first bolt reaches Ft,Rd, both against the published "Resistance CBFEM"; bolt-row forces
at M = M_CBFEM against the IDEA labels; as secondary evidence the bolt, weld and plate utilisations at our
resistance against the published IDEA utilisations.

Run: .venv/Scripts/python.exe examples/end_plate/verify.py [--cases 164 3 ... | --all] [--out runs/ep_verify]
     [--workers 2] [--reuse] [--report results/end_plate_ccx]
     (default cases: one per group of the first mode-3 row of the CM, combination 164 first; --all: every
     combination with published row forces; --reuse takes result.json of a case already run in --out;
     --report runs nothing: it writes comparison.md and table.json from the results found in --out)
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cases import GROUPS, end_plate
from steeljoint import analyze

DEFAULT = [164, 3, 182, 94]


def _run(job):
    case, out, threads, reuse = job
    out = Path(out)
    if reuse and (out / "result.json").exists():
        return json.loads((out / "result.json").read_text(encoding="utf-8"))
    case["analysis"]["threads"] = threads
    doc = analyze(case, out)
    (out / "result.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    for big in ("model.dat", "model.frd"):
        (out / big).unlink(missing_ok=True)
    return doc


def _at(history: list[dict], m: float, value) -> float | None:
    """Linear interpolation of value(history item) at multiplier m (None outside the run)."""
    prev = {"multiplier": 0.0}
    v_prev = 0.0
    for h in history:
        v = value(h)
        if h["multiplier"] >= m - 1e-9:
            t = (m - prev["multiplier"]) / (h["multiplier"] - prev["multiplier"])
            return v_prev + t * (v - v_prev)
        prev, v_prev = h, v
    return None


def _first_limit(case: dict, doc: dict):
    """Multiplier and name of the first limit among the criteria of the description `case`.

    A result made with a description that carried more criteria (weld stresses) holds the multiplier of each
    criterion, so the first limit of the present description is read from the same run."""
    lim = doc["limit"]
    keys = {k.replace("_", ".", 1) for k in case["limits"]}
    reached = {k: v for k, v in lim["by_criterion"].items() if v and k in keys}
    if not reached:
        return None, doc["status"]
    key = min(reached, key=reached.get)
    gov = lim.get("governing") or {}
    if key == f"{gov.get('component')}.{gov.get('criterion')}":
        return reached[key], f"{gov['component']} {gov['id']} {gov['criterion']}"
    component, criterion = key.split(".")
    if component != "bolt":
        return reached[key], f"{component} {criterion}"
    ft, fv, (cv, ct) = case["limits"]["bolt_tension"], case["limits"]["bolt_shear"], case["limits"]["bolt_interaction"]
    use = {"tension": lambda b: b["tension"] / ft, "shear": lambda b: b["shear"] / fv,
           "interaction": lambda b: cv * b["shear"] / fv + ct * b["tension"] / ft}[criterion]
    after = next(h for h in doc["history"] if h["multiplier"] >= reached[key] - 1e-9)
    return reached[key], f"bolt {max(after['bolts'], key=use)['id']} {criterion}"


def row(case: dict, doc: dict) -> dict:
    ref = case["benchmark"]["reference"]
    hist = doc["history"]
    lim = doc["limit"]
    m_first, first_limit = _first_limit(case, doc)
    m_bolt = lim["by_criterion"].get("bolt.tension")
    # half model: one bolt of each row, so the row force is twice the bolt tension
    rows = [_at(hist, 1.0, lambda h, k=k: 2 * h["bolts"][k]["tension"] / 1000) for k in range(len(ref["row_heights"]))]
    by = lambda key: (lambda h: h["by_criterion"].get(key) or 0.0)
    return {
        "combo": ref["combo"], "group": ref["mode3_row_cm"], "t": ref["t"], "d": ref["d"],
        "M_cbfem": ref["M_cbfem"], "M_cm": ref["M_cm"], "idea_collapse": ref["idea_collapse"],
        "M_first": m_first * ref["M_cbfem"] if m_first else None,
        "first_limit": first_limit,
        "M_bolt": m_bolt * ref["M_cbfem"] if m_bolt else None,
        "weld_stress_reached": {k: lim["by_criterion"].get(f"weld.{k}") for k in ("normal_stress", "equivalent_stress")},
        "rows_at_M_cbfem": rows, "rows_idea": ref["idea_row_forces_kN"],
        "weld_u_at_first": _at(hist, m_first, by("weld.equivalent_stress")) if m_first else None,
        "weld_u_idea": ref["welds_ut"] / 100,
        "plate_strain_at_first": 5.0 * _at(hist, m_first, by("plate.plastic_strain")) if m_first else None,
        "plate_strain_idea": ref["plates_ut"],
        "bolt_u_at_first": _at(hist, m_first, by("bolt.tension")) if m_first else None,
        "bolt_u_idea": ref["bolts_ut"] / 100,
        "equilibrium_error": doc.get("equilibrium", {}).get("max_error"),
        "nodes": doc["solver"]["mesh"]["nodes"], "seconds": doc["solver"]["seconds"],
    }


def f(v, spec=".1f"):
    if v is None:
        return "n/a"
    s = format(v, spec)
    return s.lstrip("-") if set(s) <= set("-0.") else s


def dev(v, ref):
    return "n/a" if v is None else f"{100 * (v / ref - 1):+.1f}"


def pct(v, ref):
    return "n/a" if v is None else dev(v, ref) + " %"


def table(rows: list[dict]) -> str:
    out = ["| Комб. | Группа | t, болт | IDEA: M_CBFEM, кНм (причина) | Наш первый предел, кНм | к CBFEM, % | Что определило | "
           "M по первому болту, кНм | к CBFEM, % | Силы в рядах при M_CBFEM, кН: наши | IDEA | "
           "Ft/Ft,Rd болта: наш / IDEA | σw,Ed/σw,Rd шва: наш / IDEA | εpl пластин, %: наш / IDEA | Равновесие | Узлов | с |",
           "|" + "---|" * 17]
    for r in rows:
        out.append(
            f"| {r['combo']} | {r['group']} | {r['t']:g}, M{r['d']:g} | {r['M_cbfem']:g} ({r['idea_collapse']}) | "
            f"{f(r['M_first'])} | {dev(r['M_first'], r['M_cbfem'])} | {r['first_limit']} | "
            f"{f(r['M_bolt'])} | {dev(r['M_bolt'], r['M_cbfem'])} | "
            f"{' / '.join(f(v, '.0f') for v in r['rows_at_M_cbfem'])} | {' / '.join(f(v, '.0f') for v in (r['rows_idea'] or []))} | "
            f"{f(r['bolt_u_at_first'], '.2f')} / {r['bolt_u_idea']:.2f} | {f(r['weld_u_at_first'], '.2f')} / {r['weld_u_idea']:.2f} | "
            f"{f(r['plate_strain_at_first'], '.2f')} / {r['plate_strain_idea']:.2f} | {f(r['equilibrium_error'], '.1e')} | "
            f"{r['nodes']} | {f(r['seconds'], '.0f')} |")
    return "\n".join(out)


def report(out: Path, dest: Path, combos: list[int]) -> Path:
    """Comparison table in Markdown from the result files that exist in `out`."""
    rows = []
    for c in combos:
        case = end_plate(c)
        path = out / case["name"] / "result.json"
        if path.exists():
            rows.append(row(case, json.loads(path.read_text(encoding="utf-8"))))
            (dest / case["name"]).mkdir(parents=True, exist_ok=True)
            for name in ("result.json", "model.sta"):
                shutil.copyfile(path.with_name(name), dest / case["name"] / name)
    rows.sort(key=lambda r: r["combo"])
    (dest / "table.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    d = [100 * (r["M_first"] / r["M_cbfem"] - 1) for r in rows if r["M_first"]]
    db = [100 * (r["M_bolt"] / r["M_cbfem"] - 1) for r in rows if r["M_bolt"] and r["idea_collapse"] == "Bolt collapse"]
    sec = [r["seconds"] for r in rows]
    md = ["# Торцевая пластина на CalculiX: сравнение с IDEA StatiCa", "",
          "Файл собран командой `examples/end_plate/verify.py --report`, вручную не правится. В папках комбинаций "
          "лежат `result.json` и протокол шагов CalculiX `model.sta`.", "",
          f"Посчитано комбинаций: {len(rows)} из 300 опубликованных, все с опубликованными силами в рядах болтов. "
          f"Время на расчёт от {min(sec) / 60:.0f} до {max(sec) / 60:.0f} минут.", "",
          f"Первый предел: отклонение момента от CBFEM от {min(d):+.1f} до {max(d):+.1f} %, среднее по модулю "
          f"{sum(map(abs, d)) / len(d):.1f} %, в пределах 10 %: {sum(abs(x) <= 10 for x in d)} из {len(d)}.", "",
          f"По растяжению болта, там где IDEA называет причиной разрушение болта ({len(db)} комбинаций): "
          f"от {min(db):+.1f} до {max(db):+.1f} %, среднее по модулю {sum(map(abs, db)) / len(db):.1f} %, "
          f"в пределах 10 %: {sum(abs(x) <= 10 for x in db)}.", "",
          "Первый предел: первый достигнутый предел из описания узла (растяжение и срез болта, их взаимодействие, 5 % "
          "пластической деформации пластины и шва). По болту: момент, при котором растяжение первого болта "
          "достигает несущей способности, n/a если расчёт остановлен раньше. Силы в рядах: при опубликованном моменте CBFEM, ряды сверху вниз.", "",
          "| № | t, мм | Болт | CBFEM, кНм | Причина IDEA | Первый предел, кНм | Отклонение | Определяет | По болту, кНм | "
          "Отклонение | Силы в рядах, кН: наши | IDEA | Узлов | Время, с |",
          "|" + "---|" * 14]
    for r in rows:
        ours = " / ".join(f(v, ".0f") for v in r["rows_at_M_cbfem"])
        idea = " / ".join(f(v, ".0f") for v in (r["rows_idea"] or []))
        md.append(f"| {r['combo']} | {r['t']:g} | M{r['d']:g} | {r['M_cbfem']:g} | {r['idea_collapse']} | {f(r['M_first'])} | "
                  f"{pct(r['M_first'], r['M_cbfem'])} | {r['first_limit']} | {f(r['M_bolt'])} | "
                  f"{pct(r['M_bolt'], r['M_cbfem'])} | {ours} | {idea} | {r['nodes']} | {r['seconds']:.0f} |")
    stress = [r for r in rows if any(r["weld_stress_reached"].values())]
    if stress:
        md += ["", "## Напряжения шва", "",
               "Расчёты выполнены с описанием узла, в котором расчёт останавливали ещё и напряжения шва по участку 10 мм: "
               "|σ⊥| ≤ 0.9·fu/γM2 = 352.8 МПа и σw,Ed ≤ fu/(βw·γM2) = 435.6 МПа. В таблице эталона использование швов IDEA "
               "равно 98.0-98.6 % в 298 комбинациях из 300 при моментах от 124 до 642 кНм, то есть шов в IDEA течёт и "
               "расчёт не останавливает. Поэтому в описании узла пределом шва оставлена пластическая деформация 5 %, как "
               "в эталоне швов. Модель от пределов шва не зависит, первый предел нового описания взят из тех же расчётов "
               "(`limit.by_criterion` в `result.json`). Поле `limit.governing` в этих файлах относится к прежнему "
               "описанию.", "",
               "Момент, при котором напряжение достигает предела в самом нагруженном участке шва, к моменту CBFEM:", "",
               "| № | Болт | σ⊥ по модулю 352.8 МПа | σw,Ed 435.6 МПа | Первый предел |", "|---|---|---|---|---|"]
        for r in stress:
            w = r["weld_stress_reached"]
            md.append(f"| {r['combo']} | M{r['d']:g} | {f(w['normal_stress'], '.3f')} | {f(w['equivalent_stress'], '.3f')} | "
                      f"{f(r['M_first'] / r['M_cbfem'], '.3f')} |")
    path = dest / "comparison.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", type=int, nargs="*", default=DEFAULT)
    ap.add_argument("--out", type=Path, default=Path("runs/ep_verify"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    known = [c for g in GROUPS.values() for c in g]
    if args.report:
        print(report(args.out, args.report, known))
        return
    combos = DEFAULT + [c for c in known if c not in DEFAULT] if args.all else args.cases
    if unknown := set(combos) - set(known):
        sys.exit(f"нет таких комбинаций в GROUPS: {sorted(unknown)}")
    cases = [end_plate(c) for c in combos]
    jobs = [(c, args.out / c["name"], args.threads, args.reuse) for c in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        docs = list(pool.map(_run, jobs))
    rows = [row(c, d) for c, d in zip(cases, docs)]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "verification.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(table(rows))


if __name__ == "__main__":
    main()
