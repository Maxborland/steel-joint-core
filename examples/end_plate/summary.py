"""Summary of a verify_shell.py table over the published combinations: deviation from CBFEM by group.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe examples/end_plate/summary.py runs/ep_shell/table_300.json [other.json]
     ... summary.py table.json --report results/end_plate   (writes comparison.md and a copy of the table there)

With two tables the second is compared with the first, combination by combination.
"""
from __future__ import annotations

import collections
import json
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load(path) -> dict:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["rows"]
    return {r["combo"]: r for r in rows if "error" not in r and r.get("M_first")}


def dev(r) -> float:
    return 100 * (r["M_first"] / r["M_cbfem"] - 1)


def line(values) -> str:
    return (f"n = {len(values):3d}  среднее {st.mean(values):+5.1f} %  среднее |.| {st.mean(map(abs, values)):4.1f} %  "
            f"от {min(values):+5.1f} до {max(values):+5.1f} %  в ±5 %: {sum(abs(v) <= 5 for v in values):3d}  "
            f"в ±10 %: {sum(abs(v) <= 10 for v in values):3d}")


def groups(rows, key, title):
    g = collections.defaultdict(list)
    for r in rows.values():
        g[key(r)].append(dev(r))
    print(title)
    for k in sorted(g, key=str):
        print(f"  {k!s:28s} {line(g[k])}")


def report(path, rows, ref, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.json").write_bytes(Path(path).read_bytes())
    d = [dev(r) for r in rows.values()]
    cm = [100 * (ref[c]["M_cm"] / r["M_cbfem"] - 1) for c, r in rows.items()]
    md = ["# Торцевая пластина: 300 опубликованных комбинаций, оболочечный решатель", "",
          "Эталон: момент сопротивления CBFEM из таблицы отчёта (references/end-plates.md). "
          "Отклонение = наш момент / CBFEM − 1.", "",
          "| | Среднее | Среднее по модулю | Диапазон | В ±5 % | В ±10 % |", "|---|---|---|---|---|---|",
          f"| Наш расчёт | {st.mean(d):+.1f} % | {st.mean(map(abs, d)):.1f} % | {min(d):+.1f}…{max(d):+.1f} % | "
          f"{sum(abs(v) <= 5 for v in d)} | {sum(abs(v) <= 10 for v in d)} |",
          f"| Ручной расчёт из отчёта | {st.mean(cm):+.1f} % | {st.mean(map(abs, cm)):.1f} % | "
          f"{min(cm):+.1f}…{max(cm):+.1f} % | {sum(abs(v) <= 5 for v in cm)} | {sum(abs(v) <= 10 for v in cm)} |", "",
          f"Посчитано {len(rows)} из {len(ref)}. Время на случай: среднее "
          f"{st.mean(r['seconds'] for r in rows.values()):.1f} с, наибольшее "
          f"{max(r['seconds'] for r in rows.values()):.1f} с.", "",
          "Повторить: `.venv/Scripts/python.exe examples/end_plate/verify_shell.py --all --json runs/ep_shell/table.json`, "
          "затем `examples/end_plate/summary.py runs/ep_shell/table.json --report results/end_plate`.", "",
          "| № | t, мм | Болт | Наш, кНм | CBFEM, кНм | Ручной, кНм | Отклонение | Наш критерий | Мода CBFEM |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in sorted(rows):
        r = rows[c]
        md.append(f"| {c} | {r['t']:g} | M{r['d']} | {r['M_first']:.1f} | {r['M_cbfem']:g} | {ref[c]['M_cm']:g} | "
                  f"{dev(r):+.1f} % | {r['governing']} | {ref[c]['cbfem_mode']} |")
    (out / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"отчёт: {out / 'comparison.md'}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ref = {c["combo"]: c["xlsx"] for c in
           json.loads((REPO / "references/data/end_plates_cases.json").read_text(encoding="utf-8"))["cases"]}
    args = sys.argv[1:]
    out = None
    if "--report" in args:
        i = args.index("--report")
        out = Path(args[i + 1])
        del args[i:i + 2]
    tables = [load(p) for p in args]
    if out:
        report(args[0], tables[0], ref, out)
        return
    for path, rows in zip(args, tables):
        print(f"== {path}")
        print(f"  все                          {line([dev(r) for r in rows.values()])}")
        cm = [100 * (ref[c]["M_cm"] / r["M_cbfem"] - 1) for c, r in rows.items()]
        print(f"  ручной расчёт против CBFEM   {line(cm)}")
        groups(rows, lambda r: f"t = {r['t']:g}", "по толщине пластины")
        groups(rows, lambda r: f"M{r['d']}", "по болту")
        groups(rows, lambda r: r["governing"].split()[0], "по нашему критерию")
        groups(rows, lambda r: f"IDEA mode {ref[r['combo']]['cbfem_mode']}", "по моде CBFEM")
        sec = [r["seconds"] for r in rows.values()]
        print(f"  время на случай: среднее {st.mean(sec):.1f} с, наибольшее {max(sec):.1f} с")
    if len(tables) == 2:
        a, b = tables
        both = sorted(set(a) & set(b))
        moved = [c for c in both if abs(b[c]["M_first"] / a[c]["M_first"] - 1) > 1e-3]
        print(f"== изменилось больше чем на 0,1 %: {len(moved)} из {len(both)}")
        worse = [c for c in moved if abs(dev(b[c])) > abs(dev(a[c])) + 0.5]
        print(f"  стало дальше от CBFEM больше чем на 0,5 п.п.: {len(worse)}: "
              + ", ".join(f"{c} ({dev(a[c]):+.1f} → {dev(b[c]):+.1f})" for c in worse[:20]))


if __name__ == "__main__":
    main()
