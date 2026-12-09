"""Verification A: every row of the IDEA lap-joint tables 4.1.1, 4.1.2 and 4.1.3 on the shell solver.

Run:  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/Scripts/python.exe examples/lap_joint/verify_shell.py
      (options: --only T100 L50 ..., --tables 4.1.2, --weld-hardening, --set cover_width=500 ..., --json out, -h)

One model, one weld law and one criterion for every row:
- geometry: cases.lap_joint (half of the symmetric double lap) with the dimensions of cases.SCHEME_SHELL, one set
  per table; the page gives no numbers besides the 500 mm between the parallel welds of its model, so the rest are
  ours (see sensitivity_shell.py for their influence);
- weld: throat stations, J2 on (sigma_perp, tau_perp, tau_par) with yield fu/(beta_w gamma_M2) = 360 MPa and
  linear hardening WELD_HARDENING (calibrated on table 4.1.2, see cases.WELD_HARDENING_SHELL), strain = relative
  displacement / throat;
- stop criterion: plastic strain 5 % in a weld station or in a plate, the CBFEM plate limit applied to the weld as
  well; the page obtains F_Rd with "Stop at limit strain" and says the limiting plastic strain is reached in the
  weld. Stress checks are left out: on the page they are checks after the run, not what stops it.
- no contact between cover and main plate (IDEA adds contact only as a separate user operation); --contact adds it.
F_Rd = limit multiplier x F_Rd(CM) of the table, because the half model is loaded with F_Rd(CM)/2.

The result file (--json, default runs/verify_shell/table.json) is rewritten after every row, so an interrupted or
failing run keeps the rows done so far; a row that raises is recorded with its error and the run goes on.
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

from cases import SCHEME_SHELL, WELD_HARDENING_SHELL, lap_joint  # noqa: E402
from steeljoint.pipeline import analyze  # noqa: E402

REF = json.loads((REPO / "references/data/weld_lap_joint.json").read_text(encoding="utf-8"))
TABLES = ("4.1.1", "4.1.2", "4.1.3")


def rows():
    for r in REF["table_4_1_1_parallel"]:
        yield "4.1.1", 0, r["L"], r["CM"], r["CBFEM"]
    for r in REF["table_4_1_2_transverse"]:
        yield "4.1.2", r["L"], 0, r["CM"], r["CBFEM"]
    for r in REF["table_4_1_3_grouped"]:
        yield "4.1.3", r["Lt"], r["Lp"], r["CM"], r["CBFEM"]


def case_doc(t, p, *, hardening=WELD_HARDENING_SHELL, weld_limit=0.05, plate_limit=True, contact=False,
             weld_slab=1.0, weld_size=50.0, geometry=None) -> dict:
    geo = {**SCHEME_SHELL[table_of(t, p)], **(geometry or {})}
    doc = lap_joint(t, p, contact=contact, weld_hardening=hardening, **geo)
    # the half main plate carries half the joint force along its own centroid line (uniform stress over the full
    # main plate); the case files pull at the symmetry plane z = 0, which adds a moment F t/4 at the loaded end and,
    # in the shell model, local yielding there that governed the longest welds
    doc["load_points"][0]["point"][2] = doc["parts"][0]["thickness"] / 2
    doc["limits"] = {"weld_plastic_strain": weld_limit}
    if plate_limit:
        doc["limits"]["plate_plastic_strain"] = 0.05
    doc["analysis"].update({"solver": "shell", "mode": "limit", "max_multiplier": 1.6, "increments": 16,
                            "shell": {"weld_slab": weld_slab, "weld_size": weld_size}})
    return doc


def table_of(t, p) -> str:
    return "4.1.3" if t and p else ("4.1.2" if t else "4.1.1")


def name(t, p):
    return (f"T{t:g}" if t else "") + (f"L{p:g}" if p else "")


def run_row(tab, t, p, cm, idea, **kw) -> dict:
    rec = {"table": tab, "case": name(t, p), "CM": cm, "IDEA": idea, "ours": None}
    t0 = time.perf_counter()
    try:
        res = analyze(case_doc(t, p, **kw), Path("."), solver="shell")
    except Exception as e:  # one failing row must not lose the table
        rec.update(status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=3),
                   seconds=round(time.perf_counter() - t0, 2))
        return rec
    lim = res.get("limit") or {}
    m = lim.get("multiplier")
    g = lim.get("governing") or {}
    sh = res["solver"]["shell"]
    rec.update(ours=m * cm if m is not None else None, status=res["status"],
               governing=f"{g.get('component')} {g.get('id')} [{g.get('segment', '-')}] {g.get('criterion')}" if g else None,
               governing_component=g.get("component"), seconds=round(time.perf_counter() - t0, 2),
               solver_seconds=sh["seconds"]["total"], equilibrium_error=res.get("equilibrium", {}).get("max_error"),
               nodes=res["solver"]["mesh"]["nodes"], stats=sh["stats"])
    if m is None:  # no limit state: the last converged load is a lower bound
        rec["lower_bound"] = (res.get("multiplier") or 0.0) * cm
    return rec


def line(r) -> str:
    head = f"{r['table']:6} {r['case']:10} {r['CM']:6.0f} {r['IDEA']:6.0f}"
    if r["status"] == "error":
        return f"{head} {'ошибка':>7}  {r['error'][:90]}"
    if r["ours"] is None:
        lb = r["lower_bound"]
        return (f"{head} {'>' + format(lb, '.1f'):>7} {100 * (lb / r['IDEA'] - 1):+8.1f}% {100 * lb / r['CM']:6.1f}% "
                f"{100 * r['IDEA'] / r['CM']:7.1f}%  {'нет равновесия выше (' + r['status'] + ')':34} {r['seconds']:5.2f}")
    return (f"{head} {r['ours']:7.1f} {100 * (r['ours'] / r['IDEA'] - 1):+8.1f}% {100 * r['ours'] / r['CM']:6.1f}% "
            f"{100 * r['IDEA'] / r['CM']:7.1f}%  {r['governing']:34} {r['seconds']:5.2f}")


HEAD = (f"{'табл.':6} {'случай':10} {'CM':>6} {'IDEA':>6} {'наш':>7} {'наш/IDEA':>9} {'наш/CM':>7} {'IDEA/CM':>8}  "
        f"{'определяет':34} {'с':>5}")


def summary(out: list[dict]) -> list[str]:
    lines = []
    for tab in TABLES:
        part = [r for r in out if r["table"] == tab]
        if not part:
            continue
        done = [r for r in part if r["ours"] is not None]
        d = [100 * (r["ours"] / r["IDEA"] - 1) for r in done]
        text = f"{tab}: строк {len(part)}, с пределом {len(done)}"
        if d:
            text += (f"; отклонение от IDEA от {min(d):+.1f} до {max(d):+.1f} %, среднее {sum(d) / len(d):+.1f} %, "
                     f"среднее по модулю {sum(map(abs, d)) / len(d):.1f} %")
        plates = [r["case"] for r in done if r.get("governing_component") == "plate"]
        if plates:
            text += f"; раньше шва течёт пластина: {', '.join(plates)}"
        bad = [r["case"] for r in part if r["ours"] is None]
        if bad:
            text += f"; без предела или с ошибкой: {', '.join(bad)}"
        lines.append(text)
    if out:
        secs = [r["seconds"] for r in out]
        lines.append(f"время: всего {sum(secs):.1f} с, на строку от {min(secs):.2f} до {max(secs):.2f} с "
                     "(первая строка включает загрузку модулей)")
    return lines


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contact", action="store_true", help="контакт накладки с основной пластиной")
    ap.add_argument("--weld-slab", type=float, default=1.0, help="толщина слоя шва в долях катета a (деформация = смещение / (k a))")
    ap.add_argument("--weld-size", type=float, default=50.0,
                    help="наибольший шаг станций шва, мм (станции не реже сетки более мелкой из пластин)")
    ap.add_argument("--weld-hardening", type=float, default=WELD_HARDENING_SHELL,
                    help=f"упрочнение шва, МПа на единицу пластической деформации (по умолчанию {WELD_HARDENING_SHELL:g})")
    ap.add_argument("--weld-limit", type=float, default=0.05, help="предел пластической деформации шва")
    ap.add_argument("--weld-only", action="store_true", help="без предела пластин")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="изменить размер схемы (cover_width, main_margin, cover_free, main_free, overlap)")
    ap.add_argument("--only", nargs="*", help="только эти случаи (T100, L50, T100L200 ...)")
    ap.add_argument("--tables", nargs="*", choices=TABLES, help="только эти таблицы")
    ap.add_argument("--json", type=Path, default=REPO / "runs/verify_shell/table.json",
                    help="файл результатов, переписывается после каждой строки")
    args = ap.parse_args(argv)
    geometry = {k: float(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    kw = dict(hardening=args.weld_hardening, weld_limit=args.weld_limit, plate_limit=not args.weld_only,
              contact=args.contact, weld_slab=args.weld_slab, weld_size=args.weld_size, geometry=geometry)
    params = {**kw, "scheme": {tab: {**g, **geometry} for tab, g in SCHEME_SHELL.items()}}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    print(HEAD)
    print("-" * len(HEAD))
    out = []
    for row in rows():
        tab, t, p = row[:3]
        if (args.only and name(t, p) not in args.only) or (args.tables and tab not in args.tables):
            continue
        rec = run_row(*row, **kw)
        out.append(rec)
        print(line(rec), flush=True)
        args.json.write_text(json.dumps({"params": params, "rows": out}, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print()
    print("\n".join(summary(out)))
    print(f"параметры: {json.dumps(params, ensure_ascii=False)}")
    print(f"результаты: {args.json}")


if __name__ == "__main__":
    main()
