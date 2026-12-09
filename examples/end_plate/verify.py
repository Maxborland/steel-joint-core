"""Verification table for benchmark 2 (bolted end plate) from actual runs of the example files.

For each case: our resistance (the first limit state reached: bolt Ft,Rd, plate strain 5 %, weld stress) and
the moment at which the first bolt reaches Ft,Rd, both against the published "Resistance CBFEM"; bolt-row forces
at M = M_CBFEM against the IDEA labels; as secondary evidence the bolt, weld and plate utilisations at our
resistance against the published IDEA utilisations.

Run: .venv/Scripts/python.exe examples/end_plate/verify.py [--cases 164 3 ... | --all] [--out runs/ep_verify]
     [--workers 2] [--reuse]
     (default cases: one per group of the first mode-3 row of the CM, combination 164 first; --all: every
     combination with published row forces; --reuse takes result.json of a case already run in --out)
"""
import argparse
import json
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


def row(case: dict, doc: dict) -> dict:
    ref = case["benchmark"]["reference"]
    hist = doc["history"]
    lim = doc["limit"]
    m_first, m_bolt = lim.get("multiplier"), lim["by_criterion"].get("bolt.tension")
    # half model: one bolt of each row, so the row force is twice the bolt tension
    rows = [_at(hist, 1.0, lambda h, k=k: 2 * h["bolts"][k]["tension"] / 1000) for k in range(len(ref["row_heights"]))]
    by = lambda key: (lambda h: h["by_criterion"].get(key) or 0.0)
    gov = lim.get("governing") or {}
    return {
        "combo": ref["combo"], "group": ref["mode3_row_cm"], "t": ref["t"], "d": ref["d"],
        "M_cbfem": ref["M_cbfem"], "M_cm": ref["M_cm"], "idea_collapse": ref["idea_collapse"],
        "M_first": m_first * ref["M_cbfem"] if m_first else None,
        "first_limit": f"{gov.get('component')} {gov.get('id')} {gov.get('criterion')}" if gov else doc["status"],
        "M_bolt": m_bolt * ref["M_cbfem"] if m_bolt else None,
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", type=int, nargs="*", default=DEFAULT)
    ap.add_argument("--out", type=Path, default=Path("runs/ep_verify"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    known = [c for g in GROUPS.values() for c in g]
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
