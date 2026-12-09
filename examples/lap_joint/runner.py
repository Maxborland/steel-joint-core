"""Runs lap-joint cases through the core in parallel processes and turns results into table rows."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from steeljoint import analyze


def _run(job):
    case, out = job
    out = Path(out)
    doc = analyze(case, out)
    (out / "result.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    for big in ("model.dat", "model.frd"):  # raw solver output, tens of MB per run; result.json keeps what matters
        (out / big).unlink(missing_ok=True)
    return doc


def run_all(jobs: list[tuple[dict, Path]], workers: int = 3) -> list[dict]:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run, jobs))


def _equilibrium_error(eq: dict | None) -> float | None:
    """Largest of all equilibrium terms; also right for results written before max_error included the moment."""
    if not eq:
        return None
    return max([eq["reaction_force_error"], eq["reaction_moment_error"], eq["weld_force_residual"],
                *eq["part_force_residual"].values()])


def row(case: dict, doc: dict) -> dict:
    """Resistance of the full joint from the limit multiplier of the modelled part."""
    bench = case["benchmark"]
    cm, cbfem = bench["published_kN"]["CM"], bench["published_kN"]["CBFEM"]
    unit = sum(a["F"][0] for a in case["combinations"][0]["loads"]) * bench["symmetry_factor"] / 1000
    lim = doc.get("limit", {})
    m = lim.get("multiplier")
    ours = m * unit if m is not None else None
    by = lim.get("by_criterion", {})
    m_stress, m_strain = by.get("weld.equivalent_stress"), by.get("weld.plastic_strain")
    gov = lim.get("governing") or {}
    return {
        "case": bench["case"], "weld_model": doc["solver"]["weld_model"],
        "ours_kN": ours, "CM_kN": cm, "CBFEM_kN": cbfem,
        "dev_CM_percent": 100 * (ours / cm - 1) if ours and cm else None,
        "dev_CBFEM_percent": 100 * (ours / cbfem - 1) if ours and cbfem else None,
        "status": doc["status"], "converged_to_limit": m is not None,
        "governing": f"{gov.get('id')} seg {gov.get('segment')} {gov.get('criterion')}" if gov else None,
        "equilibrium_error": _equilibrium_error(doc.get("equilibrium")),
        "weld_peeq_max": max((w["max_plastic_strain"]["value"] for w in doc.get("welds", [])), default=None),
        "plate_peeq_max": max((p["max_plastic_strain"]["value"] for p in doc.get("plates", [])), default=None),
        "nodes": doc["solver"]["mesh"]["nodes"], "seconds": doc["solver"]["seconds"],
        "last_converged_multiplier": lim.get("last_converged_multiplier"),
        "stress_kN": m_stress * unit if m_stress else None, "strain_kN": m_strain * unit if m_strain else None,
        "plate_strain_kN": by.get("plate.plastic_strain") and by["plate.plastic_strain"] * unit,
    }


def emit(text: str):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles and redirects default to cp1251, which lacks σ, ε
    print(text)


def fmt(v, spec):
    return "n/a" if v is None else format(v, spec)


def dev(v, ref):
    return "n/a" if v is None or not ref else f"{100 * (v / ref - 1):+.1f}"


def table(rows: list[dict]) -> str:
    head = ("| Случай | Модель шва | CM, кН | CBFEM, кН | F по первому пределу, кН | к CM, % | к CBFEM, % | "
            "Первый предел | F по εpl шва 5 %, кН | к CM, % | к CBFEM, % | Ошибка равновесия | Сошлось | с |")
    lines = [head, "|" + "---|" * 14]
    for r in rows:
        lines.append(
            f"| {r['case']} | {r['weld_model']} | {r['CM_kN']} | {r['CBFEM_kN']} | {fmt(r['ours_kN'], '.1f')} | "
            f"{dev(r['ours_kN'], r['CM_kN'])} | {dev(r['ours_kN'], r['CBFEM_kN'])} | {r['governing']} | "
            f"{fmt(r['strain_kN'], '.1f')} | {dev(r['strain_kN'], r['CM_kN'])} | {dev(r['strain_kN'], r['CBFEM_kN'])} | "
            f"{fmt(r['equilibrium_error'], '.1e')} | {'да' if r['converged_to_limit'] else 'нет: ' + r['status']} | "
            f"{fmt(r['seconds'], '.0f')} |")
    return "\n".join(lines)
