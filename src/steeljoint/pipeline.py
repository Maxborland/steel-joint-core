"""The five stages in sequence. Plain function over plain data so a server can call it the same way as the CLI.

Two solvers produce the same list of component states: CalculiX on the solid model (assemble, run_ccx, results)
and the shell solver (shellfe). Checks, the limit search and the result document are shared.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

from .checks import attach_checks, crossings, find_limit
from .joint import Joint, parse_joint

SCHEMA_VERSION = 1


def analyze(data: dict, workdir: Path, solver: str | None = None) -> dict:
    """Run one joint description end to end and return the result document (see README, "Выход").
    solver overrides analysis.solver of the input ("ccx" or "shell")."""
    joint = parse_joint(data)
    if solver is not None and solver != joint.analysis.solver:
        joint = dataclasses.replace(joint, analysis=dataclasses.replace(joint.analysis, solver=solver))
    run = _run_shell(joint) if joint.analysis.solver == "shell" else _run_ccx(joint, Path(workdir))
    return _document(joint, run)


def _run_ccx(joint: Joint, workdir: Path) -> dict:
    from .assemble import assemble
    from .results import extract_state, parse_dat
    from .solver import run_ccx

    an = joint.analysis
    fe = assemble(joint, workdir)
    run = run_ccx(fe.inp_path, threads=an.threads)
    dat = fe.inp_path.with_suffix(".dat")
    increments = [inc for inc in (parse_dat(dat) if dat.exists() else []) if inc.forces]
    preload = [inc for inc in increments if inc.time <= fe.load_start + 1e-9]
    states = [extract_state(fe, joint, inc) for inc in increments if inc.time > fe.load_start + 1e-9]
    for st in states:
        attach_checks(st, joint)
    last_time = states[-1]["time"] if states else 0.0
    converged = run.finished and abs(last_time - fe.load_start - 1.0) < 1e-4
    pre = None
    if fe.load_start > 0 and preload and abs(preload[-1].time - fe.load_start) < 1e-4:
        # end of the preload step, before any external load: the state the preload alone produces
        pre = extract_state(fe, joint, preload[-1])
        attach_checks(pre, joint)
    return {
        "program": "CalculiX", "states": states, "converged": converged, "preload_step": fe.load_start > 0,
        "preload_state": pre, "warnings": fe.warnings,
        "solver": {"program": "CalculiX", "version": run.version, "finished": run.finished, "converged": converged,
                   "message": run.message, "output_increments": len(states), "last_time": last_time,
                   "seconds": round(run.seconds, 1), "threads": an.threads, "weld_model": an.weld_model,
                   "preload_step": fe.load_start > 0,
                   "mesh": {**fe.stats, "size": an.mesh.size, "weld_size": an.mesh.weld_size,
                            "plate_layers": an.mesh.plate_layers, "plate_element": an.mesh.plate_element,
                            "weld_divisions": an.mesh.weld_divisions}},
    }


def _run_shell(joint: Joint) -> dict:
    from .shellfe import run_joint

    return run_joint(joint)


def _document(joint: Joint, run: dict) -> dict:
    an = joint.analysis
    states, converged, program = run["states"], run["converged"], run["program"]
    doc = {
        "schema_version": SCHEMA_VERSION,
        "joint": joint.name,
        "mode": an.mode,
        "combination": an.combination,
        "units": {"length": "mm", "force": "N", "stress": "MPa", "moment": "N*mm"},
        "converged": converged,
    }
    history = [{"multiplier": st["multiplier"], "max_utilization": st["max_utilization"],
                "governing": _short(st["governing"]), "by_criterion": st["utilization_by_criterion"],
                "equilibrium_error": st["equilibrium"]["max_error"],
                "bolts": [{k: b[k] for k in ("id", "tension", "shear")} for b in st["bolts"]],
                "contacts": [{k: c[k] for k in ("id", "normal_force", "shear_force")} for c in st["contacts"]]}
               for st in states]

    if an.mode == "forces":
        state = states[-1] if states else None
        doc["status"] = "ok" if converged else "solver_stopped"
        if not converged:
            doc["note"] = (f"{program} остановился до полной нагрузки; ниже результаты последнего сошедшегося "
                           f"приращения, множитель {state['multiplier']:.4g}" if state else
                           f"{program} не дал ни одного сошедшегося приращения")
    else:
        state, info = find_limit(states)
        if state is not None:
            attach_checks(state, joint)
            doc["status"] = "limit_reached"
            doc["limit"] = {"multiplier": info["multiplier"], "governing": _short(info["governing"]),
                            "bracket": info["bracket"], "bracket_utilization": info["bracket_utilization"],
                            "by_criterion": crossings(states)}
            if run.get("limit_note"):
                doc["note"] = run["limit_note"]
        else:
            state = states[-1] if states else None
            m = state["multiplier"] if state else 0.0
            if converged:
                doc["status"] = "limit_not_reached"
                doc["note"] = f"ни одно предельное состояние не достигнуто до множителя {m:.4g} (max_multiplier)"
            else:
                doc["status"] = "solver_stopped"
                doc["note"] = (f"{program} перестал сходиться при множителе {m:.4g} раньше, чем достигнуто какое-либо "
                               "предельное состояние; это последний сошедшийся множитель, а не сопротивление узла")
            doc["limit"] = {"multiplier": None, "last_converged_multiplier": m, "governing": None,
                            "by_criterion": crossings(states)}

    if state is not None:
        doc["multiplier"] = state["multiplier"]
        doc["max_utilization"] = state["max_utilization"]
        doc["governing"] = _short(state["governing"])
        for key in ("welds", "plates", "supports", "bolts", "contacts", "equilibrium"):
            doc[key] = state[key]
    if run["preload_step"]:
        pre = run["preload_state"]
        doc["preload_state"] = None if pre is None else {k: pre[k] for k in ("bolts", "contacts", "equilibrium")}
    doc["history"] = history
    doc["solver"] = run["solver"]
    doc["warnings"] = run["warnings"]
    doc["assumptions"] = list(joint.assumptions)
    return doc


def _short(item: dict | None) -> dict | None:
    if item is None:
        return None
    return {k: item[k] for k in ("component", "id", "segment", "criterion", "value", "limit", "utilization", "location")
            if k in item}
