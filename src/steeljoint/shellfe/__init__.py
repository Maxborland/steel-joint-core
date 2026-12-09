"""Shell solver: plates as 4-node shells at their mid-surfaces, welds, bolts and contact as point links, Newton with
PARDISO. Builds its model from the same Joint as the CalculiX solver and returns the same component states, so the
pipeline makes the same result document from either (pipeline._document).

Modules: material (modal J2 return map), kernels (numba loops, cached on disk), shell (element), links (bolt springs,
bearing, contact, weld stations), system (constraints, sparse assembly, Newton), mesh (gmsh quads with weld lines and
bolt circles on nodes), build (model from Joint), state (component results), run (load stepping and limit search).
"""
from __future__ import annotations

VERSION = "1"


def run_joint(joint) -> dict:
    """Solve one joint with the shell solver; the solver part of the pipeline's run record."""
    import numba

    from .run import run

    an = joint.analysis
    st = an.shell
    r = run(joint, st)
    b = r.built
    states = r.states
    limit_stop = an.mode == "limit" and states and states[-1]["max_utilization"] >= 1.0
    weld_stations = sum(len(w.group.dofs) for w in b.welds)
    plate_elements = sum(len(pm.quads) for pm in b.plates.values())
    sizes = sorted({round(pm.size, 3) for pm in b.plates.values()})
    secs = {k: round(v, 3) for k, v in r.seconds.items()}
    return {
        "program": "Оболочечный решатель", "states": states, "converged": r.converged,
        "preload_step": any(bm.bolt.preload for bm in b.bolts), "preload_state": r.preload_state,
        "warnings": list(b.warnings), "limit_note": ("расчёт остановлен на первом достигнутом пределе; множители остальных "
                                       "критериев после него не прослеживались") if limit_stop else None,
        "solver": {
            "program": "steeljoint.shellfe", "version": VERSION, "finished": r.converged, "converged": r.converged,
            "message": r.message, "output_increments": len(states),
            "last_time": states[-1]["multiplier"] if states else 0.0, "seconds": round(r.seconds["total"], 2),
            "threads": numba.get_num_threads(), "weld_model": "throat_stations", "preload_step": bool(r.preload_state),
            "mesh": {"nodes": len(b.model.xyz), "elements": plate_elements + weld_stations,
                     "element_types": {"S4 (MITC4 + EAS4)": plate_elements, "weld station": weld_stations},
                     "plate_elements": plate_elements, "weld_elements": weld_stations,
                     "size": sizes[0] if len(sizes) == 1 else sizes, "weld_size": st.weld_size,
                     "plate_layers": "2 x 2 Gauss + 2 faces", "plate_element": "S4",
                     "weld_divisions": 1},
            "shell": {"settings": {k: getattr(st, k) for k in st.__dataclass_fields__},
                      "plate_sizes": {pid: round(pm.size, 3) for pid, pm in b.plates.items()},
                      "subdivided_plates": [pid for pid, pm in b.plates.items() if pm.subdivided],
                      "member_joins": [f"{j.a} -> {j.b}" for j in b.joins], "joined_nodes": b.joined_nodes,
                      "welds_replaced_by_joins": b.skipped_welds,
                      "stats": r.stats, "seconds": secs},
        },
    }
