"""Check F: lap joint with a 100 mm transverse fillet weld, a = 3 mm (examples/lap_joint/lap_T100.json, half model,
joint force = 2 x model force).

References: solid ccx core 131.8 kN at the first limit (weld normal stress, |sigma_perp| = 259.2 MPa) and 154.3 kN at
sigma_w,eq = 360 MPa; segment Fx at the first limit (solid, N, 10 segments of 10 mm); IDEA StatiCa published
CM 153 kN, CBFEM 159 kN (references/data/weld_lap_joint.json).

Run: .venv/Scripts/python.exe prototypes/fast_shell/check_f_lap.py [size_factor ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np

from fastcommon import REPO, RUNS, save
from build import analyze
from build_weld import add_welds
from steeljoint.joint import parse_joint

CASE = REPO / "examples" / "lap_joint" / "lap_T100.json"
SOLID_FIRST_kN, SOLID_EQ_kN = 131.8, 154.3
SOLID_SEG = [7692.6, 6750.2, 6526.8, 6066.0, 5839.6, 5930.5, 6181.4, 6451.8, 6864.4, 7602.7]


def at(states, lam, fn):
    ms = [s["multiplier"] for s in states]
    k = int(np.searchsorted(ms, lam))
    k = min(max(k, 1), len(ms) - 1)
    t = (lam - ms[k - 1]) / (ms[k] - ms[k - 1])
    return (1 - t) * np.asarray(fn(states[k - 1])) + t * np.asarray(fn(states[k]))


def run(size_factor):
    doc = json.loads(CASE.read_text(encoding="utf-8"))
    joint = parse_joint(doc)
    force = abs(doc["combinations"][0]["loads"][0]["F"][0])
    sym = doc["benchmark"]["symmetry_factor"]
    res = analyze(joint, washer="rigid", size_factor=size_factor, weld_builder=add_welds)
    cr = res["crossings"]
    kN = {k: (None if v is None else v * force * sym / 1000) for k, v in cr.items()}
    first = min((v, k) for k, v in kN.items() if v is not None)
    seg = at(res["states"], cr[first[1]] / 1.0 if first else 0, lambda s: [g["force"][0] for g in s["welds"][0]["segments"]])
    share = seg / seg.sum()
    sol = np.array(SOLID_SEG)
    out = {"size_factor": size_factor, "first_limit": first[1], "first_limit_kN": first[0], "by_criterion_kN": kN,
           "dev_first_limit_percent": 100 * (first[0] / SOLID_FIRST_kN - 1),
           "dev_equivalent_percent": None if kN.get("weld.equivalent_stress") is None else 100 * (kN["weld.equivalent_stress"] / SOLID_EQ_kN - 1),
           "segment_Fx_at_first_N": seg.round(1).tolist(), "segment_share_percent": (100 * share).round(2).tolist(),
           "solid_share_percent": (100 * sol / sol.sum()).round(2).tolist(),
           "end_share_percent": float(100 * share[0]), "max_share_dev_points": float(100 * np.abs(share - sol / sol.sum()).max()),
           "stop": res["stop"], "nodes": res["nodes"], "shell_elements": res["shell_elements"], "equations": res["equations"],
           "increments": res["stats"]["load_increments"], "newton_iterations": res["stats"]["newton_iterations"],
           "timing_s": {k: (round(v, 3) if isinstance(v, float) else {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in res["timing"].items()},
           "history": [{"joint_kN": s["multiplier"] * force * sym / 1000, "by_criterion": s["utilization_by_criterion"]} for s in res["states"]]}
    return out


def main():
    sfs = [float(a) for a in sys.argv[1:]] or [1.0]
    out = {}
    for sf in sfs:
        r = run(sf)
        out[f"size_{sf:g}"] = r
        print(json.dumps({k: v for k, v in r.items() if k != "history"}, ensure_ascii=False, default=float))
    save(RUNS / "check_f" / ("summary.json" if sfs == [1.0] else "summary_" + "_".join(f"{s:g}" for s in sfs) + ".json"), out)


if __name__ == "__main__":
    main()
