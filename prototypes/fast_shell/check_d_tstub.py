"""Check D: back-to-back T-stub on two M16 bolts with frictionless contact (prototypes/ccx_shell/tstub_bolted.py:
same joint document, so the same geometry, materials, limits, load control 24 increments up to 1.2 x 100 kN).

Reference (solid core, C3D20R, runs/proto_shell/tstub/summary.json): first limit 90.5 kN (5 % plastic strain in
F2), bolt tension limit 92.9 kN, sum of bolt tensions at F = 50 kN 96 430 N, contact 46 430 N; 66.7 s, 19 638
equations. Variants: mesh x 0.5 and x 2 (all sizes), washer link rigid instead of distributing.

Run: .venv/Scripts/python.exe prototypes/fast_shell/check_d_tstub.py [variant ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np

from fastcommon import REPO, RUNS, save

sys.path.insert(0, str(REPO / "prototypes" / "ccx_shell"))
sys.path.insert(0, str(REPO / "examples" / "bolted"))
from tstub_bolted import UNIT, tstub_doc  # noqa: E402

from build import analyze  # noqa: E402
from steeljoint.joint import parse_joint  # noqa: E402

VARIANTS = {"base": {}, "fine": {"size_factor": 0.5}, "coarse": {"size_factor": 2.0}, "rigid_washer": {"washer": "rigid"},
            "rigid_fine": {"washer": "rigid", "size_factor": 0.5}, "rigid_coarse": {"washer": "rigid", "size_factor": 2.0}}


def at(states, mult, f):
    ms = np.array([s["multiplier"] for s in states])
    vs = np.array([f(s) for s in states])
    return float(np.interp(mult, np.concatenate([[0.0], ms]), np.concatenate([[vs[0] * 0], vs]))) if ms[-1] >= mult else None


def summarize(res) -> dict:
    st = res["states"]
    cr = res["crossings"]
    hits = {k: v for k, v in cr.items() if v is not None}
    first = min(hits, key=hits.get) if hits else None
    return {"first_limit": first, "first_limit_kN": hits[first] * UNIT / 1000 if first else None,
            "by_criterion_kN": {k: (v * UNIT / 1000 if v is not None else None) for k, v in cr.items()},
            "sum_bolt_tension_at_50kN_N": at(st, 0.5, lambda s: sum(bb["tension"] for bb in s["bolts"])),
            "bolt_tensions_at_50kN_N": [at(st, 0.5, lambda s, i=i: s["bolts"][i]["tension"]) for i in range(2)],
            "contact_at_50kN_N": at(st, 0.5, lambda s: s["contacts"][0]["normal_force"]),
            "stop": res["stop"], "nodes": res["nodes"], "shell_elements": res["shell_elements"], "equations": res["equations"],
            "increments": res["stats"]["load_increments"], "newton_iterations": res["stats"]["newton_iterations"],
            "bolt_washer_nodes": [bm["washer_nodes"] for bm in res["built"].bolts],
            "bolt_hole_nodes": [bm["hole_nodes"] for bm in res["built"].bolts],
            "contact_pairs": [c["group"].meta["pairs"] for c in res["built"].contacts],
            "timing_s": {k: (round(v, 3) if isinstance(v, float) else {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in res["timing"].items()},
            "history": [{"F_kN": round(s["multiplier"] * UNIT / 1000, 3), "bolts_N": [round(bb["tension"], 1) for bb in s["bolts"]],
                         "contact_N": round(s["contacts"][0]["normal_force"], 1),
                         "peeq": [round(p["max_plastic_strain"]["value"], 5) for p in s["plates"]],
                         "peeq_at": [p["max_plastic_strain"]["location"] for p in s["plates"]]} for s in st]}


def main():
    names = sys.argv[1:] or list(VARIANTS)
    ref = json.loads((REPO / "runs" / "proto_shell" / "tstub" / "summary.json").read_text(encoding="utf-8"))
    solid = ref["solid"]
    sref = {"first_limit_kN": solid["first_limit_kN"], "bolt_limit_kN": solid["by_criterion_kN"]["bolt.tension"],
            "sum_bolt_tension_at_50kN_N": None, "seconds": solid["seconds"], "equations": solid["equations"], "nodes": solid["nodes"]}
    h50 = next(h for h in solid["history"] if abs(h["F_kN"] - 50) < 1e-3)
    sref["sum_bolt_tension_at_50kN_N"] = sum(h50["bolts_N"])
    sref["contact_at_50kN_N"] = sum(h50["contact_N"])
    out = {"solid_reference": sref, "ccx_shell": {k: v for k, v in ref["shell"].items() if k != "history"}}
    for name in names:
        res = analyze(parse_joint(tstub_doc()), **VARIANTS[name])
        s = summarize(res)
        s["dev_first_limit_percent"] = 100 * (s["first_limit_kN"] / sref["first_limit_kN"] - 1) if s["first_limit_kN"] else None
        b = s["by_criterion_kN"].get("bolt.tension")
        s["dev_bolt_limit_percent"] = 100 * (b / sref["bolt_limit_kN"] - 1) if b else None
        s["dev_sum_tension_50_percent"] = 100 * (s["sum_bolt_tension_at_50kN_N"] / sref["sum_bolt_tension_at_50kN_N"] - 1)
        out[name] = s
        print(name, json.dumps({k: v for k, v in s.items() if k != "history"}, ensure_ascii=False, default=float))
    save(RUNS / "check_d" / ("summary.json" if len(names) == len(VARIANTS) else f"summary_{'_'.join(names)}.json"), out)


if __name__ == "__main__":
    main()
