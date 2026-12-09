"""Check E: lap splice on two M16 bolts (examples/bolted/joints.py splice, the cases of examples/bolted/functional.py).

  plain_60000, plain_6000: no preload, frictionless contact, F = 60 kN and 6 kN in 4 increments. Statics: the two
      bolts share the shear equally (30 000 + 30 000 N); contact normal force = sum of bolt tensions. Solid core
      (runs/proto_shell/bolted/solid_report.json): N = 67 037 N at 60 kN and 2 677.8 N at 6 kN.
  friction: preload 0.7 fub As = 87 920 N per bolt, mu = 0.3, F up to 90 kN in 18 increments. Statics: after the
      preload step the tensions are 87 920 N and the contact force is their sum 175 840 N; the joint slips when the
      load passes mu x sum of preloads = 52 752 N (slip start = first increment in which the bolts take more than a
      quarter of the load increment, as functional.py). The solid core run of this case stopped at the 300 s cap
      after 30 kN (bolt share 0.04 per increment up to there).

Run: .venv/Scripts/python.exe prototypes/fast_shell/check_e_splice.py [rigid|distributing]
"""
from __future__ import annotations

import json
import sys

from fastcommon import REPO, RUNS, save

sys.path.insert(0, str(REPO / "examples" / "bolted"))
from functional import MU, PRELOAD  # noqa: E402
from joints import splice  # noqa: E402

from build import analyze  # noqa: E402
from steeljoint.joint import parse_joint  # noqa: E402

SOLID_N = {60000.0: 67037.0, 6000.0: 2677.8}


def plain(force, washer):
    res = analyze(parse_joint(splice(force=force)), washer=washer, stop_after_all=False)
    s = res["states"][-1]
    v = [b["shear_vector"][0] for b in s["bolts"]]
    c = s["contacts"][0]
    t = [b["tension"] for b in s["bolts"]]
    return {"force_N": force, "bolt_shear_x_N": v, "friction_x_N": -c["force_vector"][0], "shear_plus_friction_N": sum(v) - c["force_vector"][0],
            "contact_normal_N": c["normal_force"], "sum_tensions_N": sum(t), "solid_contact_normal_N": SOLID_N[force],
            "dev_contact_vs_solid_percent": 100 * (c["normal_force"] / SOLID_N[force] - 1),
            "share_difference_percent": 100 * abs(v[0] - v[1]) / (abs(v[0]) + abs(v[1])),
            **meta(res)}


def meta(res):
    return {"stop": res["stop"], "nodes": res["nodes"], "equations": res["equations"],
            "increments": res["stats"]["preload_increments"] + res["stats"]["load_increments"],
            "newton_iterations": res["stats"]["newton_iterations"],
            "timing_s": {k: (round(v, 3) if isinstance(v, float) else {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in res["timing"].items()}}


def friction(washer):
    force = 90000.0
    res = analyze(parse_joint(splice(force=force, preload=PRELOAD, friction=MU, increments=18)), washer=washer, stop_after_all=False)
    pre = res["stats"]["after_preload"]
    rows, slip = [], None
    pf = pv = 0.0
    for s in res["states"]:
        f = s["multiplier"] * force
        v = sum(b["shear_vector"][0] for b in s["bolts"])
        c = s["contacts"][0]
        share = (v - pv) / (f - pf)
        if slip is None and share > 0.25:
            slip = (pf, f)
        rows.append({"F_N": round(f, 1), "bolt_shear_x_N": round(v, 1), "friction_x_N": round(-c["force_vector"][0], 1),
                     "sum_N": round(v - c["force_vector"][0], 1), "contact_normal_N": round(c["normal_force"], 1),
                     "mu_N": round(MU * c["normal_force"], 1), "share": round(share, 3), "sliding_pairs": c["sliding_pairs"],
                     "tensions_N": [round(b["tension"], 1) for b in s["bolts"]]})
        pf, pv = f, v
    return {"after_preload": {"tensions_N": [b["tension"] for b in pre["bolts"]], "contact_normal_N": pre["contacts"][0]["normal_force"],
                              "sum_preloads_N": 2 * PRELOAD},
            "slip_between_N": slip, "mu_sum_preload_N": MU * 2 * PRELOAD, "table": rows, **meta(res)}


def main():
    washers = sys.argv[1:] or ["rigid", "distributing"]
    out = {}
    for w in washers:
        out[w] = {"plain_60000": plain(60000.0, w), "plain_6000": plain(6000.0, w), "friction": friction(w)}
        for k, v in out[w].items():
            print(w, k, json.dumps({kk: vv for kk, vv in v.items() if kk != "table"}, ensure_ascii=False, default=float))
        for r in out[w]["friction"]["table"]:
            print("   ", r)
    save(RUNS / "check_e" / ("summary.json" if len(washers) == 2 else f"summary_{washers[0]}.json"), out)


if __name__ == "__main__":
    main()
