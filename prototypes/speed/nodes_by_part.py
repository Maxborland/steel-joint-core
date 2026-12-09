"""Where the nodes of an end-plate model are: per plate, welds, bolts and contact auxiliaries. No ccx run.

Usage: .venv/Scripts/python.exe prototypes/speed/nodes_by_part.py VARIANT [VARIANT ...]   (names from run.py --list)
"""
import sys
import tempfile
from pathlib import Path

import harness
import run as runner
import steeljoint.assemble as asm
from steeljoint.joint import parse_joint


def breakdown(name: str) -> dict:
    v = runner.V[name]
    joint = parse_joint(runner.build(v))
    with tempfile.TemporaryDirectory() as tmp, harness.tie_reach_cap(v["tie_cap"], joint.analysis.mesh.size), \
            harness.washer_rule(v["legacy_washer"]):
        fe = asm.assemble(joint, Path(tmp))
    counts = {}
    for n in range(1, len(fe.coords)):
        counts[fe.node_part[n] or "_"] = counts.get(fe.node_part[n] or "_", 0) + 1
    rest = counts.pop("_", 0)
    n_weld = sum(len(wm.nodes_a) for wm in fe.welds)  # leg nodes only, for scale
    return {"nodes": len(fe.coords) - 1, "plates": counts, "welds_and_auxiliary": rest, "weld_leg_nodes": n_weld,
            "contact_gaps": int(sum(len(c.nodes) for c in fe.contact_gaps.values()))}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for name in sys.argv[1:]:
        print(name, breakdown(name))
