"""Verification table for benchmark 1 from actual runs of the example files, plus the mesh check.

Run: .venv/Scripts/python.exe examples/lap_joint/verify.py [--out runs/verify] [--workers 3]
     .venv/Scripts/python.exe examples/lap_joint/verify.py --mesh-check   (one case, two mesh densities)
"""
import argparse
import json
from pathlib import Path

from cases import HERE, VERIFICATION, lap_joint
from runner import emit, fmt, row, run_all, table

MESH_CHECK_CASE = (100, 100)
MESHES = {"основная": {"size": 20.0, "weld_size": 4.0}, "мелкая": {"size": 10.0, "weld_size": 2.0}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("runs/verify"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--mesh-check", action="store_true", help="run one case with the base and a fine mesh")
    args = ap.parse_args()
    if args.mesh_check:
        cases = [lap_joint(*MESH_CHECK_CASE, contact=False, **m) for m in MESHES.values()]
        jobs = [(c, args.out / f"mesh_{k}") for c, k in zip(cases, ("base", "fine"))]
        rows = [row(c, d) for c, d in zip(cases, run_all(jobs, args.workers))]
        for r, (label, m) in zip(rows, MESHES.items()):
            r["mesh"] = f"{label}: size {m['size']:g}, weld_size {m['weld_size']:g}, узлов {r['nodes']}"
        (args.out / "mesh_check.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        emit("\n".join(f"{r['mesh']}: F по первому пределу {fmt(r['ours_kN'], '.1f')} кН ({r['governing']}), "
                       f"F по εpl шва 5 % {fmt(r['strain_kN'], '.1f')} кН, {fmt(r['seconds'], '.0f')} с" for r in rows))
        return
    cases = [json.loads((HERE / f"{lap_joint(t, p)['name']}.json").read_text(encoding="utf-8")) for t, p in VERIFICATION]
    jobs = [(c, args.out / c["name"]) for c in cases]
    rows = [row(c, d) for c, d in zip(cases, run_all(jobs, args.workers))]
    (args.out / "verification.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    emit(table(rows))


if __name__ == "__main__":
    main()
