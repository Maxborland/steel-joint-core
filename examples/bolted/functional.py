"""Functional checks of the bolt, contact, preload and friction models against statics (no IDEA reference).

Run: .venv/Scripts/python.exe examples/bolted/functional.py [--out runs/functional] [--reuse]
     (--reuse reads model.dat of an earlier run in --out instead of running ccx again)

1. Splice without preload, frictionless contact: the bolts carry the whole load, equally by symmetry; contact
   normal force = sum of bolt tensions. Repeated at a tenth of the load: the moment-balance error falls with the
   load, which shows that it comes from ccx running contact problems geometrically nonlinear (README).
2. Splice with preload Fp,C = 0.7 fub As per bolt and friction mu = 0.3: after the preload step bolt tension =
   preload and contact normal force = sum of preloads; under the ramped load friction carries the load until it
   reaches mu x contact normal force, then the bolts take the rest.
"""
import argparse
import json
import sys
from pathlib import Path

from joints import M16, splice
from steeljoint.assemble import assemble
from steeljoint.joint import parse_joint
from steeljoint.results import extract_state, parse_dat
from steeljoint.solver import run_ccx

PRELOAD = 0.7 * M16["fub"] * 157  # Fp,C = 0.7 fub As (EN 1993-1-8, 3.9.1) = 87 920 N
MU = 0.3  # assumed slip factor (EN 1090-2 class C surface)


def states(case: dict, out: Path, reuse: bool, threads: int = 4) -> tuple[dict | None, list[dict], float | None]:
    """State at the end of the preload step (None without preload), every load increment, solver seconds."""
    joint = parse_joint(case)
    fe = assemble(joint, out)
    dat = fe.inp_path.with_suffix(".dat")
    seconds = None
    if not (reuse and dat.exists()):
        run = run_ccx(fe.inp_path, threads=threads)
        if not run.finished:
            raise RuntimeError(f"{case['name']}: CalculiX остановился: {run.message}")
        seconds = run.seconds
    incs = [inc for inc in parse_dat(dat) if inc.forces]
    pre = [inc for inc in incs if abs(inc.time - fe.load_start) < 1e-6] if fe.load_start else []
    loaded = [extract_state(fe, joint, inc) for inc in incs if inc.time > fe.load_start + 1e-6]
    return (extract_state(fe, joint, pre[0]) if pre else None), loaded, seconds


def _sec(seconds):
    return "время из прежнего запуска" if seconds is None else f"{seconds:.0f} с"


def no_preload(out: Path, reuse: bool) -> list[str]:
    lines = ["Стыковая накладка без преднатяга, контакт без трения:"]
    for force in (60000.0, 6000.0):
        _, st, sec = states(splice(force=force), out / f"plain_{force:g}", reuse)
        s = st[-1]
        v = [b["shear_vector"][0] for b in s["bolts"]]
        t = [b["tension"] for b in s["bolts"]]
        c = s["contacts"][0]
        eq = s["equilibrium"]
        lines.append(f"  F = {force:g} Н: срез болтов {v[0]:.2f} + {v[1]:.2f} = {sum(v):.2f} Н, сила трения "
                     f"{c['shear_force']:.2f} Н; N контакта {c['normal_force']:.1f} Н, сумма натяжений {sum(t):.1f} Н; "
                     f"невязка сил {eq['reaction_force_error']:.1e}, моментов {eq['reaction_moment_error']:.1e}, "
                     f"по деталям {max(eq['part_force_residual'].values()):.1e}; {_sec(sec)}")
    return lines


def friction(out: Path, reuse: bool, threads: int = 4) -> list[str]:
    force = 90000.0
    pre, st, sec = states(splice(force=force, preload=PRELOAD, friction=MU, increments=18), out / "friction", reuse, threads)
    lines = [f"Стыковая накладка, преднатяг {PRELOAD:.0f} Н на болт, mu = {MU}, F до {force:g} Н ({_sec(sec)}):",
             f"  конец шага преднатяга: натяжения {', '.join(format(b['tension'], '.1f') for b in pre['bolts'])} Н, "
             f"N контакта {pre['contacts'][0]['normal_force']:.1f} Н, сумма преднатягов {2 * PRELOAD:.1f} Н",
             "  | F, Н | срез болтов, Н | трение (x), Н | срез + трение, Н | N контакта, Н | mu N, Н | доля приращения F на болты |",
             "  |---|---|---|---|---|---|---|"]
    prev_f = prev_v = 0.0
    slip = None
    for s in st:
        f = s["multiplier"] * force
        v = sum(b["shear_vector"][0] for b in s["bolts"])
        c = s["contacts"][0]
        fx = c["force_vector"][0]
        share = (v - prev_v) / (f - prev_f)
        if slip is None and share > 0.25:
            slip = (prev_f, f)
        lines.append(f"  | {f:.0f} | {v:.1f} | {-fx:.1f} | {v - fx:.1f} | {c['normal_force']:.1f} | "
                     f"{MU * c['normal_force']:.1f} | {share:.2f} |")
        prev_f, prev_v = f, v
    if slip:
        lines.append(f"  проскальзывание начинается (болты берут больше четверти приращения нагрузки) между F = "
                     f"{slip[0]:.0f} и {slip[1]:.0f} Н; mu x сумма преднатягов = {MU * 2 * PRELOAD:.0f} Н")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("runs/functional"))
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--threads", type=int, default=4, help="потоков ccx в расчёте с трением")
    ap.add_argument("--only-friction", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    args.out.mkdir(parents=True, exist_ok=True)
    lines = ([] if args.only_friction else no_preload(args.out, args.reuse)) + friction(args.out, args.reuse, args.threads)
    print("\n".join(lines))
    (args.out / "functional.json").write_text(json.dumps(lines, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
