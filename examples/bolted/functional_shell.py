"""Verification C: the bolt, contact, preload and friction checks of functional.py on the shell solver.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe examples/bolted/functional_shell.py

Same joints (joints.splice) and the same statics as the solid checks:
1. no preload, frictionless contact: the bolts carry the whole load, equally by symmetry; contact normal force =
   sum of bolt tensions;
2. preload Fp,C = 0.7 fub As per bolt, mu = 0.3: after the preload step bolt tension = preload and contact normal
   force = sum of preloads; friction carries the load up to mu x contact normal force, then the bolts take the rest,
   and while sliding the friction force stays mu x N.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

from functional import MU, PRELOAD  # noqa: E402
from joints import splice  # noqa: E402
from steeljoint.pipeline import analyze  # noqa: E402


def run(doc):
    t0 = time.perf_counter()
    res = analyze(doc, Path("."), solver="shell")
    return res, time.perf_counter() - t0


def no_preload() -> list[str]:
    lines = ["Стыковая накладка без преднатяга, контакт без трения:"]
    for force in (60000.0, 6000.0):
        res, sec = run(splice(force=force))
        v = [b["shear_vector"][0] for b in res["bolts"]]
        t = [b["tension"] for b in res["bolts"]]
        c = res["contacts"][0]
        eq = res["equilibrium"]
        lines.append(f"  F = {force:g} Н: срез болтов {v[0]:.2f} + {v[1]:.2f} = {sum(v):.2f} Н, сила трения "
                     f"{c['shear_force']:.2f} Н; N контакта {c['normal_force']:.1f} Н, сумма натяжений {sum(t):.1f} Н; "
                     f"невязка сил {eq['reaction_force_error']:.1e}, моментов {eq['reaction_moment_error']:.1e}, "
                     f"по деталям {max(eq['part_force_residual'].values()):.1e}; {sec:.2f} с")
    return lines


def friction() -> list[str]:
    force = 90000.0
    doc = splice(force=force, preload=PRELOAD, friction=MU, increments=18)
    res, sec = run(doc)
    pre = res["preload_state"]
    lines = [f"Стыковая накладка, преднатяг {PRELOAD:.0f} Н на болт, mu = {MU}, F до {force:g} Н ({sec:.2f} с):",
             f"  конец шага преднатяга: натяжения {', '.join(format(b['tension'], '.1f') for b in pre['bolts'])} Н, "
             f"N контакта {pre['contacts'][0]['normal_force']:.1f} Н, сумма преднатягов {2 * PRELOAD:.1f} Н",
             "  | F, Н | срез болтов, Н | трение (x), Н | срез + трение, Н | N контакта, Н | mu N, Н | трение / mu N | доля приращения F на болты |",
             "  |---|---|---|---|---|---|---|---|"]
    prev_f = prev_v = 0.0
    slip = None
    for h in res["history"]:
        f = h["multiplier"] * force
        v = sum(b["shear"] for b in h["bolts"])
        c = h["contacts"][0]
        share = (v - prev_v) / (f - prev_f)
        if slip is None and share > 0.25:
            slip = (prev_f, f)
        lines.append(f"  | {f:.0f} | {v:.1f} | {c['shear_force']:.1f} | {v + c['shear_force']:.1f} | "
                     f"{c['normal_force']:.1f} | {MU * c['normal_force']:.1f} | "
                     f"{c['shear_force'] / (MU * c['normal_force']):.4f} | {share:.2f} |")
        prev_f, prev_v = f, v
    if slip:
        lines.append(f"  проскальзывание начинается (болты берут больше четверти приращения нагрузки) между F = "
                     f"{slip[0]:.0f} и {slip[1]:.0f} Н; mu x сумма преднатягов = {MU * 2 * PRELOAD:.0f} Н")
    return lines


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(no_preload() + friction()))


if __name__ == "__main__":
    main()
