"""Check B: plastic bending of the strip 200 x 40 x 20 mm (S235), as prototypes/ccx_shell/plate_bending_shell.py.

Part 1, through-thickness rule (section level): a layer stack under uniaxial plane stress (s22 = s12 = 0 solved per
point) is bent monotonically; M(kappa) is compared with the exact uniaxial integral (m_exact of the ccx prototype):
elastic stiffness, moment at the curvature where the surface plastic strain is 5 % (hardening E/1000) and the
limit moment of the perfectly plastic section.
Part 2, element level: the strip meshed 20 x 4 (element 10 mm) under pure moment through a rigid end link, symmetry
at x = 0; perfectly plastic (load control to 1.2 Mp, limit = last converged moment, as ccx) and with hardening
(moment at the 5 % surface strain curvature from the centre-line fit uz = w0 + w1 x + kappa x^2/2, as ccx).

Run: .venv/Scripts/python.exe prototypes/fast_shell/check_b_strip.py
"""
from __future__ import annotations

import sys
import time

import numpy as np

from fastcommon import REPO, RUNS, Model, ShellSet, System, grid, plate_law, run_step, save
from material import T_PLANE, return_map
from model import NewtonError
from shell import zrule

sys.path.insert(0, str(REPO / "prototypes" / "ccx_shell"))
from plate_bending_shell import kappa_at_surface_plastic, m_exact  # noqa: E402

T, B, L, FY, E, NU = 20.0, 40.0, 200.0, 235.0, 210000.0, 0.3
H = E / 1000
MP = FY * B * T ** 2 / 4
RULES = ["lobatto5", "gauss5", "mid8", "L2G2", "L2G3", "L4G2"]


def section_moment(rule: str, h: float, kappas: np.ndarray) -> np.ndarray:
    z, w = zrule(rule)
    z, w = z * T, w * T
    law = plate_law(E, NU, FY, h)
    ep, a = np.zeros((len(z), 3)), np.zeros(len(z))
    e22 = np.zeros(len(z))
    out = []
    for k in kappas:
        for _ in range(50):
            eps = np.column_stack([k * z, e22, np.zeros(len(z))])
            s, D, ep1, a1 = return_map(law, eps @ T_PLANE.T, ep, a)
            sc = s @ T_PLANE
            Dc = np.einsum("ji,zjk,kl->zil", T_PLANE, D, T_PLANE)
            if np.abs(sc[:, 1]).max() < 1e-9 * FY:
                break
            e22 = e22 - sc[:, 1] / Dc[:, 1, 1]
        ep, a = ep1, a1
        out.append(B * np.sum(w * z * sc[:, 0]))
    return np.array(out)


def part1():
    rows = []
    k5 = kappa_at_surface_plastic(0.05, H)
    ks_h = np.linspace(0, k5, 400)[1:]
    ks_p = np.linspace(0, 200 * FY / E / (T / 2), 2000)[1:]
    for rule in RULES:
        z, w = zrule(rule)
        el = float(np.sum(w * z * z) * 12)
        m5 = section_moment(rule, H, ks_h)[-1]
        mp = section_moment(rule, 0.0, ks_p)[-1]
        rows.append({"rule": rule, "points": len(z), "elastic_EI_ratio": el, "M_at_5pct_error_percent": 100 * (m5 / m_exact(k5, H) - 1),
                     "Mp_error_percent_kappa_200_ky": 100 * (mp / MP - 1)})
    return rows


def strip_model(rule: str, h: float, dx=10.0):
    m = Model()
    ids, conn = grid(m, [0, 0, 0], [1, 0, 0], [0, 1, 0], np.arange(0, L + 1e-9, dx), np.arange(0, B + 1e-9, dx))
    m.shells.append(ShellSet(conn, m.coords, [0, 0, 1], T, plate_law(E, NU, FY, h), NU, rule))
    for n in ids[:, 0]:
        m.fixed |= {6 * n + 0, 6 * n + 4, 6 * n + 5}
    m.fixed |= {6 * ids[0, 0] + 1, 6 * ids[0, 0] + 2, 6 * ids[-1, 0] + 2}
    ref = m.add_nodes([L, B / 2, 0])[0]
    m.rigid(ids[:, -1], ref)
    line = ids[len(ids) // 2]
    return m, ref, line


def curvature(m, u, line):
    x = m.coords[line, 0]
    a = np.column_stack([np.ones_like(x), x, x ** 2 / 2])
    return float(abs(np.linalg.lstsq(a, u[6 * line + 2], rcond=None)[0][2]))


def part2(rule: str):
    out = {"rule": rule}
    for kind, h, scale, inc in (("perfect", 0.0, 1.2, 24), ("hardening", H, 1.06, 106)):
        m, ref, line = strip_model(rule, h)
        t0 = time.perf_counter()
        sysm = System(m)
        f = np.zeros(m.n_full)
        f[6 * ref + 4] = MP * scale
        hist = []
        u = np.zeros(m.n_full)
        try:
            u, incs = run_step(m, sysm, u, f, 0.0, 1.0, 1.0 / inc, dt_min=1e-5,
                               on_converged=lambda lam, uu: hist.append((lam * scale * MP, curvature(m, uu, line))))
        except NewtonError:
            pass
        sec = time.perf_counter() - t0
        sysm.release()
        ms, ks = np.array([r[0] for r in hist]), np.array([r[1] for r in hist])
        r = {"seconds": round(sec, 2), "increments": len(hist), "elastic_kappa_ratio": ks[0] / (ms[0] / (E * B * T ** 3 / 12))}
        if kind == "perfect":
            r["M_over_Mp"] = ms[-1] / MP
            r["error_percent"] = 100 * (ms[-1] / MP - 1)
        else:
            k5 = kappa_at_surface_plastic(0.05, H)
            r["error_percent_at_5pct"] = 100 * (np.interp(k5, ks, ms) / m_exact(k5, H) - 1) if ks.max() >= k5 else None
        out[kind] = r
    return out


def main():
    rows = part1()
    print("rule | points | EI ratio | M at 5 %, error % | Mp error %")
    for r in rows:
        print(f"{r['rule']} | {r['points']} | {r['elastic_EI_ratio']:.5f} | {r['M_at_5pct_error_percent']:+.3f} | {r['Mp_error_percent_kappa_200_ky']:+.3f}")
    el = [part2(rule) for rule in ("L2G2", "lobatto5")]
    for r in el:
        print(r)
    save(RUNS / "check_b" / "summary.json", {"section": rows, "element": el,
                                             "ccx_reference_source": "prototypes/ccx_shell/FINDINGS.md: S8R COMPOSITE 2 layers +0.81 % (perfect), +0.70 % (5 %)"})


if __name__ == "__main__":
    main()
