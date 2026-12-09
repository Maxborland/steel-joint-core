"""Check A: element tests of the flat shell (elastic).

1. Membrane patch test and 2. bending patch test on the distorted 5-element patch of MacNeal and Harder (1985),
   "A proposed standard set of problems to test finite element accuracy", Finite Elements in Analysis and Design 1:
   boundary dofs follow the exact linear field, every layer stress must be the exact constant one.
3. Cantilever strip bent out of plane, 4. cantilever bent in plane (regular and distorted meshes),
5. I-section cantilever of three plates sharing the junction nodes: tip deflection against Timoshenko beam theory.

Run: .venv/Scripts/python.exe prototypes/fast_shell/check_a_elements.py
"""
from __future__ import annotations

import numpy as np

from fastcommon import RUNS, Model, ShellSet, grid, linear_solve, plate_law, save

E_P, NU_P, T_P = 1e6, 0.25, 0.001
PATCH_XY = np.array([[0, 0], [0.24, 0], [0.24, 0.12], [0, 0.12], [0.04, 0.02], [0.18, 0.03], [0.16, 0.08], [0.08, 0.08]])
PATCH_EL = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]])


def patch(kind: str) -> dict:
    m = Model()
    m.add_nodes(np.column_stack([PATCH_XY, np.zeros(8)]))
    s = ShellSet(PATCH_EL, m.coords, [0, 0, 1], T_P, plate_law(E_P, NU_P), NU_P)
    m.shells.append(s)
    u0 = np.zeros(m.n_full)
    x, y = PATCH_XY[:, 0], PATCH_XY[:, 1]
    if kind == "membrane":
        field = {0: 1e-3 * (x + y / 2), 1: 1e-3 * (y + x / 2)}
        em, k = np.array([1e-3, 1e-3, 1e-3]), np.zeros(3)
    else:
        field = {2: 1e-3 * (x ** 2 + x * y + y ** 2) / 2, 3: 1e-3 * (x / 2 + y), 4: -1e-3 * (x + y / 2)}
        em, k = np.zeros(3), np.array([-1e-3, -1e-3, -1e-3])
    for n in range(4):
        for d in range(6):
            m.fixed.add(6 * n + d)
            u0[6 * n + d] = field.get(d, np.zeros(8))[n]
    u, _ = linear_solve(m, np.zeros(m.n_full), u0)
    C = E_P / (1 - NU_P ** 2) * np.array([[1, NU_P, 0], [NU_P, 1, 0], [0, 0, (1 - NU_P) / 2]])

    def local(v):  # Voigt strain in global axes -> each element's local axes
        ten = np.array([[v[0], v[2] / 2], [v[2] / 2, v[1]]])
        r = s.R[:, :2, :2]
        loc = np.einsum("eij,jk,elk->eil", r, ten, r)
        return np.stack([loc[:, 0, 0], loc[:, 1, 1], 2 * loc[:, 0, 1]], axis=1)

    strain = local(em)[:, None, :] + s.zs[None, :, None] * local(k)[:, None, :]  # (E, nz, 3)
    exp = np.einsum("ij,ezj->ezi", C, strain)
    err = np.abs(s.sig - exp[:, None]).max() / np.abs(exp).max()
    interior = np.concatenate([[6 * n + d for d in range(6)] for n in range(4, 8)])
    exact = np.array([field.get(d, np.zeros(8))[n] for n in range(4, 8) for d in range(6)])
    exact[5::6] = 0.0
    return {"test": f"patch_{kind}", "max_stress_error_rel": float(err),
            "max_interior_dof_error": float(np.abs(u[interior] - exact).max()), "passed": bool(err < 1e-8)}


def cantilever(kind: str, nx: int, ny: int, distort: float = 0.0) -> dict:
    """kind 'out': strip L 100, b 10, t 1, tip load +z. 'in': L 100, h 10, t 1, tip load +y in the plane."""
    L, b, t, P = 100.0, 10.0, 1.0, 1.0
    E, nu = 210000.0, 0.3
    G = E / (2 * (1 + nu))
    m = Model()
    xs, ys = np.linspace(0, L, nx + 1), np.linspace(0, b, ny + 1)
    ids, conn = grid(m, [0, 0, 0], [1, 0, 0], [0, 1, 0], xs, ys)
    if distort:
        X = m.coords
        for i in range(1, nx):
            for j in range(ny + 1):
                n = ids[j, i]
                X[n, 0] += distort * (1 if i % 2 else -1) * (ys[j] - b / 2) / (b / 2)
        m.xyz = list(X)
    s = ShellSet(conn, m.coords, [0, 0, 1], t, plate_law(E, nu), nu)
    m.shells.append(s)
    for n in ids[:, 0]:
        m.fixed |= {6 * n + d for d in range(6)}
    ref = m.add_nodes([L, b / 2, 0])[0]
    m.rigid(ids[:, -1], ref)
    f = np.zeros(m.n_full)
    if kind == "out":
        I, A = b * t ** 3 / 12, b * t
        f[6 * ref + 2] = P
        u, _ = linear_solve(m, f)
        w = u[6 * ref + 2]
    else:
        I, A = t * b ** 3 / 12, b * t
        f[6 * ref + 1] = P
        u, _ = linear_solve(m, f)
        w = u[6 * ref + 1]
    exact = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * G * A)
    return {"test": f"cantilever_{kind}", "mesh": f"{nx}x{ny}", "distortion_mm": distort, "tip": float(w),
            "beam_theory": exact, "ratio": float(w / exact)}


def i_beam(nx: int, nf: int, nw: int) -> dict:
    L, bf, tf, h, tw, P = 600.0, 150.0, 12.0, 200.0, 8.0, 10000.0
    E, nu = 210000.0, 0.3
    G = E / (2 * (1 + nu))
    m = Model()
    share: dict = {}
    xs = np.linspace(0, L, nx + 1)
    law = plate_law(E, nu)
    parts = []
    for z in (h / 2, -h / 2):
        ids, conn = grid(m, [0, -bf / 2, z], [1, 0, 0], [0, 1, 0], xs, np.linspace(0, bf, 2 * nf + 1), share)
        parts.append((ids, conn, [0, 0, 1], tf))
    ids, conn = grid(m, [0, 0, -h / 2], [1, 0, 0], [0, 0, 1], xs, np.linspace(0, h, nw + 1), share)
    parts.append((ids, conn, [0, -1, 0], tw))
    for ids, conn, nrm, t in parts:
        m.shells.append(ShellSet(conn, m.coords, nrm, t, law, nu))
    X = m.coords
    root = np.flatnonzero(np.abs(X[:, 0]) < 1e-9)
    tip = np.flatnonzero(np.abs(X[:, 0] - L) < 1e-9)
    for n in root:
        m.fixed |= {6 * n + d for d in range(6)}
    ref = m.add_nodes([L, 0, 0])[0]
    m.rigid(tip, ref)
    f = np.zeros(m.n_full)
    f[6 * ref + 2] = -P
    u, _ = linear_solve(m, f)
    I = 2 * (bf * tf ** 3 / 12 + bf * tf * (h / 2) ** 2) + tw * h ** 3 / 12
    exact = P * L ** 3 / (3 * E * I) + P * L / (G * tw * h)
    return {"test": "i_beam_cantilever", "mesh": f"{nx} along, {2 * nf} across flange, {nw} web", "tip": float(-u[6 * ref + 2]),
            "beam_theory": exact, "ratio": float(-u[6 * ref + 2] / exact), "dofs": m.n_full}


def main():
    rows = [patch("membrane"), patch("bending")]
    for nx, ny in ((2, 1), (4, 1), (8, 1), (16, 2), (32, 4)):
        rows.append(cantilever("out", nx, ny))
    for nx, ny in ((2, 1), (4, 1), (8, 2), (16, 4)):
        rows.append(cantilever("in", nx, ny))
    for nx, d in ((6, 5.0), (12, 2.5)):
        rows.append(cantilever("in", nx, 1, distort=d))
        rows.append(cantilever("out", nx, 1, distort=d))
    for nx, nf, nw in ((6, 2, 4), (12, 4, 8), (24, 8, 16)):
        rows.append(i_beam(nx, nf, nw))
    for r in rows:
        print(r)
    save(RUNS / "check_a" / "summary.json", rows)


if __name__ == "__main__":
    main()
