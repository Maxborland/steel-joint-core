"""Compiled loops (numba, cached on disk): the modal J2 return map at a point, the shell element with static
condensation of its enhanced modes, and the weld stations.

Modal return map: see material.py. Shell element: see shell.py; per in-plane point and thickness point the
plane-stress return map, then f = sum B^T S wJ and K = sum B^T D B wJ over the generalized strains (membrane with
the 4 enhanced modes, curvature, MITC shear, drill), then condensation of the enhanced modes:
K_c = Kuu - Kua Kaa^-1 Kau, f_c = f_u - Kua Kaa^-1 f_a.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _point(e_m, ep_n, a_n, c, p, fy, h, out_s, out_D, out_ep):
    """Modal return map at one point; writes stress, tangent (3 x 3) and plastic strain, returns the equivalent plastic
    strain (or -1 if the scalar Newton did not converge)."""
    st0 = c[0] * (e_m[0] - ep_n[0])
    st1 = c[1] * (e_m[1] - ep_n[1])
    st2 = c[2] * (e_m[2] - ep_n[2])
    q = p[0] * st0 * st0 + p[1] * st1 * st1 + p[2] * st2 * st2
    sy = fy + h * a_n
    for i in range(3):
        for j in range(3):
            out_D[i, j] = 0.0
    if 0.5 * q - sy * sy / 3.0 <= 1e-10 * fy * fy:
        out_s[0], out_s[1], out_s[2] = st0, st1, st2
        for i in range(3):
            out_D[i, i] = c[i]
            out_ep[i] = ep_n[i]
        return a_n
    r3 = np.sqrt(3.0)
    dg = 0.0
    ok = False
    for _ in range(100):
        q = 0.0
        dq = 0.0
        for i in range(3):
            sti = st0 if i == 0 else (st1 if i == 1 else st2)
            den = 1.0 + dg * c[i] * p[i]
            s = sti / den
            q += p[i] * s * s
            dq += -2.0 * p[i] * p[i] * c[i] * s * s / den
        r = np.sqrt(0.5 * q)
        g = np.sqrt(2.0 * q / 3.0)
        sy = fy + h * (a_n + dg * g)
        F = r - sy / r3
        if abs(F) <= 1e-11 * fy:
            ok = True
            break
        dF = dq / (4.0 * r) - h / r3 * (g + dg * dq / (3.0 * g))
        new = dg - F / dF
        dg = new if new > 0.5 * dg else 0.5 * dg
    if not ok:
        return -1.0
    q = 0.0
    xi = np.empty(3)
    s = np.empty(3)
    for i in range(3):
        sti = st0 if i == 0 else (st1 if i == 1 else st2)
        den = 1.0 + dg * c[i] * p[i]
        s[i] = sti / den
        xi[i] = c[i] / den
        q += p[i] * s[i] * s[i]
    g = np.sqrt(2.0 * q / 3.0)
    sy = fy + h * (a_n + dg * g)
    beta = (4.0 / 9.0) * sy * sy * h / (1.0 - (2.0 / 3.0) * h * dg)
    n = np.empty(3)
    N = np.empty(3)
    nN = 0.0
    for i in range(3):
        n[i] = p[i] * s[i]
        N[i] = xi[i] * n[i]
        nN += n[i] * N[i]
    for i in range(3):
        out_s[i] = s[i]
        out_ep[i] = ep_n[i] + dg * p[i] * s[i]
        for j in range(3):
            out_D[i, j] = (xi[i] if i == j else 0.0) - N[i] * N[j] / (nN + beta)
    return a_n + dg * g


@njit(parallel=True, cache=True)
def modal_points(eps, ep_n, a_n, c, p, fy, h, sig, D, ep, a):
    """Return map at N independent points (weld stations). eps (N, 3) modal strains. Returns the failure count."""
    n = eps.shape[0]
    bad = np.zeros(n, np.int64)
    for k in prange(n):
        s = np.empty(3)
        Dk = np.empty((3, 3))
        e = np.empty(3)
        an = _point(eps[k], ep_n[k], a_n[k], c, p, fy, h, s, Dk, e)
        if an < 0.0:
            bad[k] = 1
            an = a_n[k]
        a[k] = an
        for i in range(3):
            sig[k, i] = s[i]
            ep[k, i] = e[i]
            for j in range(3):
                D[k, i, j] = Dk[i, j]
    return bad.sum()


@njit(parallel=True, cache=True)
def shell_elements(Bx, wJ, x, zs, zw, c, p, fy, h, Tm, ep_n, a_n, Ds, kd, f, K, Kai, Kau, fa, sig, ep, a):
    """Bx (E,4,9,28), wJ (E,4), x (E,28) = [u_e, alpha]. Writes the condensed f (E,24), K (E,24,24), the condensation
    blocks Kai = Kaa^-1 (E,4,4), Kau (E,4,24), fa (E,4), and the point state. Returns the return-map failure count."""
    E = Bx.shape[0]
    nz = zs.shape[0]
    bad = np.zeros(E, np.int64)
    for e in prange(E):
        fe = np.zeros(28)
        Ke = np.zeros((28, 28))
        gen = np.zeros(9)
        S = np.zeros(9)
        Dg = np.zeros((9, 9))
        em = np.zeros(3)
        ec = np.zeros(3)
        sm = np.zeros(3)
        Dm = np.zeros((3, 3))
        Dc = np.zeros((3, 3))
        epm = np.zeros(3)
        BD = np.zeros((28, 9))
        for g in range(4):
            for i in range(9):
                v = 0.0
                for k in range(28):
                    v += Bx[e, g, i, k] * x[e, k]
                gen[i] = v
            for i in range(9):
                S[i] = 0.0
                for j in range(9):
                    Dg[i, j] = 0.0
            for z in range(nz):
                zz = zs[z]
                for i in range(3):
                    ec[i] = gen[i] + zz * gen[3 + i]
                for i in range(3):
                    em[i] = Tm[i, 0] * ec[0] + Tm[i, 1] * ec[1] + Tm[i, 2] * ec[2]
                an = _point(em, ep_n[e, g, z], a_n[e, g, z], c, p, fy, h, sm, Dm, epm)
                if an < 0.0:
                    bad[e] = 1
                    an = a_n[e, g, z]
                a[e, g, z] = an
                for i in range(3):
                    ep[e, g, z, i] = epm[i]
                for i in range(3):
                    sig[e, g, z, i] = Tm[0, i] * sm[0] + Tm[1, i] * sm[1] + Tm[2, i] * sm[2]
                w = zw[z]
                if w == 0.0:
                    continue  # sampling point (plate surface): state only
                for i in range(3):
                    for j in range(3):
                        v = 0.0
                        for k in range(3):
                            for l in range(3):
                                v += Tm[k, i] * Dm[k, l] * Tm[l, j]
                        Dc[i, j] = v
                for i in range(3):
                    S[i] += w * sig[e, g, z, i]
                    S[3 + i] += w * zz * sig[e, g, z, i]
                    for j in range(3):
                        Dg[i, j] += w * Dc[i, j]
                        Dg[i, 3 + j] += w * zz * Dc[i, j]
                        Dg[3 + i, j] += w * zz * Dc[i, j]
                        Dg[3 + i, 3 + j] += w * zz * zz * Dc[i, j]
            S[6] = Ds * gen[6]
            S[7] = Ds * gen[7]
            S[8] = kd * gen[8]
            Dg[6, 6] = Ds
            Dg[7, 7] = Ds
            Dg[8, 8] = kd
            wj = wJ[e, g]
            for k in range(28):
                v = 0.0
                for i in range(9):
                    v += Bx[e, g, i, k] * S[i]
                fe[k] += wj * v
                for j in range(9):
                    v = 0.0
                    for i in range(9):
                        v += Bx[e, g, i, k] * Dg[i, j]
                    BD[k, j] = v
            for k in range(28):
                for l in range(k, 28):
                    v = 0.0
                    for j in range(9):
                        v += BD[k, j] * Bx[e, g, j, l]
                    Ke[k, l] += wj * v
        for k in range(28):
            for l in range(k):
                Ke[k, l] = Ke[l, k]
        Kaa = Ke[24:, 24:].copy()
        inv = np.linalg.inv(Kaa)
        for i in range(4):
            fa[e, i] = fe[24 + i]
            for j in range(4):
                Kai[e, i, j] = inv[i, j]
            for j in range(24):
                Kau[e, i, j] = Ke[24 + i, j]
        X = np.zeros((24, 4))  # Kua Kaa^-1
        for i in range(24):
            for j in range(4):
                v = 0.0
                for k in range(4):
                    v += Ke[i, 24 + k] * inv[k, j]
                X[i, j] = v
        for i in range(24):
            v = fe[i]
            for k in range(4):
                v -= X[i, k] * fe[24 + k]
            f[e, i] = v
            for j in range(24):
                v = Ke[i, j]
                for k in range(4):
                    v -= X[i, k] * Ke[24 + k, j]
                K[e, i, j] = v
    return bad.sum()


@njit(parallel=True, cache=True)
def link_matrices(C, F, D, f, K):
    """f = C^T F, K = C^T D C per link: C (E,m,n), F (E,m), D (E,m,m) -> f (E,n), K (E,n,n)."""
    E, m, n = C.shape
    for e in prange(E):
        DC = np.zeros((m, n))
        for i in range(m):
            for j in range(n):
                v = 0.0
                for k in range(m):
                    v += D[e, i, k] * C[e, k, j]
                DC[i, j] = v
        for j in range(n):
            v = 0.0
            for i in range(m):
                v += C[e, i, j] * F[e, i]
            f[e, j] = v
            for l in range(n):
                v = 0.0
                for i in range(m):
                    v += C[e, i, j] * DC[i, l]
                K[e, j, l] = v
