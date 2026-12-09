"""Compiled element loop of ShellSet.evaluate (numba): same algebra as the numpy path in shell.py, one element per
parallel iteration. Per in-plane point and layer: plane-stress J2 return map in the modal basis (material.py),
then f = sum B^T S wJ and K = sum B^T D B wJ over the generalized strains (membrane with the enhanced modes,
curvature, MITC shear, drill), then static condensation of the 4 enhanced modes.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

SQ2 = np.sqrt(0.5)


@njit(cache=True, fastmath=False)
def _point(e_m, ep_n, a_n, c, p, fy, h, out_s, out_D, out_ep):
    """Modal return map at one point. e_m: modal strain (3). Writes stress, tangent (3x3), plastic strain; returns a."""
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
    st = (st0, st1, st2)
    r3 = np.sqrt(3.0)
    dg = 0.0
    ok = False
    for _ in range(100):
        q = 0.0
        dq = 0.0
        for i in range(3):
            den = 1.0 + dg * c[i] * p[i]
            s = st[i] / den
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
        den = 1.0 + dg * c[i] * p[i]
        s[i] = st[i] / den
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
def evaluate(Bx, wJ, x, zs, zw, c, p, fy, h, Tm, ep_n, a_n, Ds, kd, f, K, sig, ep, a):
    """Bx (E,4,9,28), wJ (E,4), x (E,28) = [u_e, alpha]; returns the number of elements whose return map failed."""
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
                # Cartesian stress and tangent: s_c = T^T s_m, D_c = T^T D_m T
                for i in range(3):
                    sig[e, g, z, i] = Tm[0, i] * sm[0] + Tm[1, i] * sm[1] + Tm[2, i] * sm[2]
                for i in range(3):
                    for j in range(3):
                        v = 0.0
                        for k in range(3):
                            for l in range(3):
                                v += Tm[k, i] * Dm[k, l] * Tm[l, j]
                        Dc[i, j] = v
                w = zw[z]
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
        for k in range(28):
            f[e, k] = fe[k]
            for l in range(28):
                K[e, k, l] = Ke[k, l]
    return bad.sum()
