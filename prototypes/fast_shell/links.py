"""Point links between dofs: bolt springs, bearing gaps, contact pairs and weld stations.

A link group holds E links of the same law. Each link maps its element dofs u_e (n) to a relative displacement
delta = C u_e + d0 (m components, constant C: geometrically linear). The law returns the generalized force
F = dW/d(delta) and its tangent D; the element internal force is C^T F and the tangent C^T D C.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from material import ModalLaw, return_map


@dataclass
class LinkGroup:
    name: str
    dofs: np.ndarray  # (E, n) full dof numbers
    C: np.ndarray  # (E, m, n)
    law: object
    d0: np.ndarray | None = None  # (E, m)
    meta: dict = field(default_factory=dict)

    def delta(self, u_full):
        d = np.einsum("emn,en->em", self.C, u_full[self.dofs])
        return d if self.d0 is None else d + self.d0

    def evaluate(self, u_full):
        F, D = self.law.evaluate(self.delta(u_full))
        self.F = F
        Ct = self.C.transpose(0, 2, 1)
        return (Ct @ F[..., None])[..., 0], Ct @ (D @ self.C)


class Linear:
    def __init__(self, k):
        self.k = np.atleast_1d(np.asarray(k, float))

    def evaluate(self, d):
        k = np.broadcast_to(self.k.reshape(-1, 1) if self.k.ndim == 1 else self.k, d.shape)
        return k * d, k[..., None] * np.eye(d.shape[1])

    def commit(self):
        pass

    def revert(self):
        pass


class Table:
    """Piecewise-linear F(delta) per link, extended linearly beyond both ends (the core's bolt spring curve)."""

    def __init__(self, curves):
        self.f = [np.array([p[0] for p in c]) for c in curves]
        self.u = [np.array([p[1] for p in c]) for c in curves]

    def evaluate(self, d):
        F = np.zeros_like(d)
        D = np.zeros(d.shape + (1,))
        for i, (f, u) in enumerate(zip(self.f, self.u)):
            x = d[i, 0]
            k = int(np.clip(np.searchsorted(u, x) - 1, 0, len(u) - 2))
            s = (f[k + 1] - f[k]) / (u[k + 1] - u[k])
            F[i, 0] = f[k] + s * (x - u[k])
            D[i, 0, 0] = s
        return F, D

    def commit(self):
        pass

    def revert(self):
        pass


class SmoothGap:
    """Compression-only link F = k p (1/2 + atan(p/eps)/pi), p = closure: the ccx GAPUNI law the core uses for bolt
    bearing (assemble._bearing_gaps, eps = BEARING_SMOOTHING)."""

    def __init__(self, k, eps):
        self.k, self.eps = np.asarray(k, float), eps

    def evaluate(self, d):
        p = d[:, 0]
        k = self.k
        s = 0.5 + np.arctan(p / self.eps) / np.pi
        F = (k * p * s)[:, None]
        D = (k * s + k * p / np.pi * self.eps / (self.eps ** 2 + p ** 2))[:, None, None]
        return F, D

    def commit(self):
        pass

    def revert(self):
        pass


OPEN_STIFFNESS = 1e-6  # fraction of the penalty kept by an open contact pair, so no dof loses all stiffness


class Contact:
    """Node-to-surface penalty contact with Coulomb friction (elastic stick, return mapping on slip).

    delta = (g, s1, s2): normal gap (negative = penetration) and tangential relative displacement of the slave face
    point against the master face point. Normal force N = kn A max(-g, 0); traction t: trial t_n + kt A (s - s_n),
    limited to mu N (Wriggers, Computational Contact Mechanics, 2006, ch. 5). Tangent unsymmetric on slip.
    """

    def __init__(self, kn_area, kt_area, mu):
        self.kn, self.kt, self.mu = np.asarray(kn_area, float), np.asarray(kt_area, float), mu
        E = len(self.kn)
        self.t_n = np.zeros((E, 2))
        self.s_n = np.zeros((E, 2))
        self.t = self.t_n.copy()
        self.s = self.s_n.copy()
        self.slip = np.zeros(E, bool)
        self.N = np.zeros(E)

    def evaluate(self, d):
        g, s = d[:, 0], d[:, 1:]
        closed = g < 0
        N = np.where(closed, -self.kn * g, 0.0)
        E = len(g)
        F = np.zeros((E, 3))
        D = np.zeros((E, 3, 3))
        F[:, 0] = np.where(closed, self.kn * g, OPEN_STIFFNESS * self.kn * g)
        D[:, 0, 0] = np.where(closed, self.kn, OPEN_STIFFNESS * self.kn)
        if self.mu > 0:
            t_tr = self.t_n + self.kt[:, None] * (s - self.s_n)
            nt = np.linalg.norm(t_tr, axis=1)
            lim = self.mu * N
            slip = nt > lim
            e = t_tr / np.maximum(nt, 1e-300)[:, None]
            t = np.where(slip[:, None], lim[:, None] * e, t_tr)
            F[:, 1:] = t
            stick_k = np.where(closed, self.kt, OPEN_STIFFNESS * self.kt)
            D[:, 1, 1] = D[:, 2, 2] = np.where(slip, 0.0, stick_k)
            ratio = np.where(slip, lim / np.maximum(nt, 1e-300), 0.0) * self.kt
            D[:, 1:, 1:] += ratio[:, None, None] * (np.eye(2) - e[:, :, None] * e[:, None, :])
            D[:, 1:, 0] = np.where((slip & closed)[:, None], -self.mu * self.kn[:, None] * e, 0.0)
            self.t, self.s, self.slip = t, s.copy(), slip
        self.N = N
        return F, D

    def commit(self):
        self.t_n, self.s_n = self.t.copy(), self.s.copy()

    def revert(self):
        pass


class Weld:
    """Throat-section weld station: delta = displacement of the part-A side against the part-B side, in the throat
    axes (n, b, l); strains delta / h over the slab thickness h = a, stresses by the modal J2 law with the weld yield
    surface s_perp^2 + 3 (t_perp^2 + t_par^2) = fy^2; F = stress x (a x station length)."""

    def __init__(self, law: ModalLaw, area, h):
        self.lw, self.area, self.h = law, np.asarray(area, float), h
        E = len(self.area)
        self.ep_n = np.zeros((E, 3))
        self.a_n = np.zeros(E)
        self.ep, self.a = self.ep_n.copy(), self.a_n.copy()
        self.sig = np.zeros((E, 3))

    def evaluate(self, d):
        sig, tan, self.ep, self.a = return_map(self.lw, d / self.h, self.ep_n, self.a_n)
        self.sig = sig
        return sig * self.area[:, None], tan * (self.area / self.h)[:, None, None]

    def commit(self):
        self.ep_n, self.a_n = self.ep.copy(), self.a.copy()

    def revert(self):
        pass
