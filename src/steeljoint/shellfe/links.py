"""Point links between dofs: bolt springs, bearing gaps, contact pairs and weld stations.

A link group holds E links of one law. Each link maps its dofs u_e (n) to a generalized relative displacement
delta = C u_e + d0 (m components, C constant: geometrically linear). The law returns the generalized force
F = dW/d(delta) and its tangent D; the internal force of a link is C^T F and its tangent C^T D C.
Every law keeps its committed state (commit after a converged increment, revert on a failed one) and can hand it
out and take it back (get_state / set_state) for the limit search, which restarts from an earlier increment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import kernels
from .material import ModalLaw


@dataclass
class LinkGroup:
    name: str
    dofs: np.ndarray  # (E, n) full dof numbers
    C: np.ndarray  # (E, m, n)
    law: object
    d0: np.ndarray | None = None  # (E, m)
    F: np.ndarray | None = None  # generalized forces of the last evaluation

    def delta(self, u_full):
        d = np.einsum("emn,en->em", self.C, u_full[self.dofs])
        return d if self.d0 is None else d + self.d0

    def evaluate(self, u_full):
        F, D = self.law.evaluate(self.delta(u_full))
        self.F = F
        E, m, n = self.C.shape
        f, K = np.empty((E, n)), np.empty((E, n, n))
        kernels.link_matrices(self.C, np.ascontiguousarray(F), np.ascontiguousarray(D), f, K)
        return f, K

    def node_forces(self) -> np.ndarray:
        """Force the links put on each of their dofs (E, n): minus the internal force C^T F."""
        return -np.einsum("emn,em->en", self.C, self.F)


class Stateless:
    def commit(self):
        pass

    def revert(self):
        pass

    def get_state(self):
        return None

    def set_state(self, s):
        pass


class Linear(Stateless):
    def __init__(self, k):
        self.k = float(k)

    def evaluate(self, d):
        E, m = d.shape
        return self.k * d, np.broadcast_to(self.k * np.eye(m), (E, m, m)).copy()


class Table(Stateless):
    """Piecewise-linear F(delta) for one-component links, extended linearly beyond both ends (bolt spring curve)."""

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


class SmoothGap(Stateless):
    """Compression-only link F = k p (1/2 + atan(p/eps)/pi), p = closure: the ccx GAPUNI law the solid core uses for
    bolt bearing (assemble._bearing_gaps, eps = BEARING_SMOOTHING)."""

    def __init__(self, k, eps):
        self.k, self.eps = np.asarray(k, float), eps

    def evaluate(self, d):
        p = d[:, 0]
        k = self.k
        s = 0.5 + np.arctan(p / self.eps) / np.pi
        F = (k * p * s)[:, None]
        D = (k * s + k * p / np.pi * self.eps / (self.eps ** 2 + p ** 2))[:, None, None]
        return F, D


OPEN_STIFFNESS = 1e-9  # fraction of the penalty an open contact pair keeps in the tangent (not in its force; at
#                        1e-6 the force-free tangent slowed Newton on the friction splice from 8 to 29 increments)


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
        self.t, self.s = self.t_n.copy(), self.s_n.copy()
        self.slip = np.zeros(E, bool)
        self.N = np.zeros(E)
        self.closed = np.zeros(E, bool)  # status of the last evaluate (system.newton watches the active set)
        self.gap = np.zeros(E)  # normal gap of the last evaluate, mm (positive = open)

    def evaluate(self, d):
        g, s = d[:, 0], d[:, 1:]
        closed = g < 0
        self.closed = closed
        self.gap = g.copy()
        N = np.where(closed, -self.kn * g, 0.0)
        E = len(g)
        F = np.zeros((E, 3))
        D = np.zeros((E, 3, 3))
        # an open pair carries no force; its stiffness only keeps the tangent regular. With a force of 1e-6 kn g the
        # open pairs of the friction splice pulled the faces together with 4.2 kN, the closed pairs pressed 2.4 % more
        # than the bolt preload, and friction (mu times the closed pairs) came out at 1.024 mu N of the reported net N
        F[:, 0] = np.where(closed, self.kn * g, 0.0)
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

    def get_state(self):
        return (self.t_n.copy(), self.s_n.copy(), self.t.copy(), self.s.copy(), self.slip.copy(), self.N.copy())

    def set_state(self, st):
        self.t_n, self.s_n, self.t, self.s, self.slip, self.N = (v.copy() for v in st)


@dataclass
class Weld:
    """Throat-section weld station: delta = displacement of the part-A side against the part-B side in the throat
    axes (n, b, l); strains delta / h over the slab thickness h; stresses by the modal J2 law with the weld yield
    surface s_perp^2 + 3 (t_perp^2 + t_par^2) = fy^2; F = stress x (a x station length)."""
    law: ModalLaw
    area: np.ndarray
    h: float
    ep_n: np.ndarray = field(init=False)
    a_n: np.ndarray = field(init=False)

    def __post_init__(self):
        E = len(self.area)
        self.ep_n, self.a_n = np.zeros((E, 3)), np.zeros(E)
        self.ep, self.a = self.ep_n.copy(), self.a_n.copy()
        self.sig = np.zeros((E, 3))

    def evaluate(self, d):
        E = len(d)
        sig, D, ep, a = np.empty((E, 3)), np.empty((E, 3, 3)), np.empty((E, 3)), np.empty(E)
        lw = self.law
        if kernels.modal_points(np.ascontiguousarray(d / self.h), self.ep_n, self.a_n, lw.c, lw.p, lw.fy, lw.h,
                                sig, D, ep, a):
            raise FloatingPointError("пластический возврат в шве не сошёлся")
        self.sig, self.ep, self.a = sig, ep, a
        return sig * self.area[:, None], D * (self.area / self.h)[:, None, None]

    def commit(self):
        self.ep_n, self.a_n = self.ep.copy(), self.a.copy()

    def revert(self):
        pass

    def get_state(self):
        return (self.ep_n.copy(), self.a_n.copy(), self.sig.copy())

    def set_state(self, s):
        self.ep_n, self.a_n, self.sig = (v.copy() for v in s)
        self.ep, self.a = self.ep_n.copy(), self.a_n.copy()
