"""Flat 4-node shell, 6 dof per node (ux, uy, uz, rx, ry, rz in global axes), layered J2 plasticity.

Local frame per element: e3 = plate normal, e1 along the element's first side pair, e2 = e3 x e1. Kinematics in the
local frame, u = u0 + z ry, v = v0 - z rx (Reissner-Mindlin):
- membrane: bilinear Q4 plus 4 enhanced assumed strains (Simo and Rifai 1990, "A class of mixed assumed strain
  methods and the method of incompatible modes", IJNME 29), condensed per element; removes in-plane bending locking
  and passes the patch test (enhanced field orthogonal to constants through the j0/j factor);
- bending: bilinear rotations, curvatures k = (ry,x ; -rx,y ; ry,y - rx,x);
- transverse shear: MITC4 assumed covariant shear strains tied at the side midpoints (Bathe and Dvorkin 1986,
  "A formulation of general shell elements - the use of mixed interpolation of tensorial components", IJNME 22),
  elastic, shear factor 5/6, not part of the yield function (as in layered shells of Abaqus, see the report);
- drilling: Hughes and Brezzi (1989) penalty on rz - (v,x - u,y)/2, stiffness DRILL * G * t, 2 x 2 points.
In-plane 2 x 2 Gauss points; through the thickness the rule chosen in check_b (section_rule.py).
Geometrically linear: constant B matrices are built once; each Newton iteration only reruns the material.
"""
from __future__ import annotations

import numpy as np

from material import T_PLANE, ModalLaw, return_map

DRILL = 1e-3
KAPPA = 5.0 / 6.0
USE_NUMBA = True  # compiled element loop (shell_nb.py); False runs the numpy path, kept as its reference
XI = np.array([-1.0, 1.0, 1.0, -1.0])
ETA = np.array([-1.0, -1.0, 1.0, 1.0])
GP = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) / np.sqrt(3.0)


def zrule(name: str):
    """Points and weights through the thickness on [-1/2, 1/2] (multiply z by t, w by t)."""
    if name.startswith("lobatto"):
        n = int(name[7:])
        tab = {3: ([-1, 0, 1], [1 / 3, 4 / 3, 1 / 3]),
               5: ([-1, -np.sqrt(3 / 7), 0, np.sqrt(3 / 7), 1], [0.1, 49 / 90, 32 / 45, 49 / 90, 0.1])}[n]
        return np.array(tab[0]) / 2, np.array(tab[1]) / 2
    if name.startswith("gauss"):
        x, w = np.polynomial.legendre.leggauss(int(name[5:]))
        return x / 2, w / 2
    if name.startswith("L"):  # "L2G2": 2 equal layers, Gauss 2 in each
        nl, ng = (int(s) for s in name[1:].split("G"))
        x, w = np.polynomial.legendre.leggauss(ng)
        edges = np.linspace(-0.5, 0.5, nl + 1)
        z = np.concatenate([(a + b) / 2 + x * (b - a) / 2 for a, b in zip(edges[:-1], edges[1:])])
        return z, np.tile(w / (2 * nl), nl)
    if name.startswith("mid"):  # n equal layers, midpoint each
        n = int(name[3:])
        return (np.arange(n) + 0.5) / n - 0.5, np.full(n, 1.0 / n)
    raise ValueError(name)


def shape(xi, eta):
    n = 0.25 * (1 + XI * xi) * (1 + ETA * eta)
    dn = np.stack([0.25 * XI * (1 + ETA * eta), 0.25 * ETA * (1 + XI * xi)])  # (2, 4)
    return n, dn


class ShellSet:
    """All elements of one plate: same thickness, material and normal."""

    def __init__(self, conn: np.ndarray, xyz: np.ndarray, normal, thickness: float, law: ModalLaw, nu: float,
                 rule: str = "L2G2"):
        self.conn = np.asarray(conn, int)
        E = len(self.conn)
        X = xyz[self.conn]  # (E, 4, 3)
        e3 = np.broadcast_to(np.asarray(normal, float) / np.linalg.norm(normal), (E, 3))
        d = X[:, 1] - X[:, 0] + X[:, 2] - X[:, 3]
        d -= (d * e3).sum(1)[:, None] * e3
        e1 = d / np.linalg.norm(d, axis=1)[:, None]
        e2 = np.cross(e3, e1)
        self.R = np.stack([e1, e2, e3], axis=1)  # rows: local axes
        xy = np.einsum("eij,eaj->eai", self.R[:, :2], X - X.mean(1)[:, None])  # (E, 4, 2)
        self.t, self.law = thickness, law
        G = law.c[2]
        self.zs, self.zw = zrule(rule)
        self.zs, self.zw = self.zs * thickness, self.zw * thickness
        self.Ds = KAPPA * G * thickness
        self.kd = DRILL * G * thickness
        n0, dn0 = shape(0.0, 0.0)
        J0 = np.einsum("ra,eak->erk", dn0, xy)
        J0i = np.linalg.inv(J0)
        j0 = np.linalg.det(J0)
        if np.any(j0 <= 0):
            raise ValueError("элемент с обратным обходом узлов")

        def jac(xi, eta):
            n, dn = shape(xi, eta)
            return n, dn, np.einsum("ra,eak->erk", dn, xy)

        tying = {}
        for name, (xi, eta) in {"A": (0, 1), "C": (0, -1), "B": (1, 0), "D": (-1, 0)}.items():
            n, dn, J = jac(xi, eta)
            row = np.zeros((E, 24))
            r = 0 if name in "AC" else 1  # e_xi at A, C; e_eta at B, D
            row[:, 2::6] = dn[r]
            row[:, 4::6] = n[None, :] * J[:, r, 0][:, None]
            row[:, 3::6] = -n[None, :] * J[:, r, 1][:, None]
            tying[name] = row
        Bm = np.zeros((E, 4, 3, 24))
        Bb = np.zeros((E, 4, 3, 24))
        Bs = np.zeros((E, 4, 2, 24))
        Bd = np.zeros((E, 4, 24))
        Gm = np.zeros((E, 4, 3, 4))
        wJ = np.zeros((E, 4))
        for g, (xi, eta) in enumerate(GP):
            n, dn, J = jac(xi, eta)
            j = np.linalg.det(J)
            Ji = np.linalg.inv(J)
            dx = np.einsum("eij,ja->eia", Ji, dn)  # (E, 2, 4): N_a,x and N_a,y
            Nx, Ny = dx[:, 0], dx[:, 1]
            Bm[:, g, 0, 0::6] = Nx
            Bm[:, g, 1, 1::6] = Ny
            Bm[:, g, 2, 0::6] = Ny
            Bm[:, g, 2, 1::6] = Nx
            Bb[:, g, 0, 4::6] = Nx
            Bb[:, g, 1, 3::6] = -Ny
            Bb[:, g, 2, 4::6] = Ny
            Bb[:, g, 2, 3::6] = -Nx
            e_xi = 0.5 * (1 + eta) * tying["A"] + 0.5 * (1 - eta) * tying["C"]
            e_eta = 0.5 * (1 + xi) * tying["B"] + 0.5 * (1 - xi) * tying["D"]
            Bs[:, g] = np.einsum("eij,ejk->eik", Ji, np.stack([e_xi, e_eta], axis=1))
            Bd[:, g, 5::6] = n
            Bd[:, g, 1::6] += -0.5 * Nx
            Bd[:, g, 0::6] += 0.5 * Ny
            for k, Et in enumerate(([[xi, 0], [0, 0]], [[0, 0], [0, eta]], [[0, xi / 2], [xi / 2, 0]],
                                    [[0, eta / 2], [eta / 2, 0]])):
                eps = np.einsum("eij,jk,elk->eil", J0i, np.array(Et, float), J0i) * (j0 / j)[:, None, None]
                Gm[:, g, :, k] = np.stack([eps[:, 0, 0], eps[:, 1, 1], 2 * eps[:, 0, 1]], axis=1)
            wJ[:, g] = j
        self.wJ = wJ
        self.area = wJ.sum(1)
        # generalized strains (em 3, k 3, g 2, gd 1) in terms of global dofs, plus the 4 enhanced modes: (E, 4, 9, 28)
        Rbig = np.zeros((E, 24, 24))
        for a in range(8):
            Rbig[:, 3 * a:3 * a + 3, 3 * a:3 * a + 3] = self.R
        Bl = np.concatenate([Bm, Bb, Bs, Bd[:, :, None, :]], axis=2)
        self.Bx = np.zeros((E, 4, 9, 28))
        self.Bx[..., :24] = Bl @ Rbig[:, None]
        self.Bx[:, :, :3, 24:] = Gm
        nz = len(self.zs)
        self.alpha = np.zeros((E, 4))
        self.alpha_n = np.zeros((E, 4))
        self.ep_n = np.zeros((E, 4, nz, 3))
        self.a_n = np.zeros((E, 4, nz))
        self.ep = self.ep_n.copy()
        self.a = self.a_n.copy()
        self.sig = np.zeros((E, 4, nz, 3))
        self.dofs = (6 * self.conn[:, :, None] + np.arange(6)).reshape(E, 24)

    # ------------------------------------------------------------ evaluation
    def strains(self, u_full: np.ndarray):
        """Generalized strains (E, 4, 9) at the in-plane points: membrane (with enhanced part), curvature, shear, drill."""
        x = np.concatenate([u_full[self.dofs], self.alpha], axis=1)
        return self.Bx @ x[:, None, :, None]

    def evaluate(self, u_full: np.ndarray):
        """Internal force and condensed tangent (global axes) of every element at displacement u_full."""
        f, K = self._element_nb(u_full) if USE_NUMBA else self._element_np(u_full)
        Kuu, Kau, Kaa = K[:, :24, :24], K[:, 24:, :24], K[:, 24:, 24:]
        h = f[:, 24:]
        Kaai = np.linalg.inv(Kaa)
        self._cond = (Kaai, Kau, h)
        X = Kau.transpose(0, 2, 1) @ Kaai  # (E, 24, 4)
        return f[:, :24] - (X @ h[..., None])[..., 0], Kuu - X @ Kau

    def _element_nb(self, u_full):
        import shell_nb
        E, nz = len(self.conn), len(self.zs)
        x = np.ascontiguousarray(np.concatenate([u_full[self.dofs], self.alpha], axis=1))
        f, K = np.empty((E, 28)), np.empty((E, 28, 28))
        self.sig, self.ep, self.a = np.empty((E, 4, nz, 3)), np.empty((E, 4, nz, 3)), np.empty((E, 4, nz))
        lw = self.law
        bad = shell_nb.evaluate(self.Bx, self.wJ, x, self.zs, self.zw, lw.c, lw.p, float(lw.fy), float(lw.h), T_PLANE,
                                self.ep_n, self.a_n, float(self.Ds), float(self.kd), f, K, self.sig, self.ep, self.a)
        if bad:
            raise RuntimeError("пластический возврат не сошёлся")
        return f, K

    def _element_np(self, u_full):
        gen = self.strains(u_full)[..., 0]
        z, w = self.zs, self.zw
        eps = gen[:, :, None, 0:3] + z[None, None, :, None] * gen[:, :, None, 3:6]
        sm, Dm, self.ep, self.a = return_map(self.law, eps @ T_PLANE.T, self.ep_n, self.a_n)
        self.sig = sm @ T_PLANE  # Cartesian (s11, s22, s12)
        D = T_PLANE.T @ Dm @ T_PLANE
        E = len(self.conn)
        S = np.empty((E, 4, 9))
        S[..., 0:3] = np.einsum("egzi,z->egi", self.sig, w)
        S[..., 3:6] = np.einsum("egzi,z->egi", self.sig, w * z)
        S[..., 6:8] = self.Ds * gen[..., 6:8]
        S[..., 8] = self.kd * gen[..., 8]
        Dg = np.zeros((E, 4, 9, 9))
        Dg[..., 0:3, 0:3] = np.einsum("egzij,z->egij", D, w)
        Dg[..., 0:3, 3:6] = Dg[..., 3:6, 0:3] = np.einsum("egzij,z->egij", D, w * z)
        Dg[..., 3:6, 3:6] = np.einsum("egzij,z->egij", D, w * z * z)
        Dg[..., 6, 6] = Dg[..., 7, 7] = self.Ds
        Dg[..., 8, 8] = self.kd
        wJ = self.wJ[..., None, None]
        BxT = self.Bx.transpose(0, 1, 3, 2)
        f = (BxT @ (S[..., None] * wJ)).sum(1)[..., 0]  # (E, 28)
        K = (BxT @ ((Dg * wJ) @ self.Bx)).sum(1)  # (E, 28, 28)
        return f, K

    def update_alpha(self, du_full: np.ndarray):
        Kaai, Kau, h = self._cond
        r = h + (Kau @ du_full[self.dofs][..., None])[..., 0]
        self.alpha -= (Kaai @ r[..., None])[..., 0]

    def commit(self):
        self.alpha_n = self.alpha.copy()
        self.ep_n, self.a_n = self.ep.copy(), self.a.copy()

    def revert(self):
        self.alpha = self.alpha_n.copy()

    def peeq_max(self):
        """Largest equivalent plastic strain and the element holding it (committed state)."""
        per = self.a_n.reshape(len(self.conn), -1).max(1)
        k = int(np.argmax(per))
        return float(per[k]), k

    def mises(self):
        s = self.sig
        return np.sqrt(s[..., 0] ** 2 + s[..., 1] ** 2 - s[..., 0] * s[..., 1] + 3 * s[..., 2] ** 2)
