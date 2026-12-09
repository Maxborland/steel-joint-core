"""Flat 4-node shell, 6 dof per node (ux, uy, uz, rx, ry, rz in global axes), layered J2 plasticity.

Local frame per element: e3 = plate normal, e1 along the element's first side pair, e2 = e3 x e1. Kinematics in the
local frame, u = u0 + z ry, v = v0 - z rx (Reissner-Mindlin):
- membrane: bilinear Q4 plus 4 enhanced assumed strains (Simo and Rifai 1990, "A class of mixed assumed strain
  methods and the method of incompatible modes", IJNME 29), condensed per element; passes the patch test (enhanced
  field orthogonal to constants through the j0/j factor);
- bending: bilinear rotations, curvatures k = (ry,x ; -rx,y ; ry,y - rx,x);
- transverse shear: MITC4 assumed covariant shear strains tied at the side midpoints (Bathe and Dvorkin 1986,
  "A formulation of general shell elements - the use of mixed interpolation of tensorial components", IJNME 22),
  elastic, shear factor 5/6, outside the yield function;
- drilling: Hughes and Brezzi (1989) penalty on rz - (v,x - u,y)/2, stiffness DRILL * G * t.
In-plane 2 x 2 Gauss points. Through the thickness two equal layers with two Gauss points each (exact elastic bending
and exact limit moment, prototypes/fast_shell/FINDINGS.md) plus two sampling points on the faces z = -/+ t/2 with
zero weight: they carry their own plastic history and give the surface plastic strain that the 5 % limit is checked
on (IDEA integrates with 5 Gauss-Lobatto points, which include both faces; references/cbfem-theory.md).
Geometrically linear: the B matrices are built once; each Newton iteration only reruns the material.
"""
from __future__ import annotations

import numpy as np

from . import kernels
from .material import T_PLANE, ModalLaw

DRILL = 1e-3
KAPPA = 5.0 / 6.0
XI = np.array([-1.0, 1.0, 1.0, -1.0])
ETA = np.array([-1.0, -1.0, 1.0, 1.0])
GP = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) / np.sqrt(3.0)


def thickness_points():
    """Points and weights on [-1/2, 1/2] (multiply z and w by t): 2 layers x 2 Gauss points, then the two faces."""
    x, w = np.polynomial.legendre.leggauss(2)
    z = np.concatenate([-0.25 + x / 4, 0.25 + x / 4, [-0.5, 0.5]])
    return z, np.concatenate([w / 4, w / 4, [0.0, 0.0]])


def shape(xi, eta):
    n = 0.25 * (1 + XI * xi) * (1 + ETA * eta)
    dn = np.stack([0.25 * XI * (1 + ETA * eta), 0.25 * ETA * (1 + XI * xi)])  # (2, 4)
    return n, dn


class ShellSet:
    """All elements of one plate: same thickness, material and normal."""

    def __init__(self, conn: np.ndarray, xyz: np.ndarray, normal, thickness: float, law: ModalLaw):
        self.conn = np.asarray(conn, np.int64)
        E = len(self.conn)
        X = xyz[self.conn]  # (E, 4, 3)
        self.centroid, self._patch = X.mean(1), None
        e3 = np.broadcast_to(np.asarray(normal, float) / np.linalg.norm(normal), (E, 3))
        d = X[:, 1] - X[:, 0] + X[:, 2] - X[:, 3]
        d -= (d * e3).sum(1)[:, None] * e3
        e1 = d / np.linalg.norm(d, axis=1)[:, None]
        e2 = np.cross(e3, e1)
        self.R = np.stack([e1, e2, e3], axis=1)  # rows: local axes
        xy = np.einsum("eij,eaj->eai", self.R[:, :2], X - X.mean(1)[:, None])  # (E, 4, 2)
        self.t, self.law = thickness, law
        G = law.c[2]
        z, w = thickness_points()
        self.zs, self.zw = z * thickness, w * thickness
        self.Ds = KAPPA * G * thickness
        self.kd = DRILL * G * thickness
        _, dn0 = shape(0.0, 0.0)
        J0 = np.einsum("ra,eak->erk", dn0, xy)
        J0i = np.linalg.inv(J0)
        j0 = np.linalg.det(J0)
        if np.any(j0 <= 0):
            raise ValueError("элемент оболочки с обратным обходом узлов")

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
            if np.any(j <= 0):
                raise ValueError("вырожденный элемент оболочки (якобиан не положителен)")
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
        self.ep, self.a = self.ep_n.copy(), self.a_n.copy()
        self.sig = np.zeros((E, 4, nz, 3))
        self.dofs = (6 * self.conn[:, :, None] + np.arange(6)).reshape(E, 24)
        self._f = np.empty((E, 24))
        self._K = np.empty((E, 24, 24))
        self._Kai = np.empty((E, 4, 4))
        self._Kau = np.empty((E, 4, 24))
        self._fa = np.empty((E, 4))
        self._base = self._base_n = None  # see mark

    def evaluate(self, u_full: np.ndarray):
        """Condensed internal force (E, 24) and tangent (E, 24, 24) in global axes at displacement u_full."""
        x = np.ascontiguousarray(np.concatenate([u_full[self.dofs], self.alpha], axis=1))
        lw = self.law
        bad = kernels.shell_elements(self.Bx, self.wJ, x, self.zs, self.zw, lw.c, lw.p, lw.fy, lw.h, T_PLANE,
                                     self.ep_n, self.a_n, self.Ds, self.kd, self._f, self._K, self._Kai, self._Kau,
                                     self._fa, self.sig, self.ep, self.a)
        if bad:
            raise FloatingPointError("пластический возврат не сошёлся")
        return self._f, self._K

    def mark(self):
        """Keep the enhanced modes and their condensation data of the last evaluate as the base of later steps."""
        self._base = (self.alpha.copy(), self._fa.copy(), self._Kau.copy(), self._Kai.copy())

    def update_alpha(self, du_full: np.ndarray):
        """Enhanced modes at base displacement + du: alpha = alpha_b - Kaa^-1 (f_a + Kau du), all from the base. The
        evaluate of a rejected trial overwrites the condensation arrays, so every trial of a line search starts from
        the marked base (with no base, e.g. after set_state, alpha stays as it is)."""
        if self._base is None:
            return
        a0, fa, Kau, Kai = self._base
        self.alpha = a0 - np.einsum("eij,ej->ei", Kai, fa + np.einsum("eij,ej->ei", Kau, du_full[self.dofs]))

    def commit(self):
        self.alpha_n = self.alpha.copy()
        self.ep_n, self.a_n = self.ep.copy(), self.a.copy()
        self.mark()
        self._base_n = self._base

    def revert(self):
        self.alpha = self.alpha_n.copy()
        self._base = self._base_n

    def get_state(self):
        return (self.alpha_n.copy(), self.ep_n.copy(), self.a_n.copy(), self.sig.copy())

    def set_state(self, s):
        self.alpha_n, self.ep_n, self.a_n, self.sig = (v.copy() for v in s)
        self.alpha = self.alpha_n.copy()
        self._base = self._base_n = None

    def set_strain_patch(self, radius: float):
        """Measure the plate strain over patches: element_peeq of an element becomes the area mean, over the elements
        whose centroids lie within radius of its own, of their face strains. radius 0 restores the point peak."""
        self._patch = None
        if radius <= 0:
            return
        from scipy.sparse import csr_matrix
        from scipy.spatial import cKDTree

        tree = cKDTree(self.centroid)
        pairs = tree.query_pairs(radius, output_type="ndarray")
        own = np.arange(len(self.conn))
        rows = np.concatenate([pairs[:, 0], pairs[:, 1], own])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0], own])
        w = csr_matrix((self.area[cols], (rows, cols)), shape=(len(own), len(own)))
        self._patch = csr_matrix(w.multiply(1.0 / w.sum(1)))

    def element_peeq(self) -> np.ndarray:
        """Committed equivalent plastic strain per element: the largest over all points (faces included), or with a
        strain patch the larger of the two patch means of the face strains (set_strain_patch)."""
        a = self.a_n.reshape(len(self.conn), 4, -1)
        if self._patch is None:
            return a.max((1, 2))
        return (self._patch @ a[:, :, -2:].mean(1)).max(1)

    def element_mises(self) -> np.ndarray:
        s = self.sig
        vm = np.sqrt(s[..., 0] ** 2 + s[..., 1] ** 2 - s[..., 0] * s[..., 1] + 3 * s[..., 2] ** 2)
        return vm.reshape(len(self.conn), -1).max(1)
