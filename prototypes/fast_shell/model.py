"""Model container, linear constraints by elimination, vectorized assembly and the Newton driver with PARDISO.

Dofs: 6 per node (ux, uy, uz, rx, ry, rz) in global axes, then scalar dofs (bolt pretension gaps).
Constraints: u_dep = sum c_j u_j, resolved by substitution into u_full = T u_red; fixed dofs keep their value.
Assembly: every element and link value is mapped once to the reduced CSR pattern through a sparse matrix A, so in
the Newton loop the reduced tangent is K_red.data = A @ (all element values): no Python loop over elements.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from links import LinkGroup
from shell import ShellSet


class Timer:
    def __init__(self):
        self.t = {}

    def add(self, key, dt):
        self.t[key] = self.t.get(key, 0.0) + dt


@dataclass
class Model:
    xyz: list = field(default_factory=list)
    n_scalar: int = 0
    shells: list = field(default_factory=list)  # ShellSet
    shell_part: list = field(default_factory=list)
    links: list = field(default_factory=list)  # LinkGroup
    cons: dict = field(default_factory=dict)  # dep dof -> {indep dof: coef}
    fixed: set = field(default_factory=set)
    timer: Timer = field(default_factory=Timer)

    def add_nodes(self, pts) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, float))
        first = len(self.xyz)
        self.xyz.extend(pts)
        return np.arange(first, first + len(pts))

    def add_scalar(self) -> int:
        self.n_scalar += 1
        return self.n_scalar - 1

    @property
    def coords(self):
        return np.asarray(self.xyz)

    @property
    def n_full(self):
        return 6 * len(self.xyz) + self.n_scalar

    def scalar_dof(self, k):
        return 6 * len(self.xyz) + k

    # ------------------------------------------------------------ constraints
    def constrain(self, dep: int, terms: dict):
        if dep in self.cons or dep in self.fixed:
            raise ValueError(f"степень свободы {dep} уже связана или закреплена")
        self.cons[int(dep)] = {int(k): float(v) for k, v in terms.items() if v != 0.0}

    def rigid(self, slaves, master: int, rotations=True):
        """Slave nodes follow master node as a rigid body: u_s = u_m + r_m x (x_s - x_m); r_s = r_m."""
        X = self.coords
        for s in np.atleast_1d(slaves):
            r = X[s] - X[master]
            # (theta x r)_d
            cross = ((0.0, r[2], -r[1]), (-r[2], 0.0, r[0]), (r[1], -r[0], 0.0))
            for d in range(3):
                terms = {6 * master + d: 1.0}
                for k in range(3):
                    if abs(cross[d][k]) > 1e-12:
                        terms[6 * master + 3 + k] = cross[d][k]
                self.constrain(6 * s + d, terms)
                if rotations:
                    self.constrain(6 * s + 3 + d, {6 * master + 3 + d: 1.0})

    def distributing(self, ref: int, nodes, weights=None):
        """RBE3-type link: the reference node moves with the weighted least-squares rigid motion of the nodes.
        u_ref = sum w u_i + theta x (x_ref - x_bar), theta = S^-1 sum w r_i x u_i, S = sum w (|r|^2 I - r r^T)."""
        X = self.coords
        nodes = np.atleast_1d(nodes)
        w = np.full(len(nodes), 1.0 / len(nodes)) if weights is None else np.asarray(weights) / np.sum(weights)
        xb = (w[:, None] * X[nodes]).sum(0)
        r = X[nodes] - xb
        S = sum(wi * (ri @ ri * np.eye(3) - np.outer(ri, ri)) for wi, ri in zip(w, r))
        Si = np.linalg.inv(S)
        # theta = Si sum_i w_i [r_i]x u_i ;  [r]x u = r x u
        th = np.zeros((3, len(nodes), 3))  # theta_d as coefficients of u_{i,k}
        for i, (wi, ri) in enumerate(zip(w, r)):
            rx = np.array([[0, -ri[2], ri[1]], [ri[2], 0, -ri[0]], [-ri[1], ri[0], 0]])
            th[:, i, :] = wi * Si @ rx
        lever = X[ref] - xb
        lx = np.array([[0, -lever[2], lever[1]], [lever[2], 0, -lever[0]], [-lever[1], lever[0], 0]])
        for d in range(3):
            terms = {}
            for i, n in enumerate(nodes):
                for k in range(3):
                    c = (w[i] if k == d else 0.0) - (lx[d] @ th[:, i, k])  # (theta x lever)_d = -(lever x theta)_d
                    terms[6 * n + k] = terms.get(6 * n + k, 0.0) + c
            self.constrain(6 * ref + d, terms)
            self.constrain(6 * ref + 3 + d, {6 * n + k: th[d, i, k] for i, n in enumerate(nodes) for k in range(3)})

    # ------------------------------------------------------------ system
    def referenced(self) -> np.ndarray:
        parts = [s.dofs.ravel() for s in self.shells] + [g.dofs.ravel() for g in self.links]
        parts += [np.array(list(self.cons), int)] + [np.array(list(t), int) for t in self.cons.values() if t]
        return np.unique(np.concatenate(parts))


class System:
    """Reduced system for one set of fixed dofs."""

    def __init__(self, model: Model, extra_fixed=()):
        t0 = time.perf_counter()
        m = model
        n = m.n_full
        fixed = np.zeros(n, bool)
        fixed[list(m.fixed | set(extra_fixed))] = True
        ref = np.zeros(n, bool)
        ref[m.referenced()] = True
        fixed |= ~ref
        dep = np.zeros(n, bool)
        dep[list(m.cons)] = True
        if np.any(dep & fixed):
            bad = np.flatnonzero(dep & fixed)[:5]
            raise ValueError(f"зависимые степени свободы закреплены: {bad}")
        rows, cols, vals = [], [], []
        for d, terms in m.cons.items():
            for j, c in terms.items():
                rows.append(d)
                cols.append(j)
                vals.append(c)
        free = np.flatnonzero(~dep & ~fixed)
        rows += list(free)
        cols += list(free)
        vals += [1.0] * len(free)
        S = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        for _ in range(30):
            S2 = (S @ S).tocsr()
            S2.eliminate_zeros()
            if not np.any(dep[S2.indices]):
                S = S2
                break
            S = S2
        else:
            raise ValueError("цикл в связях")
        S = S.tocsc()[:, free].tocsr()
        S.eliminate_zeros()
        self.T = S
        self.free = free
        self.n_red = len(free)
        self.model = model
        # assembly map
        rr, cc = [], []
        for s in m.shells:
            d = s.dofs
            rr.append(np.repeat(d, 24, axis=1).ravel())
            cc.append(np.tile(d, (1, 24)).ravel())
        for g in m.links:
            k = g.dofs.shape[1]
            rr.append(np.repeat(g.dofs, k, axis=1).ravel())
            cc.append(np.tile(g.dofs, (1, k)).ravel())
        I, J = np.concatenate(rr), np.concatenate(cc)
        Tc = self.T
        cI = np.diff(Tc.indptr)[I]
        cJ = np.diff(Tc.indptr)[J]
        cnt = cI * cJ
        v = np.repeat(np.arange(len(I)), cnt)
        start = np.repeat(np.cumsum(cnt) - cnt, cnt)
        k = np.arange(len(v)) - start
        cJv = cJ[v]
        pa = Tc.indptr[I[v]] + k // cJv
        pb = Tc.indptr[J[v]] + k % cJv
        a, b = Tc.indices[pa], Tc.indices[pb]
        coef = Tc.data[pa] * Tc.data[pb]
        key = a.astype(np.int64) * self.n_red + b
        ukey, pos = np.unique(key, return_inverse=True)
        self.A = sp.csr_matrix((coef, (pos, v)), shape=(len(ukey), len(I)))
        ra, cb = ukey // self.n_red, ukey % self.n_red
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(ra, minlength=self.n_red))]).astype(np.int32)
        self.indices = cb.astype(np.int32)
        if np.any(np.diff(self.indptr) == 0):
            raise ValueError("в системе есть степени свободы без жёсткости")
        import pypardiso
        self.solver = pypardiso.PyPardisoSolver(mtype=11)
        self.analysed = False
        self.setup_seconds = time.perf_counter() - t0

    def assemble(self, u_full):
        """Internal force (full) and reduced tangent (CSR)."""
        m = self.model
        fs, ks, ds = [], [], []
        t0 = time.perf_counter()
        for s in m.shells:
            f, K = s.evaluate(u_full)
            fs.append(f.ravel())
            ks.append(K.ravel())
            ds.append(s.dofs.ravel())
        t1 = time.perf_counter()
        m.timer.add("shell_material", t1 - t0)
        for g in m.links:
            f, K = g.evaluate(u_full)
            fs.append(f.ravel())
            ks.append(K.ravel())
            ds.append(g.dofs.ravel())
        t2 = time.perf_counter()
        m.timer.add("links", t2 - t1)
        f_int = np.bincount(np.concatenate(ds), weights=np.concatenate(fs), minlength=m.n_full)
        data = self.A @ np.concatenate(ks)
        K = sp.csr_matrix((data, self.indices, self.indptr), shape=(self.n_red, self.n_red))
        m.timer.add("assembly", time.perf_counter() - t2)
        return f_int, K

    def solve(self, K, r):
        t0 = time.perf_counter()
        s = self.solver
        s._check_A(K)
        b = r.reshape(-1, 1)
        s.set_phase(23 if self.analysed else 13)
        x = s._call_pardiso(K, b)
        self.analysed = True
        self.model.timer.add("linear_solve", time.perf_counter() - t0)
        return x.ravel()

    def release(self):
        self.solver.free_memory(everything=True)


@dataclass
class Increment:
    lam: float
    iterations: int


class NewtonError(RuntimeError):
    pass


def run_step(model: Model, system: System, u: np.ndarray, f_unit: np.ndarray, lam0: float, lam1: float, dt: float,
             on_converged=None, dt_min=1e-4, dt_max=None, tol=1e-6, max_iter=30, f_base=None, log=None):
    """Ramp f_ext = f_base + lam f_unit from lam0 to lam1 with automatic cutback; returns u and the increment log."""
    dt_max = dt_max or dt
    f_base = np.zeros_like(f_unit) if f_base is None else f_base
    lam = lam0
    incs = []
    easy = 0
    T = system.T
    while lam < lam1 - 1e-12:
        d = min(dt, lam1 - lam)
        lam_t = lam + d
        f_ext = f_base + lam_t * f_unit
        u_t = u.copy()
        ok = False
        fe = T.T @ f_ext
        ref = max(np.linalg.norm(fe), 1.0)

        def residual(uu):
            f_int, K = system.assemble(uu)
            r = T.T @ (f_ext - f_int)
            return r, K, np.linalg.norm(r)

        try:
            r, K, rn = residual(u_t)
        except (RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            rn = np.inf
        for it in range(max_iter):
            if log is not None:
                log.append((lam_t, it, rn / ref))
            if it > 0 and rn <= tol * ref:
                ok = True
                break
            if not np.isfinite(rn) or (it > 6 and rn > 1e3 * ref):
                break
            du = T @ system.solve(K, r)
            # backtracking line search on the residual norm (halving, at most 3 times)
            base = [(s.alpha.copy(), s._cond) for s in model.shells]
            eta, best = 1.0, None
            for _ in range(4):
                for s, (a0, c0) in zip(model.shells, base):
                    s.alpha, s._cond = a0.copy(), c0
                    s.update_alpha(eta * du)
                try:
                    rt, Kt, rnt = residual(u_t + eta * du)
                except (RuntimeError, FloatingPointError, np.linalg.LinAlgError):
                    rnt = np.inf
                if np.isfinite(rnt) and (best is None or rnt < best[0]):
                    best = (rnt, eta)
                if rnt < rn:
                    break
                eta *= 0.5
            if best is None:
                rn = np.inf
                break
            if best[1] != eta:
                eta = best[1]
                for s, (a0, c0) in zip(model.shells, base):
                    s.alpha, s._cond = a0.copy(), c0
                    s.update_alpha(eta * du)
                rt, Kt, rnt = residual(u_t + eta * du)
            u_t = u_t + eta * du
            r, K, rn = rt, Kt, rnt
        if not ok:
            for s in model.shells:
                s.revert()
            for g in model.links:
                g.law.revert()
            dt = d / 2
            easy = 0
            if dt < dt_min * (lam1 - lam0):
                raise NewtonError(f"шаг нагрузки меньше минимального при lam = {lam:.6g}")
            continue
        u = u_t
        for s in model.shells:
            s.commit()
        for g in model.links:
            g.law.commit()
        lam = lam_t
        incs.append(Increment(lam, it))
        if on_converged and on_converged(lam, u):
            break
        easy = easy + 1 if it <= 5 else 0
        if easy >= 2:
            dt = min(dt * 1.5, dt_max)
    return u, incs
