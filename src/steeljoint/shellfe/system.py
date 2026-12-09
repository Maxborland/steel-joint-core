"""Model container, linear constraints by elimination, assembly into the reduced sparse system, Newton with PARDISO.

Dofs: 6 per node (ux, uy, uz, rx, ry, rz) in global axes. A scalar dof (bolt pretension gap) is the first dof of
a node that nothing else uses.
Constraints u_dep = sum c_j u_j are resolved by substitution, u_full = T u_red; fixed dofs stay zero.
Assembly: every element and link matrix entry maps to one entry of the reduced CSR pattern through the sparse
matrix A (built once per System), so K_red.data = A @ (all element values) and there is no Python loop over
elements in the Newton loop. Without frictional contact the tangent is symmetric: only its upper triangle is
assembled and PARDISO factorizes it as positive definite (Cholesky, about half the time of the unsymmetric LU),
falling back to symmetric indefinite if that fails.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .links import Contact, LinkGroup
from .shell import ShellSet


class NewtonError(RuntimeError):
    pass


@dataclass
class Model:
    xyz: list = field(default_factory=list)
    shells: list = field(default_factory=list)  # ShellSet
    links: list = field(default_factory=list)  # LinkGroup
    cons: dict = field(default_factory=dict)  # dep dof -> {indep dof: coef}
    fixed: set = field(default_factory=set)
    timer: dict = field(default_factory=dict)

    def tick(self, key, dt):
        self.timer[key] = self.timer.get(key, 0.0) + dt

    def add_nodes(self, pts) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, float))
        first = len(self.xyz)
        self.xyz.extend(pts)
        return np.arange(first, first + len(pts))

    @property
    def coords(self):
        return np.asarray(self.xyz)

    @property
    def n_full(self):
        return 6 * len(self.xyz)

    def free_dof(self, dof: int) -> bool:
        return dof not in self.cons and dof not in self.fixed

    def constrain(self, dep: int, terms: dict):
        if not self.free_dof(dep):
            raise ValueError(f"степень свободы {dep} уже связана или закреплена")
        self.cons[int(dep)] = {int(k): float(v) for k, v in terms.items() if v != 0.0}

    def rigid(self, slaves, master: int, rotations=True):
        """Slave nodes follow the master node as a rigid body: u_s = u_m + theta_m x (x_s - x_m), theta_s = theta_m."""
        X = self.coords
        for s in np.atleast_1d(slaves):
            r = X[s] - X[master]
            cross = ((0.0, r[2], -r[1]), (-r[2], 0.0, r[0]), (r[1], -r[0], 0.0))  # (theta x r)_d per theta_k
            for d in range(3):
                terms = {6 * master + d: 1.0}
                terms.update({6 * master + 3 + k: cross[d][k] for k in range(3) if abs(cross[d][k]) > 1e-12})
                self.constrain(6 * s + d, terms)
                if rotations:
                    self.constrain(6 * s + 3 + d, {6 * master + 3 + d: 1.0})

    def distributing(self, ref: int, nodes):
        """RBE3-type link: the reference node takes the least-squares rigid motion of the nodes (equal weights).
        u_ref = mean u_i + theta x (x_ref - x_bar), theta = S^-1 sum r_i x u_i / n, S = sum (|r|^2 I - r r^T) / n."""
        X = self.coords
        nodes = np.atleast_1d(nodes)
        w = 1.0 / len(nodes)
        xb = X[nodes].mean(0)
        r = X[nodes] - xb
        S = sum(w * (ri @ ri * np.eye(3) - np.outer(ri, ri)) for ri in r)
        Si = np.linalg.inv(S)
        th = np.stack([w * Si @ _skew(ri) for ri in r], axis=1)  # (3, n, 3): theta_d per u_{i,k}
        lx = _skew(X[ref] - xb)
        for d in range(3):
            terms = {}
            for i, n in enumerate(nodes):
                for k in range(3):
                    terms[6 * n + k] = (w if k == d else 0.0) - lx[d] @ th[:, i, k]
            self.constrain(6 * ref + d, terms)
            self.constrain(6 * ref + 3 + d, {6 * n + k: th[d, i, k] for i, n in enumerate(nodes) for k in range(3)})

    def referenced(self) -> np.ndarray:
        parts = [s.dofs.ravel() for s in self.shells] + [g.dofs.ravel() for g in self.links]
        parts += [np.array(list(self.cons), int)] + [np.array(list(t), int) for t in self.cons.values() if t]
        return np.unique(np.concatenate(parts))

    # state of all elements and links, for restarts of the limit search
    def snapshot(self):
        return ([s.get_state() for s in self.shells], [g.law.get_state() for g in self.links])

    def restore(self, snap):
        for s, st in zip(self.shells, snap[0]):
            s.set_state(st)
        for g, st in zip(self.links, snap[1]):
            g.law.set_state(st)

    def commit(self):
        for s in self.shells:
            s.commit()
        for g in self.links:
            g.law.commit()

    def revert(self):
        for s in self.shells:
            s.revert()
        for g in self.links:
            g.law.revert()


def _skew(r):
    return np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])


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
        dep[[d for d, t in m.cons.items() if t]] = True
        fixed[[d for d, t in m.cons.items() if not t]] = True  # u = 0 written as a constraint (symmetry)
        if np.any(dep & fixed):
            raise ValueError(f"зависимые степени свободы закреплены: {np.flatnonzero(dep & fixed)[:5]}")
        rows = np.fromiter((d for d, t in m.cons.items() for _ in t), np.int64)
        cols = np.fromiter((j for t in m.cons.values() for j in t), np.int64)
        vals = np.fromiter((c for t in m.cons.values() for c in t.values()), float)
        free = np.flatnonzero(~dep & ~fixed)
        own = np.flatnonzero(~dep)  # fixed dofs keep their identity row so chains do not drop their terms
        S = sp.csr_matrix((np.concatenate([vals, np.ones(len(own))]),
                           (np.concatenate([rows, own]), np.concatenate([cols, own]))), shape=(n, n))
        for _ in range(30):  # substitute chains of constraints until no dependent dof is referenced
            if not np.any(dep[S.indices]):
                break
            S = (S @ S).tocsr()
            S.eliminate_zeros()
        else:
            raise ValueError("цикл в связях")
        self.S_dep = S[np.flatnonzero(dep)]  # dependent dof -> the free and fixed dofs it follows
        S = S.tocsc()[:, free].tocsr()
        S.eliminate_zeros()
        self.T, self.free, self.n_red, self.model = S, free, len(free), model
        self.dep, self.fixed = dep, fixed
        rr, cc = [], []
        for d in [s.dofs for s in m.shells] + [g.dofs for g in m.links]:
            k = d.shape[1]
            rr.append(np.repeat(d, k, axis=1).ravel())
            cc.append(np.tile(d, (1, k)).ravel())
        I, J = np.concatenate(rr), np.concatenate(cc)
        # every (I, J) entry spreads to the products T[I, a] T[J, b]
        cI, cJ = np.diff(S.indptr)[I], np.diff(S.indptr)[J]
        cnt = cI * cJ
        v = np.repeat(np.arange(len(I)), cnt)
        k = np.arange(len(v)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        cJv = cJ[v]
        pa = S.indptr[I[v]] + k // cJv
        pb = S.indptr[J[v]] + k % cJv
        ra, ca = S.indices[pa].astype(np.int64), S.indices[pb].astype(np.int64)
        # every tangent is symmetric except frictional contact (Contact: unsymmetric on slip); a symmetric system is
        # stored as its upper triangle and factorized as symmetric (positive definite first, see solve)
        self.symmetric = not any(isinstance(g.law, Contact) and g.law.mu > 0 for g in m.links)
        keep = ca >= ra if self.symmetric else np.ones(len(ra), bool)
        key = ra[keep] * self.n_red + ca[keep]
        ukey, pos = np.unique(key, return_inverse=True)
        self.A = sp.csr_matrix(((S.data[pa] * S.data[pb])[keep], (pos, v[keep])), shape=(len(ukey), len(I)))
        ra = ukey // self.n_red
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(ra, minlength=self.n_red))]).astype(np.int32)
        self.indices = (ukey % self.n_red).astype(np.int32)
        if np.any(np.diff(self.indptr) == 0):
            raise ValueError("в модели есть степени свободы без жёсткости")
        self._all_dofs = np.concatenate([d.ravel() for d in [s.dofs for s in m.shells] + [g.dofs for g in m.links]])
        self._new_solver(2 if self.symmetric else 11)
        m.tick("setup", time.perf_counter() - t0)

    def passed_on(self, r_full):
        """r_full with the force at each dependent dof handed on to the dofs it follows: about zero at free dofs once
        converged, the whole reaction at fixed ones (also what reaches them through a tie)."""
        g = np.where(self.dep, 0.0, r_full)
        return g + self.S_dep.T @ r_full[self.dep]

    def _new_solver(self, mtype):
        import pypardiso
        self.solver = pypardiso.PyPardisoSolver(mtype=mtype)
        self.analysed = False

    def assemble(self, u_full):
        """Internal force (full vector) and reduced tangent (CSR)."""
        m = self.model
        fs, ks = [], []
        t0 = time.perf_counter()
        for s in m.shells:
            f, K = s.evaluate(u_full)
            fs.append(f.ravel())
            ks.append(K.ravel())
        t1 = time.perf_counter()
        for g in m.links:
            f, K = g.evaluate(u_full)
            fs.append(f.ravel())
            ks.append(K.ravel())
        t2 = time.perf_counter()
        f_int = np.bincount(self._all_dofs, weights=np.concatenate(fs), minlength=m.n_full)
        self.f_int = f_int
        K =sp.csr_matrix((self.A @ np.concatenate(ks), self.indices, self.indptr), shape=(self.n_red, self.n_red))
        m.tick("shells", t1 - t0)
        m.tick("links", t2 - t1)
        m.tick("assembly", time.perf_counter() - t2)
        return f_int, K

    def solve(self, K, r):
        """K^-1 r. A symmetric tangent is tried as positive definite (Cholesky); if that factorization fails (a
        tangent that is not positive definite), the system switches to the symmetric indefinite solver for good."""
        import pypardiso
        t0 = time.perf_counter()
        while True:
            s = self.solver
            s._check_A(K)
            s.set_phase(23 if self.analysed else 13)  # the pattern is fixed: reuse the symbolic factorization
            try:
                x = s._call_pardiso(K, r.reshape(-1, 1)).ravel()
            except pypardiso.pardiso_wrapper.PyPardisoError:
                if s.mtype != 2:
                    raise
                s.free_memory(everything=True)
                self._new_solver(-2)
                continue
            break
        self.analysed = True
        self.model.tick("linear_solve", time.perf_counter() - t0)
        return x

    def release(self):
        self.solver.free_memory(everything=True)


STALL_ITER, STALL_SPAN, STALL_RATIO = 6, 3, 0.25
ACTIVE_SET_GROWTH = 10.0  # a full step that opened or closed contact pairs is taken while its residual stays below this


def newton(model: Model, system: System, u: np.ndarray, f_ext: np.ndarray, predictor=None, tol=1e-6, max_iter=25,
           stall=False):
    """Equilibrium at f_ext from u (plus an optional predicted displacement increment). Returns (u, iterations) or
    raises NewtonError; the element and link trial states are left at the returned u.
    stall: give up from iteration STALL_ITER on once the residual has fallen less than 1/STALL_RATIO over the last
    STALL_SPAN iterations. For load steps that the caller can cut back: past the collapse load of a perfectly
    plastic weld there is no equilibrium, and the full max_iter only spent time finding that out. An iteration in
    which contact pairs opened or closed does not count as stalled: the residual of an active-set search falls
    unevenly, and the contact set does not depend on the step size, so a cut-back step meets the same search."""
    T = system.T
    ref = max(np.linalg.norm(T.T @ f_ext), 1.0)
    contacts = [g.law for g in model.links if isinstance(g.law, Contact)]

    def residual(uu):
        f_int, K = system.assemble(uu)
        r = T.T @ (f_ext - f_int)
        return r, K, float(np.linalg.norm(r))

    u_t = u if predictor is None else u + predictor
    if predictor is not None:
        for s in model.shells:
            s.update_alpha(predictor)
    try:
        r, K, rn = residual(u_t)
    except (FloatingPointError, np.linalg.LinAlgError):
        raise NewtonError("элемент не вычислился в начале приращения") from None
    history = [rn]
    for it in range(1, max_iter + 1):
        du = T @ system.solve(K, r)
        for s in model.shells:
            s.mark()
        start = [c.closed.copy() for c in contacts]
        eta = 1.0
        best = None
        for _ in range(4):  # backtracking on the residual norm
            for s in model.shells:
                s.update_alpha(eta * du)
            try:
                trial = residual(u_t + eta * du)
            except (FloatingPointError, np.linalg.LinAlgError):
                trial = None
            if trial is not None and np.isfinite(trial[2]) and (best is None or trial[2] < best[1][2]):
                best = (eta, trial)
            if trial is not None and trial[2] < rn:
                break
            if (eta == 1.0 and best is not None and best[0] == 1.0 and trial[2] < ACTIVE_SET_GROWTH * rn
                    and any(np.any(c.closed != c0) for c, c0 in zip(contacts, start))):
                break  # full step of an active-set search: backtracking it only slowed the search down
            eta *= 0.5
        if best is None:
            raise NewtonError("элемент не вычислился")
        if best[0] != eta:
            eta = best[0]
            for s in model.shells:
                s.update_alpha(eta * du)
            r, K, rn = residual(u_t + eta * du)
        else:
            r, K, rn = best[1]
        u_t = u_t + eta * du
        history.append(rn)
        if rn <= tol * ref:
            return u_t, it
        if it > 6 and rn > 1e3 * ref:
            break
        if (stall and it >= STALL_ITER and rn > STALL_RATIO * history[-1 - STALL_SPAN]
                and not any(np.any(c.closed != c0) for c, c0 in zip(contacts, start))):
            break
    raise NewtonError("равновесие не найдено")
