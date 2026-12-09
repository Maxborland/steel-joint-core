"""Load stepping on the shell model: optional preload step, then the load ramp with automatic step control.

In limit mode, once a check has a positive utilization, each ramp step is aimed just past the multiplier where the
secant of the last two states reaches utilization 1, and at most MAX_UTILIZATION_STEP of utilization further (_aim).
A ramp step whose Newton fails is halved, and later steps go at most halfway to the multiplier that failed (near
the collapse of a weld with little hardening every step past it fails, and repeating it cost most of the run time);
ramp Newton gives up early on a stalled residual (system.newton, stall). The ramp stops at the first increment where
any check reaches utilization 1, and the bracket [last passing, first failing] is narrowed by restarts from the last
passing state (Illinois false position on max utilization - 1, _narrow) until it is narrower than limit_tolerance x
multiplier; a probe without equilibrium is retried halfway to it. The interpolation of checks.find_limit is then made
over that narrow bracket.
In forces mode the ramp ends at multiplier 1 (the combination as given; the parser refuses max_multiplier there).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..checks import attach_checks
from .build import Built, build
from .state import extract
from .system import NewtonError, System, newton

PRELOAD_INCREMENTS = 4
GROWTH = 1.5  # step growth after two increments of at most EASY iterations
EASY = 4
MIN_STEP = 1e-4  # of the load range
MAX_PROBES = 16
AIM_OVERSHOOT = 0.02  # ramp step aimed this much past the extrapolated limit (_aim)
MAX_UTILIZATION_STEP = 0.25  # ramp steps aimed at no larger a utilization rise than this (_aim)


@dataclass
class ShellRun:
    built: Built
    states: list
    preload_state: dict | None
    converged: bool
    message: str
    stats: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)


def load_vector(b: Built) -> np.ndarray:
    f = np.zeros(b.model.n_full)
    comb = b.joint.combinations[b.joint.analysis.combination]
    for act in comb.actions:
        ref = b.refs[act.at]
        f[6 * ref:6 * ref + 3] += act.force
        f[6 * ref + 3:6 * ref + 6] += act.moment
    return f


def _crossed(st) -> bool:
    return st["max_utilization"] >= 1.0


def run(joint, settings) -> ShellRun:
    t0 = time.perf_counter()
    b = build(joint, settings)
    m = b.model
    an = joint.analysis
    stats = {"preload_increments": 0, "load_increments": 0, "newton_iterations": 0, "cutbacks": 0,
             "limit_probes": 0}
    u = np.zeros(m.n_full)
    preload_state = None
    pre = [bm for bm in b.bolts if bm.bolt.preload]
    if pre:
        sys_pre = System(m, extra_fixed=[bm.T for bm in b.bolts if not bm.bolt.preload])
        f_pre = np.zeros(m.n_full)
        for bm in pre:
            f_pre[bm.T] = bm.bolt.preload
        lam, du_prev = 0.0, None
        try:
            for k in range(1, PRELOAD_INCREMENTS + 1):
                u_new, it = newton(m, sys_pre, u, f_pre * k / PRELOAD_INCREMENTS, predictor=du_prev)
                du_prev, u = u_new - u, u_new
                m.commit()
                stats["preload_increments"] += 1
                stats["newton_iterations"] += it
        except NewtonError as e:
            sys_pre.release()
            return ShellRun(b, [], None, False, f"преднапряжение болтов: {e}", stats,
                            {"total": time.perf_counter() - t0})
        preload_state = extract(b, sys_pre, u, f_pre, 0.0)
        attach_checks(preload_state, joint)
        sys_pre.release()
    system = System(m, extra_fixed=[bm.T for bm in b.bolts])
    stats["equations"] = system.n_red
    f1 = load_vector(b)  # the pretension dofs are fixed from here on: the gap they hold keeps the preload
    top = an.max_multiplier if an.mode == "limit" else 1.0
    dt = top / an.increments
    lam, du_prev, dl_prev, easy, aim = 0.0, None, None, 0, np.inf
    ceiling = np.inf  # limit mode: the last multiplier Newton failed at; steps stop halfway to it
    states, converged, message = [], True, "полная нагрузка"
    limit = an.mode == "limit"
    while lam < top - 1e-12 * top:
        half = 0.5 * (ceiling - lam)
        if half < MIN_STEP * top:  # that close, the failure may have been the long way there: try it again
            ceiling, half = np.inf, np.inf
        d = min(dt, top - lam, aim, half)
        pred = None if du_prev is None else du_prev * (d / dl_prev)
        try:
            u_new, it = newton(m, system, u, f1 * (lam + d), predictor=pred, stall=limit)
        except NewtonError:
            m.revert()
            stats["cutbacks"] += 1
            if limit:
                ceiling = lam + d
            dt = d / 2
            easy = 0
            if dt < MIN_STEP * top:
                converged, message = False, f"равновесие не найдено при множителе {lam + d:.4g}"
                break
            continue
        snap = (m.snapshot(), u.copy(), lam) if limit else None
        du_prev, dl_prev, u = u_new - u, d, u_new
        m.commit()
        lam += d
        stats["load_increments"] += 1
        stats["newton_iterations"] += it
        st = extract(b, system, u, f1 * lam, lam)
        attach_checks(st, joint)
        states.append(st)
        prev = states[-2] if len(states) > 1 else None
        if limit and _crossed(st):
            states[-1:] = _narrow(b, system, f1, snap, prev, st, settings.limit_tolerance, stats)
            message = "достигнут первый предел"
            break
        easy = easy + 1 if it <= EASY else 0
        if easy >= 2:
            dt = min(dt * GROWTH, top / an.increments * 4)
        if limit:
            aim = _aim(prev, st, MIN_STEP * top)
    system.release()
    total = time.perf_counter() - t0
    tm = dict(m.timer)
    seconds = {"mesh": b.seconds["mesh"], "model": b.seconds["model"], **{k: v for k, v in tm.items()},
               "total": total}
    seconds["other"] = total - sum(v for k, v in seconds.items() if k not in ("total",))
    return ShellRun(b, states, preload_state, converged, message, stats, seconds)


def _aim(prev, st, floor) -> float:
    """Next ramp step that should just reach utilization 1: the secant through the last two states extended to 1
    (prev None = the unloaded state), plus AIM_OVERSHOOT. On a utilization that grows faster than linearly, as
    plastic strain does, the secant lands past the limit, so the first failing state is already close to it. The
    step is also kept to a rise of MAX_UTILIZATION_STEP on that secant, so the plastic flow before the limit is
    followed in several increments."""
    u1, l1 = st["max_utilization"], st["multiplier"]
    u0, l0 = (prev["max_utilization"], prev["multiplier"]) if prev else (0.0, 0.0)
    if u1 <= 0.0 or u1 <= u0:
        return np.inf
    per_unit = (l1 - l0) / (u1 - u0)
    return max(min((1.0 - u1) * (1.0 + AIM_OVERSHOOT), MAX_UTILIZATION_STEP) * per_unit, floor)


def _narrow(b, system, f1, snap, prev, fail, tol, stats):
    """Refine the multiplier of the first limit between the committed state snap (passing) and fail: Illinois
    false position on max_utilization - 1, each probe restarted from the last passing state. Once a probe has
    passed, the next one starts from the secant predictor through the last two passing states; the failing ramp
    step is no predictor (its plastic flow is far larger than near the limit), so the first probe starts from the
    tangent at the passing state. A probe without equilibrium leaves the bracket as it is; the next probes go at most
    halfway to it. Probes run Newton to max_iter (no stall exit): close to the limit it converges slowly but does."""
    rate = None
    m, joint = b.model, b.joint
    s_lo, u0_lo, l_lo = snap
    g_lo = (prev["max_utilization"] if prev else 0.0) - 1.0
    hi, l_hi = fail, fail["multiplier"]
    g_hi = hi["max_utilization"] - 1.0
    kept = 0  # +1: the last probe moved lo (hi kept), -1: it moved hi
    cap = np.inf  # the last multiplier a probe found no equilibrium at; the next probe goes halfway to it
    out_lo = []
    for _ in range(MAX_PROBES):
        if l_hi - l_lo <= tol * l_hi:
            break
        frac = min(max(g_lo / (g_lo - g_hi), 0.01), 0.99) if g_hi > g_lo else 0.5
        lam = l_lo + frac * (l_hi - l_lo)
        if lam >= cap:
            lam = 0.5 * (l_lo + cap)
        try:
            m.restore(s_lo)
            u, it = newton(m, system, u0_lo, f1 * lam, predictor=None if rate is None else rate * (lam - l_lo))
        except NewtonError:
            # one increment from lo was too long a way through the plastic flow; the bracket stays, the next
            # probe is half as far
            m.restore(s_lo)
            stats["cutbacks"] += 1
            rate, cap = None, lam
            continue
        m.commit()
        stats["limit_probes"] += 1
        stats["newton_iterations"] += it
        st = extract(b, system, u, f1 * lam, lam)
        attach_checks(st, joint)
        g = st["max_utilization"] - 1.0
        if g >= 0.0:
            hi, l_hi, g_hi = st, lam, g
            g_lo = g_lo / 2 if kept == -1 else g_lo
            kept = -1
            m.restore(s_lo)
        else:
            out_lo.append(st)
            rate = (u - u0_lo) / (lam - l_lo)
            u0_lo, s_lo, l_lo, g_lo = u, m.snapshot(), lam, g
            g_hi = g_hi / 2 if kept == 1 else g_hi
            kept = 1
    return out_lo + [hi]
