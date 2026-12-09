"""Timed copy of steeljoint.pipeline.analyze with hooks the core does not have yet.

Hooks: text patches of the written deck (step control, solver, output, contact gaps), ccx stdout read line by line
with timestamps (phase breakdown), a wall-clock timeout, and an early stop that kills ccx as soon as a completed
increment reaches utilization >= 1. Nothing in src/ is changed; see FINDINGS.md for what the core would need.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "examples" / "end_plate"))

import steeljoint.assemble as asm  # noqa: E402
from steeljoint.checks import attach_checks, crossings, find_limit  # noqa: E402
from steeljoint.joint import parse_joint  # noqa: E402
from steeljoint.results import extract_state, parse_dat, _HEADER  # noqa: E402
from steeljoint.solver import find_ccx  # noqa: E402

# ---------------------------------------------------------------- deck patches

def _load_step_static(text: str) -> tuple[int, int]:
    """Span of the *STATIC keyword line and its data line in the last (load) step."""
    k = text.rfind("\n*STATIC")
    start = k + 1
    end = text.index("\n", text.index("\n", start) + 1)
    return start, end


def patch_static(text: str, initial: float, maximum: float, solver: str | None = None) -> str:
    """Automatic incrementation: initial increment, max increment (time period 1)."""
    s, e = _load_step_static(text)
    head = "*STATIC" + (f", SOLVER={solver}" if solver else "")
    return text[:s] + f"{head}\n{initial:.6g}, 1., {min(initial, maximum) * 1e-4:.6g}, {maximum:.6g}" + text[e:]


def patch_solver(text: str, solver: str) -> str:
    s, e = _load_step_static(text)
    line_end = text.index("\n", s)
    return text[:s] + f"*STATIC, SOLVER={solver}" + text[line_end:]


def patch_controls(text: str, values: str) -> str:
    return text.replace("*CONTROLS, PARAMETERS=TIME INCREMENTATION\n12, 24, 9, 40, 10, 4, 12, 10",
                        f"*CONTROLS, PARAMETERS=TIME INCREMENTATION\n{values}")


def patch_plate_output(text: str, what: str) -> str:
    """Plate element output: 'PEEQ' only (no stresses), or as written."""
    return text.replace("*EL PRINT, ELSET=PLATES\nS, PEEQ", f"*EL PRINT, ELSET=PLATES\n{what}")


_GAP = re.compile(r"^(\*GAP, ELSET=C\d+G\d+\n)([^\n]*)$", re.M)


def patch_contact_smoothing(text: str, eps: float) -> str:
    """Contact gaps: tensile force at infinity = k*eps/pi (ccx gap law, manual eq. 249); the core uses 1e-3 N/mm2*a."""
    def sub(m):
        f = m.group(2).split(",")
        k = float(f[5])
        f[6] = f" {k * eps / 3.141592653589793:.9g}"
        return m.group(1) + ",".join(f)
    return _GAP.sub(sub, text)


PATCHES = {"static": patch_static, "solver": patch_solver, "controls": patch_controls,
           "plate_output": patch_plate_output, "contact_smoothing": patch_contact_smoothing}


# ---------------------------------------------------------------- ccx run with timestamps and early stop

class _Monitor:
    """Reads the .dat as ccx writes it and evaluates every complete increment.

    ccx writes the .dat (and the .sta) through buffers, so a block can sit half-written for a whole increment. An
    increment counts as complete when every result block it has holds as many rows as the first increment, whose
    completeness is proven by the header of the second one following it.
    """

    def __init__(self, fe, joint, dat: Path):
        self.fe, self.joint, self.dat = fe, joint, dat
        self.states: list[dict] = []
        self.seen: set[float] = set()
        self.template: dict | None = None
        self.crossed_at: float | None = None
        self.last_size = -1

    @staticmethod
    def _shape(inc) -> dict:
        return {**{("f", k): len(v[0]) for k, v in inc.forces.items()},
                **{("s", k): len(v[0]) for k, v in inc.stresses.items()},
                **{("p", k): len(v[0]) for k, v in inc.peeq.items()}}

    def poll(self) -> bool:
        """True once a complete increment is at or past the first limit."""
        if not self.dat.exists():
            return False
        size = self.dat.stat().st_size
        if size == self.last_size:
            return False
        self.last_size = size
        incs = [i for i in parse_dat(self.dat) if i.forces]
        if self.template is None:
            if len(incs) < 2:
                return False
            self.template = self._shape(incs[0])
        for inc in incs:
            if inc.time in self.seen or inc.time <= self.fe.load_start + 1e-9:
                continue
            if self._shape(inc) != self.template:
                break  # still being written
            st = extract_state(self.fe, self.joint, inc)
            attach_checks(st, self.joint)
            self.states.append(st)
            self.seen.add(inc.time)
            if st["max_utilization"] >= 1.0 and self.crossed_at is None:
                self.crossed_at = st["multiplier"]
        return self.crossed_at is not None

class _Sampler:
    """Working set and CPU time of the ccx process every 0.1 s (Windows API through ctypes).

    ccx's stdout reaches a pipe in blocks, so line timestamps resolve whole iterations only. Inside an iteration the
    SPOOLES factor is the only phase that holds the factor matrices: the working set jumps while it runs.
    """

    def __init__(self, pid: int, t0: float):
        import ctypes
        from ctypes import wintypes
        self.ct, self.t0, self.samples, self.stop = ctypes, t0, [], False
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.psapi = ctypes.WinDLL("psapi", use_last_error=True)
        self.h = self.k32.OpenProcess(0x0400 | 0x0010, False, pid)

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        self.PMC = PMC

    def run(self):
        ct = self.ct
        ft = [ct.c_ulonglong() for _ in range(4)]
        pmc = self.PMC()
        pmc.cb = ct.sizeof(pmc)
        while not self.stop and self.h:
            ok = self.psapi.GetProcessMemoryInfo(self.h, ct.byref(pmc), pmc.cb)
            ok2 = self.k32.GetProcessTimes(self.h, *[ct.byref(x) for x in ft])
            if ok and ok2:
                cpu = (ft[2].value + ft[3].value) * 1e-7
                self.samples.append((round(time.perf_counter() - self.t0, 2), pmc.PagefileUsage >> 20, round(cpu, 2)))
            time.sleep(0.1)


def run_ccx_timed(inp: Path, threads: int, timeout: float, monitor: _Monitor | None = None,
                  extra_env: dict | None = None) -> dict:
    exe, env = find_ccx()
    env.update(extra_env or {})
    for key in ("OMP_NUM_THREADS", "CCX_NPROC_STIFFNESS", "CCX_NPROC_EQUATION_SOLVER", "CCX_NPROC_RESULTS"):
        env[key] = str(threads)
    lines: list[tuple[float, str]] = []
    t0 = time.perf_counter()
    proc = subprocess.Popen([exe, "-i", inp.stem], cwd=inp.parent, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, bufsize=1, text=True, errors="replace")

    def reader():
        for ln in proc.stdout:
            lines.append((time.perf_counter() - t0, ln.rstrip("\n")))

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    sampler = _Sampler(proc.pid, t0)
    ts = threading.Thread(target=sampler.run, daemon=True)
    ts.start()
    stopped = None
    while proc.poll() is None:
        time.sleep(1.0)
        if time.perf_counter() - t0 > timeout:
            stopped = "timeout"
        elif monitor is not None and monitor.poll():
            stopped = "early_stop"
        if stopped:
            proc.kill()
            break
    proc.wait()
    sampler.stop = True
    th.join(timeout=10)
    ts.join(timeout=5)
    seconds = time.perf_counter() - t0
    (inp.parent / "model.log").write_text("\n".join(f"{t:9.3f} {ln}" for t, ln in lines) + "\n", encoding="utf-8")
    (inp.parent / "samples.tsv").write_text("t_s\tcommit_MB\tcpu_s\n" + "\n".join(
        "\t".join(map(str, s)) for s in sampler.samples) + "\n", encoding="utf-8")
    text = "\n".join(ln for _, ln in lines)
    ph = phases(lines, seconds)
    ph["after_first_flush"] = sample_breakdown(sampler.samples, ph["flushes"][0] if ph["flushes"] else 0.0)
    return {"seconds": seconds, "finished": "Job finished" in text, "stopped": stopped, "phases": ph,
            "returncode": proc.returncode}


def sample_breakdown(samples: list[tuple], start: float) -> dict:
    """Seconds after `start` spent in: factor (commit above the midpoint of its range and > 1.5 cores busy),
    parallel (other > 1.5 cores: stiffness, stress/residual), serial (<= 1.5 cores: SPOOLES ordering and solve,
    contact and MPC bookkeeping, output). Classification by CPU rate and memory, not by ccx's own timers."""
    s = [x for x in samples if x[0] >= start]
    if len(s) < 3:
        return {}
    lo, hi = min(x[1] for x in s), max(x[1] for x in s)
    mid = (lo + hi) / 2
    out = {"factor": 0.0, "parallel": 0.0, "serial": 0.0}
    for a, b in zip(s, s[1:]):
        dt = b[0] - a[0]
        rate = (b[2] - a[2]) / dt if dt > 0 else 0.0
        key = "serial" if rate <= 1.5 else ("factor" if b[1] > mid else "parallel")
        out[key] += dt
    out = {k: round(v, 1) for k, v in out.items()}
    out["peak_commit_MB"] = hi
    return out


def phases(lines: list[tuple[float, str]], total: float) -> dict:
    """Setup and per-iteration wall time from timestamped stdout.

    ccx flushes its stdout to the pipe about once per iteration, so a line's timestamp is the end of the iteration
    it belongs to (or later). 'setup' runs to the flush that carries the first iteration: input, ties, MPC
    decascading and matrix structure, plus that first iteration. 'iteration_s' is the mean spacing of later flushes.
    """
    iters = [t for t, ln in lines if ln.strip().startswith("iteration ")]
    equations = nnz = None
    for k, (t, ln) in enumerate(lines):
        if "number of equations" in ln and k + 1 < len(lines):
            equations = int(lines[k + 1][1].split()[0])
        if "nonzero lower triangular" in ln and k + 1 < len(lines):
            nnz = int(lines[k + 1][1].split()[0])
    decascade = next((t for t, ln in lines if "Decascading" in ln or "Determining the structure" in ln), None)
    ends = sorted({t for t, ln in lines if "convergence" in ln.lower()})
    per = (ends[-1] - ends[0]) / (len(ends) - 1) if len(ends) > 1 else None
    return {"iterations": len(iters), "equations": equations, "nonzeros": nnz,
            "before_first_iteration_s": decascade, "iteration_s": None if per is None else round(per, 2),
            "flushes": [round(t, 1) for t in ends[:60]]}


# ---------------------------------------------------------------- weld tie reach

class tie_reach_cap:
    """Caps the reach of the weld master-face search on parts with their own mesh_size.

    The core takes faces within (part mesh size + weld leg) of a weld leg as TIE masters and leaves every node of
    those faces out of a bolt washer. A coarser end plate therefore widens the tied zone until the washer of a
    bolt next to a flange weld has fewer than three nodes and assemble() refuses the joint. With the cap the
    search uses leg + min(part size, cap); with cap = 12 the reference deck (plate_size 12) is unchanged.
    """

    def __init__(self, cap: float | None, member_size: float):
        self.cap, self.member_size = cap, member_size
        self.real = asm._master_faces

    def __enter__(self):
        if self.cap is not None:
            def capped(coords, faces, w, leg, reach):
                part = reach - w.leg_length
                if abs(part - self.member_size) > 1e-9:
                    reach = w.leg_length + min(part, self.cap)
                return self.real(coords, faces, w, leg, reach)
            asm._master_faces = capped
        return self

    def __exit__(self, *exc):
        asm._master_faces = self.real


class washer_rule:
    """legacy=True: bolt washers keep the plate nodes a weld ties to, as the core did when the reference runs
    (runs/ep_verify, runs/ep_sensitivity, 2026-12-08 22:27-23:23) were made. assemble.py changed at 23:24 to leave
    those nodes out; with legacy=True the reference deck is reproduced byte for byte (checked by run.py --check-deck).
    """

    def __init__(self, legacy: bool):
        self.legacy = legacy
        self.real = asm._bolt_model

    def __enter__(self):
        if self.legacy:
            real = self.real
            asm._bolt_model = lambda b, bolt, k, coords, part_nodes, joint, taken, tied: real(
                b, bolt, k, coords, part_nodes, joint, taken, {})
        return self

    def __exit__(self, *exc):
        asm._bolt_model = self.real


# ---------------------------------------------------------------- one timed analysis

def analyze_timed(data: dict, workdir: Path, *, patches=(), threads=4, timeout=480.0, early_stop=False,
                  keep_dat=False, tie_cap=None, legacy_washer=True, extra_env=None) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    t = {}
    t0 = time.perf_counter()
    joint = parse_joint(data)

    gmsh_time = [0.0]
    real_mesh = asm._mesh_outline_2d

    def timed_mesh(*a, **k):
        s = time.perf_counter()
        try:
            return real_mesh(*a, **k)
        finally:
            gmsh_time[0] += time.perf_counter() - s

    asm._mesh_outline_2d = timed_mesh
    try:
        with tie_reach_cap(tie_cap, joint.analysis.mesh.size), washer_rule(legacy_washer):
            fe = asm.assemble(joint, workdir)
    finally:
        asm._mesh_outline_2d = real_mesh
    t["assemble"] = time.perf_counter() - t0
    t["gmsh_2d"] = gmsh_time[0]

    s = time.perf_counter()
    text = fe.inp_path.read_text(encoding="ascii")
    for name, kw in patches:
        text = PATCHES[name](text, **kw)
    fe.inp_path.write_text(text, encoding="ascii")
    t["patch"] = time.perf_counter() - s

    dat = fe.inp_path.with_suffix(".dat")
    for old in (dat, fe.inp_path.with_suffix(".sta"), fe.inp_path.with_suffix(".frd")):
        old.unlink(missing_ok=True)
    mon = _Monitor(fe, joint, dat) if early_stop else None
    run = run_ccx_timed(fe.inp_path, threads, timeout, mon, extra_env)
    t["ccx"] = run["seconds"]

    s = time.perf_counter()
    increments = [inc for inc in (parse_dat(dat) if dat.exists() else []) if inc.forces]
    t["parse_dat"] = time.perf_counter() - s
    s = time.perf_counter()
    states = []
    template = _Monitor._shape(increments[0]) if increments else None
    for inc in increments:
        if inc.time <= fe.load_start + 1e-9:
            continue
        if _Monitor._shape(inc) != template:
            break  # an increment cut off by the kill or the timeout: its output is incomplete
        st = extract_state(fe, joint, inc)
        attach_checks(st, joint)
        states.append(st)
    t["extract"] = time.perf_counter() - s
    t["total"] = time.perf_counter() - t0
    sizes = {p.suffix: p.stat().st_size for p in workdir.glob("model.*") if p.is_file()}
    if not keep_dat:
        for big in (dat, fe.inp_path.with_suffix(".frd")):
            big.unlink(missing_ok=True)

    limit_state, info = find_limit(states) if states else (None, None)
    history = [{"multiplier": st["multiplier"], "max_utilization": st["max_utilization"],
                "by_criterion": st["utilization_by_criterion"],
                "governing": {k: st["governing"].get(k) for k in ("component", "id", "segment", "criterion")},
                "bolts": [{"id": b["id"], "tension": b["tension"], "shear": b["shear"]} for b in st["bolts"]],
                "welds": [{"id": w["id"], "utilization": w["utilization"]} for w in st["welds"]],
                "equilibrium_error": st["equilibrium"]["max_error"]} for st in states]
    return {
        "timings": {k: round(v, 2) for k, v in t.items()},
        "ccx": {k: run[k] for k in ("finished", "stopped", "returncode", "phases")},
        "file_bytes": sizes,
        "mesh": fe.stats,
        "limit": None if info is None else {"multiplier": info["multiplier"], "bracket": info["bracket"],
                                            "governing": {k: info["governing"].get(k) for k in
                                                          ("component", "id", "segment", "criterion")}},
        "crossings": crossings(states) if states else {},
        "history": history,
    }


def save(doc: dict, path: Path):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
