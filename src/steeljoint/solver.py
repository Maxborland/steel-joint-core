"""Stage 3: CalculiX run. ccx is GPL software, so it is only ever started as a separate process."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BUNDLED = REPO / ".tools" / "ccx-env" / "Library"


@dataclass
class RunInfo:
    returncode: int
    finished: bool  # ccx printed "Job finished"
    seconds: float
    version: str
    log_path: Path
    message: str  # last error line from ccx, empty when finished


def find_ccx() -> tuple[str, dict]:
    """Locate ccx: CCX environment variable, then the repository's bundled build, then PATH."""
    env = dict(os.environ)
    exe = env.get("CCX")
    if not exe and (BUNDLED / "bin" / "ccx.exe").exists():
        exe = str(BUNDLED / "bin" / "ccx.exe")
        env["PATH"] = os.pathsep.join([str(BUNDLED / "bin"), str(BUNDLED / "mingw-w64" / "bin"), env.get("PATH", "")])
    exe = exe or shutil.which("ccx") or shutil.which("ccx_2.24")
    if not exe:
        raise FileNotFoundError("CalculiX (ccx) не найден: задайте переменную окружения CCX или положите ccx в PATH")
    return exe, env


def run_ccx(inp: Path, threads: int = 4, timeout: float | None = None) -> RunInfo:
    exe, env = find_ccx()
    for key in ("OMP_NUM_THREADS", "CCX_NPROC_STIFFNESS", "CCX_NPROC_EQUATION_SOLVER", "CCX_NPROC_RESULTS"):
        env[key] = str(threads)
    log = inp.with_suffix(".log")
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run([exe, "-i", inp.stem], cwd=inp.parent, env=env, stdout=fh, stderr=subprocess.STDOUT,
                              timeout=timeout)
    seconds = time.perf_counter() - t0
    text = log.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"CalculiX Version (\S+)", text)
    errors = [ln.strip() for ln in text.splitlines() if "*ERROR" in ln]
    finished = "Job finished" in text
    return RunInfo(proc.returncode, finished, seconds, m.group(1).rstrip(",") if m else "unknown", log,
                   "" if finished else (errors[-1] if errors else text.strip().splitlines()[-1] if text.strip() else ""))
