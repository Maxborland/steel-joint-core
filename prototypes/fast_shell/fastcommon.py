"""Shared helpers of the fast-shell checks: paths, structured meshes, linear solve, json output."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = REPO / "runs" / "proto_fast"
for p in (str(HERE), str(REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.stdout.reconfigure(encoding="utf-8")

from material import ModalLaw  # noqa: E402
from model import Model, System, run_step  # noqa: E402
from shell import ShellSet  # noqa: E402

E_STEEL, NU = 210000.0, 0.3


def grid(model: Model, origin, e1, e2, xs, ys, nodes=None):
    """Structured quad grid in the plane origin + x e1 + y e2; returns (node id array (ny, nx), conn (E, 4)).
    nodes: optional dict (rounded xyz -> id) to share nodes with earlier grids."""
    origin, e1, e2 = (np.asarray(v, float) for v in (origin, e1, e2))
    ids = np.zeros((len(ys), len(xs)), int)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            p = origin + x * e1 + y * e2
            key = tuple(np.round(p, 6))
            if nodes is not None and key in nodes:
                ids[j, i] = nodes[key]
            else:
                ids[j, i] = model.add_nodes(p)[0]
                if nodes is not None:
                    nodes[key] = ids[j, i]
    conn = np.array([[ids[j, i], ids[j, i + 1], ids[j + 1, i + 1], ids[j + 1, i]]
                     for j in range(len(ys) - 1) for i in range(len(xs) - 1)])
    return ids, conn


def plate_law(E=E_STEEL, nu=NU, fy=1e12, h=0.0):
    return ModalLaw.plane(E, nu, fy, h)


def linear_solve(model: Model, f_ext: np.ndarray, u0=None):
    """One elastic solve through the Newton driver (converges in one iteration for a linear model)."""
    sysm = System(model)
    u = np.zeros(model.n_full) if u0 is None else u0
    u, incs = run_step(model, sysm, u, f_ext, 0.0, 1.0, 1.0, tol=1e-9)
    sysm.release()
    return u, sysm


def save(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
