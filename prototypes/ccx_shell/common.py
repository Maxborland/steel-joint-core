"""Shared pieces of the shell prototypes: deck writing, ccx run with a time cap, .dat parsing, structured shell meshes.

Nothing here changes src/; the core is only imported.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from steeljoint.solver import run_ccx  # noqa: E402

RUNS = REPO / "runs" / "proto_shell"
TIME_CAP = 300.0  # s, one ccx run at most (task limit)


@dataclass
class Run:
    name: str
    inp: Path
    finished: bool
    seconds: float
    message: str
    timed_out: bool = False
    log_tail: str = ""

    @property
    def dat(self) -> Path:
        return self.inp.with_suffix(".dat")


def run_deck(sub: str, name: str, lines: list[str]) -> Run:
    """Write <runs>/<sub>/<name>.inp and run ccx on it, one process, 4 threads, capped at TIME_CAP seconds."""
    d = RUNS / sub
    d.mkdir(parents=True, exist_ok=True)
    inp = d / f"{name}.inp"
    inp.write_text("\n".join(lines) + "\n", encoding="ascii")
    for old in (inp.with_suffix(".dat"), inp.with_suffix(".sta")):
        old.unlink(missing_ok=True)
    try:
        info = run_ccx(inp, threads=4, timeout=TIME_CAP)
    except subprocess.TimeoutExpired:
        return Run(name, inp, False, TIME_CAP, f"остановлен по лимиту {TIME_CAP:.0f} с", True)
    log = inp.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
    tail = "\n".join(ln for ln in log.splitlines() if "*ERROR" in ln or "*WARNING" in ln)[-3000:]
    return Run(name, inp, info.finished, info.seconds, info.message, False, tail)


_HEAD = re.compile(r"^\s*([a-z][a-z ]*?)\s*\(.*?\)\s*for set\s+(\S+)\s+and time\s+(\S+)", re.I)
_TOTAL = re.compile(r"^\s*total force \(fx,fy,fz\) for set\s+(\S+)\s+and time\s+(\S+)", re.I)
_CONTACT = re.compile(r"^\s*statistics for slave set\s+(\S+),\s*master set\s+(\S+)\s+and time\s+(\S+)", re.I)
_EXP = re.compile(r"(?<=\d)([+-]\d{3})")


def _floats(s: str) -> list[float]:
    """Numeric tokens of a .dat row; shell stress rows end with an orientation name such as _shell_0000000001."""
    out = []
    for tok in _EXP.sub(r"E\1", s).split():
        try:
            out.append(float(tok))
        except ValueError:
            break
    return out


def parse_dat(path: Path) -> dict[float, dict]:
    """time -> {(kind, SET): rows}; kind is e.g. 'displacements', 'forces', 'stresses', 'equivalent plastic strain',
    'total force', 'contact'. Rows are float arrays as printed (first column node or element)."""
    out: dict[float, dict] = {}
    key, time, rows = None, 0.0, []

    def flush():
        if key and rows:
            width = max(len(r) for r in rows)
            arr = np.array([r + [np.nan] * (width - len(r)) for r in rows])
            out.setdefault(time, {})[key] = arr

    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m, t, c = _HEAD.match(line), _TOTAL.match(line), _CONTACT.match(line)
        if t:
            flush()
            key, time, rows = ("total force", t.group(1).upper()), float(t.group(2)), []
        elif c:
            flush()
            key, time, rows = ("contact", c.group(1).upper()), float(c.group(3)), []
        elif m:
            flush()
            key, time, rows = (m.group(1).lower(), m.group(2).upper()), float(m.group(3)), []
        elif key and key[0] == "contact":
            s = line.strip()
            if s and (s[0].isdigit() or s[0] in "-+."):
                rows.append(_floats(s))
                if len(rows) == 4:  # force+moment, centre+normal, moment about centre, area/N/T
                    flush()
                    key, rows = None, []
        elif key:
            s = line.strip()
            if s and (s[0].isdigit() or s[0] in "-+."):
                try:
                    rows.append(_floats(s))
                except ValueError:
                    pass
            elif s:
                flush()
                key, rows = None, []
    flush()
    return dict(sorted(out.items()))


def sta_times(path: Path) -> list[float]:
    """Total times of converged increments from the .sta file."""
    times = []
    if path.exists():
        for ln in path.read_text(errors="replace").splitlines():
            p = ln.split()
            if len(p) >= 7 and p[0].isdigit():
                try:
                    times.append(float(p[-3]))
                except ValueError:
                    pass
    return times


class Nodes:
    """Node registry that merges coincident points, so plates meshed separately share nodes on common lines."""

    def __init__(self, tol: float = 1e-6):
        self.xyz: list[np.ndarray] = [np.zeros(3)]
        self.index: dict[tuple, int] = {}
        self.tol = tol

    def add(self, p, merge: bool = True, group: str = "") -> int:
        """group: nodes merge only within the same group (a solid block touching a shell keeps its own nodes)."""
        p = np.asarray(p, float)
        key = (group,) + tuple(np.round(p / self.tol).astype(np.int64))
        if merge and key in self.index:
            return self.index[key]
        self.xyz.append(p)
        nid = len(self.xyz) - 1
        if merge:
            self.index[key] = nid
        return nid

    def coords(self) -> np.ndarray:
        return np.array(self.xyz)

    def cards(self, nset: str = "NALL") -> list[str]:
        return [f"*NODE, NSET={nset}"] + [f"{i}, {x:.9g}, {y:.9g}, {z:.9g}" for i, (x, y, z) in enumerate(self.xyz) if i]


@dataclass
class Elements:
    rows: list[tuple[str, str, list[int]]] = field(default_factory=list)  # (type, elset, nodes)

    def add(self, etype: str, elset: str, nodes) -> int:
        self.rows.append((etype, elset, [int(n) for n in nodes]))
        return len(self.rows)

    def cards(self) -> list[str]:
        blocks: dict[tuple[str, str], list[int]] = {}
        for eid, (etype, elset, _) in enumerate(self.rows, start=1):
            blocks.setdefault((etype, elset), []).append(eid)
        out = []
        for (etype, elset), eids in blocks.items():
            out.append(f"*ELEMENT, TYPE={etype}, ELSET={elset}")
            for eid in eids:
                row = [str(eid)] + [str(n) for n in self.rows[eid - 1][2]]
                out.append(", ".join(row[:16]) + ("," if len(row) > 16 else ""))
                if len(row) > 16:
                    out.append(", ".join(row[16:]))
        return out

    def of(self, elset: str) -> list[int]:
        return [i + 1 for i, r in enumerate(self.rows) if r[1] == elset]


def shell_grid(nodes: Nodes, els: Elements, elset: str, origin, e1, e2, xs, ys, kind: str = "S8R") -> dict:
    """Structured quadratic shell mesh of the rectangle origin + x e1 + y e2 over the corner grids xs, ys.

    kind S8R: quads; S6: each quad split into two triangles. Normal = e1 x e2. Returns {(i, j): node} on the
    doubled grid (i over 2*len(xs)-1 stations), so callers can pick edges and lines."""
    o, e1, e2 = (np.asarray(v, float) for v in (origin, e1, e2))
    xf = np.concatenate([[xs[0]], np.ravel([[0.5 * (a + b), b] for a, b in zip(xs[:-1], xs[1:])])])
    yf = np.concatenate([[ys[0]], np.ravel([[0.5 * (a + b), b] for a, b in zip(ys[:-1], ys[1:])])])
    g = {}
    for i, x in enumerate(xf):
        for j, y in enumerate(yf):
            if kind == "S8R" and i % 2 and j % 2:
                continue
            g[(i, j)] = nodes.add(o + x * e1 + y * e2)
    for i in range(0, len(xf) - 1, 2):
        for j in range(0, len(yf) - 1, 2):
            c = [(i, j), (i + 2, j), (i + 2, j + 2), (i, j + 2)]
            if kind == "S8R":
                m = [(i + 1, j), (i + 2, j + 1), (i + 1, j + 2), (i, j + 1)]
                els.add("S8R", elset, [g[k] for k in c + m])
            else:
                for tri in ((c[0], c[1], c[2]), (c[0], c[2], c[3])):
                    mids = [((a[0] + b[0]) // 2, (a[1] + b[1]) // 2) for a, b in zip(tri, tri[1:] + tri[:1])]
                    for k in mids:
                        if k not in g:
                            g[k] = nodes.add(o + xf[k[0]] * e1 + yf[k[1]] * e2)
                    els.add("S6", elset, [g[k] for k in list(tri) + mids])
    return g


HEX_CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
HEX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def hex_block(nodes: Nodes, els: Elements, elset: str, lo, hi, n, group: str, etype: str = "C3D20R") -> list[int]:
    """Structured C3D20R block on the axis-aligned box lo..hi with n = (nx, ny, nz) divisions; its nodes merge only
    within `group`. Returns all node ids of the block."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return hex_grid(nodes, els, elset, *(np.linspace(lo[d], hi[d], n[d] + 1) for d in range(3)), group=group, etype=etype)


def hex_grid(nodes: Nodes, els: Elements, elset: str, xs, ys, zs, group: str, etype: str = "C3D20R") -> list[int]:
    """C3D20R bricks on the tensor grid of stations xs, ys, zs (ascending); nodes merge within `group`."""
    ids = set()
    for x0, x1 in zip(xs[:-1], xs[1:]):
        for y0, y1 in zip(ys[:-1], ys[1:]):
            for z0, z1 in zip(zs[:-1], zs[1:]):
                a, h = np.array([x0, y0, z0]), np.array([x1 - x0, y1 - y0, z1 - z0])
                pts = [a + h * np.array(c) for c in HEX_CORNERS]
                conn = [nodes.add(p, group=group) for p in pts]
                conn += [nodes.add(0.5 * (pts[p] + pts[q]), group=group) for p, q in HEX_EDGES]
                els.add(etype, elset, conn)
                ids.update(conn)
    return sorted(ids)


def shell_edge_faces(els: Elements, xyz: np.ndarray, elset: str, on_edge) -> list[tuple[int, int]]:
    """(element, face number) of the shell edges whose two corner nodes satisfy on_edge(point).
    ccx shell faces: S8R edges 1-2..4-1 are faces 3..6, S6 edges 1-2..3-1 are faces 3..5."""
    out = []
    for eid in els.of(elset):
        etype, _, conn = els.rows[eid - 1]
        nc = 4 if etype.startswith("S8") or etype.startswith("S4") else 3
        for k in range(nc):
            if on_edge(xyz[conn[k]]) and on_edge(xyz[conn[(k + 1) % nc]]):
                out.append((eid, 3 + k))
    return out


def ids_lines(ids, per_line: int = 12) -> list[str]:
    ids = [int(i) for i in ids]
    return [", ".join(str(i) for i in ids[k:k + per_line]) + "," for k in range(0, len(ids), per_line)]


def nset(name: str, ids) -> list[str]:
    return [f"*NSET, NSET={name}"] + ids_lines(ids)


def material(name: str, E: float, nu: float, fy: float | None, hardening: float = 0.0) -> list[str]:
    """Bilinear plasticity as in the core: hardening is the stress rise per unit plastic strain (E/1000 = 210)."""
    out = [f"*MATERIAL, NAME={name}", "*ELASTIC", f"{E:.6g}, {nu:.6g}"]
    if fy is not None:
        out += ["*PLASTIC", f"{fy:.6g}, 0."] + ([f"{fy + hardening:.6g}, 1."] if hardening > 0 else [])
    return out


def von_mises(s: np.ndarray) -> np.ndarray:
    sxx, syy, szz, sxy, sxz, syz = s.T
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * (sxy ** 2 + sxz ** 2 + syz ** 2))


def save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
