"""Stage 1: joint description. Parses and validates the input JSON into typed data.

Units everywhere: mm, N, MPa. Errors are collected and reported together, in plain Russian.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

DOF_NAMES = {"ux": 1, "uy": 2, "uz": 3}
MODES = ("forces", "limit")
WELD_MODELS = ("prism", "throat")
PLATE_ELEMENTS = ("C3D20R", "C3D8I")
SOLVERS = ("ccx", "shell")
WASHERS = ("rigid", "distributing")
SIDES = ("top", "bottom")
# The input is a trust boundary (the core is meant to run behind a server): no id may carry a line break or a
# deck keyword into anything written for ccx, so ids are kept to a plain character set.
SAFE_ID = re.compile(r"[A-Za-z0-9_.\-]{1,64}")


class InputError(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("\n".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class Material:
    id: str
    E: float
    nu: float
    fy: float
    hardening: float  # slope of the stress / plastic strain line after yield
    fu: float | None = None  # needed only for plates a bolt bears on (bearing stiffness)


@dataclass(frozen=True)
class Plate:
    id: str
    material: str
    thickness: float
    outline: tuple[tuple[float, float], ...]
    holes: tuple[tuple[tuple[float, float], ...], ...]
    origin: np.ndarray
    x_axis: np.ndarray
    y_axis: np.ndarray
    normal: np.ndarray
    mesh_size: float | None = None  # overrides analysis.mesh.size for this part
    layers: int | None = None  # overrides analysis.mesh.plate_layers for this part

    def to_global(self, u, v, w):
        return self.origin + np.multiply.outer(u, self.x_axis) + np.multiply.outer(v, self.y_axis) \
            + np.multiply.outer(w, self.normal)

    def to_local(self, p):
        d = np.asarray(p, float) - self.origin
        return np.stack([d @ self.x_axis, d @ self.y_axis, d @ self.normal], axis=-1)


@dataclass(frozen=True)
class Weld:
    id: str
    parts: tuple[str, str]
    throat: float
    start: np.ndarray
    end: np.ndarray
    legs: tuple[np.ndarray, np.ndarray]  # unit vectors on the surface of parts[0] and parts[1], normal to the root
    material: str
    mesh_size: float | None = None  # overrides analysis.mesh.weld_size (and weld_segment, if larger) for this weld

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    @property
    def axis(self) -> np.ndarray:
        return (self.end - self.start) / self.length

    @property
    def leg_length(self) -> float:
        cos_half = np.sqrt((1.0 + float(self.legs[0] @ self.legs[1])) / 2.0)
        return self.throat / cos_half

    def throat_axes(self):
        """Local axes of the throat section: along the weld, bisector (root to face), normal towards parts[0]."""
        e_l = self.axis
        e_b = self.legs[0] + self.legs[1]
        e_b /= np.linalg.norm(e_b)
        e_n = self.legs[0] - self.legs[1]
        e_n /= np.linalg.norm(e_n)
        return e_l, e_b, e_n


@dataclass(frozen=True)
class BoltType:
    """Bolt assembly: the data of the CBFEM bolt spring (theory page, VDI 2230 / Agerskov) and bearing links."""
    id: str
    diameter: float  # d_b
    hole_diameter: float
    tensile_area: float  # A_t
    head_diameter: float  # D_H
    washer_inner: float  # D_W1
    washer_outer: float  # D_W2
    washer_thickness: float  # L_W, sum of both washers
    fub: float
    fyb: float
    elongation: float  # A, elongation after fracture
    E: float
    footprint_diameter: float  # washer area tied rigidly to the plate surface (our assumption, see README)


@dataclass(frozen=True)
class Bolt:
    id: str
    type: BoltType
    parts: tuple[str, ...]  # head side first
    head: np.ndarray  # axis point on the outer face of parts[0]
    axis: np.ndarray  # unit vector from head to nut
    faces: tuple[tuple[float, float], ...]  # per part: axial coordinates of its two faces, measured from head
    preload: float | None

    @property
    def grip(self) -> float:
        return self.faces[-1][1] - self.faces[0][0]


@dataclass(frozen=True)
class ContactSurface:
    part: str
    side: str  # "top": the face at +thickness along the part normal, "bottom": the face at the outline plane


@dataclass(frozen=True)
class Contact:
    id: str
    slave: ContactSurface
    master: ContactSurface
    friction: float
    penalty: float | None  # pressure per overclosure, MPa/mm
    stick_slope: float | None  # shear stress per slip, MPa/mm


@dataclass(frozen=True)
class Region:
    parts: tuple[str, ...]
    box: tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Support:
    id: str
    region: Region
    dofs: tuple[int, ...]


@dataclass(frozen=True)
class LoadPoint:
    id: str
    region: Region
    point: np.ndarray


@dataclass(frozen=True)
class Action:
    at: str
    force: np.ndarray
    moment: np.ndarray


@dataclass(frozen=True)
class Combination:
    id: str
    actions: tuple[Action, ...]


@dataclass(frozen=True)
class Limits:
    plate_plastic_strain: dict[str, float]  # part id or "default" -> limit
    weld_equivalent_stress: dict[str, float]  # weld id or "default" -> sigma_w,Rd
    weld_normal_stress: dict[str, float]  # weld id or "default" -> limit on |sigma_perp|
    weld_plastic_strain: dict[str, float]  # weld id or "default" -> limit on PEEQ in the weld solid
    bolt_tension: dict[str, float] = field(default_factory=dict)  # bolt id or "default" -> F_t limit, N
    bolt_shear: dict[str, float] = field(default_factory=dict)  # bolt id or "default" -> F_v limit, N
    bolt_interaction: dict[str, tuple[float, float]] = field(default_factory=dict)  # (a, b): a*Fv/Fv_lim + b*Ft/Ft_lim <= 1

    def for_part(self, table: dict, key: str):
        return table.get(key, table.get("default"))


@dataclass(frozen=True)
class Mesh:
    size: float
    weld_size: float
    plate_layers: int
    weld_divisions: int
    weld_segment: float
    plate_element: str
    bolt_size: float = 4.0


@dataclass(frozen=True)
class Member:
    """Plates of one rolled or welded section (flanges, web). The shell solver joins them rigidly where an edge of one
    lies on a face of another and builds no weld between them; it sizes their elements by section_height. The
    CalculiX solver ignores members (its section plates are joined by the welds of the description)."""
    id: str
    parts: tuple[str, ...]
    section_height: float


@dataclass(frozen=True)
class ShellSettings:
    """Settings of the shell solver (analysis.solver = "shell"); the CalculiX solver ignores them.

    Element size per plate (IDEA defaults, references/cbfem-theory.md): a member plate section_height /
    member_elements; a plate welded to a member (end plate) the largest section_height of those members /
    plate_elements; any other plate its smaller side / elements_across; all kept within [min_size, max_size] and
    then multiplied by size_factor (mesh studies).

    Plate strain: the 5 % limit is checked on the face strain averaged over a circle whose area is strain_patch
    elements of that nominal size (before size_factor), so the check does not depend on how far the mesh is refined
    at weld lines and bolt holes. The default 0.25 is the area one in-plane integration point of such an element
    stands for (2 x 2 points per element); strain_patch = 0 checks the largest point value."""
    washer: str = "rigid"  # washer area under head and nut: "rigid" body or "distributing" (RBE3-type) link
    elements_across: float = 8.0
    min_size: float = 10.0
    max_size: float = 50.0
    weld_size: float = 50.0  # largest spacing of weld stations, mm; they also follow the finer welded plate's mesh
    weld_slab: float = 1.0  # weld strain = relative displacement / (weld_slab x throat)
    hole_nodes: int = 16  # nodes on a bolt hole circle, a multiple of 8
    limit_tolerance: float = 1e-3  # limit mode: width of the final bracket, relative to the multiplier
    member_elements: float = 8.0
    plate_elements: float = 16.0
    size_factor: float = 1.0
    strain_patch: float = 0.25


@dataclass(frozen=True)
class Analysis:
    mode: str
    combination: str
    weld_model: str
    max_multiplier: float
    increments: int
    threads: int
    mesh: Mesh
    solver: str = "ccx"
    shell: ShellSettings = field(default_factory=ShellSettings)
    # CalculiX, limit mode: half of the increments cover 0..refine_from, the other half refine_from..max_multiplier,
    # so the limit is bracketed by small load steps (0 = one uniform ramp). The shell solver narrows on its own.
    refine_from: float = 0.0

    def multiplier_at(self, t: float) -> float:
        """Load multiplier at step time t in [0, 1] of the CalculiX load step."""
        if not self.refine_from:
            return t * self.max_multiplier
        if t <= 0.5:
            return 2 * t * self.refine_from
        return self.refine_from + (2 * t - 1) * (self.max_multiplier - self.refine_from)


@dataclass(frozen=True)
class Joint:
    name: str
    materials: dict[str, Material]
    plates: dict[str, Plate]
    welds: tuple[Weld, ...]
    bolts: tuple[Bolt, ...] = ()
    contacts: tuple[Contact, ...] = ()
    supports: tuple[Support, ...] = ()
    load_points: dict[str, LoadPoint] = field(default_factory=dict)
    combinations: dict[str, Combination] = field(default_factory=dict)
    limits: Limits | None = None
    analysis: Analysis | None = None
    assumptions: tuple[str, ...] = ()
    members: tuple[Member, ...] = ()

    def member_of(self, part: str) -> Member | None:
        return next((m for m in self.members if part in m.parts), None)


class _Reader:
    """Collects all input errors instead of stopping at the first one."""

    def __init__(self):
        self.errors: list[str] = []

    def err(self, where: str, msg: str):
        self.errors.append(f"{where}: {msg}")

    def num(self, d: dict, key: str, where: str, *, default=None, positive=False, minimum=None, integer=False):
        if key not in d:
            if default is None:
                self.err(where, f"нет обязательного поля '{key}'")
                return 0.0
            return default
        v = d[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            self.err(where, f"поле '{key}' должно быть конечным числом, получено {v!r}")
            return default if default is not None else 0.0
        if integer and int(v) != v:
            self.err(where, f"поле '{key}' должно быть целым, получено {v!r}")
        if positive and v <= 0:
            self.err(where, f"поле '{key}' должно быть больше нуля, получено {v}")
        if minimum is not None and v < minimum:
            self.err(where, f"поле '{key}' должно быть не меньше {minimum}, получено {v}")
        return int(v) if integer else float(v)

    def vec(self, d: dict, key: str, where: str, n=3, *, default=None, unit=False):
        if key not in d:
            if default is None:
                self.err(where, f"нет обязательного поля '{key}'")
                return np.zeros(n)
            return np.asarray(default, float)
        v = d[key]
        if not (isinstance(v, list) and len(v) == n and all(_finite(x) for x in v)):
            self.err(where, f"поле '{key}' должно быть списком из {n} конечных чисел, получено {v!r}")
            return np.zeros(n)
        a = np.asarray(v, float)
        if unit:
            norm = np.linalg.norm(a)
            if norm < 1e-12:
                self.err(where, f"вектор '{key}' нулевой")
                return np.zeros(n)
            a = a / norm
        return a

    def text(self, d: dict, key: str, where: str, *, choices=None, default=None) -> str:
        if key not in d:
            if default is None:
                self.err(where, f"нет обязательного поля '{key}'")
                return ""
            return default
        v = d[key]
        if not isinstance(v, str) or not v:
            self.err(where, f"поле '{key}' должно быть непустой строкой, получено {v!r}")
            return ""
        if choices and v not in choices:
            self.err(where, f"поле '{key}' должно быть одним из {', '.join(choices)}, получено {v!r}")
        return v

    def ident(self, d: dict, key: str, where: str) -> str:
        """An id: letters, digits, '_', '-', '.', at most 64 characters."""
        v = self.text(d, key, where)
        return v if self.check_id(v, f"поле '{key}'", where) else ""

    def check_id(self, v: str, what: str, where: str) -> bool:
        if v and not SAFE_ID.fullmatch(v):
            self.err(where, f"{what} может содержать только латинские буквы, цифры, '_', '-', '.' "
                            f"(до 64 символов), получено {v!r}")
            return False
        return bool(v)

    def items(self, d: dict, key: str, where: str, *, required=True) -> list:
        v = d.get(key, None)
        if v is None:
            if required:
                self.err(where, f"нет обязательного списка '{key}'")
            return []
        if not isinstance(v, list):
            self.err(where, f"поле '{key}' должно быть списком")
            return []
        return v

    def polygon(self, pts, where: str):
        if not (isinstance(pts, list) and len(pts) >= 3 and all(
                isinstance(p, list) and len(p) == 2 and all(_finite(x) for x in p) for p in pts)):
            self.err(where, "контур должен быть списком из не менее чем трёх точек [x, y]")
            return ()
        a = np.asarray(pts, float)
        area = 0.5 * np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1])
        if abs(area) < 1e-9:
            self.err(where, "контур имеет нулевую площадь")
        return tuple((float(x), float(y)) for x, y in pts)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _shell_settings(r: _Reader, an: dict) -> ShellSettings:
    sh = an.get("shell", {})
    w = "analysis.shell"
    if not isinstance(sh, dict):
        r.err(w, "должен быть объектом")
        return ShellSettings()
    d = ShellSettings()
    unknown = sorted(set(sh) - set(d.__dataclass_fields__))
    if unknown:
        r.err(w, f"неизвестные поля {', '.join(map(repr, unknown))}; допустимы: "
                 f"{', '.join(d.__dataclass_fields__)}")
    s = ShellSettings(r.text(sh, "washer", w, choices=WASHERS, default=d.washer),
                      r.num(sh, "elements_across", w, default=d.elements_across, positive=True),
                      r.num(sh, "min_size", w, default=d.min_size, positive=True),
                      r.num(sh, "max_size", w, default=d.max_size, positive=True),
                      r.num(sh, "weld_size", w, default=d.weld_size, positive=True),
                      r.num(sh, "weld_slab", w, default=d.weld_slab, positive=True),
                      r.num(sh, "hole_nodes", w, default=d.hole_nodes, integer=True, minimum=8),
                      r.num(sh, "limit_tolerance", w, default=d.limit_tolerance, positive=True),
                      r.num(sh, "member_elements", w, default=d.member_elements, positive=True),
                      r.num(sh, "plate_elements", w, default=d.plate_elements, positive=True),
                      r.num(sh, "size_factor", w, default=d.size_factor, positive=True),
                      r.num(sh, "strain_patch", w, default=d.strain_patch, minimum=0.0))
    if s.min_size > s.max_size:
        r.err(w, f"min_size ({s.min_size:g}) больше max_size ({s.max_size:g})")
    if s.hole_nodes % 8:
        r.err(w, f"hole_nodes должно делиться на 8, получено {s.hole_nodes}")
    if not s.limit_tolerance < 0.1:
        r.err(w, f"limit_tolerance должно быть меньше 0.1, получено {s.limit_tolerance:g}")
    return s


def _part_list(r: _Reader, d: dict, key: str, where: str, part_ids, *, minimum: int) -> tuple[str, ...]:
    parts = d.get(key)
    if not (isinstance(parts, list) and len(parts) >= minimum and all(isinstance(p, str) for p in parts)):
        r.err(where, f"поле '{key}' должно быть списком не менее чем из {minimum} идентификаторов деталей")
        return ()
    for p in parts:
        if p not in part_ids:
            r.err(where, f"деталь {p!r} не описана в 'parts'")
    if len(set(parts)) != len(parts):
        r.err(where, f"в поле '{key}' детали повторяются")
    return tuple(parts)


def _region(r: _Reader, d, where: str, part_ids) -> Region:
    if not isinstance(d, dict):
        r.err(where, "нужен объект {'part' или 'parts': ..., 'box': [[xmin, ymin, zmin], [xmax, ymax, zmax]]}")
        return Region((), (np.zeros(3), np.zeros(3)))
    if "parts" in d:
        parts = _part_list(r, d, "parts", where, part_ids, minimum=1)
    else:
        part = r.text(d, "part", where)
        if part and part not in part_ids:
            r.err(where, f"деталь {part!r} не описана в 'parts'")
        parts = (part,)
    box = d.get("box")
    if not (isinstance(box, list) and len(box) == 2):
        r.err(where, "поле 'box' должно быть [[xmin, ymin, zmin], [xmax, ymax, zmax]]")
        return Region(parts, (np.zeros(3), np.zeros(3)))
    lo = r.vec({"v": box[0]}, "v", where + ".box[0]")
    hi = r.vec({"v": box[1]}, "v", where + ".box[1]")
    if np.any(lo > hi):
        r.err(where, "в 'box' минимум больше максимума")
    return Region(parts, (lo, hi))


def _inside(poly, p, margin: float) -> bool:
    """Point p lies inside polygon poly with at least `margin` to every edge."""
    a = np.asarray(poly, float)
    b = np.roll(a, -1, axis=0)
    x, y = p
    crossings = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0])
                                                    / np.where(b[:, 1] == a[:, 1], 1e-300, b[:, 1] - a[:, 1]))
    if np.count_nonzero(crossings) % 2 == 0:
        return False
    e = b - a
    t = np.clip(((p - a) * e).sum(axis=1) / np.maximum((e * e).sum(axis=1), 1e-300), 0, 1)
    return bool(np.min(np.linalg.norm(a + e * t[:, None] - p, axis=1)) >= margin)


BOLT_TYPE_FIELDS = ("diameter", "hole_diameter", "tensile_area", "head_diameter", "washer_inner", "washer_outer",
                    "washer_thickness", "fub", "fyb", "elongation", "E")


def _bolt_types(r: _Reader, data: dict) -> dict[str, BoltType]:
    raw = data.get("bolt_types", {})
    if not isinstance(raw, dict):
        r.err("bolt_types", "должен быть объектом {имя: {diameter, hole_diameter, ...}}")
        return {}
    out = {}
    for tid, t in raw.items():
        w = f"bolt_types.{tid}"
        if not r.check_id(tid, "имя типа болта", "bolt_types") or not isinstance(t, dict):
            if isinstance(tid, str) and tid and not isinstance(t, dict):
                r.err(w, "должен быть объектом")
            continue
        v = {k: r.num(t, k, w, positive=True) for k in BOLT_TYPE_FIELDS}
        if v["hole_diameter"] < v["diameter"]:
            r.err(w, "диаметр отверстия меньше диаметра болта")
        if not v["washer_inner"] < v["washer_outer"]:
            r.err(w, "внутренний диаметр шайбы должен быть меньше наружного")
        if v["fyb"] >= v["fub"]:
            r.err(w, "fyb должен быть меньше fub")
        if v["elongation"] >= 1:
            r.err(w, "elongation задаётся долей (0.12 = 12 %)")
        if v["elongation"] * v["E"] / 4 <= v["fyb"]:
            r.err(w, "A·E/4 должно быть больше fyb, иначе билинейная диаграмма CBFEM не определена")
        fp = r.num(t, "footprint_diameter", w, default=v["washer_outer"], positive=True)
        if fp <= v["hole_diameter"]:
            r.err(w, "footprint_diameter должен быть больше диаметра отверстия")
        out[tid] = BoltType(tid, **v, footprint_diameter=fp)
    return out


def _bolt(r: _Reader, b: dict, w: str, types: dict, plates: dict, materials: dict) -> Bolt | None:
    n_err = len(r.errors)
    bid = r.ident(b, "id", w)
    w = f"{w} ({bid})"
    tid = r.text(b, "type", w)
    if tid and tid not in types:
        r.err(w, f"тип болта {tid!r} не описан в 'bolt_types'")
    parts = _part_list(r, b, "parts", w, plates, minimum=2)
    pos = r.vec(b, "position", w)
    preload = r.num(b, "preload", w, positive=True) if b.get("preload") is not None else None
    if len(r.errors) > n_err or any(plates[p].material not in materials for p in parts):
        return None
    bt = types[tid]
    n0 = plates[parts[0]].normal
    spans = []
    for pid in parts:
        p = plates[pid]
        if abs(abs(float(p.normal @ n0)) - 1.0) > 1e-6:
            r.err(w, f"деталь {pid!r} не параллельна детали {parts[0]!r}: ось болта должна быть перпендикулярна всем деталям")
            return None
        s0 = float((p.origin - pos) @ n0)
        s1 = s0 + p.thickness * float(p.normal @ n0)
        spans.append((min(s0, s1), max(s0, s1)))
        if materials[p.material].fu is None:
            r.err(w, f"у материала детали {pid!r} нет 'fu': он нужен для жёсткости смятия под болтом")
        uv = p.to_local(pos)[:2]
        r_hole = bt.hole_diameter / 2
        if not _inside(p.outline, uv, r_hole) or any(_inside(h, uv, 0.0) or not _outside(h, uv, r_hole) for h in p.holes):
            r.err(w, f"отверстие болта не помещается в контур детали {pid!r}")
    sign = 1.0 if spans[-1][0] > spans[0][0] else -1.0
    axis = n0 * sign
    spans = [tuple(sorted((sign * a, sign * b))) for a, b in spans]
    for k in range(len(spans) - 1):
        if spans[k + 1][0] < spans[k][1] - 1e-3:
            r.err(w, f"детали {parts[k]!r} и {parts[k + 1]!r} перекрываются или перечислены не по порядку от головки к гайке")
            return None
    head = pos + axis * spans[0][0]
    faces = tuple((a - spans[0][0], b - spans[0][0]) for a, b in spans)
    return Bolt(bid, bt, parts, head, axis, faces, preload)


def _outside(poly, p, margin: float) -> bool:
    """Point p lies outside polygon poly with at least `margin` to every edge."""
    a = np.asarray(poly, float)
    e = np.roll(a, -1, axis=0) - a
    t = np.clip(((p - a) * e).sum(axis=1) / np.maximum((e * e).sum(axis=1), 1e-300), 0, 1)
    return bool(np.min(np.linalg.norm(a + e * t[:, None] - p, axis=1)) >= margin)


def _surface(r: _Reader, d, where: str, plates: dict) -> ContactSurface:
    if not isinstance(d, dict):
        r.err(where, "нужен объект {'part': ..., 'side': 'top' | 'bottom'}")
        return ContactSurface("", "top")
    part = r.text(d, "part", where)
    if part and part not in plates:
        r.err(where, f"деталь {part!r} не описана в 'parts'")
    return ContactSurface(part, r.text(d, "side", where, choices=SIDES))


def _face_plane(p: Plate, side: str) -> tuple[np.ndarray, np.ndarray]:
    """A point and the outward normal of one big face of a plate."""
    if side == "top":
        return p.origin + p.normal * p.thickness, p.normal
    return p.origin, -p.normal


def _contact(r: _Reader, c: dict, w: str, plates: dict) -> Contact:
    cid = r.ident(c, "id", w)
    w = f"{w} ({cid})"
    slave = _surface(r, c.get("slave"), w + ".slave", plates)
    master = _surface(r, c.get("master"), w + ".master", plates)
    friction = r.num(c, "friction", w, default=0.0, minimum=0.0)
    penalty = r.num(c, "penalty", w, positive=True) if "penalty" in c else None
    stick = r.num(c, "stick_slope", w, positive=True) if "stick_slope" in c else None
    if slave.part and slave.part == master.part:
        r.err(w, "контакт должен связывать две разные детали")
    elif slave.part in plates and master.part in plates and slave.side in SIDES and master.side in SIDES:
        ps, ns = _face_plane(plates[slave.part], slave.side)
        pm, nm = _face_plane(plates[master.part], master.side)
        if float(ns @ nm) > -1 + 1e-6 or abs(float((ps - pm) @ nm)) > 1e-3:
            r.err(w, "поверхности контакта должны лежать в одной плоскости и смотреть друг на друга "
                     "(проверьте 'side' и положение деталей)")
    return Contact(cid, slave, master, friction, penalty, stick)


def _unique(r: _Reader, ids: list[str], where: str):
    seen = set()
    for i in ids:
        if i in seen:
            r.err(where, f"идентификатор '{i}' повторяется")
        seen.add(i)


def parse_joint(data: dict) -> Joint:
    """Validate the raw input dict and return a Joint. Raises InputError with every problem found."""
    r = _Reader()
    if not isinstance(data, dict):
        raise InputError(["вход: ожидается JSON-объект"])

    materials = {}
    mats = data.get("materials")
    if not isinstance(mats, dict) or not mats:
        r.err("materials", "нужен непустой объект {имя: {E, nu, fy, hardening}}")
        mats = {}
    for mid, m in mats.items():
        w = f"materials.{mid}"
        if not r.check_id(mid, "имя материала", "materials"):
            continue
        if not isinstance(m, dict):
            r.err(w, "должен быть объектом")
            continue
        E = r.num(m, "E", w, positive=True)
        fy = r.num(m, "fy", w, positive=True)
        nu = r.num(m, "nu", w, default=0.3)
        if not 0 <= nu < 0.5:
            r.err(w, f"коэффициент Пуассона должен быть в [0; 0.5), получено {nu}")
        fu = r.num(m, "fu", w, positive=True) if "fu" in m else None
        materials[mid] = Material(mid, E, nu, fy, r.num(m, "hardening", w, default=E / 1000.0, minimum=0.0), fu)

    plates = {}
    raw_parts = r.items(data, "parts", "parts")
    for i, p in enumerate(raw_parts):
        w = f"parts[{i}]"
        if not isinstance(p, dict):
            r.err(w, "должен быть объектом")
            continue
        pid = r.ident(p, "id", w)
        w = f"parts[{i}] ({pid})"
        if r.text(p, "type", w, choices=("plate",), default="plate") != "plate":
            continue
        mat = r.text(p, "material", w)
        if mat and mat not in materials:
            r.err(w, f"материал '{mat}' не описан в 'materials'")
        x_axis = r.vec(p, "x_axis", w, default=[1, 0, 0], unit=True)
        normal = r.vec(p, "normal", w, default=[0, 0, 1], unit=True)
        if abs(float(x_axis @ normal)) > 1e-6:
            r.err(w, "'x_axis' и 'normal' должны быть перпендикулярны")
        holes = tuple(r.polygon(h, f"{w}.holes[{k}]") for k, h in enumerate(r.items(p, "holes", w, required=False)))
        plates[pid] = Plate(pid, mat, r.num(p, "thickness", w, positive=True), r.polygon(p.get("outline"), w + ".outline"),
                            holes, r.vec(p, "origin", w, default=[0, 0, 0]), x_axis, np.cross(normal, x_axis), normal,
                            r.num(p, "mesh_size", w, positive=True) if p.get("mesh_size") is not None else None,
                            r.num(p, "layers", w, integer=True, minimum=1) if p.get("layers") is not None else None)
    _unique(r, [p.get("id") for p in raw_parts if isinstance(p, dict)], "parts")

    welds = []
    raw_welds = r.items(data, "welds", "welds", required=False)
    for i, wd in enumerate(raw_welds):
        w = f"welds[{i}]"
        if not isinstance(wd, dict):
            r.err(w, "должен быть объектом")
            continue
        wid = r.ident(wd, "id", w)
        w = f"welds[{i}] ({wid})"
        r.text(wd, "type", w, choices=("fillet",), default="fillet")
        parts = wd.get("parts")
        if not (isinstance(parts, list) and len(parts) == 2 and all(isinstance(x, str) for x in parts)):
            r.err(w, "поле 'parts' должно быть списком из двух идентификаторов деталей")
            parts = ["", ""]
        for pid in parts:
            if pid and pid not in plates:
                r.err(w, f"деталь '{pid}' не описана в 'parts'")
        if parts[0] == parts[1] and parts[0]:
            r.err(w, "шов должен соединять две разные детали")
        start, end = r.vec(wd, "start", w), r.vec(wd, "end", w)
        legs_raw = wd.get("legs")
        if not (isinstance(legs_raw, list) and len(legs_raw) == 2):
            r.err(w, "поле 'legs' должно быть списком из двух векторов: направление катета по детали parts[0] и по parts[1]")
            legs_raw = [[1, 0, 0], [0, 1, 0]]
        legs = tuple(r.vec({"v": v}, "v", f"{w}.legs[{k}]", unit=True) for k, v in enumerate(legs_raw))
        length = float(np.linalg.norm(end - start))
        if length < 1e-6:
            r.err(w, "начало и конец шва совпадают")
        else:
            axis = (end - start) / length
            for k in range(2):
                if abs(float(legs[k] @ axis)) > 1e-3:
                    r.err(w, f"катет legs[{k}] должен быть перпендикулярен оси шва")
            angle = np.degrees(np.arccos(np.clip(float(legs[0] @ legs[1]), -1, 1)))
            if not 60.0 <= angle <= 120.0:
                r.err(w, f"угол между катетами {angle:.1f}°, угловой шов допускается от 60° до 120°")
        mat = r.text(wd, "material", w)
        if mat and mat not in materials:
            r.err(w, f"материал '{mat}' не описан в 'materials'")
        welds.append(Weld(wid, (parts[0], parts[1]), r.num(wd, "throat", w, positive=True), start, end, legs, mat,
                          r.num(wd, "mesh_size", w, positive=True) if wd.get("mesh_size") is not None else None))
    _unique(r, [wd.get("id") for wd in raw_welds if isinstance(wd, dict)], "welds")

    types = _bolt_types(r, data)
    raw_bolts = r.items(data, "bolts", "bolts", required=False)
    bolts = []
    for i, b in enumerate(raw_bolts):
        if not isinstance(b, dict):
            r.err(f"bolts[{i}]", "должен быть объектом")
            continue
        bolt = _bolt(r, b, f"bolts[{i}]", types, plates, materials)
        if bolt is not None:
            bolts.append(bolt)
    _unique(r, [b.get("id") for b in raw_bolts if isinstance(b, dict)], "bolts")
    raw_contacts = r.items(data, "contacts", "contacts", required=False)
    contacts = []
    for i, c in enumerate(raw_contacts):
        if isinstance(c, dict):
            contacts.append(_contact(r, c, f"contacts[{i}]", plates))
        else:
            r.err(f"contacts[{i}]", "должен быть объектом")
    _unique(r, [c.get("id") for c in raw_contacts if isinstance(c, dict)], "contacts")

    supports = []
    for i, s in enumerate(r.items(data, "supports", "supports")):
        w = f"supports[{i}]"
        if not isinstance(s, dict):
            r.err(w, "должен быть объектом")
            continue
        dofs = s.get("dofs")
        if not (isinstance(dofs, list) and dofs and all(isinstance(d, str) and d in DOF_NAMES for d in dofs)):
            r.err(w, f"поле 'dofs' должно быть непустым списком из {', '.join(DOF_NAMES)}")
            dofs = []
        supports.append(Support(r.ident(s, "id", w), _region(r, s.get("region"), w + ".region", plates),
                                tuple(sorted(DOF_NAMES[d] for d in dofs))))
    if not supports:
        r.err("supports", "нужно хотя бы одно закрепление")

    load_points = {}
    for i, lp in enumerate(r.items(data, "load_points", "load_points")):
        w = f"load_points[{i}]"
        if not isinstance(lp, dict):
            r.err(w, "должен быть объектом")
            continue
        lid = r.ident(lp, "id", w)
        load_points[lid] = LoadPoint(lid, _region(r, lp.get("region"), w + ".region", plates), r.vec(lp, "point", w))

    combinations = {}
    for i, c in enumerate(r.items(data, "combinations", "combinations")):
        w = f"combinations[{i}]"
        if not isinstance(c, dict):
            r.err(w, "должно быть объектом")
            continue
        cid = r.ident(c, "id", w)
        actions = []
        for k, a in enumerate(r.items(c, "loads", w)):
            wa = f"{w}.loads[{k}]"
            if not isinstance(a, dict):
                r.err(wa, "должна быть объектом")
                continue
            at = r.text(a, "at", wa)
            if at and at not in load_points:
                r.err(wa, f"точка приложения {at!r} не описана в 'load_points'")
            actions.append(Action(at, r.vec(a, "F", wa, default=[0, 0, 0]), r.vec(a, "M", wa, default=[0, 0, 0])))
        combinations[cid] = Combination(cid, tuple(actions))

    lim = data.get("limits", {})
    if not isinstance(lim, dict):
        r.err("limits", "должен быть объектом")
        lim = {}

    def table(key: str, default):
        t = lim.get(key, {})
        if isinstance(t, (int, float)) and not isinstance(t, bool):
            t = {"default": t}
        if not isinstance(t, dict):
            r.err(f"limits.{key}", "должно быть числом или объектом {'default': ..., '<id>': ...}")
            return {}
        out = {} if default is None else {"default": default}
        for k, v in t.items():
            out[k] = r.num(t, k, f"limits.{key}", positive=True)
        return out

    interaction = lim.get("bolt_interaction", {})
    if isinstance(interaction, list):
        interaction = {"default": interaction}
    if not isinstance(interaction, dict):
        r.err("limits.bolt_interaction", "должно быть [a, b] или объектом {'default': [a, b], '<id>': [a, b]}")
        interaction = {}
    pairs = {}
    for k, v in interaction.items():
        if isinstance(v, list) and len(v) == 2 and all(_finite(x) and x >= 0 for x in v) and any(v):
            pairs[k] = (float(v[0]), float(v[1]))
        else:
            r.err("limits.bolt_interaction", f"{k!r}: нужны два неотрицательных коэффициента [a, b] "
                                             f"в правиле a·Fv/Fv,lim + b·Ft/Ft,lim <= 1, получено {v!r}")
    limits = Limits(table("plate_plastic_strain", 0.05), table("weld_equivalent_stress", None),
                    table("weld_normal_stress", None), table("weld_plastic_strain", None),
                    table("bolt_tension", None), table("bolt_shear", None), pairs)
    for wd in welds:
        if all(limits.for_part(t, wd.id) is None for t in (limits.weld_equivalent_stress, limits.weld_plastic_strain)):
            r.err("limits", f"нет предела для шва '{wd.id}': задайте weld_equivalent_stress или weld_plastic_strain "
                            f"('default' или '{wd.id}')")

    an = data.get("analysis", {})
    if not isinstance(an, dict):
        r.err("analysis", "должен быть объектом")
        an = {}
    me = an.get("mesh", {})
    if not isinstance(me, dict):
        r.err("analysis.mesh", "должен быть объектом")
        me = {}
    size = r.num(me, "size", "analysis.mesh", default=10.0, positive=True)
    weld_size = r.num(me, "weld_size", "analysis.mesh", default=2.0, positive=True)
    mesh = Mesh(size, weld_size, r.num(me, "plate_layers", "analysis.mesh", default=2, integer=True, minimum=1),
                r.num(me, "weld_divisions", "analysis.mesh", default=2, integer=True, minimum=1),
                r.num(me, "weld_segment", "analysis.mesh", default=10.0, positive=True),
                r.text(me, "plate_element", "analysis.mesh", choices=PLATE_ELEMENTS, default="C3D20R"),
                r.num(me, "bolt_size", "analysis.mesh", default=weld_size, positive=True))
    mode = r.text(an, "mode", "analysis", choices=MODES, default="forces")
    if mode == "forces" and an.get("max_multiplier", 1.0) != 1.0:
        # forces is the combination as given; a multiplier here used to scale the loads silently
        r.err("analysis", f"max_multiplier = {an['max_multiplier']!r} задаётся только в режиме limit (верхняя граница "
                          "роста нагрузки); в режиме forces сочетание прикладывается как есть: уберите поле или "
                          "умножьте нагрузки сочетания")
    comb = r.text(an, "combination", "analysis")
    if comb and comb not in combinations:
        r.err("analysis", f"сочетание '{comb}' не описано в 'combinations'")
    analysis = Analysis(mode, comb, r.text(an, "weld_model", "analysis", choices=WELD_MODELS, default="throat"),
                        r.num(an, "max_multiplier", "analysis", default=1.0, positive=True),
                        r.num(an, "increments", "analysis", default=20, integer=True, minimum=1),
                        r.num(an, "threads", "analysis", default=4, integer=True, minimum=1), mesh,
                        r.text(an, "solver", "analysis", choices=SOLVERS, default="ccx"), _shell_settings(r, an),
                        r.num(an, "refine_from", "analysis", default=0.0, minimum=0.0))
    if analysis.refine_from and (mode != "limit" or analysis.refine_from >= analysis.max_multiplier):
        r.err("analysis", f"refine_from = {analysis.refine_from!r} задаётся только в режиме limit и должно быть "
                          "меньше max_multiplier: это множитель, с которого шаги нагрузки становятся мелкими")

    members = []
    raw_members = r.items(data, "members", "members", required=False)
    for i, mb in enumerate(raw_members):
        w = f"members[{i}]"
        if not isinstance(mb, dict):
            r.err(w, "должен быть объектом {'id', 'parts', 'section_height'}")
            continue
        mid = r.ident(mb, "id", w)
        w = f"members[{i}] ({mid})"
        members.append(Member(mid, _part_list(r, mb, "parts", w, plates, minimum=2),
                              r.num(mb, "section_height", w, positive=True)))
    _unique(r, [mb.get("id") for mb in raw_members if isinstance(mb, dict)], "members")
    seen_parts: dict[str, str] = {}
    for mb in members:
        for p in mb.parts:
            if p in seen_parts:
                r.err("members", f"деталь {p!r} входит и в {seen_parts[p]!r}, и в {mb.id!r}: деталь может входить "
                                 "только в один стержень")
            seen_parts[p] = mb.id

    assumptions = data.get("assumptions", [])
    if not (isinstance(assumptions, list) and all(isinstance(a, str) for a in assumptions)):
        r.err("assumptions", "должен быть списком строк")
        assumptions = []

    name = data.get("name", "joint")
    if not isinstance(name, str):
        r.err("name", "должно быть строкой")
    if r.errors:
        raise InputError(r.errors)
    return Joint(name, materials, plates, tuple(welds), tuple(bolts), tuple(contacts), tuple(supports),
                 load_points, combinations, limits, analysis, tuple(assumptions), tuple(members))
