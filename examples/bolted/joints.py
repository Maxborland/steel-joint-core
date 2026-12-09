"""Small bolted joints whose bolt and contact forces follow from statics alone.

Used by the functional checks (functional.py) and by the fast tests. Every input value here is an explicit
assumption of the check; the M16 8.8 bolt data are standard: ISO 898-1 (fub 800, fyb 640, A = 12 %),
ISO 898-1 tensile area 157 mm2, ISO 4017 head 24 mm across flats, ISO 7089 washer 17/30/3, hole 18 mm (EN 1090-2 normal).
"""

M16 = {"diameter": 16, "hole_diameter": 18, "tensile_area": 157, "head_diameter": 24, "washer_inner": 17,
       "washer_outer": 30, "washer_thickness": 3, "fub": 800, "fyb": 640, "elongation": 0.12, "E": 210000}
S355 = {"E": 210000, "nu": 0.3, "fy": 355, "fu": 490, "hardening": 210}


def _plate(pid, x0, x1, y0, y1, z, t):
    return {"id": pid, "type": "plate", "material": "S355", "thickness": t,
            "outline": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "origin": [0, 0, z]}


def _box(part, lo, hi):
    return {"part": part, "box": [lo, hi]}


def _doc(name, parts, bolts, contacts, supports, load_points, loads, *, mode="forces", increments=4, size=10.0,
         bolt_size=4.0, limits=None):
    return {"name": name, "materials": {"S355": S355}, "bolt_types": {"M16": M16}, "parts": parts, "welds": [],
            "bolts": bolts, "contacts": contacts, "supports": supports, "load_points": load_points,
            "combinations": [{"id": "N", "loads": loads}],
            "limits": {"plate_plastic_strain": 0.05, **(limits or {})},
            "analysis": {"mode": mode, "combination": "N", "increments": increments, "max_multiplier": 1.0,
                         "mesh": {"size": size, "bolt_size": bolt_size, "plate_layers": 2}}}


def tension_pair(force=40000.0, t=10.0, contact=False):
    """Two 60x60 plates stacked along z, one central M16, plate A held on its side faces, plate B pulled off by
    `force` (+z) through its side faces. Without contact the bolt is the only path: tension = force exactly."""
    L = 60.0
    parts = [_plate("A", 0, L, 0, L, 0, t), _plate("B", 0, L, 0, L, t, t)]
    bolts = [{"id": "B1", "type": "M16", "parts": ["A", "B"], "position": [L / 2, L / 2, 0]}]
    supports = [{"id": "a_left", "region": _box("A", [0, 0, 0], [0, L, t]), "dofs": ["ux", "uy", "uz"]},
                {"id": "a_right", "region": _box("A", [L, 0, 0], [L, L, t]), "dofs": ["ux", "uy", "uz"]},
                # B is held by one bolt only, which gives it no stiffness against spinning about the bolt axis
                {"id": "b_spin", "region": _box("B", [0, 0, 1.5 * t], [L, 0, 1.5 * t]), "dofs": ["ux"]}]
    load_points = [{"id": "b_left", "region": _box("B", [0, 0, t], [0, L, 2 * t]), "point": [0, L / 2, 1.5 * t]},
                   {"id": "b_right", "region": _box("B", [L, 0, t], [L, L, 2 * t]), "point": [L, L / 2, 1.5 * t]}]
    contacts = [{"id": "AB", "slave": {"part": "B", "side": "bottom"}, "master": {"part": "A", "side": "top"}}] if contact else []
    loads = [{"at": "b_left", "F": [0, 0, force / 2]}, {"at": "b_right", "F": [0, 0, force / 2]}]
    return _doc("tension_pair", parts, bolts, contacts, supports, load_points, loads)


def splice(force=60000.0, preload=None, friction=0.0, t=10.0, mode="forces", increments=4, max_multiplier=1.0,
           limits=None, contact=True, load_z=None):
    """Lap joint: plate B (x 60..160) lies on plate A (x 0..170), width 80, two M16 at x = 80, y = 20 and 60.
    A is held at x = 0, B is pulled along +x at x = 160 by `force` acting in the contact plane, so that friction
    alone carries it without a couple. Contact B bottom / A top; B stays inside A, so no plate edge cuts across
    the contact zone.
    Statics: sum of bolt shears + contact friction = force; the two bolts share equally by symmetry.
    contact=False with load_z = 1.5 t (load in line with B's bearing, B does not tilt) is the light variant
    used by the fast tests."""
    W = 80.0
    parts = [_plate("A", 0, 170, 0, W, 0, t), _plate("B", 60, 160, 0, W, t, t)]
    bolts = [{"id": f"B{k}", "type": "M16", "parts": ["A", "B"], "position": [80, y, 0], "preload": preload}
             for k, y in ((1, 20.0), (2, 60.0))]
    contacts = [{"id": "AB", "slave": {"part": "B", "side": "bottom"}, "master": {"part": "A", "side": "top"},
                 "friction": friction}] if contact else []
    supports = [{"id": "a_end", "region": _box("A", [0, 0, 0], [0, W, t]), "dofs": ["ux", "uy", "uz"]}]
    load_points = [{"id": "b_end", "region": _box("B", [160, 0, t], [160, W, 2 * t]), "point": [160, W / 2, t if load_z is None else load_z]}]
    doc = _doc("splice", parts, bolts, contacts, supports, load_points, [{"at": "b_end", "F": [force, 0, 0]}],
               mode=mode, increments=increments, limits=limits)
    doc["analysis"]["max_multiplier"] = max_multiplier
    return doc


def clamp(preload=50000.0, push=0.0, t=10.0):
    """Two 60x60 plates and one central M16 (preloaded unless preload is None), loaded only by `push` (-z) on B.
    Statics: bolt tension = preload when push = 0; contact normal force = bolt tension + push."""
    L = 60.0
    parts = [_plate("A", 0, L, 0, L, 0, t), _plate("B", 0, L, 0, L, t, t)]
    bolts = [{"id": "B1", "type": "M16", "parts": ["A", "B"], "position": [L / 2, L / 2, 0], "preload": preload}]
    contacts = [{"id": "AB", "slave": {"part": "B", "side": "bottom"}, "master": {"part": "A", "side": "top"}}]
    supports = [{"id": "a_left", "region": _box("A", [0, 0, 0], [0, L, t]), "dofs": ["ux", "uy", "uz"]},
                {"id": "a_right", "region": _box("A", [L, 0, 0], [L, L, t]), "dofs": ["ux", "uy", "uz"]},
                {"id": "b_spin", "region": _box("B", [0, 0, 1.5 * t], [L, 0, 1.5 * t]), "dofs": ["ux"]},
                {"id": "b_side", "region": _box("B", [0, 0, 1.5 * t], [0, L, 1.5 * t]), "dofs": ["uy"]}]
    load_points = [{"id": "b_left", "region": _box("B", [0, 0, t], [0, L, 2 * t]), "point": [0, L / 2, 1.5 * t]},
                   {"id": "b_right", "region": _box("B", [L, 0, t], [L, L, 2 * t]), "point": [L, L / 2, 1.5 * t]}]
    loads = [{"at": "b_left", "F": [0, 0, -push / 2]}, {"at": "b_right", "F": [0, 0, -push / 2]}]
    return _doc("clamp", parts, bolts, contacts, supports, load_points, loads)
