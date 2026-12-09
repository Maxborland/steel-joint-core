"""Benchmark 2, bolted end plate (beam to column, five bolt rows, bending moment): joint descriptions for the core.

Source: https://www.ideastatica.com/support-center/verification-examples/bolted-end-plate-connections-verification-ec
Every case is read from references/data:
  end_plates_cases.json      t, d, outer, top edge, inner, p, p_5, M_cm, M_cbfem (published xlsx); w, b_p, plate
                             edges (measured on the published PNG); row heights (derived); a_f = 14, a_w = 8 and
                             bolt grade 8.8 (fitted to the published hand calculation, references/end-plates.md)
  end_plates_row_forces.json IDEA bolt-row forces (read from the published PNG labels)
Values that are not published, measured, derived or fitted are listed in ASSUMPTIONS and written into each case.

Model: one half of the joint, cut by the plane x = 0 through the beam and column webs. The end plate lies in
the x-z plane between y = 0 (column side) and y = t; z = 0 is the centre of compression (mid bottom flange).
The beam (IPE 600 by its published dimensions) runs along +y, the column flange is at y < 0.

Run: .venv/Scripts/python.exe examples/end_plate/cases.py   (rewrites examples/end_plate/ep_*.json)
"""
import json
from pathlib import Path

SOURCE = "https://www.ideastatica.com/support-center/verification-examples/bolted-end-plate-connections-verification-ec"
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "references" / "data"

# beam: published on every PNG (h 600, b 220, tw 12, tf 19); these are the IPE 600 dimensions, so r = 24 (EN 10365)
BEAM = {"h": 600.0, "b": 220.0, "tw": 12.0, "tf": 19.0, "r": 24.0}
# column: not published. HEB 400 (EN 10365) is our choice: the PNG side view shows a column flange about 24 mm thick
COLUMN = {"h": 400.0, "b": 300.0, "tw": 13.5, "tf": 24.0, "r": 27.0}
A_F, A_W = 14.0, 8.0  # weld throats, fitted (references/end-plates.md)
FU, FUB, FYB, GAMMA_M2, BETA_W = 490.0, 800.0, 640.0, 1.25, 0.9  # S355 fu (EN 10025-2), 8.8 (ISO 898-1), EN 1993-1-8
SIGMA_W_RD = FU / (BETA_W * GAMMA_M2)  # 435.6 MPa
SIGMA_PERP_RD = 0.9 * FU / GAMMA_M2  # 352.8 MPa
BEAM_STUB = 600.0  # beam length from the end plate to the loaded end
COLUMN_EXTRA = 400.0  # column length beyond each end of the end plate, both column ends fixed

# ISO 898-1 tensile area, ISO 4017 head across flats, ISO 7089 washer (inner, outer, thickness), EN 1090-2 normal hole
BOLTS = {16: (157.0, 24.0, (17.0, 30.0, 3.0), 18.0), 20: (245.0, 30.0, (21.0, 37.0, 3.0), 22.0),
         24: (353.0, 36.0, (25.0, 44.0, 4.0), 26.0), 27: (459.0, 41.0, (28.0, 50.0, 4.0), 30.0)}

ASSUMPTIONS = [
    "Сечение колонны не опубликовано. Принят HEB 400 (h 400, b 300, tw 13.5, tf 24, r 27): на боковом виде PNG "
    "полка колонны около 24 мм. Рёбер в колонне нет (на PNG их не видно). Чувствительность к tf и рёбрам: sensitivity.py.",
    f"Длина колонны: торцевая пластина плюс {COLUMN_EXTRA:g} мм вверх и вниз, оба торца колонны защемлены.",
    f"Балка выступает на {BEAM_STUB:g} мм от торцевой пластины; момент приложен к её торцу через жёсткую связь "
    "по полкам и стенке. Где IDEA прикладывает нагрузку, не опубликовано.",
    "Модель: половина узла, плоскость симметрии x = 0 через стенки балки и колонны; сопротивление = 2 x модель.",
    "Сопряжения стенки и полок прокатных профилей (радиус r) моделируются угловыми швами той же площади "
    "(катет 0.655 r), материал S355, проверяются только по пластической деформации 5 %; они обрываются за два "
    "элемента до нагруженного торца балки и до защемлённых торцов колонны.",
    "Контакт без трения между торцевой пластиной и полкой колонны. Болты без преднатяга, головка со стороны балки.",
    "Пятно опоры шайбы — наружный диаметр шайбы ISO 7089 (footprint_diameter по умолчанию).",
    f"Материал швов: упругопластический, предел текучести sigma_w,Rd = fu/(beta_w*gamma_M2) = {SIGMA_W_RD:.1f} МПа "
    "(как в эталоне 1). Пределы шва: sigma_w,Ed и |sigma_perp| по участку, пластическая деформация 5 %.",
    "Пределы болтов: Ft,Rd = 0.9 fub As/gamma_M2, Fv,Rd = 0.6 fub As/gamma_M2, взаимодействие "
    "Fv/Fv,Rd + Ft/(1.4 Ft,Rd) <= 1 (EN 1993-1-8, табл. 3.4).",
]


def _load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def reference(combo: int) -> dict:
    """Published and derived data of one combination, plus the IDEA row forces where they were read."""
    case = next(c for c in _load("end_plates_cases.json")["cases"] if c["combo"] == combo)
    rows = {c["combo"]: c for c in _load("end_plates_row_forces.json")["cases"]}
    out = {"combo": combo, **case["xlsx"], "w": case["png_measured"]["w"], "b_p": case["png_measured"]["b_p"],
           "plate_top": case["png_measured"]["plate_top"], "plate_bottom": case["png_measured"]["plate_bottom"],
           "row_heights": case["derived"]["row_heights"], "idea_row_forces_kN": None, "idea_collapse": None}
    if combo in rows:
        out["idea_row_forces_kN"] = rows[combo]["idea_force_kN"]
        out["idea_collapse"] = rows[combo]["idea_utilization"]["collapse"]
    else:  # bar lengths measured on the published picture of the combination
        out["idea_row_forces_kN"] = [r["idea"] for r in case["png_measured"]["rows"]]
    return out


def _plate(pid, t, outline, origin, x_axis, normal, mesh_size=None, layers=None):
    p = {"id": pid, "type": "plate", "material": "S355", "thickness": t, "outline": outline, "origin": origin,
         "x_axis": x_axis, "normal": normal}
    if mesh_size:
        p["mesh_size"] = mesh_size
    if layers:
        p["layers"] = layers
    return p


def _weld(wid, parts, throat, start, end, legs, material="weld", mesh_size=None):
    w = {"id": wid, "type": "fillet", "parts": parts, "throat": throat, "start": start, "end": end, "legs": legs,
         "material": material}
    if mesh_size:
        w["mesh_size"] = mesh_size
    return w


def end_plate(combo: int, *, column=None, stiffeners=False, size=40.0, plate_size=12.0, weld_size=6.0,
              bolt_size=5.0, footprint=None, beam_stub=BEAM_STUB, column_extra=COLUMN_EXTRA, max_multiplier=1.3,
              increments=26, mode="limit", weld_segment=10.0) -> dict:
    ref = reference(combo)
    col = {**COLUMN, **(column or {})}
    t, d = ref["t"], int(ref["d"])
    half_b, x_bolt = ref["b_p"] / 2, ref["w"] / 2
    z_lo, z_hi = ref["plate_bottom"], ref["plate_top"]
    tf, tw2, hb = BEAM["tf"], BEAM["tw"] / 2, BEAM["h"]
    z_bf, z_tf = -tf / 2, hb - tf - tf / 2  # bottom faces of the beam flanges (mid bottom flange at z = 0)
    y_end = t + beam_stub
    ctf, ctw2 = col["tf"], col["tw"] / 2
    c_lo, c_hi = z_lo - column_extra, z_hi + column_extra
    y_back = -(col["h"] - ctf)  # front face of the back flange
    leg = lambda r: 0.655 * r  # fillet of equal area to the root radius: leg^2/2 = r^2 (1 - pi/4)
    throat = lambda r: leg(r) / 2 ** 0.5

    X, Y, Z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
    parts = [
        _plate("end_plate", t, [[z_lo, 0], [z_hi, 0], [z_hi, half_b], [z_lo, half_b]], [0, 0, 0], Z, Y, plate_size),
        _plate("beam_bf", tf, [[0, t], [BEAM["b"] / 2, t], [BEAM["b"] / 2, y_end], [0, y_end]], [0, 0, z_bf], X, Z, layers=1),
        _plate("beam_tf", tf, [[0, t], [BEAM["b"] / 2, t], [BEAM["b"] / 2, y_end], [0, y_end]], [0, 0, z_tf], X, Z, layers=1),
        _plate("beam_web", tw2, [[t, z_bf + tf], [y_end, z_bf + tf], [y_end, z_tf], [t, z_tf]], [0, 0, 0], Y, X, layers=1),
        _plate("col_flange", ctf, [[c_lo, 0], [c_hi, 0], [c_hi, col["b"] / 2], [c_lo, col["b"] / 2]], [0, -ctf, 0], Z, Y,
               plate_size),
        _plate("col_web", ctw2, [[y_back, c_lo], [-ctf, c_lo], [-ctf, c_hi], [y_back, c_hi]], [0, 0, 0], Y, X, layers=1),
        _plate("col_back", ctf, [[c_lo, 0], [c_hi, 0], [c_hi, col["b"] / 2], [c_lo, col["b"] / 2]], [0, y_back - ctf, 0],
               Z, Y, layers=1),
    ]
    top, inner_top, bot, inner_bot = z_tf + tf, z_tf, z_bf, z_bf + tf
    half_bf = BEAM["b"] / 2
    welds = [
        _weld("flange_top_outer", ["end_plate", "beam_tf"], A_F, [0, t, top], [half_bf, t, top], [Z, Y]),
        _weld("flange_top_inner", ["end_plate", "beam_tf"], A_F, [tw2, t, inner_top], [half_bf, t, inner_top],
              [[0, 0, -1], Y]),
        _weld("flange_bot_outer", ["end_plate", "beam_bf"], A_F, [0, t, bot], [half_bf, t, bot], [[0, 0, -1], Y]),
        _weld("flange_bot_inner", ["end_plate", "beam_bf"], A_F, [tw2, t, inner_bot], [half_bf, t, inner_bot], [Z, Y]),
        _weld("web", ["end_plate", "beam_web"], A_W, [tw2, t, inner_bot], [tw2, t, inner_top], [X, Y]),
        # root fillets stop two elements short of the loaded and fixed member ends: a tie into a node that is
        # fixed or linked to the load point carries force that ccx leaves out of RF, and the balance breaks
        _weld("beam_root_bot", ["beam_bf", "beam_web"], throat(BEAM["r"]), [tw2, t, inner_bot],
              [tw2, y_end - 2 * size, inner_bot], [X, Z], "S355", size),
        _weld("beam_root_top", ["beam_tf", "beam_web"], throat(BEAM["r"]), [tw2, t, inner_top],
              [tw2, y_end - 2 * size, inner_top], [X, [0, 0, -1]], "S355", size),
        _weld("col_root_front", ["col_flange", "col_web"], throat(col["r"]), [ctw2, -ctf, c_lo + 2 * size],
              [ctw2, -ctf, c_hi - 2 * size], [X, [0, -1, 0]], "S355", size),
        _weld("col_root_back", ["col_back", "col_web"], throat(col["r"]), [ctw2, y_back, c_lo + 2 * size],
              [ctw2, y_back, c_hi - 2 * size], [X, Y], "S355", size),
    ]
    if stiffeners:
        # full-depth column stiffeners in line with the beam flanges, thickness = beam flange, welded with a = A_W
        for name, zc in (("stiff_top", z_tf), ("stiff_bot", z_bf)):
            parts.append(_plate(name, tf, [[ctw2, y_back], [col["b"] / 2, y_back], [col["b"] / 2, -ctf], [ctw2, -ctf]],
                                [0, 0, zc], X, Z))
            for side, (zf, lz) in (("a", (zc, [0, 0, -1])), ("b", (zc + tf, Z))):
                welds += [_weld(f"{name}_{side}_front", ["col_flange", name], A_W, [ctw2, -ctf, zf], [col["b"] / 2, -ctf, zf],
                                [lz, [0, -1, 0]]),
                          _weld(f"{name}_{side}_web", ["col_web", name], A_W, [ctw2, y_back, zf], [ctw2, -ctf, zf], [lz, X])]

    bt = BOLTS[d]
    bolt_type = {"diameter": d, "hole_diameter": bt[3], "tensile_area": bt[0], "head_diameter": bt[1],
                 "washer_inner": bt[2][0], "washer_outer": bt[2][1], "washer_thickness": bt[2][2],
                 "fub": FUB, "fyb": FYB, "elongation": 0.12, "E": 210000}
    if footprint:
        bolt_type["footprint_diameter"] = footprint
    bolts = [{"id": f"R{k}", "type": f"M{d}", "parts": ["end_plate", "col_flange"], "position": [x_bolt, t, h]}
             for k, h in enumerate(ref["row_heights"], start=1)]
    ft_rd = 0.9 * FUB * bt[0] / GAMMA_M2
    fv_rd = 0.6 * FUB * bt[0] / GAMMA_M2

    big = 1e5
    column_parts = ["col_flange", "col_web", "col_back"] + (["stiff_top", "stiff_bot"] if stiffeners else [])
    all_parts = [p["id"] for p in parts]
    real_welds = [w["id"] for w in welds if w["material"] == "weld"]
    m_half = ref["M_cbfem"] * 1e6 / 2  # N mm per half model; the multiplier is then M / M_cbfem
    return {
        "name": f"ep_{combo}",
        "description": f"Торцевая пластина, комбинация {combo}: t = {t:g}, M{d}, w = {ref['w']:g}, b_p = {ref['b_p']:g}",
        "assumptions": ASSUMPTIONS,
        "benchmark": {"source": SOURCE, "reference": ref, "symmetry_factor": 2,
                      "unit_load_note": "сочетание = M_cbfem/2 на половину узла, поэтому множитель = M/M_cbfem"},
        "materials": {
            "S355": {"E": 210000, "nu": 0.3, "fy": 355, "fu": FU, "hardening": 210},
            "weld": {"E": 210000, "nu": 0.3, "fy": SIGMA_W_RD, "hardening": 210},
        },
        "bolt_types": {f"M{d}": bolt_type},
        "parts": parts,
        # the shell solver joins the plates of each section at their mid-surfaces and leaves out the root fillets;
        # the solid model ignores members and joins the plates by the root fillets
        "members": [{"id": "beam", "parts": ["beam_bf", "beam_tf", "beam_web"], "section_height": hb},
                    {"id": "column", "parts": ["col_flange", "col_web", "col_back"], "section_height": col["h"]}],
        "welds": welds,
        "bolts": bolts,
        "contacts": [{"id": "plate_column", "slave": {"part": "end_plate", "side": "bottom"},
                      "master": {"part": "col_flange", "side": "top"}}],
        "supports": [
            {"id": "symmetry", "region": {"parts": all_parts, "box": [[0, -big, -big], [0, big, big]]}, "dofs": ["ux"]},
            {"id": "column_bottom", "region": {"parts": column_parts, "box": [[-big, -big, c_lo], [big, big, c_lo]]},
             "dofs": ["ux", "uy", "uz"]},
            {"id": "column_top", "region": {"parts": column_parts, "box": [[-big, -big, c_hi], [big, big, c_hi]]},
             "dofs": ["ux", "uy", "uz"]},
        ],
        "load_points": [{"id": "beam_end", "region": {"parts": ["beam_bf", "beam_tf", "beam_web"],
                                                      "box": [[-big, y_end, -big], [big, y_end, big]]},
                         "point": [0, y_end, (hb - tf) / 2]}],
        "combinations": [{"id": "M", "loads": [{"at": "beam_end", "M": [-m_half, 0, 0]}]}],
        "limits": {"plate_plastic_strain": 0.05,
                   "weld_equivalent_stress": {w: SIGMA_W_RD for w in real_welds},
                   "weld_normal_stress": {w: SIGMA_PERP_RD for w in real_welds},
                   "weld_plastic_strain": 0.05,
                   "bolt_tension": ft_rd, "bolt_shear": fv_rd, "bolt_interaction": [1.0, 1 / 1.4]},
        "analysis": {"mode": mode, "combination": "M", "max_multiplier": max_multiplier, "increments": increments,
                     "threads": 4, "weld_model": "throat",
                     "mesh": {"size": size, "weld_size": weld_size, "bolt_size": bolt_size, "plate_layers": 2,
                              "weld_divisions": 2, "weld_segment": weld_segment}},
    }


GROUPS = {0: [3, 19, 124], 1: [182, 195, 175], 2: [164, 42, 178, 186], 5: [94, 298, 147]}


def main():
    for combo in sorted({c for g in GROUPS.values() for c in g}):
        case = end_plate(combo)
        path = HERE / f"{case['name']}.json"
        path.write_text(json.dumps(case, ensure_ascii=False, indent=1), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
