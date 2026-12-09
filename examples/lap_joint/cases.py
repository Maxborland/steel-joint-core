"""Benchmark 1, fillet welds in a lap joint: joint descriptions for the core, one JSON per case.

Source of the published resistances: https://www.ideastatica.com/support-center/verification-examples/fillet-weld-in-lap-joint
(tables 4.1.1-4.1.3, transcribed in references/data/weld_lap_joint.json and read from there). The specimen geometry is not given in
numbers on that page, so the dimensions below are our assumptions and are listed in every case file.

Model: one half of a symmetric double-lap joint. The main plate (t = 20, half its thickness modelled,
symmetry plane z = 0) is pulled in +x; one cover plate (t = 20) lies on it and is clamped at its far end.
The transverse weld runs across the cover end, the two parallel welds along the cover edges. The half
model carries one of the two transverse lines and two of the four parallel lines, so the joint resistance
is 2 x the resistance of the model. The symmetry plane does not cross any weld, so every support reaction
is a clean SPC reaction.

Run: .venv/Scripts/python.exe examples/lap_joint/cases.py   (rewrites examples/lap_joint/*.json)
"""
import json
from pathlib import Path

SOURCE = "https://www.ideastatica.com/support-center/verification-examples/fillet-weld-in-lap-joint"
HERE = Path(__file__).resolve().parent

T_PLATE = 20.0
THROAT = 3.0
LEG = THROAT * 2 ** 0.5
FU, BETA_W, GAMMA_M2 = 360.0, 0.8, 1.25
SIGMA_W_RD = FU / (BETA_W * GAMMA_M2)  # 360 MPa
SIGMA_PERP_RD = 0.9 * FU / GAMMA_M2  # 259.2 MPa
SYMMETRY_FACTOR = 2
WELD_STRAIN_LIMIT = 0.05  # the CBFEM plate limit strain, applied to the weld solid as well (our assumption)



def _published() -> dict[tuple[float, float], tuple[int, int]]:
    """F_Rd in kN, (component method, CBFEM), keyed by (transverse, parallel) weld length."""
    ref = json.loads((HERE.parents[1] / "references/data/weld_lap_joint.json").read_text(encoding="utf-8"))
    table = {(0, r["L"]): r for r in ref["table_4_1_1_parallel"]}
    table |= {(r["L"], 0): r for r in ref["table_4_1_2_transverse"]}
    table |= {(r["Lt"], r["Lp"]): r for r in ref["table_4_1_3_grouped"]}
    return {k: (r["CM"], r["CBFEM"]) for k, r in table.items()}


PUBLISHED = _published()

COVER_WIDTH_PARALLEL = 200.0  # cover width when there is no transverse weld
MAIN_MARGIN = 100.0  # main plate extends this far beyond each cover edge
OVERLAP_TRANSVERSE_ONLY = 50.0
COVER_FREE = 150.0  # cover length beyond the main plate end, clamped at its far end
MAIN_FREE = 200.0  # main plate length beyond the overlap, loaded at its far end

# Shell-solver verification (verify_shell.py): dimensions of lap_joint per table and the weld hardening for all rows.
# Transverse welds run across the whole cover end (cover width = Lt). Where there are parallel welds, they run along
# the cover edges 500 mm apart, as in the published model: with cover width = Lt the 20 mm cover of T100L400..L600
# yields before the welds (sensitivity_shell.py grouped), while the page says the weld strain limit governs.
SCHEME_SHELL = {"4.1.1": {"cover_width": 500.0}, "4.1.2": {}, "4.1.3": {"cover_width": 500.0}}
# Linear hardening of the weld material, MPa, the one parameter calibrated on table 4.1.2 (the weld law of IDEA is not
# published, references/cbfem-theory.md). sensitivity_shell.py hardening: series total over IDEA +0.97 % at 0 MPa,
# +1.10 % at 10, +1.24 % at 21, +1.50 % at 42, +3.60 % at 210 (the earlier default); every row within +-2 % up to
# 21 MPa, and 0 MPa leaves no equilibrium past the weld collapse, so the 5 % strain falls on a plateau.
# 10 MPa keeps a positive tangent with the largest margin to +2 %. The CalculiX examples keep weld_hardening=210.
WELD_HARDENING_SHELL = 10.0

def assumptions(*, thickness, throat, cover_width, overlap, cover_free, main_margin, main_free, contact,
                weld_hardening) -> list[str]:
    """What the model assumes, written from the values this joint description actually uses."""
    return [
        "Геометрия образца на странице IDEA дана только рисунком; размеры ниже выбраны нами.",
        "Модель: половина симметричного двухстороннего нахлёста (плоскость симметрии z = 0 посередине основной "
        "пластины); сопротивление узла = 2 x сопротивление модели.",
        f"Основная пластина t = {thickness:g} мм (в модели половина толщины), накладка t = {thickness:g} мм, S235. "
        f"Катет шва по расчётному сечению a = {throat:g} мм.",
        f"Ширина накладки (расстояние между продольными швами) {cover_width:g} мм, нахлёст {overlap:g} мм.",
        f"Основная пластина шире накладки на {main_margin:g} мм с каждой стороны, чтобы пластины не текли раньше швов.",
        f"Накладка выступает за торец основной пластины на {cover_free:g} мм и защемлена по торцу; "
        f"основная пластина нагружена через жёсткий торец в {main_free:g} мм за нахлёстом.",
        "Контакт без трения между нижней гранью накладки и верхней гранью основной пластины." if contact else
        "Контакта между накладкой и основной пластиной в модели нет.",
        f"Материал шва: упругопластический, предел текучести = sigma_w,Rd = fu/(beta_w*gamma_M2) = {SIGMA_W_RD:g} МПа, "
        f"упрочнение {weld_hardening:g} МПа.",
        "Предельные состояния перечислены в поле limits. Предел пластической деформации шва 5 % принят как у пластин "
        "в CBFEM: на странице эталона F_Rd получено в режиме Stop at limit strain, отдельного предела для шва "
        "открытая теория не называет.",
    ]


def lap_joint(transverse: float, parallel: float, *, weld_model="throat", size=20.0, weld_size=4.0,
              weld_segment=10.0, cover_width=None, overlap=None, cover_free=COVER_FREE, main_margin=MAIN_MARGIN,
              main_free=MAIN_FREE, clamp_dofs=("ux", "uy", "uz"), weld_hardening=210.0,
              max_multiplier=1.4, increments=28, contact=True, throat=THROAT, thickness=T_PLATE,
              unit_load_kN=None, main_overhang=0.0) -> dict:
    """Half model; transverse/parallel are the weld lengths of one line in mm (0 = no such weld).
    cover_width: distance between the parallel welds (the cover width); a transverse weld shorter than it is
    centred on the cover end. throat, thickness: weld throat and plate thickness, the published tables use 3 and
    20 mm. unit_load_kN: joint force of the combination for cases outside the published tables. main_overhang: how
    far the main plate runs past the start of the parallel welds, towards the clamped end of the cover."""
    if not (transverse or parallel):
        raise ValueError("нужен хотя бы один шов")
    wc = cover_width or (transverse if transverse else COVER_WIDTH_PARALLEL)
    if transverse > wc:
        raise ValueError(f"поперечный шов {transverse:g} мм длиннее торца накладки {wc:g} мм")
    lo = overlap or (parallel if parallel else OVERLAP_TRANSVERSE_ONLY)
    half_c, half_m = wc / 2, wc / 2 + main_margin
    zm = thickness / 2  # top of the half main plate
    x_end = lo + main_free
    welds = []
    if transverse:
        welds.append({"id": "transverse", "type": "fillet", "parts": ["main", "cover"], "throat": throat,
                      "start": [lo, -transverse / 2, zm], "end": [lo, transverse / 2, zm],
                      "legs": [[1, 0, 0], [0, 0, 1]], "material": "weld"})
    if parallel:
        for k, side in ((1, 1.0), (2, -1.0)):
            welds.append({"id": f"parallel_{k}", "type": "fillet", "parts": ["main", "cover"], "throat": throat,
                          "start": [0, side * half_c, zm], "end": [parallel, side * half_c, zm],
                          "legs": [[0, side, 0], [0, 0, 1]], "material": "weld"})
    published = (throat, thickness) == (THROAT, T_PLATE)
    cm, cbfem = PUBLISHED.get((transverse, parallel), (None, None)) if published else (None, None)
    load = (unit_load_kN or cm or 100) * 1000 / SYMMETRY_FACTOR
    big = 1e4
    name = (f"T{transverse:g}" if transverse else "") + (f"L{parallel:g}" if parallel else "")
    return {
        "name": f"lap_{name}",
        "description": f"Нахлёст с угловыми швами a = {throat:g} мм: поперечный {transverse:g} мм, продольный {parallel:g} мм",
        "assumptions": assumptions(thickness=thickness, throat=throat, cover_width=wc, overlap=lo,
                                   cover_free=cover_free, main_margin=main_margin, main_free=main_free,
                                   contact=contact, weld_hardening=weld_hardening),
        "benchmark": {"source": SOURCE, "case": name, "symmetry_factor": SYMMETRY_FACTOR,
                      "published_kN": {"CM": cm, "CBFEM": cbfem},
                      "unit_load_note": "сочетание = F_Rd(CM)/2 на половину узла, поэтому множитель = F/F_Rd(CM)"},
        "materials": {
            "S235": {"E": 210000, "nu": 0.3, "fy": 235, "hardening": 210},
            "weld": {"E": 210000, "nu": 0.3, "fy": SIGMA_W_RD, "hardening": weld_hardening},
        },
        "parts": [
            {"id": "main", "type": "plate", "material": "S235", "thickness": zm,
             "outline": [[-main_overhang, -half_m], [x_end, -half_m], [x_end, half_m], [-main_overhang, half_m]],
             "origin": [0, 0, 0]},
            {"id": "cover", "type": "plate", "material": "S235", "thickness": thickness,
             "outline": [[-cover_free, -half_c], [lo, -half_c], [lo, half_c], [-cover_free, half_c]],
             "origin": [0, 0, zm]},
        ],
        "welds": welds,
        "bolts": [],
        "contacts": [{"id": "cover_main", "slave": {"part": "cover", "side": "bottom"},
                      "master": {"part": "main", "side": "top"}}] if contact else [],
        "supports": [
            {"id": "symmetry_z_main", "region": {"part": "main", "box": [[-big, -big, 0], [big, big, 0]]}, "dofs": ["uz"]},
            {"id": "clamp_cover", "region": {"part": "cover", "box": [[-cover_free, -big, -big], [-cover_free, big, big]]},
             "dofs": list(clamp_dofs)},
        ],
        "load_points": [{"id": "main_end", "region": {"part": "main", "box": [[x_end, -big, -big], [x_end, big, big]]},
                         "point": [x_end, 0, 0]}],
        "combinations": [{"id": "N", "loads": [{"at": "main_end", "F": [load, 0, 0]}]}],
        "limits": {"plate_plastic_strain": 0.05, "weld_equivalent_stress": SIGMA_W_RD,
                   "weld_normal_stress": SIGMA_PERP_RD, "weld_plastic_strain": WELD_STRAIN_LIMIT},
        "analysis": {"mode": "limit", "combination": "N", "weld_model": weld_model,
                     "max_multiplier": max_multiplier, "increments": increments, "threads": 4,
                     "mesh": {"size": size, "weld_size": weld_size, "plate_layers": 2, "weld_divisions": 2,
                              "weld_segment": weld_segment}},
    }


VERIFICATION = [(100, 0), (200, 0), (400, 0), (0, 100), (0, 200), (0, 400), (0, 600), (100, 100), (200, 200)]


def main():
    for t, p in VERIFICATION:
        case = lap_joint(t, p)
        path = HERE / f"{case['name']}.json"
        path.write_text(json.dumps(case, ensure_ascii=False, indent=1), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
