"""Speed measures, one variant per run, against the core's reference runs.

Usage (from the repository root):
  .venv/Scripts/python.exe prototypes/speed/run.py --list
  .venv/Scripts/python.exe prototypes/speed/run.py NAME [NAME ...] [--force]
  .venv/Scripts/python.exe prototypes/speed/run.py --assemble-only NAME ...   (mesh size and assembly time, no ccx)
Each run writes runs/proto_speed/NAME/{model.inp, model.log (ccx stdout with timestamps), run.json}; model.dat and
model.frd are deleted after parsing. Runs are sequential: one ccx process at a time.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import importlib.util

import harness
import metrics
from cases import end_plate  # examples/end_plate (harness puts it on sys.path)

_spec = importlib.util.spec_from_file_location("lap_cases", harness.REPO / "examples" / "lap_joint" / "cases.py")
_lap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lap)
lap_joint = _lap.lap_joint

OUT = harness.REPO / "runs" / "proto_speed"

# end_plate() keyword defaults of the core: size 40, plate_size 12, weld_size 6, bolt_size 5, increments 26, max 1.3
S12 = {"increments": 12, "max_multiplier": 1.2}  # examples/end_plate/sensitivity.py STEPS; reference "ep_164_s12"
# IDEA default density (cbfem-theory.md): 8 elements over a member section height (600 mm -> 75, capped at 50),
# 16 over the end plate height (h = 600 -> 37.5 mm); elements 10..50 mm
IDEA_LIKE = {"size": 50.0, "plate_size": 37.5}
CAP = 12.0  # tie reach cap (harness.tie_reach_cap): plate_size > 12 fails in the core without it; base deck unchanged

V = {}


def ep(name, combo=164, kw=None, mesh=None, patches=(), threads=4, timeout=480.0, early_stop=False, note="",
       tie_cap=CAP, legacy_washer=True, ref=None, part_mesh=None, contact=None, env=None):
    V[name] = {"env": env or {}, "case": f"ep_{combo}", "combo": combo, "kw": kw or {}, "mesh": mesh or {}, "patches": list(patches),
               "part_mesh": part_mesh or {}, "contact": contact or {},
               "threads": threads, "timeout": timeout, "early_stop": early_stop, "note": note, "tie_cap": tie_cap,
               "legacy_washer": legacy_washer, "ref": ref or f"ep_{combo}"}


def lap(name, kw=None, mesh=None, patches=(), threads=4, timeout=480.0, early_stop=False, note="",
        tie_cap=None, legacy_washer=True, ref="lap_L200", part_mesh=None, contact=None, env=None):
    V[name] = {"env": env or {}, "case": "lap_L200", "kw": kw or {}, "mesh": mesh or {}, "patches": list(patches),
               "part_mesh": part_mesh or {}, "contact": contact or {},
               "threads": threads, "timeout": timeout, "early_stop": early_stop, "note": note, "tie_cap": tie_cap,
               "legacy_washer": legacy_washer, "ref": ref}


# probes on the reference mesh: a few iterations only (killed by timeout), for per-iteration cost
for n in (1, 2, 4, 6):
    ep(f"probe_t{n}", threads=n, timeout=150.0, note=f"базовая сетка, {n} потоков, первые итерации")
ep("probe_t4_peeq", patches=[("plate_output", {"what": "PEEQ"})], timeout=150.0,
   note="базовая сетка, вывод пластин только PEEQ")
ep("probe_t4_iter", patches=[("solver", {"solver": "ITERATIVE CHOLESKY"})], timeout=240.0,
   note="базовая сетка, итерационный решатель (Cholesky)")
ep("probe_t4_scal", patches=[("solver", {"solver": "ITERATIVE SCALING"})], timeout=240.0,
   note="базовая сетка, итерационный решатель (scaling)")
ep("cap_base", timeout=150.0, note="базовая сетка с ограничением охвата привязки шва (проверка: колода та же)")

# mesh density, one parameter at a time. 12 increments to 1.2 against the same deck run that way (ep_164_s12),
# 6 threads and early stop: neither changes the result (the limit and the rows at m = 1 come from increments
# before the stop; threads only reorder floating-point sums), both keep each run under the 8-minute cap
SW = {"threads": 6, "early_stop": True, "ref": "ep_164_s12"}
UNBUF = {"GFORTRAN_UNBUFFERED_ALL": "1"}  # gfortran runtime: the .dat of an increment is on disk when it ends
ep("m_base_s12", kw=S12, **SW, note="базовая сетка, 12 шагов, 6 потоков, ранняя остановка (контроль: равен опоре)")
ep("m_colf40", kw=S12, part_mesh={"col_flange": 40.0}, **SW,
   note="полка колонны 40 мм вместо 12 (сгущение у болтов остаётся)")
ep("m_colf24", kw=S12, part_mesh={"col_flange": 24.0}, **SW, note="полка колонны 24 мм вместо 12")
ep("m_ep20", kw=S12, part_mesh={"end_plate": 20.0}, **SW, note="торцевая пластина 20 мм вместо 12")
ep("m_plate20", kw={**S12, "plate_size": 20.0}, **SW, note="пластина и полка колонны 20 мм вместо 12")
ep("m_plate37", kw={**S12, "plate_size": 37.5}, **SW,
   note="пластина и полка колонны 37.5 мм (16 на высоту сечения, как IDEA)")
ep("m_bolt10", kw={**S12, "bolt_size": 10.0}, **SW, note="зона болта 10 мм вместо 5")
ep("m_weld10", kw={**S12, "weld_size": 10.0}, **SW, note="шов и зона шва 10 мм вместо 6")
ep("m_wdiv1", kw=S12, mesh={"weld_divisions": 1}, **SW, note="сечение шва 1x1 элемент вместо 2x2")
ep("m_layers1", kw=S12, mesh={"plate_layers": 1}, **SW,
   note="один слой C3D20R по толщине пластины и полки колонны вместо двух")
ep("m_size60", kw={**S12, "size": 60.0}, **SW, note="стержни 60 мм вместо 40")
ep("m_idea", kw={**S12, **IDEA_LIKE}, **SW, note="густота IDEA: стержни 50, пластины 37.5, шов 6, болт 5")
ep("m_short", kw={**S12, "beam_stub": 300.0, "column_extra": 200.0}, **SW,
   note="балка 300 мм вместо 600, колонна +200 вместо +400")
# second round on the IDEA-density mesh (m_idea), one change at a time; reference stays ep_164_s12
I = {**S12, **IDEA_LIKE}
ep("i_early", kw=I, **SW, note="m_idea с рабочей ранней остановкой (в m_idea монитор не срабатывал)")
ep("i_early_unbuf", kw=I, env=UNBUF, **SW, note="m_idea, ранняя остановка, вывод ccx без буфера (GFORTRAN_UNBUFFERED_ALL)")
ep("i_late", kw=I, threads=6, ref="ep_164_s12", note="m_idea без ранней остановки (12 шагов до 1.2 целиком)")
ep("i_t4", kw=I, threads=4, early_stop=True, env=UNBUF, ref="ep_164_s12", note="m_idea, 4 потока вместо 6")
ep("i_inc6", kw={**I, "increments": 6}, env=UNBUF, **SW, note="m_idea, 6 шагов до 1.2 вместо 12")
ep("i_auto", kw=I, patches=[("static", {"initial": 1 / 12, "maximum": 0.25})], env=UNBUF, **SW,
   note="m_idea, автошаг ccx: начальный 0.1, max 0.3 по множителю (вместо ровных 0.1)")
ep("i_peeq", kw=I, patches=[("plate_output", {"what": "PEEQ"})], env=UNBUF, **SW, note="m_idea, вывод пластин только PEEQ (без S)")
ep("i_weld10", kw={**I, "weld_size": 10.0}, env=UNBUF, **SW, note="m_idea + шов 10 мм")
ep("i_bolt10", kw={**I, "bolt_size": 10.0}, env=UNBUF, **SW, note="m_idea + зона болта 10 мм")
ep("i_layers1", kw=I, mesh={"plate_layers": 1}, env=UNBUF, **SW, note="m_idea + один слой по толщине пластины и полки")
ep("i_short", kw={**I, "beam_stub": 300.0, "column_extra": 200.0}, env=UNBUF, **SW, note="m_idea + балка 300, колонна +200")
ep("i_pen50", kw=I, contact={"penalty": 210000.0 / 50}, env=UNBUF, **SW, note="m_idea, жёсткость контакта E/50 вместо E/20")
ep("i_smooth", kw=I, patches=[("contact_smoothing", {"eps": 3e-6})], env=UNBUF, **SW,
   note="m_idea, сглаживание контактных зазоров в 10 раз сильнее (растяжение открытого зазора до 0.01 МПа)")
ep("i_iter", kw=I, patches=[("solver", {"solver": "ITERATIVE CHOLESKY"})], env=UNBUF, **SW,
   note="m_idea, итерационный решатель ccx (Cholesky)")
lap("lap_ref_t4", note="L200, параметры ядра по умолчанию (замер времени)")
ep("c3_base", combo=3, timeout=150.0, note="случай 3, базовая сетка (только проверка колоды)")


def build(v: dict) -> dict:
    if v["case"].startswith("ep_"):
        case = end_plate(v["combo"], **v["kw"])
    else:
        case = lap_joint(0, 200, **v["kw"])
    case["analysis"]["mesh"].update(v["mesh"])
    for p in case["parts"]:
        if p["id"] in v["part_mesh"]:
            p["mesh_size"] = v["part_mesh"][p["id"]]
    for c in case["contacts"]:
        c.update(v["contact"])
    case["analysis"]["threads"] = v["threads"]
    return case

def busy() -> list[str]:
    """Other ccx processes would distort the timing (another executor may run its own)."""
    import subprocess
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq ccx.exe", "/FO", "CSV", "/NH"], capture_output=True,
                         text=True).stdout
    return [ln for ln in out.splitlines() if "ccx" in ln.lower()]


def run(name: str, force: bool, assemble_only: bool) -> dict | None:
    v = V[name]
    out = OUT / name
    rj = out / ("assemble.json" if assemble_only else "run.json")
    if rj.exists() and not force:
        return json.loads(rj.read_text(encoding="utf-8"))
    case = build(v)
    if assemble_only:
        from steeljoint.joint import parse_joint
        import steeljoint.assemble as asm
        t0 = time.perf_counter()
        try:
            joint = parse_joint(case)
            with harness.tie_reach_cap(v["tie_cap"], joint.analysis.mesh.size), harness.washer_rule(v["legacy_washer"]):
                fe = asm.assemble(joint, out)
        except ValueError as e:
            doc = {"name": name, "note": v["note"], "error": str(e), "mesh": {"nodes": None}, "assemble_s": None}
            harness.save(doc, rj)
            return doc
        doc = {"name": name, "note": v["note"], "mesh": fe.stats, "assemble_s": round(time.perf_counter() - t0, 2),
               "inp_bytes": fe.inp_path.stat().st_size}
        harness.save(doc, rj)
        return doc
    others = busy()
    doc = harness.analyze_timed(case, out, patches=[tuple(p) for p in v["patches"]], threads=v["threads"],
                                timeout=v["timeout"], early_stop=v["early_stop"], tie_cap=v["tie_cap"],
                                legacy_washer=v["legacy_washer"], extra_env=v.get("env"))
    doc.update({"name": name, "case": v["case"], "note": v["note"], "variant": v, "other_ccx_at_start": others,
                "other_ccx_at_end": busy()})
    s = metrics.summarize(doc)
    doc["summary"] = s
    doc["reference"] = v["ref"]
    doc["deviation"] = metrics.deviation(s, metrics.reference(v["ref"]))
    harness.save(doc, rj)
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.list:
        for k, v in V.items():
            print(f"{k:16s} {v['case']:9s} {v['note']}")
        return
    for name in args.names:
        doc = run(name, args.force, args.assemble_only)
        if args.assemble_only:
            print(f"{name}: nodes {doc['mesh']['nodes']}, assemble {doc['assemble_s']} s {doc.get('error', '')}")
            continue
        s, d, t = doc["summary"], doc["deviation"], doc["timings"]
        ph = doc["ccx"]["phases"]
        print(f"{name}: total {t['total']} s (assemble {t['assemble']}, ccx {t['ccx']}, parse {t['parse_dat']}, "
              f"extract {t['extract']}), nodes {s['nodes']}, it {ph['iterations']}, setup {ph['before_first_iteration_s']} s, per it {ph['iteration_s']} s, "
              f"stopped {doc['ccx']['stopped']}, mult {s['multiplier']}, gov {s['governing']}, "
              f"dev {d['multiplier_pct']}, rows {[round(r, 1) if r is not None else None for r in d['rows_pct']]}",
              flush=True)


if __name__ == "__main__":
    main()
