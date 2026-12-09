"""Item 5: back-to-back T-stub on two M16 bolts, shells vs the solid core at the same in-plan mesh.

Two flanges 160 x 60 x 12 (S355, E/1000 hardening) lie on each other, bolts at x = 30 and 130 (y = 30). The webs
are 8 mm strips across the width at x = 76..84: the lower one held (ux, uy, uz), the upper one pulled +z through a
rigid link. Frictionless contact between the flanges, so prying shows up as contact force: Q = sum of bolt
tensions - F. Limits: plate plastic strain 5 %, bolt tension F_t,Rd = 0.9 fub As / 1.25 = 90432 N.

Solid: the joint document goes through the core (steeljoint.analyze, C3D20R, 2 layers per plate, gap contact).
Shell: the same plates meshed by the same gmsh routine, S8R/S6 COMPOSITE 2 layers on the mid-surfaces, bolts and
contact gaps as in bolted_shell.py. The support and load strips act on the mid-surface nodes in the shell model and
on the bottom / top face nodes in the solid model.

Run: .venv/Scripts/python.exe prototypes/ccx_shell/tstub_bolted.py [--skip-solid]
"""
import argparse
import json
import re
import sys

import numpy as np

from common import REPO, RUNS, Elements, Nodes, material, nset, parse_dat, run_deck, save

sys.path.insert(0, str(REPO / "examples" / "bolted"))
from bolted_shell import bolt_model, contact_gaps, mesh_plates  # noqa: E402
from joints import _box, _doc, _plate  # noqa: E402
import steeljoint.pipeline as pipeline  # noqa: E402
from steeljoint.assemble import _rigid_link  # noqa: E402
from steeljoint.checks import attach_checks, crossings  # noqa: E402
from steeljoint.joint import parse_joint  # noqa: E402
from steeljoint.solver import run_ccx  # noqa: E402

UNIT = 100000.0  # N per load multiplier
FT_RD = 0.9 * 800 * 157 / 1.25
T = 12.0


def tstub_doc(max_multiplier=1.2, increments=24):
    parts = [_plate("F1", 0, 160, 0, 60, 0, T), _plate("F2", 0, 160, 0, 60, T, T)]
    bolts = [{"id": f"B{k}", "type": "M16", "parts": ["F1", "F2"], "position": [x, 30, 0], "preload": None}
             for k, x in ((1, 30.0), (2, 130.0))]
    contacts = [{"id": "FF", "slave": {"part": "F2", "side": "bottom"}, "master": {"part": "F1", "side": "top"}}]
    supports = [{"id": "web1", "region": _box("F1", [76, 0, 0], [84, 60, 0]), "dofs": ["ux", "uy", "uz"]}]
    load_points = [{"id": "web2", "region": _box("F2", [76, 0, 2 * T], [84, 60, 2 * T]), "point": [80, 30, 2 * T]}]
    doc = _doc("tstub", parts, bolts, contacts, supports, load_points, [{"at": "web2", "F": [0, 0, UNIT]}],
               mode="limit", increments=increments, limits={"bolt_tension": FT_RD})
    doc["analysis"]["max_multiplier"] = max_multiplier
    return doc


def build(joint):
    nodes, els = Nodes(), Elements()
    plates = mesh_plates(joint, nodes, els)
    n_shell = len(nodes.xyz) - 1
    cards, eqs, sets, metas = [], ["*EQUATION"], [], []
    for k, bolt in enumerate(joint.bolts, start=1):
        c, e, s, m = bolt_model(bolt, k, joint, plates, nodes, els)
        cards += c
        eqs += e
        sets += s
        metas.append(m)
    gap_cards, gap_eqs, qs = contact_gaps(els, nodes, nodes.coords(), plates["F2"], plates["F1"], -1e-9)
    ref, rot = nodes.add([80, 30, 2 * T], merge=False), nodes.add([80, 30, 2 * T], merge=False)
    xyz = nodes.coords()

    def strip(pid):
        ids = plates[pid]["nodes"]
        return ids[(xyz[ids][:, 0] > 76 - 1e-6) & (xyz[ids][:, 0] < 84 + 1e-6)]

    s355 = joint.materials["S355"]
    lines = nodes.cards() + els.cards() + material("S355", s355.E, s355.nu, s355.fy, s355.hardening)
    for pl in plates.values():
        lines += [f"*SHELL SECTION, ELSET={pl['elset']}, COMPOSITE"] + [f"{T / 2:.9g}, , S355"] * 2
    lines += cards + gap_cards
    for name, ids in sets:
        lines += nset(name, ids)
    lines += nset("CQ", qs) + nset("SUP", strip("F1")) + nset("LOAD", strip("F2"))
    lines += eqs + gap_eqs[1:] + _rigid_link(xyz, strip("F2"), ref, rot)
    lines += ["*BOUNDARY", "SUP, 1, 3"] + [f"{m['T']}, 1, 1" for m in metas]
    out = []
    for name, _ in sets:
        out += [f"*NODE PRINT, NSET={name}", "RF"]
    out += ["*NODE PRINT, NSET=CQ", "RF", "*NODE PRINT, NSET=SUP", "RF", f"*NODE PRINT, NSET=REFN", "U",
            "*EL PRINT, ELSET=PF1", "PEEQ", "*EL PRINT, ELSET=PF2", "PEEQ"]
    lines += nset("REFN", [ref])
    an = joint.analysis
    dt = 1.0 / an.increments
    lines += ["*STEP, INC=100000", "*CONTROLS, PARAMETERS=TIME INCREMENTATION", "12, 24, 9, 40, 10, 4, 12, 10",
              "*STATIC", f"{dt:.6g}, 1., {dt * 1e-4:.6g}, {dt:.6g}", "*CLOAD", f"{ref}, 3, {UNIT * an.max_multiplier:.9g}"]
    lines += out + ["*END STEP"]
    return lines, metas, n_shell, len(qs), len(xyz) - 1


def shell_states(dat, metas, joint):
    out = []
    for t, d in parse_dat(dat).items():
        if ("forces", f"{metas[0]['tag']}M") not in d:
            continue
        bolts = []
        for m in metas:
            tension = float(d[("forces", f"{m['tag']}M")][0][1:4] @ m["axis"])
            bolts.append({"id": m["id"], "position": None, "tension": tension, "shear": 0.0,
                          "limits": {"tension": FT_RD, "shear": None, "interaction": None},
                          "utilization": {"tension": None, "shear": None, "interaction": None}})
        plates = [{"id": pid, "max_plastic_strain": {"value": float(np.nanmax(d[("equivalent plastic strain", f"P{pid}")][:, 2])),
                                                      "location": None}} for pid in ("F1", "F2")]
        mult = t * joint.analysis.max_multiplier
        st = {"time": t, "multiplier": mult, "plates": plates, "welds": [], "bolts": bolts,
              "contact_normal": float(d[("forces", "CQ")][:, 3].sum()),
              "support_fz": float(d[("forces", "SUP")][:, 3].sum()),
              "uz": float(d[("displacements", "REFN")][0][3])}
        attach_checks(st, joint)
        out.append(st)
    return out


def summarize(states, unit):
    cross = crossings(states)
    hits = {k: m for k, m in cross.items() if m is not None}
    first = min(hits, key=hits.get) if hits else None
    return {"first_limit": first, "first_limit_kN": hits[first] * unit / 1000 if first else None,
            "by_criterion_kN": {k: (m * unit / 1000 if m is not None else None) for k, m in cross.items()}}


def equations(log):
    m = re.search(r"number of equations\s+(\d+)", log.read_text(errors="replace")) if log.exists() else None
    return int(m.group(1)) if m else None


def run_solid(doc):
    out = RUNS / "tstub" / "solid"
    pipeline.run_ccx = lambda inp, threads=4: run_ccx(inp, threads=4, timeout=300)
    res = pipeline.analyze(doc, out)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    lim = res.get("limit", {})
    first = lim.get("governing")
    return {"status": res["status"], "first_limit_kN": lim.get("multiplier") and lim["multiplier"] * UNIT / 1000,
            "governing": first, "by_criterion_kN": {k: (v * UNIT / 1000 if v is not None else None)
                                                    for k, v in lim.get("by_criterion", {}).items()},
            "nodes": res["solver"]["mesh"]["nodes"], "seconds": res["solver"]["seconds"],
            "equations": equations(out / "model.log"),
            "history": [{"F_kN": h["multiplier"] * UNIT / 1000, "bolts_N": [round(b["tension"], 1) for b in h["bolts"]],
                         "contact_N": [round(c["normal_force"], 1) for c in h["contacts"]]} for h in res["history"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-solid", action="store_true")
    args = ap.parse_args()
    doc = tstub_doc()
    joint = parse_joint(doc)
    lines, metas, n_shell, n_gaps, n_deck = build(joint)
    r = run_deck("tstub", "tstub_shell", lines)
    states = shell_states(r.dat, metas, joint)
    res = {"shell": {"finished": r.finished, "message": r.message, "seconds": round(r.seconds, 1), "timed_out": r.timed_out,
                     "shell_nodes": n_shell, "deck_nodes": n_deck, "contact_gaps": n_gaps,
                     "equations": equations(r.inp.with_suffix(".log")), "log": r.log_tail[-400:],
                     **summarize(states, UNIT),
                     "history": [{"F_kN": st["multiplier"] * UNIT / 1000, "uz_mm": round(st["uz"], 4),
                                  "bolts_N": [round(b["tension"], 1) for b in st["bolts"]],
                                  "contact_N": round(st["contact_normal"], 1), "support_N": round(st["support_fz"], 1),
                                  "peeq": [round(p["max_plastic_strain"]["value"], 5) for p in st["plates"]]}
                                 for st in states]}}
    if not args.skip_solid:
        res["solid"] = run_solid(doc)
    save(RUNS / "tstub" / "summary.json", res)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "history"} for k, v in res.items()},
                     ensure_ascii=False, indent=1, default=float))
    for k, v in res.items():
        print(k)
        for h in v["history"]:
            print("  ", h)


if __name__ == "__main__":
    main()
