"""Item 2: two shells meeting at a right angle (tee: flange and web). ccx joins them through a knot.

Both cases are run on S8R COMPOSITE (2 layers) shells and on C3D20R solids (2 layers through each plate) with the
same in-plane density; S235 elastic-perfectly plastic, load control until ccx stops (last converged load = limit).

  beam   T-section cantilever: flange 150 x 12, web 200 x 8 below it, length 300. Clamped at x = 0, tip load -z
         through a rigid end. Global bending: the junction carries the flange-web shear flow.
  lateral same tee, web edge pushed +y: the web root moment must pass the junction into the flange (a hinge
         there would make the model a mechanism); plastic hinge at the web root.
  tstub  flange bending, no bolts: flange 150 x 12 on roller supports (u_z = 0) along lines y = +-60 (solid: on the
         flange underside; shell: on the mid-surface), length 100, web 100 x 8 pulled -z at its free edge.
         The junction is the plastic hinge line of the flange.

Shell ends are loaded and clamped through stiff elastic blocks TIE-d to the shell edge faces (item 1 shows that
rotational shell loads and SPCs fail in plasticity).

Run: .venv/Scripts/python.exe prototypes/ccx_shell/tee_knot.py
"""
import numpy as np

from common import (RUNS, Elements, Nodes, hex_block, hex_grid, material, nset, parse_dat, run_deck, save,
                    shell_edge_faces, shell_grid, von_mises)
from steeljoint.assemble import _rigid_link

E, NU, FY = 210000.0, 0.3, 235.0
BF, TF, TW = 150.0, 12.0, 8.0
CASES = {
    "beam": {"L": 300.0, "hw": 200.0, "dx": 20.0, "nw": 10, "scale": 1.3, "increments": 26},
    "tstub": {"L": 100.0, "hw": 100.0, "dx": 20.0, "nw": 5, "scale": 2.0, "increments": 40},
    "lateral": {"L": 100.0, "hw": 100.0, "dx": 20.0, "nw": 5, "scale": 2.0, "increments": 40},
}
Y_SHELL = np.array([-75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75], float)
Y_SOLID = np.array([-75, -60, -45, -30, -17, -4, 0, 4, 17, 30, 45, 60, 75], float)


def analytic(case: str) -> dict:
    c = CASES[case]
    if case == "beam":
        af, aw = BF * TF, c["hw"] * TW
        pna = (af + aw) / 2 / BF  # from the flange top, inside the flange
        z = pna
        mp = FY * (BF * z * z / 2 + BF * (TF - z) ** 2 / 2 + aw * (TF + c["hw"] / 2 - z))
        return {"Mp_section": mp, "P_from_Mp": mp / c["L"], "note": "plastic moment of the T section, shear ignored"}
    if case == "lateral":
        mw = FY * TW ** 2 / 4 * c["L"]
        return {"web_Mp": mw, "F_hinge_at_flange_face_lever_100": mw / c["hw"],
                "F_hinge_at_flange_axis_lever_106": mw / (c["hw"] + TF / 2),
                "note": "web cantilever, plastic hinge at the web root; flange stays elastic"}
    mpl = FY * TF ** 2 / 4
    out = {"m_pl_per_mm": mpl, "note": "roller supports: one hinge per side at the web, F/2 * m = m_pl * L"}
    for label, m in (("hinge_at_web_face_m56", 60 - TW / 2), ("hinge_at_web_axis_m60", 60.0)):
        out[label] = 2 * mpl * c["L"] / m
    return out


def shell_model(case: str):
    c = CASES[case]
    L, hw = c["L"], c["hw"]
    xs = np.arange(0, L + 1e-9, c["dx"])
    nodes, els = Nodes(), Elements()
    gf = shell_grid(nodes, els, "FL", [0, -BF / 2, 0], [1, 0, 0], [0, 1, 0], xs, Y_SHELL + BF / 2)
    zw = np.linspace(0, hw + TF / 2, c["nw"] + 1)
    gw = shell_grid(nodes, els, "WB", [0, 0, -(hw + TF / 2)], [1, 0, 0], [0, 0, 1], xs, zw)
    shell_nodes = len(nodes.xyz) - 1
    blocks = []
    if case == "beam":
        # clamp blocks at x = 0 and loading blocks at x = L, one per plate edge, each TIE-d to that edge face
        for tag, x0, x1 in (("C", -10.0, 0.0), ("T", L, L + 10.0)):
            fb = hex_grid(nodes, els, f"B{tag}F", [x0, x1], Y_SHELL, [-TF / 2, TF / 2], group=f"{tag}f")
            wb = hex_grid(nodes, els, f"B{tag}W", [x0, x1], [-TW / 2, TW / 2], zw - (hw + TF / 2), group=f"{tag}w")
            blocks.append((tag, x0, x1, fb, wb))
        ref = nodes.add([L, 0, 0], merge=False)
    else:
        ref = nodes.add([L / 2, 0, -(hw + TF / 2)], merge=False)
    rot = nodes.add(nodes.xyz[ref], merge=False)
    xyz = nodes.coords()
    lines = nodes.cards() + els.cards() + material("S235", E, NU, FY) + material("RIGID", 100 * E, 0.0, None)
    lines += ["*SHELL SECTION, ELSET=FL, COMPOSITE"] + [f"{TF / 2:.9g}, , S235"] * 2
    lines += ["*SHELL SECTION, ELSET=WB, COMPOSITE"] + [f"{TW / 2:.9g}, , S235"] * 2
    bc = ["*BOUNDARY"]
    if case == "beam":
        for tag, x0, x1, fb, wb in blocks:
            near_x, far_x = (x1, x0) if tag == "C" else (x0, x1)
            lines += [f"*SOLID SECTION, ELSET=B{tag}F, MATERIAL=RIGID", f"*SOLID SECTION, ELSET=B{tag}W, MATERIAL=RIGID"]
            for part, blk, elset in (("F", fb, "FL"), ("W", wb, "WB")):
                near = [n for n in blk if abs(xyz[n][0] - near_x) < 1e-9]
                faces = shell_edge_faces(els, xyz, elset, lambda p, x=near_x: abs(p[0] - x) < 1e-9)
                nm = f"{tag}{part}"
                lines += nset(f"{nm}N", near) + [f"*SURFACE, NAME={nm}S, TYPE=NODE", f"{nm}N,", f"*SURFACE, NAME={nm}M, TYPE=ELEMENT"]
                lines += [f"{e}, S{f}" for e, f in faces] + [f"*TIE, NAME=T{nm}, POSITION TOLERANCE=1.0", f"{nm}S, {nm}M"]
            far = np.array([n for n in fb + wb if abs(xyz[n][0] - far_x) < 1e-9])
            if tag == "C":
                bc += [f"{n}, 1, 3" for n in far]
            else:
                lines += _rigid_link(xyz, far, ref, rot)
    else:
        # rollers: u_z on the support lines, u_x on their nodes at x = 0, u_y of the loaded web edge
        sup = [n for n in gf.values() if abs(abs(xyz[n][1]) - 60) < 1e-9]
        bc += [f"{n}, 3, 3" for n in sup] + [f"{n}, 1, 1" for n in sup if abs(xyz[n][0]) < 1e-9]
        if case == "lateral":
            bc += [f"{n}, 2, 2" for n in sup]
        edge = np.array([n for n in gw.values() if abs(xyz[n][2] + hw + TF / 2) < 1e-9])
        lines += _rigid_link(xyz, edge, ref, rot)
        bc += [f"{rot}, 1, 1"] + ([f"{ref}, 2, 2"] if case == "tstub" else [])  # rotation about the edge line has no stiffness in a collinear link
    return lines + bc, ref, xyz, els, shell_nodes


def solid_model(case: str):
    c = CASES[case]
    L, hw = c["L"], c["hw"]
    xs = np.arange(0, L + 1e-9, c["dx"])
    nodes, els = Nodes(), Elements()
    hex_grid(nodes, els, "FL", xs, Y_SOLID, [-TF / 2, 0, TF / 2], group="s")
    hex_grid(nodes, els, "WB", xs, [-TW / 2, 0, TW / 2], np.linspace(-(hw + TF / 2), -TF / 2, c["nw"] + 1), group="s")
    ref = nodes.add([L if case == "beam" else L / 2, 0, 0 if case == "beam" else -(hw + TF / 2)], merge=False)
    rot = nodes.add(nodes.xyz[ref], merge=False)
    xyz = nodes.coords()
    allids = np.arange(1, len(xyz) - 2)
    lines = nodes.cards() + els.cards() + material("S235", E, NU, FY)
    lines += ["*SOLID SECTION, ELSET=FL, MATERIAL=S235", "*SOLID SECTION, ELSET=WB, MATERIAL=S235"]
    bc = ["*BOUNDARY"]
    if case == "beam":
        bc += [f"{n}, 1, 3" for n in allids if abs(xyz[n][0]) < 1e-9]
        lines += _rigid_link(xyz, np.array([n for n in allids if abs(xyz[n][0] - L) < 1e-9]), ref, rot)
    else:
        sup = [n for n in allids if abs(abs(xyz[n][1]) - 60) < 1e-9 and abs(xyz[n][2] + TF / 2) < 1e-9]
        bc += [f"{n}, 3, 3" for n in sup] + [f"{n}, 1, 1" for n in sup if abs(xyz[n][0]) < 1e-9]
        if case == "lateral":  # horizontal reaction at the flange mid-plane, as in the shell model
            bc += [f"{n}, 2, 2" for n in allids if abs(abs(xyz[n][1]) - 60) < 1e-9 and abs(xyz[n][2]) < 1e-9]
        lines += _rigid_link(xyz, np.array([n for n in allids if abs(xyz[n][2] + hw + TF / 2) < 1e-9]), ref, rot)
        bc += [f"{ref}, 2, 2"] if case == "tstub" else []
    return lines + bc, ref, xyz, els, len(xyz) - 3


def sta_stats(path) -> dict:
    """Converged increments and total Newton iterations from the .sta file (columns STEP INC ATT ITRS ...)."""
    inc = it = 0
    for ln in path.read_text(errors="replace").splitlines():
        p = ln.split()
        if len(p) >= 7 and p[0].isdigit():
            inc += 1
            it += int(p[3])
    return {"increments_converged": inc, "newton_iterations": it}


def run(case: str, kind: str, p_ref: float) -> dict:
    c = CASES[case]
    lines, ref, xyz, els, n_nodes = (shell_model if kind == "shell" else solid_model)(case)
    dt = 1.0 / c["increments"]
    P = p_ref * c["scale"]
    lines += ["*STEP, INC=1000", "*STATIC", f"{dt:.6g}, 1., {dt * 1e-4:.6g}, {dt:.6g}", "*CLOAD", f"{ref}, 2, {P:.9g}" if case == "lateral" else f"{ref}, 3, {-P:.9g}",
              f"*NODE PRINT, NSET=REF", "U", "*EL PRINT, ELSET=FL", "S, PEEQ", "*EL PRINT, ELSET=WB", "S, PEEQ", "*END STEP"]
    lines = lines[:lines.index("*BOUNDARY")] + nset("REF", [ref]) + lines[lines.index("*BOUNDARY"):]
    r = run_deck("tee", f"{case}_{kind}", lines)
    res = {"case": case, "model": kind, "nodes_in_deck": n_nodes, "finished": r.finished, "message": r.message,
           "seconds": round(r.seconds, 2), "timed_out": r.timed_out}
    log = r.inp.with_suffix(".log").read_text(errors="replace")
    import re
    m = re.search(r"number of equations\s+(\d+)", log)
    res["equations"] = int(m.group(1)) if m else None
    res.update(sta_stats(r.inp.with_suffix(".sta")))
    data = parse_dat(r.dat)
    if not data:
        res["log"] = r.log_tail[-500:]
        return res
    times = sorted(data)
    t1, tl = times[0], times[-1]
    u1 = data[t1][("displacements", "REF")][0][2 if case == "lateral" else 3]
    res["elastic_stiffness_N_per_mm"] = abs(t1 * P / u1)
    res["limit_load_N"] = tl * P
    res["limit_over_reference"] = tl * c["scale"]
    # stresses at the first (elastic) increment near the junction, and peak PEEQ at the limit
    centroid = {eid: xyz[[n for n in els.rows[eid - 1][2] if n < len(xyz)]].mean(axis=0) for eid in range(1, len(els.rows) + 1)}
    for elset in ("FL", "WB"):
        s = data[t1][("stresses", elset)]
        vm = von_mises(s[:, 2:8])
        cy = np.array([abs(centroid[int(e)][1]) if elset == "FL" else -centroid[int(e)][2] for e in s[:, 0]])
        near = cy < 20.0
        res[f"{elset}_max_mises_elastic_near_junction"] = float(vm[near].max())
        res[f"{elset}_max_mises_elastic_away"] = float(vm[~near].max())
        pe = data[tl].get(("equivalent plastic strain", elset))
        res[f"{elset}_max_peeq_at_limit"] = float(np.nanmax(pe[:, 2])) if pe is not None else 0.0
    res["load_at_first_increment_N"] = t1 * P
    return res


def main():
    rows = []
    for case in CASES:
        an = analytic(case)
        p_ref = {"beam": an.get("P_from_Mp"), "tstub": an.get("hinge_at_web_face_m56"),
                 "lateral": an.get("F_hinge_at_flange_face_lever_100")}[case]
        for kind in ("shell", "solid"):
            r = run(case, kind, p_ref)
            r["analytic"] = an
            r["reference_load_N"] = p_ref
            rows.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "analytic"})
    save(RUNS / "tee" / "summary.json", rows)


if __name__ == "__main__":
    main()
