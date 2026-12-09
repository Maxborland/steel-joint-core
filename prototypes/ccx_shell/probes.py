"""Probe 0: which ccx 2.24 constraints and contacts accept shell (S8R) nodes, and where they attach.

Base: cantilever S8R plate 100 x 40, t = 10, mid-surface z = 0, clamped at x = 0, elastic.
Each probe adds one feature and is run as its own deck. Result: runs/proto_shell/probes/summary.json.

Run: .venv/Scripts/python.exe prototypes/ccx_shell/probes.py
"""
import numpy as np

from common import Elements, Nodes, material, nset, parse_dat, run_deck, save, shell_grid, RUNS

L, B, T = 100.0, 40.0, 10.0
E = 210000.0
P = 1000.0  # N, tip force


def base(kind="S8R"):
    nodes, els = Nodes(), Elements()
    g = shell_grid(nodes, els, "PL", [0, 0, 0], [1, 0, 0], [0, 1, 0], np.arange(0, L + 1, 10), np.arange(0, B + 1, 10), kind)
    xyz = nodes.coords()
    clamp = [n for n in g.values() if abs(xyz[n][0]) < 1e-9]
    tip = [n for n in g.values() if abs(xyz[n][0] - L) < 1e-9]
    return nodes, els, g, clamp, tip


def head(nodes, els, extra_mat=()):
    return (nodes.cards() + els.cards() + material("ST", E, 0.3, None) + list(extra_mat)
            + ["*SHELL SECTION, ELSET=PL, MATERIAL=ST", f"{T}"])


def hex20(nodes, els, elset, lo, hi):
    """One C3D20R brick on the box lo..hi (own nodes, not merged)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    pts = [lo + np.array(k) * (hi - lo) for k in c]
    ids = [nodes.add(p, merge=False) for p in pts]
    ids += [nodes.add(0.5 * (pts[a] + pts[b]), merge=False) for a, b in edges]
    els.add("C3D20R", elset, ids)
    return ids


def step(cload_lines, outputs):
    return (["*STEP", "*STATIC", "*CLOAD"] + cload_lines + outputs + ["*END STEP"])


def tip_load(tip, total):
    return [f"{n}, 3, {total / len(tip):.9g}" for n in tip]


def clamp_bc(clamp):
    return ["*BOUNDARY"] + [f"{n}, 1, 6" for n in clamp]


def probe_tie():
    """Solid brick on top of the plate, bottom face TIE-d (node slave) to shell faces S2 (top, POS)."""
    nodes, els, g, clamp, tip = base()
    blk = hex20(nodes, els, "BLK", [40, 10, T / 2], [60, 30, T / 2 + 5])
    xyz = nodes.coords()
    bottom = [n for n in blk if abs(xyz[n][2] - T / 2) < 1e-9]
    under = [eid for eid in els.of("PL") if 30 <= np.mean([xyz[n][0] for n in els.rows[eid - 1][2][:4]]) <= 70]
    mid_line = sorted([n for n in g.values() if abs(xyz[n][1] - 20) < 1e-9], key=lambda n: xyz[n][0])
    lines = head(nodes, els, material("SOFT", 1000.0, 0.3, None)) + ["*SOLID SECTION, ELSET=BLK, MATERIAL=SOFT"]
    lines += nset("BOT", bottom) + nset("MID", mid_line)
    lines += ["*SURFACE, NAME=SB, TYPE=NODE", "BOT,", "*SURFACE, NAME=SM, TYPE=ELEMENT"] + [f"{e}, S2" for e in under]
    lines += ["*TIE, NAME=T1", "SB, SM"] + clamp_bc(clamp)
    lines += step(tip_load(tip, P), ["*NODE PRINT, NSET=BOT", "U", "*NODE PRINT, NSET=MID", "U"])
    run = run_deck("probes", "tie_shell_face", lines)
    res = {"probe": "*TIE solid nodes -> shell faces S2", "finished": run.finished, "message": run.message,
           "warnings": run.log_tail[-600:], "seconds": run.seconds}
    if run.finished:
        d = parse_dat(run.dat)[1.0]
        ub = d[("displacements", "BOT")]
        um = d[("displacements", "MID")]
        xm = xyz[um[:, 0].astype(int)][:, 0]
        slope = np.interp(50.0, xm, np.gradient(um[:, 3], xm))
        uxb = ub[:, 1].mean()
        uxm = np.interp(50.0, xm, um[:, 1])
        res.update({"slope_dw_dx_at_50": slope, "ux_block_bottom_mean": uxb, "ux_shell_mid_at_50": uxm,
                    "ux_expected_if_tied_to_surface": -T / 2 * slope,
                    "attachment": "surface" if abs(uxb - (-T / 2 * slope)) < 0.2 * abs(T / 2 * slope) else
                    ("mid-surface" if abs(uxb - uxm) < 0.2 * abs(T / 2 * slope) else "unclear")})
    return res


def probe_tie_edge():
    """Steel brick against the tip edge of the plate (x = L, z = -T/2..T/2), its face TIE-d to the shell edge
    faces S4; a couple on the far brick face. If the edge face is the expanded brick face, the couple bends
    the plate: tip w = M L^2 / (2 E I)."""
    nodes, els, g, clamp, tip = base()
    blk = hex20(nodes, els, "BLK", [L, 0, -T / 2], [L + 10, B, T / 2])
    xyz = nodes.coords()
    near = [n for n in blk if abs(xyz[n][0] - L) < 1e-9]
    far_top = [n for n in blk if abs(xyz[n][0] - L - 10) < 1e-9 and abs(xyz[n][2] - T / 2) < 1e-9]
    far_bot = [n for n in blk if abs(xyz[n][0] - L - 10) < 1e-9 and abs(xyz[n][2] + T / 2) < 1e-9]
    edge = [eid for eid in els.of("PL") if abs(xyz[els.rows[eid - 1][2][1]][0] - L) < 1e-9]
    M = 1.0e6
    F = M / T
    lines = head(nodes, els) + ["*SOLID SECTION, ELSET=BLK, MATERIAL=ST"] + nset("NEAR", near)
    lines += ["*SURFACE, NAME=SB, TYPE=NODE", "NEAR,", "*SURFACE, NAME=SM, TYPE=ELEMENT"] + [f"{e}, S4" for e in edge]
    lines += ["*TIE, NAME=T1, POSITION TOLERANCE=0.5", "SB, SM"] + clamp_bc(clamp)
    # far face: top nodes pulled -x, bottom pushed +x: moment about +y... sign follows the check below
    cl = [f"{n}, 1, {-F / len(far_top):.9g}" for n in far_top] + [f"{n}, 1, {F / len(far_bot):.9g}" for n in far_bot]
    lines += step(cl, ["*NODE PRINT, NSET=NALL", "U"])
    run = run_deck("probes", "tie_shell_edge", lines)
    I = B * T ** 3 / 12
    res = {"probe": "*TIE solid face -> shell edge faces S4, couple", "finished": run.finished,
           "message": run.message, "warnings": run.log_tail[-300:], "seconds": run.seconds,
           "w_tip_beam_theory": M * L ** 2 / (2 * E * I)}
    if run.finished:
        res["w_tip"] = _tip_w(run, tip)
    return res


def probe_equation_rotation():
    """*EQUATION using a rotational DOF (5) of a shell node."""
    nodes, els, g, clamp, tip = base()
    dummy = nodes.add([L + 50, 0, 0], merge=False)
    lines = head(nodes, els) + clamp_bc(clamp) + [f"{dummy}, 2, 3", "*EQUATION", "2", f"{dummy}, 1, 1., {tip[0]}, 5, -1."]
    lines += step(tip_load(tip, P), [f"*NODE PRINT, NSET=NALL", "U"])
    run = run_deck("probes", "equation_rot_dof", lines)
    res = {"probe": "*EQUATION with shell rotational DOF 5", "finished": run.finished, "message": run.message,
           "warnings": run.log_tail[-600:], "seconds": run.seconds}
    if run.finished:
        d = parse_dat(run.dat)[1.0][("displacements", "NALL")]
        row = d[d[:, 0] == dummy][0]
        xyz = nodes.coords()
        line = sorted([n for n in g.values() if abs(xyz[n][1]) < 1e-9], key=lambda n: xyz[n][0])
        um = np.array([d[d[:, 0] == n][0] for n in line])
        slope = np.gradient(um[:, 3], xyz[line][:, 0])[-1]
        res.update({"dummy_ux_equals_rotation": row[1], "tip_slope_dw_dx": slope})
    return res


def _tip_w(run, tip):
    d = parse_dat(run.dat)
    u = d[max(d)][("displacements", "NALL")]
    return float(np.mean([u[u[:, 0] == n][0][3] for n in tip]))


def probe_rigid_body():
    """Rigid tip edge with a moment on its rotational node, against the same moment as edge forces on a
    linear *EQUATION link of the tip nodes to a node pair (translations only)."""
    M = 1.0e6
    I = B * T ** 3 / 12
    res = {"probe": "*RIGID BODY on shell nodes", "w_tip_beam_theory": M * L ** 2 / (2 * E * I)}
    nodes, els, g, clamp, tip = base()
    ref = nodes.add([L, B / 2, 0], merge=False)
    rot = nodes.add([L, B / 2, 0], merge=False)
    lines = head(nodes, els) + nset("TIP", tip) + clamp_bc(clamp) + [f"*RIGID BODY, NSET=TIP, REF NODE={ref}, ROT NODE={rot}"]
    lines += ["*STEP", "*STATIC", "*CLOAD", f"{rot}, 2, {-M:.9g}", "*NODE PRINT, NSET=NALL", "U", "*END STEP"]
    run = run_deck("probes", "rigid_body", lines)
    res.update({"finished": run.finished, "message": run.message, "seconds": run.seconds,
                "warnings": " ".join(run.log_tail.split())[:300]})
    if run.finished:
        res["w_tip"] = _tip_w(run, tip)
    return res


def probe_mpc_beam():
    nodes, els, g, clamp, tip = base()
    extra = nodes.add([L + 20, 20, 0], merge=False)
    lines = head(nodes, els) + clamp_bc(clamp) + ["*MPC", f"BEAM, {tip[0]}, {extra}"]
    lines += step(tip_load(tip, P), [])
    run = run_deck("probes", "mpc_beam", lines)
    return {"probe": "*MPC BEAM on a shell node", "finished": run.finished, "message": run.message,
            "warnings": run.log_tail[-600:], "seconds": run.seconds}


def probe_coupling():
    """*COUPLING + *KINEMATIC from a reference node to the shell edge faces at the tip; moment on the ref node.
    Pure bending M: tip rotation M L / (E I) is the check."""
    nodes, els, g, clamp, tip = base()
    xyz = nodes.coords()
    ref = nodes.add([L, B / 2, 0], merge=False)
    # shell edge face: face 4 is edge 2-3 (x = L for elements in the last column)
    edge_elems = [eid for eid in els.of("PL") if abs(xyz[els.rows[eid - 1][2][1]][0] - L) < 1e-9]
    M = 1.0e6
    lines = head(nodes, els) + clamp_bc(clamp)
    lines += ["*SURFACE, NAME=TIPS, TYPE=ELEMENT"] + [f"{e}, S4" for e in edge_elems]
    lines += [f"*COUPLING, REF NODE={ref}, SURFACE=TIPS, CONSTRAINT NAME=C1", "*KINEMATIC", "1, 3"]
    lines += ["*STEP", "*STATIC", "*CLOAD", f"{ref}, 5, {-M:.9g}", "*NODE PRINT, NSET=NALL", "U", "*END STEP"]
    run = run_deck("probes", "coupling_kinematic", lines)
    res = {"probe": "*COUPLING KINEMATIC 1-3 to shell edge faces, moment on ref node", "finished": run.finished, "message": run.message,
           "warnings": run.log_tail[-600:], "seconds": run.seconds}
    if run.finished:
        d = parse_dat(run.dat)[1.0][("displacements", "NALL")]
        w_tip = np.mean([d[d[:, 0] == n][0][3] for n in tip])
        I = B * T ** 3 / 12
        res.update({"w_tip": w_tip, "w_tip_beam_theory": M * L ** 2 / (2 * E * I)})
    return res


def probe_contact():
    """Second S8R plate lying on the first (mid-surfaces T apart), surface-to-surface penalty contact
    lower S2 (top) / upper S1 (bottom), upper plate pushed down at its centre line. Upper plate is free in plane
    except a soft spring set; contact force printed by *CONTACT PRINT."""
    nodes, els, g, clamp, tip = base()
    g2 = shell_grid(nodes, els, "UP", [0, 0, T], [1, 0, 0], [0, 1, 0], np.arange(40, 81, 10), np.arange(0, B + 1, 10))
    xyz = nodes.coords()
    up_nodes = sorted(set(g2.values()))
    lines = head(nodes, els) + ["*SHELL SECTION, ELSET=UP, MATERIAL=ST", f"{T}"] + clamp_bc(clamp)
    lines += [f"{n}, 1, 2" for n in up_nodes] + ["*BOUNDARY"] + [f"{n}, 1, 6" for n in tip]
    lines += ["*SURFACE, NAME=LOWT, TYPE=ELEMENT"] + [f"{e}, S2" for e in els.of("PL")]
    lines += ["*SURFACE, NAME=UPB, TYPE=ELEMENT"] + [f"{e}, S1" for e in els.of("UP")]
    lines += ["*SURFACE INTERACTION, NAME=I1", "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR", f"{50 * E:.6g}",
              "*CONTACT PAIR, INTERACTION=I1, TYPE=SURFACE TO SURFACE", "UPB, LOWT"]
    push = [n for n in up_nodes if abs(xyz[n][0] - 60) < 1e-9]
    F = 10000.0
    lines += nset("UPN", up_nodes)
    lines += ["*STEP, INC=100", "*STATIC", "0.25, 1.", "*CLOAD"] + [f"{n}, 3, {-F / len(push):.9g}" for n in push]
    lines += ["*NODE PRINT, NSET=UPN", "U", "*CONTACT PRINT, SLAVE=UPB, MASTER=LOWT", "CF", "*END STEP"]
    run = run_deck("probes", "contact_s2s", lines)
    res = {"probe": "surface-to-surface contact between two S8R plates", "finished": run.finished,
           "message": run.message, "warnings": run.log_tail[-600:], "seconds": run.seconds, "applied": F}
    if run.finished:
        d = parse_dat(run.dat)
        last = d[max(d)]
        cf = [v for k, v in last.items() if k[0] == "contact"]
        u = last[("displacements", "UPN")]
        res.update({"contact_rows": cf[0][:4].tolist() if cf else None, "upper_uz_mean": float(u[:, 3].mean())})
    return res


def main():
    out = [probe_tie(), probe_tie_edge(), probe_equation_rotation(), probe_rigid_body(), probe_mpc_beam(), probe_coupling(), probe_contact()]
    save(RUNS / "probes" / "summary.json", out)
    for r in out:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
