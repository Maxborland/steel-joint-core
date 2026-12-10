"""Stage 4: force extraction. Parses the ccx .dat file and turns it into component forces per increment.

Weld forces come from RF at the weld leg nodes, which are TIE slave nodes: there RF is the force the tied
plate applies to the weld, summed from the weld element internal forces at the integration points. This
avoids *SECTION PRINT, which works from extrapolated nodal stresses.
Bolt forces come the same way from RF (ccx sums the internal forces of all elements at a node): at the spring
end node it is the spring force, at the washer nodes the force each washer puts on its plate, at the shank
nodes the bearing force on each plate. Contact forces come from *CONTACT PRINT, CF.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .assemble import CONTACT_TENSION, FeModel
from .joint import Joint

_HEADER = re.compile(r"^\s*(forces|displacements|stresses|equivalent plastic strain)\b.*?for set\s+(\S+)\s+and time\s+(\S+)")
_CONTACT = re.compile(r"^\s*statistics for slave set\s+(\S+),\s*master set\s+(\S+)\s+and time\s+(\S+)")
_FORTRAN_EXP = re.compile(r"(?<=\d)([+-]\d{3})")


@dataclass
class Increment:
    time: float
    forces: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # set -> (node ids, Nx3)
    stresses: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # set -> (elem ids, Nx6)
    peeq: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # set -> (elem ids, N)
    contacts: dict[tuple[str, str], dict] = field(default_factory=dict)  # (slave, master) -> CF statistics
    displacements: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # set -> (node ids, Nx3)


def _rows(lines: list[str]) -> np.ndarray:
    try:
        return np.array([ln.split() for ln in lines], float)
    except ValueError:  # ccx writes 1.0-100 for exponents of three digits
        return np.array([_FORTRAN_EXP.sub(r"E\1", ln).split() for ln in lines], float)


def parse_dat(path: Path) -> list[Increment]:
    """Read every result block of a ccx .dat file, grouped by output time."""
    incs: dict[float, Increment] = {}
    kind = name = None
    block: list[str] = []

    def flush():
        if kind is None or not block:
            return
        a = [_rows([ln])[0] for ln in block] if kind == "contact" else _rows(block)  # contact rows differ in width
        inc = incs.setdefault(time, Increment(time))
        if kind == "forces":
            inc.forces[name] = (a[:, 0].astype(int), a[:, 1:4])
        elif kind == "displacements":
            inc.displacements[name] = (a[:, 0].astype(int), a[:, 1:4])
        elif kind == "stresses":
            inc.stresses[name] = (a[:, 0].astype(int), a[:, 2:8])
        elif kind == "contact":
            # rows: force and moment about the origin; centre and normal; moment about centre; area, N, T
            inc.contacts[name] = {"force": a[0][:3], "area": float(a[3][0]), "normal": float(a[3][1]),
                                  "shear": float(a[3][2])}
        else:
            inc.peeq[name] = (a[:, 0].astype(int), a[:, 2])

    time = 0.0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _HEADER.match(line)
            c = _CONTACT.match(line) if m is None else None
            if m or c:
                flush()
                if m:
                    kind, name, time = m.group(1), m.group(2).upper(), float(m.group(3))
                else:
                    kind, name, time = "contact", (c.group(1).upper(), c.group(2).upper()), float(c.group(3))
                block = []
            elif kind == "contact":
                s = line.strip()
                if s and (s[0].isdigit() or s[0] == "-"):
                    block.append(s)
                    if len(block) == 4:
                        flush()
                        kind, block = None, []
            elif kind is not None:
                s = line.strip()
                if not s:
                    if block:
                        flush()
                        kind, block = None, []
                elif s[0].isdigit() or s[0] == "-":
                    block.append(s)
                else:
                    flush()
                    kind, block = None, []
    flush()
    return [incs[t] for t in sorted(incs)]


def _von_mises(s: np.ndarray) -> np.ndarray:
    sxx, syy, szz, sxy, sxz, syz = s.T
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * (sxy ** 2 + sxz ** 2 + syz ** 2))


def _max_at(fe: FeModel, elems: np.ndarray, values: np.ndarray, mask: np.ndarray) -> dict:
    if not mask.any():
        return {"value": 0.0, "element": None, "location": None}
    k = np.flatnonzero(mask)[np.argmax(values[mask])]
    e = int(elems[k])
    return {"value": float(values[k]), "element": e, "location": [round(float(x), 3) for x in fe.elem_centroid[e]]}


def _segment_forces(fe: FeModel, wm, ids: np.ndarray, rf: np.ndarray) -> np.ndarray:
    """Sum nodal forces per weld segment; a node on a segment boundary is shared half and half."""
    w = wm.weld
    s = (fe.coords[ids] - w.start) @ w.axis
    ls = w.length / wm.segments
    pos = s / ls
    out = np.zeros((wm.segments, 3))
    for p, f in zip(pos, rf):
        k = int(np.floor(p + 1e-6))
        if abs(p - round(p)) < 1e-6 and 0 < round(p) < wm.segments:
            out[k - 1] += 0.5 * f
            out[k] += 0.5 * f
        else:
            out[min(max(k, 0), wm.segments - 1)] += f
    return out


def _forces(inc: Increment, name: str, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids, f = inc.forces.get(name, (np.array([], int), np.zeros((0, 3))))
    if len(ids) != len(nodes):
        raise ValueError(f"в .dat нет сил для набора {name}")
    return ids, f


def _add(part_force: dict, fe: FeModel, ids, rf):
    """Add nodal forces to the force balance of the plates the nodes belong to."""
    for n, f in zip(ids, rf):
        part_force[fe.node_part[int(n)]] += f


def extract_state(fe: FeModel, joint: Joint, inc: Increment) -> dict:
    """Component forces and plate results at one output increment, in plain JSON-ready data."""
    mult = joint.analysis.multiplier_at(max(inc.time - fe.load_start, 0.0))
    comb = joint.combinations[joint.analysis.combination]

    applied_f, applied_m = np.zeros(3), np.zeros(3)
    part_force = {pid: np.zeros(3) for pid in joint.plates}
    for act in comb.actions:
        lp = joint.load_points[act.at]
        applied_f += act.force * mult
        applied_m += (act.moment + np.cross(lp.point, act.force)) * mult
    for name, nodes in fe.load_sets.values():
        _add(part_force, fe, *_forces(inc, name, nodes))  # RF of a linked node: the load share its plate gets

    supports, react_f, react_m = [], np.zeros(3), np.zeros(3)
    claimed: set[tuple[int, int]] = set()  # a node dof fixed by two supports counts once
    gap_share = _gap_shares(fe, inc)
    for s in joint.supports:
        name = fe.support_names[s.id]
        ids, rf = _forces(inc, name, fe.support_nodes[s.id])
        rf = rf.copy()
        for row, n in enumerate(ids):
            for d in range(3):
                if d + 1 not in s.dofs or (int(n), d) in claimed:
                    rf[row, d] = 0.0  # RF of a free dof is only the equilibrium residual
                else:
                    claimed.add((int(n), d))
                    rf[row, d] += gap_share.get(int(n), (0.0, 0.0, 0.0))[d]
        f, m = rf.sum(axis=0), np.cross(fe.coords[ids], rf).sum(axis=0)
        react_f += f
        react_m += m
        _add(part_force, fe, ids, rf)
        supports.append({"id": s.id, "parts": list(s.region.parts), "force": f.tolist(), "moment_about_origin": m.tolist()})

    welds, weld_balance = [], 0.0
    for wm in fe.welds:
        w = wm.weld
        tag_a, tag_b = fe.weld_names[w.id]
        ids_a, rf_a = _forces(inc, tag_a, wm.nodes_a)
        ids_b, rf_b = _forces(inc, tag_b, wm.nodes_b)
        seg = _segment_forces(fe, wm, ids_a, rf_a)
        total_a, total_b = rf_a.sum(axis=0), rf_b.sum(axis=0)
        part_force[w.parts[0]] -= total_a
        part_force[w.parts[1]] -= total_b
        weld_balance = max(weld_balance, float(np.linalg.norm(total_a + total_b)))
        e_l, e_b, e_n = w.throat_axes()
        ls = w.length / wm.segments
        area = wm.section_area * ls
        segments = []
        for k, f in enumerate(seg):
            sp, tp, tl = f @ e_n / area, f @ e_b / area, f @ e_l / area
            segments.append({"index": k, "s_from": round(k * ls, 4), "s_to": round((k + 1) * ls, 4),
                             "force": f.tolist(), "sigma_perp": sp, "tau_perp": tp, "tau_par": tl,
                             "sigma_eq": float(np.sqrt(sp ** 2 + 3 * (tp ** 2 + tl ** 2)))})
        welds.append({"id": w.id, "parts": list(w.parts), "throat": w.throat, "length": w.length,
                      "axes": {"l": e_l.tolist(), "b": e_b.tolist(), "n": e_n.tolist()},
                      "force": total_a.tolist(), "segments": segments})
    wel, wpe = inc.peeq.get("WELDS", (np.array([], int), np.zeros(0)))
    w_part = np.array([fe.elem_part[int(e)] for e in wel])
    for wm, wd in zip(fe.welds, welds):
        mask = w_part == wd["id"]
        wd["max_plastic_strain"] = _max_at(fe, wel, wpe, mask)
        along = np.array([(fe.elem_centroid[int(e)] - wm.weld.start) @ wm.weld.axis for e in wel[mask]])
        seg_of = np.floor(along / (wm.weld.length / wm.segments)).astype(int).clip(0, wm.segments - 1)
        peak = np.zeros(wm.segments)
        np.maximum.at(peak, seg_of, wpe[mask])
        for s, p in zip(wd["segments"], peak):
            s["plastic_strain"] = float(p)

    plates = []
    sel, sv = inc.stresses.get("PLATES", (np.array([], int), np.zeros((0, 6))))
    pel, pe = inc.peeq.get("PLATES", (np.array([], int), np.zeros(0)))
    vm = _von_mises(sv)
    s_part = np.array([fe.elem_part[int(e)] for e in sel])
    p_part = np.array([fe.elem_part[int(e)] for e in pel])
    for pid in joint.plates:
        plates.append({"id": pid, "max_von_mises": _max_at(fe, sel, vm, s_part == pid),
                       "max_plastic_strain": _max_at(fe, pel, pe, p_part == pid)})

    bolts, bolt_residual = _bolts(fe, joint, inc, part_force)
    contacts = _contacts(fe, joint, inc, part_force)

    # pure-moment loading has no force scale of its own: use moment / model size instead; under preload alone
    # the bolt and contact forces are the only scale
    size = float(np.linalg.norm(np.ptp(fe.coords[1:], axis=0)))
    norm_f = max([float(np.linalg.norm(applied_f)), float(np.linalg.norm(applied_m)) / size, 1e-9]
                 + [abs(b["tension"]) for b in bolts] + [abs(c["normal_force"]) for c in contacts])
    norm_m = max(float(np.linalg.norm(applied_m)), norm_f * size)
    equilibrium = {
        "applied_force": applied_f.tolist(), "applied_moment_about_origin": applied_m.tolist(),
        "reaction_force": react_f.tolist(), "reaction_moment_about_origin": react_m.tolist(),
        "reaction_force_error": float(np.linalg.norm(applied_f + react_f)) / norm_f,
        "reaction_moment_error": float(np.linalg.norm(applied_m + react_m)) / norm_m,
        "part_force_residual": {pid: float(np.linalg.norm(f)) / norm_f for pid, f in part_force.items()},
        "weld_force_residual": weld_balance / norm_f,
        "bolt_force_residual": bolt_residual / norm_f,
    }
    equilibrium["max_error"] = max([equilibrium["reaction_force_error"], equilibrium["reaction_moment_error"],
                                    equilibrium["weld_force_residual"], equilibrium["bolt_force_residual"]]
                                   + list(equilibrium["part_force_residual"].values()))
    return {"time": inc.time, "multiplier": mult, "welds": welds, "plates": plates, "supports": supports,
            "bolts": bolts, "contacts": contacts, "equilibrium": equilibrium}


def _bolts(fe: FeModel, joint: Joint, inc: Increment, part_force: dict) -> tuple[list[dict], float]:
    """Bolt forces; adds the force each bolt puts on each plate to part_force. Returns (bolts, worst residual).

    The residual of a bolt is the larger of two closures that hold exactly for a free bolt body: the forces it
    puts on all its plates sum to zero, and the spring force equals the axial force of the head washer.
    """
    out, worst = [], 0.0
    lim = joint.limits
    for bm in fe.bolts:
        bolt, axis = bm.bolt, bm.bolt.axis
        tension = float(_forces(inc, bm.tension_set, [bm.tension_node])[1][0] @ axis)
        total = np.zeros(3)
        washers = []
        for pid, name, nodes in bm.washer_sets:
            ids, rf = _forces(inc, name, nodes)
            _add(part_force, fe, ids, rf)
            washers.append(rf.sum(axis=0))
            total += washers[-1]
        bearing = []
        for pid, name, nodes in bm.bearing_sets:
            ids, rf = _forces(inc, name, nodes)
            f = rf.sum(axis=0)
            part_force[pid] += f
            bearing.append({"part": pid, "force": f.tolist()})
            total += f
        # shear in each plane between consecutive plates: lateral part of everything the bolt puts on the plates on
        # the head side of it. Besides bearing that includes the head washer: the axial spring runs between the
        # washers and tilts as the plates slide, so its force has a small lateral part.
        planes, acc = [], washers[0].copy()
        for br in bearing[:-1]:
            acc = acc + np.asarray(br["force"])
            planes.append(acc - (acc @ axis) * axis)
        k = int(np.argmax([np.linalg.norm(v) for v in planes]))
        worst = max(worst, float(np.linalg.norm(total)), abs(tension - float(washers[0] @ axis)))
        t_lim = lim.for_part(lim.bolt_tension, bolt.id)
        v_lim = lim.for_part(lim.bolt_shear, bolt.id)
        rule = lim.for_part(lim.bolt_interaction, bolt.id)
        out.append({
            "id": bolt.id, "position": bolt.head.tolist(), "axis": axis.tolist(), "parts": list(bolt.parts),
            "diameter": bolt.type.diameter, "tension": tension, "shear": float(np.linalg.norm(planes[k])),
            "shear_vector": planes[k].tolist(), "shear_plane": k + 1, "preload": bolt.preload,
            "bearing": bearing, "stiffness": {"axial": bm.stiffness, "bearing": bm.bearing_stiffness},
            "utilization": {"tension": None, "shear": None, "interaction": None},
            "limits": {"tension": t_lim, "shear": v_lim, "interaction": list(rule) if rule else None},
        })
    return out, worst


def _gap_shares(fe: FeModel, inc: Increment) -> dict[int, np.ndarray]:
    """Gap force each master face node receives through the *EQUATION of its gap node.

    ccx leaves forces carried by an equation out of RF, so where a master face node is also fixed, its RF misses
    that share of the contact force: the support reaction is RF plus this share."""
    share: dict[int, np.ndarray] = {}
    for cg in fe.contact_gaps.values():
        _, rf = _forces(inc, cg.nset, cg.nodes)
        for f, (nodes, w) in zip(rf, cg.weights):
            for n, wi in zip(nodes, w):
                share[int(n)] = share.get(int(n), np.zeros(3)) + f * wi
    return share


def _gap_contact(fe: FeModel, c, inc: Increment, part_force: dict) -> dict:
    """Contact modelled by gaps: RF at the master-side gap nodes is the gap force, the force on the slave part."""
    cg = fe.contact_gaps[c.id]
    _, rf = _forces(inc, cg.nset, cg.nodes)
    f = rf.sum(axis=0)
    part_force[c.slave.part] += f
    part_force[c.master.part] -= f
    normal = float(f @ cg.normal)
    pressed = rf @ cg.normal > 10 * CONTACT_TENSION * cg.areas
    opening, where = _gap_opening(fe, cg, inc)
    return {"id": c.id, "slave": c.slave.part, "master": c.master.part, "normal_force": normal,
            "shear_force": float(np.linalg.norm(f - normal * cg.normal)), "force_vector": f.tolist(),
            "area_in_contact": float(cg.areas[pressed].sum()), "max_opening": opening, "opening_location": where}


def _gap_opening(fe: FeModel, cg, inc: Increment) -> tuple[float | None, list | None]:
    """Largest opening of the joint along the master normal, mm, and the slave node where it is.

    Opening of a gap = its initial clearance + (displacement of the slave node - displacement of the master face
    point under it) along the normal. None when the .dat has no displacements (written by an earlier version)."""
    if cg.nset not in inc.displacements or cg.slave_nset not in inc.displacements:
        return None, None
    u_q = dict(zip(*inc.displacements[cg.nset]))
    u_s = dict(zip(*inc.displacements[cg.slave_nset]))
    rel = np.array([u_s[int(s)] - u_q[int(q)] for s, q in zip(cg.slaves, cg.nodes)])
    opening = cg.clearance + rel @ cg.normal
    k = int(np.argmax(opening))
    return max(float(opening[k]), 0.0), fe.coords[int(cg.slaves[k])].tolist()


def _contacts(fe: FeModel, joint: Joint, inc: Increment, part_force: dict) -> list[dict]:
    """Total contact force per pair: the force on the slave plate, its normal part (+ = compression) and shear."""
    out = []
    for c in joint.contacts:
        if c.id in fe.contact_gaps:
            out.append(_gap_contact(fe, c, inc, part_force))
            continue
        rec = inc.contacts.get(fe.contact_names[c.id])
        f = np.asarray(rec["force"]) if rec else np.zeros(3)
        part_force[c.slave.part] += f
        part_force[c.master.part] -= f
        # ccx's own shear statistic sums the nodal magnitudes; normal and shear here come from the resultant,
        # as for the gap contact. n: master face normal, pointing to the slave
        master = joint.plates[c.master.part]
        n = master.normal if c.master.side == "top" else -master.normal
        normal = float(f @ n)
        out.append({"id": c.id, "slave": c.slave.part, "master": c.master.part, "normal_force": normal,
                    "shear_force": float(np.linalg.norm(f - normal * n)), "force_vector": f.tolist(),
                    "area_in_contact": rec["area"] if rec else None, "max_opening": None, "opening_location": None})
    return out
