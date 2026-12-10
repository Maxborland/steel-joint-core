"""Component results of one converged state, in the same shape as the solid core's results.extract_state, so that
checks.py, the result document and the report read both solvers alike.

Forces come from the model directly: weld stations, bolt spring and bearing links, contact pairs are links with
known generalized forces; support reactions and washer forces are the constraint forces, i.e. the full-vector
residual f_int - f_ext at the constrained node. A support reaction also takes what dependent dofs (member joins)
hand on to the fixed dofs they follow (System.passed_on).
"""
from __future__ import annotations

import numpy as np

from .build import Built


def _loc(x):
    return [round(float(v), 3) for v in x]


def extract(b: Built, system, u: np.ndarray, f_ext: np.ndarray, multiplier: float) -> dict:
    joint, m = b.joint, b.model
    X = m.coords
    r_full = system.f_int - f_ext  # constraint (reaction) forces at dependent and fixed dofs
    free = np.zeros(m.n_full, bool)
    free[system.free] = True

    applied_f, applied_m = np.zeros(3), np.zeros(3)
    comb = joint.combinations[joint.analysis.combination]
    for act in comb.actions:
        lp = joint.load_points[act.at]
        applied_f += act.force * multiplier
        applied_m += (act.moment + np.cross(lp.point, act.force)) * multiplier

    supports, react_f, react_m = [], np.zeros(3), np.zeros(3)
    claimed = np.zeros(len(X), bool)
    R6 = system.passed_on(r_full).reshape(-1, 6)
    for sup in joint.supports:
        nodes, _ = b.support_nodes[sup.id]
        nodes = np.unique(nodes[~claimed[nodes]])
        claimed[nodes] = True
        r = R6[nodes]
        f = r[:, :3].sum(0)
        mo = (np.cross(X[nodes], r[:, :3]) + r[:, 3:]).sum(0)
        react_f += f
        react_m += mo
        supports.append({"id": sup.id, "parts": list(sup.region.parts), "force": f.tolist(), "moment_about_origin": mo.tolist()})

    plates = []
    for pid, pm in b.plates.items():
        sh = pm.shells
        peeq, vm = sh.element_peeq(), sh.element_mises()
        cen = X[pm.nodes[pm.quads]].mean(1)
        ep, ev = int(np.argmax(peeq)), int(np.argmax(vm))
        plates.append({"id": pid,
                       "max_von_mises": {"value": float(vm[ev]), "element": ev, "location": _loc(cen[ev])},
                       "max_plastic_strain": {"value": float(peeq[ep]), "element": ep, "location": _loc(cen[ep])}})

    welds, weld_balance = [], 0.0
    for wm in b.welds:
        w = wm.weld
        F = wm.group.F @ wm.Q  # station forces in global axes: force part 0 puts into the weld
        seg = wm.seg_weight.T @ F
        nf = wm.group.node_forces()
        transl = np.r_[0:3]
        weld_balance = max(weld_balance, float(np.linalg.norm(nf.reshape(len(nf), -1, 6)[:, :, transl].sum((0, 1)))))
        ls = w.length / wm.segments
        area = w.throat * ls
        e_l, e_b, e_n = w.throat_axes()
        a = wm.law.a_n
        segs = []
        for k, f in enumerate(seg):
            sp, tp, tl = f @ e_n / area, f @ e_b / area, f @ e_l / area
            segs.append({"index": k, "s_from": round(k * ls, 4), "s_to": round((k + 1) * ls, 4), "force": f.tolist(),
                         "sigma_perp": float(sp), "tau_perp": float(tp), "tau_par": float(tl),
                         "sigma_eq": float(np.sqrt(sp ** 2 + 3 * (tp ** 2 + tl ** 2))),
                         "plastic_strain": float(a[wm.seg_weight[:, k] > 0].max())})
        i = int(np.argmax(a))
        welds.append({"id": w.id, "parts": list(w.parts), "throat": w.throat, "length": w.length,
                      "axes": {"l": e_l.tolist(), "b": e_b.tolist(), "n": e_n.tolist()},
                      "force": F.sum(0).tolist(), "segments": segs,
                      "max_plastic_strain": {"value": float(a[i]), "element": i,
                                             "location": _loc(w.start + wm.s[i] * e_l)}})

    lim = joint.limits
    bolts, bolt_residual = [], 0.0
    for bm in b.bolts:
        bolt, axis = bm.bolt, bm.bolt.axis
        tension = float(bm.spring.F[0, 0])
        washers = [-system.f_int[6 * bm.H:6 * bm.H + 3], -system.f_int[6 * bm.N:6 * bm.N + 3]]
        bearing, total = [], washers[0] + washers[1]
        for pid, g, radial in bm.bearing:
            f = (radial * g.F[:, :1]).sum(0)  # shank pushes the hole edge outward
            bearing.append({"part": pid, "force": f.tolist()})
            total = total + f
        planes, acc = [], washers[0].copy()
        for br in bearing[:-1]:
            acc = acc + np.asarray(br["force"])
            planes.append(acc - (acc @ axis) * axis)
        k = int(np.argmax([np.linalg.norm(v) for v in planes]))
        bolt_residual = max(bolt_residual, float(np.linalg.norm(total)))
        rule = lim.for_part(lim.bolt_interaction, bolt.id)
        bolts.append({
            "id": bolt.id, "position": bolt.head.tolist(), "axis": axis.tolist(), "parts": list(bolt.parts),
            "diameter": bolt.type.diameter, "tension": tension, "shear": float(np.linalg.norm(planes[k])),
            "shear_vector": planes[k].tolist(), "shear_plane": k + 1, "preload": bolt.preload, "bearing": bearing,
            "stiffness": {"axial": bm.k, "bearing": bm.k_bearing},
            "utilization": {"tension": None, "shear": None, "interaction": None},
            "limits": {"tension": lim.for_part(lim.bolt_tension, bolt.id), "shear": lim.for_part(lim.bolt_shear, bolt.id),
                       "interaction": list(rule) if rule else None},
        })

    contacts = []
    for c, g, Q in b.contacts:
        f = -(g.F @ Q).sum(0)  # force of the master on the slave
        n = Q[0]
        normal = float(f @ n)
        closed = g.law.N > 0
        contacts.append({"id": c.id, "slave": c.slave.part, "master": c.master.part, "normal_force": normal,
                         "shear_force": float(np.linalg.norm(f - normal * n)), "force_vector": f.tolist(),
                         "area_in_contact": float(g.area[closed].sum()),
                         "max_opening": max(float(g.law.gap.max()), 0.0),
                         "opening_location": g.points[int(np.argmax(g.law.gap))].tolist(),
                         "sliding_pairs": int(np.count_nonzero(g.law.slip & closed)) if g.law.mu > 0 else 0})

    part_res = {}
    res = np.where(free, R6.ravel(), 0.0).reshape(-1, 6)
    for pid, pm in b.plates.items():
        part_res[pid] = float(np.linalg.norm(res[pm.nodes, :3].sum(0)))

    size = float(np.linalg.norm(np.ptp(X, axis=0)))
    norm_f = max([float(np.linalg.norm(applied_f)), float(np.linalg.norm(applied_m)) / size, 1e-9]
                 + [abs(bb["tension"]) for bb in bolts] + [abs(cc["normal_force"]) for cc in contacts])
    norm_m = max(float(np.linalg.norm(applied_m)), norm_f * size)
    eq = {"applied_force": applied_f.tolist(), "applied_moment_about_origin": applied_m.tolist(),
          "reaction_force": react_f.tolist(), "reaction_moment_about_origin": react_m.tolist(),
          "reaction_force_error": float(np.linalg.norm(applied_f + react_f)) / norm_f,
          "reaction_moment_error": float(np.linalg.norm(applied_m + react_m)) / norm_m,
          "part_force_residual": {k: v / norm_f for k, v in part_res.items()},
          "weld_force_residual": weld_balance / norm_f, "bolt_force_residual": bolt_residual / norm_f}
    eq["max_error"] = max([eq["reaction_force_error"], eq["reaction_moment_error"], eq["weld_force_residual"],
                           eq["bolt_force_residual"]] + list(eq["part_force_residual"].values()))
    return {"time": multiplier, "multiplier": multiplier, "welds": welds, "plates": plates, "supports": supports,
            "bolts": bolts, "contacts": contacts, "equilibrium": eq}
