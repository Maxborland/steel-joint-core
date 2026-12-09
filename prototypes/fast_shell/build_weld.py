"""Fillet welds as throat-section link stations between two shell plates (check F).

Each weld is cut into the core's segments (round(length / weld_segment)) and each segment into stations of at most
weld_size. A station at root point r joins the point r + leg/2 legs[0] on the surface of parts[0] to the point
r + leg/2 legs[1] on the surface of parts[1]. A surface point moves with the shell it lies on: bilinear interpolation
of the four nodes of the element that contains its projection, each node carried with the offset z n off the
mid-surface (the same rule as the contact pairs). The relative displacement u_A - u_B, in the throat axes
(n, b, l) of joint.Weld.throat_axes, over the slab thickness a, gives the throat strains; the weld law is J2 on the
throat stresses, sigma_perp^2 + 3 (tau_perp^2 + tau_par^2) <= fy^2 (links.Weld); station force = stress x a x
station length. Segment stresses are the segment's force over a x segment length, as the core's results.py reads
them from the solid weld's leg reactions.
"""
from __future__ import annotations

import math

import numpy as np

from build import _natural, point_block
from links import LinkGroup, Weld
from material import ModalLaw


def _surface_row(pm, X, p):
    """dofs (24,) and 3 x 24 block giving the displacement of point p on plate pm's surface."""
    P = pm.plate
    loc = P.to_local(p)
    uv, z = loc[:2], float(loc[2]) - P.thickness / 2
    conn = pm.shells.conn
    idx = {n: i for i, n in enumerate(pm.nodes)}
    quv = np.array([[pm.uv[idx[n]] for n in row] for row in conn])
    best = None
    for e in np.flatnonzero(np.all((uv >= quv.min(1) - 1e-6) & (uv <= quv.max(1) + 1e-6), axis=1)):
        xi, inside = _natural(quv[e], uv)
        if inside:
            best = (e, xi)
            break
        if best is None or np.abs(xi).max() < np.abs(best[1]).max():
            best = (e, xi)
    if best is None:
        raise ValueError(f"weld point {p} is outside plate {pm.pid}")
    e, xi = best
    a, c = np.clip(xi, -1, 1)
    N = 0.25 * np.array([(1 - a) * (1 - c), (1 + a) * (1 - c), (1 + a) * (1 + c), (1 - a) * (1 + c)])
    B = point_block(z * P.normal)
    return np.concatenate([6 * q + np.arange(6) for q in conn[e]]), np.hstack([Ni * B for Ni in N])


def add_welds(b):
    joint, m = b.joint, b.model
    mesh = joint.analysis.mesh
    X = m.coords
    for w in joint.welds:
        size = w.mesh_size or mesh.weld_size
        segments = max(1, int(round(w.length / max(mesh.weld_segment, w.mesh_size or 0.0))))
        per_seg = max(1, int(math.ceil(w.length / segments / size)))
        n_st = segments * per_seg
        ls = w.length / n_st
        s_mid = (np.arange(n_st) + 0.5) * ls
        e_l, e_b, e_n = w.throat_axes()
        Q = np.array([e_n, e_b, e_l])
        leg = w.leg_length
        pa, pb = b.plates[w.parts[0]], b.plates[w.parts[1]]
        dofs, C = [], []
        for s in s_mid:
            root = w.start + s * e_l
            da, Ba = _surface_row(pa, X, root + 0.5 * leg * w.legs[0])
            db, Bb = _surface_row(pb, X, root + 0.5 * leg * w.legs[1])
            dofs.append(np.concatenate([da, db]))
            C.append(Q @ np.hstack([Ba, -Bb]))
        mat = joint.materials[w.material]
        law = ModalLaw.weld(mat.E, mat.nu, mat.fy, mat.hardening)
        wl = Weld(law, np.full(n_st, w.throat * ls), w.throat)
        g = LinkGroup(f"weld.{w.id}", np.array(dofs), np.array(C), wl)
        m.links.append(g)
        seg_of = np.arange(n_st) // per_seg
        b.welds.append({"weld": w, "group": g, "state": _state_fn(w, g, wl, Q, seg_of, segments)})


def _state_fn(w, g, wl, Q, seg_of, segments):
    def st():
        F = g.F @ Q  # station forces in global axes (force of part B on part A side, along u_A - u_B)
        ls = w.length / segments
        area = w.throat * ls
        e_l, e_b, e_n = w.throat_axes()
        segs = []
        for k in range(segments):
            f = F[seg_of == k].sum(0)
            sp, tp, tl = f @ e_n / area, f @ e_b / area, f @ e_l / area
            segs.append({"index": k, "s_from": round(k * ls, 4), "s_to": round((k + 1) * ls, 4), "force": f.tolist(),
                         "sigma_perp": float(sp), "tau_perp": float(tp), "tau_par": float(tl),
                         "sigma_eq": float(np.sqrt(sp ** 2 + 3 * (tp ** 2 + tl ** 2))),
                         "plastic_strain": float(wl.a[seg_of == k].max())})
        return {"id": w.id, "parts": list(w.parts), "throat": w.throat, "length": w.length, "force": F.sum(0).tolist(),
                "segments": segs, "max_plastic_strain": {"value": float(wl.a.max())}}
    return st
