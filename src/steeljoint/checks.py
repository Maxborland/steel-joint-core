"""Stage 5: checks. Compares extracted component results with the limits given in the input.

No design code lives here: the limits are data. Mode "limit" finds the multiplier at which the first
limit is reached by linear interpolation between the last passing and the first failing increment.
"""
from __future__ import annotations

from .joint import Joint


def utilizations(state: dict, joint: Joint) -> list[dict]:
    """Every checked item of one state: component, id, criterion, value, limit, utilization."""
    lim = joint.limits
    out = []
    for p in state["plates"]:
        limit = lim.for_part(lim.plate_plastic_strain, p["id"])
        value = p["max_plastic_strain"]["value"]
        out.append({"component": "plate", "id": p["id"], "criterion": "plastic_strain", "value": value,
                    "limit": limit, "utilization": value / limit, "location": p["max_plastic_strain"]["location"]})
    for w in state["welds"]:
        eq = lim.for_part(lim.weld_equivalent_stress, w["id"])
        nrm = lim.for_part(lim.weld_normal_stress, w["id"])
        pl = lim.for_part(lim.weld_plastic_strain, w["id"])
        for s in w["segments"]:
            if eq is not None:
                out.append({"component": "weld", "id": w["id"], "segment": s["index"], "criterion": "equivalent_stress",
                            "value": s["sigma_eq"], "limit": eq, "utilization": s["sigma_eq"] / eq})
            if pl is not None:
                out.append({"component": "weld", "id": w["id"], "segment": s["index"], "criterion": "plastic_strain",
                            "value": s["plastic_strain"], "limit": pl, "utilization": s["plastic_strain"] / pl})
            if nrm is not None:
                out.append({"component": "weld", "id": w["id"], "segment": s["index"], "criterion": "normal_stress",
                            "value": abs(s["sigma_perp"]), "limit": nrm, "utilization": abs(s["sigma_perp"]) / nrm})
    for b in state["bolts"]:
        out += _bolt_items(b)
    return out


def _bolt_items(b: dict) -> list[dict]:
    """Bolt tension, shear and their interaction, each only where the input gives the limits it needs.

    Compression in the bolt spring is not a bolt action (the plates carry it), so tension counts from zero.
    """
    lim = b["limits"]
    ft, fv = max(b["tension"], 0.0), b["shear"]
    items = []
    if lim["tension"] is not None:
        items.append(("tension", ft, lim["tension"], ft / lim["tension"]))
    if lim["shear"] is not None:
        items.append(("shear", fv, lim["shear"], fv / lim["shear"]))
    if lim["interaction"] is not None and lim["tension"] is not None and lim["shear"] is not None:
        a, c = lim["interaction"]
        u = a * fv / lim["shear"] + c * ft / lim["tension"]
        items.append(("interaction", u, 1.0, u))
    return [{"component": "bolt", "id": b["id"], "criterion": crit, "value": value, "limit": limit, "utilization": u,
             "location": b["position"]} for crit, value, limit, u in items]


def governing(items: list[dict]) -> dict | None:
    return max(items, key=lambda x: x["utilization"]) if items else None


def attach_checks(state: dict, joint: Joint) -> dict:
    """Write utilizations into the component entries of a state and return the governing item."""
    items = utilizations(state, joint)
    by_weld: dict[str, list[dict]] = {}
    for it in items:
        if it["component"] == "weld":
            by_weld.setdefault(it["id"], []).append(it)
    for p in state["plates"]:
        it = next(i for i in items if i["component"] == "plate" and i["id"] == p["id"])
        p["utilization"] = it["utilization"]
        p["plastic_strain_limit"] = it["limit"]
    for w in state["welds"]:
        mine = by_weld.get(w["id"], [])
        for s in w["segments"]:
            s["utilization"] = max(i["utilization"] for i in mine if i["segment"] == s["index"])
        w["utilization"] = max((s["utilization"] for s in w["segments"]), default=0.0)
    for b in state["bolts"]:
        for it in items:
            if it["component"] == "bolt" and it["id"] == b["id"]:
                b["utilization"][it["criterion"]] = it["utilization"]
    gov = governing(items)
    state["max_utilization"] = gov["utilization"] if gov else 0.0
    state["governing"] = gov
    worst: dict[str, dict] = {}
    for it in items:
        key = f"{it['component']}.{it['criterion']}"
        if key not in worst or it["utilization"] > worst[key]["utilization"]:
            worst[key] = it
    state["governing_by_criterion"] = worst
    state["utilization_by_criterion"] = {k: it["utilization"] for k, it in worst.items()}
    return gov


def crossings(states: list[dict]) -> dict[str, float | None]:
    """Multiplier at which each criterion first reaches utilization 1 (None if not within the run)."""
    out: dict[str, float | None] = {}
    for key in (states[0]["utilization_by_criterion"] if states else {}):
        out[key] = None
        m0, u0 = 0.0, 0.0
        for st in states:
            m1, u1 = st["multiplier"], st["utilization_by_criterion"][key]
            if u1 >= 1.0:
                out[key] = m0 + (1.0 - u0) / (u1 - u0) * (m1 - m0) if u1 > u0 else m1
                break
            m0, u0 = m1, u1
    return out


def _lerp(a, b, t):
    if isinstance(a, dict):
        return {k: _lerp(a[k], b[k], t) if k in b else a[k] for k in a}
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [_lerp(x, y, t) for x, y in zip(a, b)]
    if isinstance(a, float) and isinstance(b, float):
        return a + (b - a) * t
    return b  # ids, element numbers, locations: taken from the failing increment


def _zero(a):
    if isinstance(a, dict):
        return {k: _zero(v) for k, v in a.items()}
    if isinstance(a, list):
        return [_zero(v) for v in a]
    return 0.0 if isinstance(a, float) else a


def find_limit(states: list[dict]) -> tuple[dict | None, dict | None]:
    """The criterion that reaches utilization 1 first. Returns (interpolated state, crossing info) or (None, None)."""
    hits = {k: m for k, m in crossings(states).items() if m is not None}
    if not hits:
        return None, None
    key = min(hits, key=hits.get)
    i = next(k for k, st in enumerate(states) if st["utilization_by_criterion"][key] >= 1.0)
    st = states[i]
    prev = states[i - 1] if i > 0 else {**_zero(st), "multiplier": 0.0, "utilization_by_criterion": {key: 0.0}}
    m0, m1 = prev["multiplier"], st["multiplier"]
    limit_state = _lerp(prev, st, (hits[key] - m0) / (m1 - m0) if m1 > m0 else 1.0)
    limit_state["multiplier"] = hits[key]
    info = {"multiplier": hits[key], "governing": st["governing_by_criterion"][key], "bracket": [m0, m1],
            "bracket_utilization": [prev["utilization_by_criterion"][key], st["utilization_by_criterion"][key]]}
    return limit_state, info
