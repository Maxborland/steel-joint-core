"""Comparable numbers from a run: limit multiplier, governing item, bolt-row forces at multiplier 1, deviations.

Works on the core's result.json (reference runs) and on the documents harness.analyze_timed writes.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# reference = core defaults (end_plate(): mesh 40/12/6/5, 26 increments, max 1.3); lap: lap_joint() defaults
REFERENCES = {
    "ep_164": REPO / "runs" / "ep_verify" / "ep_164" / "result.json",
    # same deck, 12 increments up to 1.2 (examples/end_plate/sensitivity.py "base"); the brief's reference multiplier
    "ep_164_s12": REPO / "runs" / "ep_sensitivity" / "ep_164_base" / "result.json",
    "ep_3": REPO / "runs" / "ep_verify" / "ep_3" / "result.json",
    "lap_L200": REPO / "runs" / "verify_contact" / "lap_L200" / "result.json",
}
M_CBFEM = {"ep_164": 382.0, "ep_3": 124.0}


def at(history: list[dict], m: float, value) -> float | None:
    """Linear interpolation of value(history item) at multiplier m, as examples/end_plate/verify.py does."""
    prev_m, prev_v = 0.0, 0.0
    for h in history:
        v = value(h)
        if h["multiplier"] >= m - 1e-9:
            return prev_v + (m - prev_m) / (h["multiplier"] - prev_m) * (v - prev_v)
        prev_m, prev_v = h["multiplier"], v
    return None


def summarize(doc: dict) -> dict:
    lim = doc.get("limit") or {}
    gov = lim.get("governing") or {}
    hist = doc["history"]
    n_bolts = len(hist[0]["bolts"]) if hist else 0
    rows = [at(hist, 1.0, lambda h, k=k: 2 * h["bolts"][k]["tension"] / 1000) for k in range(n_bolts)]
    mesh = doc.get("mesh") or doc.get("solver", {}).get("mesh", {})
    seconds = doc["timings"]["total"] if "timings" in doc else doc["solver"]["seconds"]
    return {"multiplier": lim.get("multiplier"),
            "governing": " ".join(str(gov[k]) for k in ("component", "id", "criterion") if gov.get(k) is not None)
            + (f" seg {gov['segment']}" if gov.get("segment") is not None else ""),
            "rows_at_1_kN": rows, "nodes": mesh.get("nodes"), "seconds": seconds,
            "increments": len(hist)}


def reference(case: str) -> dict:
    return summarize(json.loads(REFERENCES[case].read_text(encoding="utf-8")))


def deviation(s: dict, ref: dict) -> dict:
    d = {"multiplier_pct": None, "rows_pct": []}
    if s["multiplier"] is not None and ref["multiplier"] is not None:
        d["multiplier_pct"] = 100 * (s["multiplier"] / ref["multiplier"] - 1)
    for a, b in zip(s["rows_at_1_kN"], ref["rows_at_1_kN"]):
        d["rows_pct"].append(None if a is None or b is None or abs(b) < 1e-6 else 100 * (a / b - 1))
    d["governing_same"] = s["governing"] == ref["governing"]
    return d
