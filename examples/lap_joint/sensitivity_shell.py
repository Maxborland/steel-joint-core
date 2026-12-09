"""Sensitivity of the shell-solver lap-joint resistances to what the IDEA page does not give in numbers.

Run:  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/Scripts/python.exe examples/lap_joint/sensitivity_shell.py STUDY
      STUDY = hardening | geometry | grouped   (options: --only T100 L50 ..., --json out)

hardening: weld hardening values on the rows of the chosen scheme (the calibration of WELD_HARDENING_SHELL);
geometry:  one dimension at a time changed from SCHEME_SHELL (cover width = distance of the parallel welds, main
           plate margin, free lengths, clamp of the cover end) at the chosen hardening;
grouped:   cover width / main plate margin variants on table 4.1.3, where the plates must not yield before the weld.
Printed: deviation from IDEA in % per row and variant, and the governing component when it is not the weld.
The JSON file is rewritten after every run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cases import SCHEME_SHELL, WELD_HARDENING_SHELL  # noqa: E402
from verify_shell import REPO, name, rows, run_row  # noqa: E402

STUDIES = {
    "hardening": {
        "rows": None, "tables": ("4.1.2",),
        "variants": {f"h={h:g}": {"hardening": h} for h in (0.0, 10.0, 21.0, 42.0, 210.0)},
    },
    "geometry": {
        "rows": ("L50", "L100", "L200", "L400", "T100", "T300", "T100L100", "T300L300"), "tables": None,
        "variants": {
            "схема": {},
            "B=300": {"geometry": {"cover_width": 300.0}},
            "B=800": {"geometry": {"cover_width": 800.0}},
            "поля 25": {"geometry": {"main_margin": 25.0}},
            "поля 250": {"geometry": {"main_margin": 250.0}},
            "накл. 50": {"geometry": {"cover_free": 50.0}},
            "накл. 400": {"geometry": {"cover_free": 400.0}},
            "осн. 100": {"geometry": {"main_free": 100.0}},
            "осн. 500": {"geometry": {"main_free": 500.0}},
            "торец ux,uy": {"geometry": {"clamp_dofs": ("ux", "uy")}},
            "контакт": {"contact": True},
        },
    },
    "grouped": {
        "rows": None, "tables": ("4.1.3",),
        "variants": {
            "B=Lt": {"geometry": {"cover_width": None}},
            "схема": {},
            "схема, поля 250": {"geometry": {"main_margin": 250.0}},
        },
    },
}


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=STUDIES)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--variants", nargs="*", help="только эти варианты")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    st = STUDIES[args.study]
    path = args.json or REPO / f"runs/verify_shell/sensitivity_{args.study}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    picked = [r for r in rows() if (st["tables"] is None or r[0] in st["tables"])
              and (st["rows"] is None or name(r[1], r[2]) in st["rows"])
              and (not args.only or name(r[1], r[2]) in args.only)]
    variants = {k: v for k, v in st["variants"].items() if not args.variants or k in args.variants}
    print(f"схема {SCHEME_SHELL}, упрочнение шва {WELD_HARDENING_SHELL:g} МПа, если вариант его не меняет")
    print(f"{'случай':10} {'IDEA':>6} " + " ".join(f"{k:>16}" for k in variants))
    out = []
    for row in picked:
        cells = []
        for k, v in variants.items():
            v = {"hardening": WELD_HARDENING_SHELL, **v}
            rec = run_row(*row, **{kk: vv for kk, vv in v.items()})
            rec["variant"] = k
            out.append(rec)
            path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            if rec["ours"] is None:
                cells.append(f"{rec['status'][:16]:>16}")
            else:
                tag = "" if rec.get("governing_component") == "weld" else " пл."
                cells.append(f"{100 * (rec['ours'] / rec['IDEA'] - 1):+7.1f}%{tag:4} {rec['seconds']:3.0f}с")
        print(f"{name(row[1], row[2]):10} {row[4]:6.0f} " + " ".join(cells), flush=True)
    print(f"результаты: {path}")


if __name__ == "__main__":
    main()
