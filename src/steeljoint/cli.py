"""Command line: `python -m steeljoint run|validate ...`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .joint import InputError, parse_joint
from .pipeline import analyze

DESCRIPTION = """Расчётное ядро стальных узлов: CalculiX на объёмной модели или собственный оболочечный решатель.

Команды:
  run       собрать МКЭ-модель узла, рассчитать её (analysis.solver или --solver) и записать result.json
  validate  проверить входной файл и перечислить ошибки

Входной файл: JSON, единицы мм, Н, МПа (формат описан в docs/core.md).
Режим задаётся во входе, analysis.mode:
  forces  усилия в компонентах при заданном сочетании, приложенном как есть (max_multiplier здесь не задаётся)
  limit   пропорциональное увеличение сочетания до первого предельного состояния, нагрузка растёт до
          max_multiplier; выводится предельный множитель и определяющий компонент.
Ключ --mode переопределяет режим из файла.
"""


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(f"файл не найден: {path}")
    except json.JSONDecodeError as e:
        raise SystemExit(f"{path}: это не JSON (строка {e.lineno}, позиция {e.colno}: {e.msg})")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="steeljoint", description=DESCRIPTION,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="рассчитать узел", description="Рассчитать узел и записать <out>/result.json. "
                         "В той же папке остаются model.inp, model.dat и журнал ccx (model.log).")
    run.add_argument("input", type=Path, help="входной JSON")
    run.add_argument("--out", type=Path, required=True, help="папка для модели и результатов")
    run.add_argument("--mode", choices=("forces", "limit"), help="переопределить analysis.mode")
    run.add_argument("--threads", type=int, help="переопределить analysis.threads")
    run.add_argument("--solver", choices=("ccx", "shell"),
                     help="переопределить analysis.solver: ccx (объёмная модель, CalculiX) или shell "
                          "(оболочки, быстрый решатель ядра)")
    val = sub.add_parser("validate", help="проверить входной файл",
                         description="Проверить входной файл без расчёта. Код возврата 0, если ошибок нет.")
    val.add_argument("input", type=Path, help="входной JSON")
    args = ap.parse_args(argv)

    data = _load(args.input)
    if args.cmd == "validate":
        try:
            joint = parse_joint(data)
        except InputError as e:
            print(f"{args.input}: найдено ошибок: {len(e.errors)}")
            for msg in e.errors:
                print(f"  - {msg}")
            return 1
        print(f"{args.input}: ошибок нет. Деталей {len(joint.plates)}, швов {len(joint.welds)}, "
              f"болтов {len(joint.bolts)}, контактов {len(joint.contacts)}, закреплений {len(joint.supports)}, "
              f"режим {joint.analysis.mode}.")
        return 0

    an = data.setdefault("analysis", {})
    if args.mode:
        if args.mode == "forces" and an.get("mode", "forces") != "forces" and an.pop("max_multiplier", 1.0) != 1.0:
            print("--mode forces: max_multiplier из файла относится к режиму limit и не применяется, сочетание "
                  "прикладывается как есть", file=sys.stderr)
        an["mode"] = args.mode
    if args.threads:
        an["threads"] = args.threads
    if args.solver:
        an["solver"] = args.solver
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        doc = analyze(data, args.out)
    except InputError as e:
        print("Ошибки во входном файле:", file=sys.stderr)
        for msg in e.errors:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Модель не собрана: {e}", file=sys.stderr)
        return 1
    out = args.out / "result.json"
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    lim = doc.get("limit")
    summary = f"{doc['status']}"
    if lim and lim.get("multiplier") is not None:
        g = lim["governing"]
        summary += f", предельный множитель {lim['multiplier']:.4f}, определяет {g['component']} {g['id']} ({g['criterion']})"
    elif "multiplier" in doc:
        summary += f", множитель {doc['multiplier']:.4f}, max использование {doc['max_utilization']:.3f}"
    print(f"{summary}. Результат: {out}")
    return 0 if doc["status"] in ("ok", "limit_reached", "limit_not_reached") else 2
