"""HTML report over result.json: python -m steeljoint.report <result.json> --out <report.html>.

Shows only what the result file holds; computes nothing structural. Every section reads the document
defensively, so a result from an older or newer schema still renders and a missing section says so.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import math
import sys
from functools import partial
from pathlib import Path

from matplotlib.figure import Figure

DASH = "—"
EXPECTED_UNITS = {"length": "mm", "force": "N", "stress": "MPa", "moment": "N*mm"}

STATUS = {"ok": "расчёт выполнен", "limit_reached": "предел достигнут",
          "limit_not_reached": "предел не достигнут", "solver_stopped": "решатель остановился"}
MODE = {"forces": "усилия при заданном сочетании", "limit": "предельный множитель сочетания"}
COMPONENT = {"plate": "пластина", "weld": "шов", "bolt": "болт", "contact": "контакт"}
CRITERION = {"plastic_strain": "εpl", "equivalent_stress": "σw,Ed", "normal_stress": "|σ⊥|",
             "tension": "Ft", "shear": "Fv", "interaction": "Ft + Fv"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STYLES = ["-", "--", "-.", ":"]


# ---------- reading and formatting at the boundary ----------

def _num(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def _fmt(x, digits: int, scale: float = 1.0) -> str:
    v = _num(x)
    if v is None:
        return DASH
    s = f"{v * scale:.{digits}f}"
    if float(s) == 0.0:
        s = s.lstrip("-")
    return s.replace("-", "−")


kn = partial(_fmt, digits=2, scale=1e-3)
knm = partial(_fmt, digits=3, scale=1e-6)
mpa = mm = partial(_fmt, digits=1)
strain = partial(_fmt, digits=2, scale=100.0)
util = partial(_fmt, digits=1, scale=100.0)
mult = partial(_fmt, digits=3)


def sci(x) -> str:
    v = _num(x)
    return DASH if v is None else f"{v:.1e}".replace("-", "−")


def _e(x) -> str:
    return html.escape(str(x)) if x is not None else DASH


def _list(x) -> list:
    return x if isinstance(x, list) else []


def _dict(x) -> dict:
    return x if isinstance(x, dict) else {}


def _vec(v, f) -> list[str]:
    v = v if isinstance(v, list) and len(v) == 3 else [None] * 3
    return [f(c) for c in v]


def _point(p) -> str:
    return "(" + ", ".join(_vec(p, mm)) + ")" if isinstance(p, list) and len(p) == 3 else DASH


def passes(u) -> bool | None:
    """Status is read from the utilization as displayed (0.1 %), so a printed 100.0 % never reads as failed."""
    v = _num(u)
    return None if v is None else round(v * 100.0, 1) <= 100.0


def status_cell(u) -> str:
    ok = passes(u)
    if ok is None:
        return DASH
    return '<span class="ok">✓ выполнено</span>' if ok else '<span class="fail">✗ не выполнено</span>'


def criterion_text(key) -> str:
    """Plain text, for chart legends only: never put the result into HTML."""
    if not key:
        return DASH
    comp, _, crit = str(key).rpartition(".")
    name = CRITERION.get(crit, crit)
    return f"{name} ({COMPONENT.get(comp, comp)})" if comp else name


def criterion_label(key) -> str:
    return _e(criterion_text(key))


def criterion_value(crit: str | None, v) -> str:
    crit = crit or ""
    if "strain" in crit:
        return strain(v) + " %" if _num(v) is not None else DASH
    if "stress" in crit:
        return mpa(v) + " МПа" if _num(v) is not None else DASH
    if crit in ("tension", "shear"):
        return kn(v) + " кН" if _num(v) is not None else DASH
    return _fmt(v, 3)


def describe(item) -> str:
    """'шов transverse, участок 0: σw,Ed' for a governing item."""
    item = _dict(item)
    if not item:
        return DASH
    out = f"{COMPONENT.get(item.get('component'), _e(item.get('component')))} {_e(item.get('id'))}"
    if item.get("segment") is not None:
        out += f", участок {_e(item.get('segment'))}"
    return out + f": {CRITERION.get(item.get('criterion'), _e(item.get('criterion')))}"


# ---------- html pieces ----------

def table(headers: list[str], rows: list[list[str]], row_ids: list[str | None] | None = None,
          caption: str | None = None) -> str:
    head = "".join(f'<th scope="col">{h}</th>' for h in headers)
    body = []
    for i, cells in enumerate(rows):
        rid = row_ids[i] if row_ids and row_ids[i] else None
        attr = f' id="{_e(rid)}"' if rid else ""
        body.append(f"<tr{attr}><th scope=\"row\">{cells[0]}</th>" + "".join(f"<td>{c}</td>" for c in cells[1:]) + "</tr>")
    cap = f"<caption>{caption}</caption>" if caption else ""
    return f"<table>{cap}<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def absent(what: str) -> str:
    return f'<p class="absent">В файле результата нет раздела «{what}».</p>'


def section(anchor: str, title: str, body: str) -> str:
    return f'<section id="{anchor}"><h2>{title}</h2>{body}</section>'


def figure(fig: Figure, alt: str, caption: str) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    share = round(100 * fig.get_figwidth() / 6.7)  # same type size in every chart
    return (f'<figure><img src="data:image/png;base64,{data}" alt="{_e(alt)}" style="width:{share}%">'
            f"<figcaption>{caption}</figcaption></figure>")


def _axes(width: float = 6.7, height: float = 2.6):
    fig = Figure(figsize=(width, height))
    ax = fig.subplots()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e3e3e3", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, colors="#333333")
    return fig, ax


# ---------- sections ----------

def header(doc: dict, source: str | None) -> str:
    solver = _dict(doc.get("solver"))
    mesh = _dict(solver.get("mesh"))
    types = ", ".join(f"{_e(k)}: {_e(v)}" for k, v in _dict(mesh.get("element_types")).items()) or DASH
    conv = doc.get("converged")
    items = [
        ("Режим", _e(MODE.get(doc.get("mode"), doc.get("mode")))),
        ("Сочетание", _e(doc.get("combination"))),
        ("Статус", _e(STATUS.get(doc.get("status"), doc.get("status")))),
        ("Решатель сошёлся", DASH if conv is None else ("да" if conv else "нет")),
        ("Дата расчёта", _e(doc["created"]) if doc.get("created") else "в файле не указана"),
        ("Решатель", f"{_e(solver.get('program'))} {_e(solver.get('version'))}" if solver else DASH),
        ("Сообщение решателя", _e(solver.get("message")) if solver.get("message") else DASH),
        ("Приращений с выводом", _e(solver.get("output_increments"))),
        ("Время расчёта, с", _fmt(solver.get("seconds"), 1)),
        ("Потоков", _e(solver.get("threads"))),
        ("Модель шва", _e(solver.get("weld_model"))),
        ("Сетка", f"узлов {_e(mesh.get('nodes'))}, элементов {_e(mesh.get('elements'))} ({types}); "
                  f"в пластинах {_e(mesh.get('plate_elements'))}, в швах {_e(mesh.get('weld_elements'))}"
         if mesh else DASH),
        ("Параметры сетки", f"размер {mm(mesh.get('size'))} мм, у швов {mm(mesh.get('weld_size'))} мм, "
                            f"слоёв по толщине пластин {_e(mesh.get('plate_layers'))} ({_e(mesh.get('plate_element'))}), "
                            f"делений шва {_e(mesh.get('weld_divisions'))}" if mesh else DASH),
        ("Файл результата", _e(source) if source else DASH),
        ("Версия схемы", _e(doc.get("schema_version"))),
    ]
    dl = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in items)
    return f"<header><h1>Расчёт узла {_e(doc.get('joint'))}</h1><dl class=\"meta\">{dl}</dl></header>"


def banners(doc: dict) -> str:
    out = []
    limit = _dict(doc.get("limit"))
    note = _e(doc["note"]) if doc.get("note") else None
    if doc.get("converged") is False:
        msg = _dict(doc.get("solver")).get("message")
        text = "CalculiX не дошёл до конца шага нагрузки"
        text += f" (сообщение: {_e(msg)})." if msg else "."
        if note:
            text += f" Ядро: {note}."
        elif doc.get("mode") == "limit" and _num(limit.get("multiplier")) is None:
            text += (f" Предельное состояние не достигнуто. Последний сошедшийся множитель "
                     f"{mult(limit.get('last_converged_multiplier'))} не является сопротивлением узла;"
                     " все значения ниже относятся к этому приращению.")
        elif doc.get("mode") != "limit":
            text += (f" Значения ниже относятся к последнему сошедшемуся приращению (множитель "
                     f"{mult(doc.get('multiplier'))}), а не к полной нагрузке сочетания.")
        out.append(text)
    elif doc.get("status") == "limit_not_reached":
        text = f"Ядро: {note}." if note else (f"Ни одно предельное состояние не достигнуто до множителя "
                                               f"{mult(doc.get('multiplier'))}.")
        out.append(text + " Это верхняя граница расчёта, а не сопротивление узла.")
    elif doc.get("converged") is None:
        out.append("В файле нет сведений о сходимости решателя.")
    if note and doc.get("converged") is not False and doc.get("status") != "limit_not_reached":
        out.append(f"Ядро: {note}.")
    units = doc.get("units")
    if isinstance(units, dict) and units != EXPECTED_UNITS:
        out.append(f"Единицы в файле ({_e(units)}) отличаются от ожидаемых ({_e(EXPECTED_UNITS)}); "
                   "отчёт пересчитывает значения как из Н, МПа, мм, и они могут быть неверны.")
    return "".join(f'<div class="alert" role="alert"><strong>Внимание.</strong> {t}</div>' for t in out)


def _best(items, key):
    scored = [(v, it) for it in items if (v := _num(key(it))) is not None]
    return max(scored, key=lambda p: p[0]) if scored else (None, items[0] if items else None)


def _plate_line(plates: list, gov: dict) -> list[str] | None:
    u, p = _best(plates, lambda p: p.get("utilization"))
    return [_e(p.get("id")), "εpl", criterion_value("plastic_strain", _dict(p.get("max_plastic_strain")).get("value")),
            criterion_value("plastic_strain", p.get("plastic_strain_limit")), util(u), status_cell(u)]


def _bolt_line(bolts: list, gov: dict) -> list[str] | None:
    pairs = [(b, c) for b in bolts for c in _dict(b.get("utilization"))]
    u, (b, crit) = _best(pairs, lambda bc: bc[0]["utilization"][bc[1]]) if pairs else (None, (None, None))
    if u is None:
        return None
    value = b.get(crit) if crit in ("tension", "shear") else None
    return [_e(b.get("id")), CRITERION.get(crit, _e(crit)), criterion_value(crit, value),
            criterion_value(crit, _dict(b.get("limits")).get(crit)), util(u), status_cell(u)]


def _weld_line(welds: list, gov: dict) -> list[str] | None:
    pairs = [(w, _dict(s)) for w in welds for s in _list(w.get("segments"))]
    u, (w, s) = _best(pairs, lambda ws: ws[1].get("utilization")) if pairs else (None, (None, None))
    if u is None:
        return None
    # welds[] carry no limits; criterion, value and limit are known only when this segment governs the joint
    same = gov.get("component") == "weld" and gov.get("id") == w.get("id") and gov.get("segment") == s.get("index")
    crit = gov.get("criterion") if same else None
    return [f"{_e(w.get('id'))}, участок {_e(s.get('index'))}", CRITERION.get(crit, DASH) if crit else DASH,
            criterion_value(crit, gov.get("value")) if same else DASH,
            criterion_value(crit, gov.get("limit")) if same else DASH, util(u), status_cell(u)]


def _contact_line(contacts: list, gov: dict) -> list[str] | None:
    fn, c = _best(contacts, lambda c: c.get("normal_force"))
    return [_e(c.get("id")), "Fn max", kn(fn) + " кН" if fn is not None else DASH, DASH, DASH, "справочно"]


SUMMARY_LINES = [("plates", "Пластины", _plate_line), ("bolts", "Болты", _bolt_line), ("welds", "Швы", _weld_line),
                 ("contacts", "Контакт (справочно)", _contact_line)]


def summary(doc: dict) -> str:
    parts = []
    mode = doc.get("mode")
    limit = _dict(doc.get("limit"))
    if mode == "limit":
        m = _num(limit.get("multiplier"))
        if m is not None:
            br = _list(limit.get("bracket")) + [None, None]
            bu = _list(limit.get("bracket_utilization")) + [None, None]
            parts.append(
                f'<p class="headline">Предельный множитель α = {mult(m)}</p>'
                f"<p>Определяет: {describe(limit.get('governing'))}. "
                f"Найден линейной интерполяцией между приращениями с множителями "
                f"{mult(br[0])} и {mult(br[1])} (использование {util(bu[0])} % и {util(bu[1])} %). "
                f"Решатель сошёлся: {'да' if doc.get('converged') else 'нет'}.</p>")
        else:
            parts.append(f'<p class="headline">Предельный множитель не определён</p>'
                         f"<p>Последний сошедшийся множитель {mult(limit.get('last_converged_multiplier'))}; "
                         "это не сопротивление узла.</p>")
        byc = _dict(limit.get("by_criterion"))
        if byc:
            rows = [[criterion_label(k), mult(v) if _num(v) is not None else "не достигнут"] for k, v in byc.items()]
            parts.append(table(["Критерий", "Множитель, при котором использование достигает 100 %"], rows,
                               caption="Множитель достижения предела по каждому критерию отдельно"))
    else:
        parts.append(f'<p class="headline">Множитель сочетания {mult(doc.get("multiplier"))}</p>')
    parts.append(f"<p>Наибольшее использование в отчётном состоянии {util(doc.get('max_utilization'))} %; "
                 f"определяет {describe(doc.get('governing'))}.</p>")

    gov = _dict(doc.get("governing"))
    rows, ids = [], []
    for key, label, line in SUMMARY_LINES:
        items = _list(doc.get(key))
        cells = line(items, gov) if items else None
        what = "нет в файле" if key not in doc else "использование не задано" if items else "в узле нет"
        rows.append([label, *(cells or [what] + [DASH] * 5)])
        ids.append(f"summary-{key}")

    parts.append(table(["Группа", "Определяющий элемент", "Критерий", "Значение", "Предел", "Использование, %",
                        "Статус"], rows, ids, caption="Сводка проверок в отчётном состоянии"))
    if "welds" in doc and _list(doc["welds"]) and gov.get("component") != "weld":
        parts.append('<p class="small">Критерий, значение и предел шва в файле есть только для определяющей '
                     "проверки узла; здесь определяет не шов, поэтому показано только использование.</p>")
    return section("summary", "1. Сводка проверок", "".join(parts))


def plates_section(doc: dict) -> str:
    if "plates" not in doc:
        return section("plates", "2. Пластины", absent("пластины"))
    plates = _list(doc["plates"])
    if not plates:
        return section("plates", "2. Пластины", "<p>Пластин в узле нет.</p>")
    rows = []
    for p in plates:
        vm, pe = _dict(p.get("max_von_mises")), _dict(p.get("max_plastic_strain"))
        rows.append([_e(p.get("id")), mpa(vm.get("value")), strain(pe.get("value")), strain(p.get("plastic_strain_limit")),
                     util(p.get("utilization")), status_cell(p.get("utilization")), _point(pe.get("location"))])
    return section("plates", "2. Пластины", table(
        ["Деталь", "σvM max, МПа", "εpl max, %", "Предел εpl, %", "Использование, %", "Статус",
         "Место εpl max (x, y, z), мм"], rows, [f"plate-{p.get('id')}" for p in plates]))


def bolts_section(doc: dict) -> str:
    if "bolts" not in doc:
        return section("bolts", "3. Болты", absent("болты"))
    bolts = _list(doc["bolts"])
    if not bolts:
        return section("bolts", "3. Болты", "<p>Болтов в узле нет.</p>")
    rows = []
    for b in bolts:
        u = _dict(b.get("utilization"))
        worst = max((v for v in u.values() if _num(v) is not None), default=None)
        rows.append([_e(b.get("id")), mm(b.get("diameter")), kn(b.get("tension")), kn(b.get("shear")),
                     kn(b.get("preload")), util(u.get("tension")), util(u.get("shear")), util(u.get("interaction")),
                     status_cell(worst)])
    out = table(["Болт", "d, мм", "Ft, кН", "Fv, кН", "Fp, кН", "Ut, %", "Uv, %", "Ut+v, %", "Статус"], rows,
                [f"bolt-{b.get('id')}" for b in bolts])
    named = [(str(b.get("id")), _num(b.get("tension"))) for b in bolts]
    named = [(n, v) for n, v in named if v is not None]
    if named:
        fig, ax = _axes(width=min(6.7, 2.0 + 0.45 * len(named)), height=2.2)
        ax.bar([n for n, _ in named], [v / 1000 for _, v in named], color=SERIES[0], width=0.5)
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_ylabel("Ft, кН", fontsize=8)
        ax.set_xlabel("болт", fontsize=8)
        alt = "Растяжение болтов, кН: " + "; ".join(f"{n} {kn(v)}" for n, v in named)
        out += figure(fig, alt, "Растяжение болтов (положительное значение означает растяжение). Значения в таблице выше.")
    return section("bolts", "3. Болты", out)


def _weld_chart(w: dict) -> str:
    segs = [s for s in _list(w.get("segments")) if _num(s.get("s_from")) is not None and _num(s.get("s_to")) is not None]
    if not segs:
        return ""
    fig, ax = _axes()
    series = [("sigma_eq", "σw,Ed"), ("sigma_perp", "σ⊥"), ("tau_perp", "τ⊥"), ("tau_par", "τ∥")]
    for i, (key, label) in enumerate(series):
        xs, ys = [], []
        for s in segs:
            v = _num(s.get(key))
            xs += [s["s_from"], s["s_to"]]
            ys += [v if v is not None else math.nan] * 2
        ax.plot(xs, ys, color=SERIES[i], linestyle=STYLES[i], linewidth=2.0 if i == 0 else 1.4, label=label)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("координата вдоль шва s, мм", fontsize=8)
    ax.set_ylabel("напряжение, МПа", fontsize=8)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    eq = [(s.get("index"), _num(s.get("sigma_eq"))) for s in segs if _num(s.get("sigma_eq")) is not None]
    alt = f"Напряжения по участкам шва {w.get('id')} вдоль длины."
    if eq:
        top = max(eq, key=lambda p: p[1])
        alt += (f" σw,Ed от {mpa(min(v for _, v in eq))} до {mpa(top[1])} МПа, наибольшее на участке {top[0]}."
                " Все значения в таблице по участкам.")
    return figure(fig, alt, f"Шов {_e(w.get('id'))}: напряжения в расчётном сечении по участкам "
                            "(среднее по участку, ступенчатая линия)")


def welds_section(doc: dict) -> str:
    title = "4. Сварные швы"
    if "welds" not in doc:
        return section("welds", title, absent("швы"))
    welds = _list(doc["welds"])
    if not welds:
        return section("welds", title, "<p>Швов в узле нет.</p>")
    rows = []
    for w in welds:
        _, s = _best(_list(w.get("segments")), lambda s: s.get("utilization"))
        s = _dict(s)
        rows.append([_e(w.get("id")), " – ".join(_e(p) for p in _list(w.get("parts"))) or DASH, mm(w.get("throat")),
                     mm(w.get("length")), f"{_e(s.get('index'))} ({mm(s.get('s_from'))}–{mm(s.get('s_to'))})" if s else DASH,
                     mpa(s.get("sigma_perp")), mpa(s.get("tau_perp")), mpa(s.get("tau_par")), mpa(s.get("sigma_eq")),
                     strain(s.get("plastic_strain")), util(s.get("utilization")), status_cell(s.get("utilization"))])
    out = table(["Шов", "Детали A – B", "a, мм", "L, мм", "Участок (s, мм)", "σ⊥, МПа", "τ⊥, МПа", "τ∥, МПа",
                 "σw,Ed, МПа", "εpl, %", "U, %", "Статус"], rows, [f"weld-{w.get('id')}" for w in welds],
                caption="Определяющий участок каждого шва (наибольшее использование)")
    for w in welds:
        force = _vec(w.get("force"), kn)
        pe = _dict(w.get("max_plastic_strain"))
        out += (f"<h3>Шов {_e(w.get('id'))}</h3>"
                f"<p>Сила от детали A на шов (глобальные оси), кН: Fx = {force[0]}, Fy = {force[1]}, Fz = {force[2]}. "
                f"Наибольшая εpl в шве {strain(pe.get('value'))} %, место {_point(pe.get('location'))} мм.</p>")
        out += _weld_chart(w)
        segs = _list(w.get("segments"))
        if segs:
            srows = [[_e(s.get("index")), mm(s.get("s_from")), mm(s.get("s_to")), mpa(s.get("sigma_perp")),
                      mpa(s.get("tau_perp")), mpa(s.get("tau_par")), mpa(s.get("sigma_eq")), strain(s.get("plastic_strain")),
                      util(s.get("utilization")), status_cell(s.get("utilization"))] for s in segs]
            out += (f"<details><summary>Все участки шва {_e(w.get('id'))} ({len(segs)})</summary>"
                    + table(["Участок", "s от, мм", "s до, мм", "σ⊥, МПа", "τ⊥, МПа", "τ∥, МПа", "σw,Ed, МПа", "εpl, %",
                             "U, %", "Статус"], srows) + "</details>")
    return section("welds", title, out)


def contacts_section(doc: dict) -> str:
    title = "5. Контактные реакции"
    if "contacts" not in doc:
        return section("contacts", title, absent("контакт"))
    contacts = _list(doc["contacts"])
    if not contacts:
        return section("contacts", title, "<p>Контактных поверхностей в узле нет.</p>")
    rows = [[_e(c.get("id")), kn(c.get("normal_force")), kn(c.get("shear_force")), *_vec(c.get("force_vector"), kn),
             _fmt(c.get("area_in_contact"), 0), _fmt(c.get("max_opening"), 3)] for c in contacts]
    return section("contacts", title, table(["Контакт", "Fn, кН", "Fs, кН", "Fx, кН", "Fy, кН", "Fz, кН",
                                             "Площадь в контакте, мм²", "Раскрытие, мм"], rows, [f"contact-{c.get('id')}" for c in contacts]))


def equilibrium_section(doc: dict) -> str:
    title = "6. Проверка равновесия"
    out = ""
    if "equilibrium" in doc:
        eq = _dict(doc["equilibrium"])
        out += table(["Величина", "Fx, кН", "Fy, кН", "Fz, кН", "Mx, кН·м", "My, кН·м", "Mz, кН·м"], [
            ["Приложенная нагрузка", *_vec(eq.get("applied_force"), kn), *_vec(eq.get("applied_moment_about_origin"), knm)],
            ["Сумма реакций", *_vec(eq.get("reaction_force"), kn), *_vec(eq.get("reaction_moment_about_origin"), knm)],
        ], caption="Моменты относительно начала координат")
        rows = [["Реакции: силы", sci(eq.get("reaction_force_error"))],
                ["Реакции: моменты", sci(eq.get("reaction_moment_error"))]]
        rows += [[f"Силы на деталь {_e(k)}", sci(v)] for k, v in _dict(eq.get("part_force_residual")).items()]
        rows += [["Силы шва (от A плюс от B)", sci(eq.get("weld_force_residual"))],
                 ["Наибольшая", sci(eq.get("max_error"))]]
        out += table(["Невязка", "Относительная величина"], rows, caption="Относительные невязки равновесия")
    else:
        out += absent("равновесие")
    if "supports" in doc:
        sup = _list(doc["supports"])
        if sup:
            out += table(["Закрепление", "Деталь", "Rx, кН", "Ry, кН", "Rz, кН", "Mx, кН·м", "My, кН·м", "Mz, кН·м"],
                         [[_e(s.get("id")), _e(s.get("part")), *_vec(s.get("force"), kn),
                           *_vec(s.get("moment_about_origin"), knm)] for s in sup],
                         caption="Реакции закреплений (моменты относительно начала координат)")
    else:
        out += absent("закрепления")
    return section("equilibrium", title, out)


HISTORY_CAP = 200.0


def history_section(doc: dict) -> str:
    title = "7. Использование по критериям при росте нагрузки"
    if "history" not in doc:
        return section("history", title, absent("история нагружения"))
    hist = [h for h in _list(doc["history"]) if isinstance(h, dict) and _num(h.get("multiplier")) is not None]
    if len(hist) < 2:
        return section("history", title, "<p>В истории меньше двух приращений, график не строится.</p>")
    keys: list[str] = []
    for h in hist:
        keys += [k for k in _dict(h.get("by_criterion")) if k not in keys]
    series = {k: [_num(_dict(h.get("by_criterion")).get(k)) for h in hist] for k in keys}
    if not series:
        series = {"max": [_num(h.get("max_utilization")) for h in hist]}
    xs = [h["multiplier"] for h in hist]
    fig, ax = _axes(height=3.0)
    clipped = False
    for i, (k, ys) in enumerate(series.items()):
        vals = [y * 100.0 if y is not None else math.nan for y in ys]
        clipped |= any(v > HISTORY_CAP for v in vals if not math.isnan(v))
        ax.plot(xs, vals, color=SERIES[i % len(SERIES)], linestyle=STYLES[i % len(STYLES)], linewidth=1.6,
                label="наибольшее использование" if k == "max" else criterion_text(k))
    ax.axhline(100.0, color="#b00020", linewidth=1.0)
    ax.text(xs[0], 102, "предел 100 %", fontsize=7, color="#b00020", va="bottom")
    lm = _num(_dict(doc.get("limit")).get("multiplier"))
    if lm is not None:
        ax.axvline(lm, color="#333333", linewidth=0.8, linestyle="--")
        ax.text(lm, 4, f" α = {mult(lm)}", fontsize=7, color="#333333")
    ax.set_ylim(0, HISTORY_CAP if clipped else None)
    ax.set_xlim(0, max(xs))
    ax.set_xlabel("множитель нагрузки α", fontsize=8)
    ax.set_ylabel("использование, %", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    caption = "Использование по каждому критерию в выведенных приращениях; красная линия означает предел 100 %."
    if clipped:
        caption += f" Ось обрезана на {HISTORY_CAP:.0f} %, значения выше не показаны."
    alt = (f"График использования по критериям при множителе от {mult(xs[0])} до {mult(xs[-1])}. "
           + ("Множитель достижения 100 % по каждому критерию приведён в таблице сводки." if doc.get("mode") == "limit"
              else ""))
    return section("history", title, figure(fig, alt, caption))


LEGEND = [
    ("α", "множитель нагрузки: доля заданного сочетания"),
    ("U", "использование: значение, делённое на предел из входного файла; статус по U, округлённому до 0.1 %"),
    ("σvM", "эквивалентное напряжение по Мизесу в пластине"),
    ("εpl", "эквивалентная пластическая деформация (PEEQ), наибольшая в точке интегрирования"),
    ("a", "расчётная толщина углового шва"),
    ("σ⊥", "нормальное напряжение в расчётном сечении шва, положительное при растяжении"),
    ("τ⊥", "касательное напряжение в расчётном сечении поперёк оси шва"),
    ("τ∥", "касательное напряжение в расчётном сечении вдоль оси шва"),
    ("σw,Ed", "эквивалентное напряжение шва √(σ⊥² + 3(τ⊥² + τ∥²))"),
    ("s", "координата вдоль шва от его начала; напряжения участка равны его равнодействующей, делённой на a × длину"),
    ("Ft, Fv, Fp", "растяжение, срез и преднатяг болта"),
    ("Ut, Uv, Ut+v", "использование болта по растяжению, по срезу и по их совместному действию"),
    ("Fn, Fs", "нормальная и касательная сила контакта"),
    (DASH, "значения нет в файле результата"),
]


def notes_section(doc: dict) -> str:
    out = "<h3>Предупреждения</h3>"
    if "warnings" not in doc:
        out += absent("предупреждения")
    else:
        w = _list(doc["warnings"])
        out += "<ul>" + "".join(f"<li>{_e(x)}</li>" for x in w) + "</ul>" if w else "<p>Предупреждений нет.</p>"
    out += "<h3>Допущения</h3>"
    if "assumptions" not in doc:
        out += absent("допущения")
    else:
        a = _list(doc["assumptions"])
        out += "<ul>" + "".join(f"<li>{_e(x)}</li>" for x in a) + "</ul>" if a else "<p>Допущений во входе нет.</p>"
    out += "<h3>Обозначения</h3><dl class=\"legend\">" + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in LEGEND) + "</dl>"
    out += ("<p class=\"small\">Единицы: силы в кН, моменты в кН·м, напряжения в МПа, деформации и использование в %, "
            "длины в мм. Отчёт показывает только значения из файла результата и ничего не пересчитывает, "
            "кроме перевода единиц.</p>")
    return section("notes", "8. Предупреждения, допущения, обозначения", out)


CSS = """
:root{color-scheme:light}
body{font:14px/1.45 "Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif;color:#1a1a1a;background:#fff;
max-width:190mm;margin:24px auto;padding:0 12px}
h1{font-size:22px;margin:0 0 12px}h2{font-size:17px;margin:28px 0 10px;padding-bottom:4px;border-bottom:1px solid #c8c8c8}
h3{font-size:15px;margin:20px 0 6px}
dl.meta{display:grid;grid-template-columns:max-content 1fr;gap:2px 16px;margin:0}dl.meta dt{color:#555}dl.meta dd{margin:0}
dl.legend{display:grid;grid-template-columns:max-content 1fr;gap:2px 16px}dl.legend dt{font-weight:600}dl.legend dd{margin:0}
table{border-collapse:collapse;width:100%;margin:8px 0 14px;font-variant-numeric:tabular-nums;font-size:13px}
caption{text-align:left;color:#555;padding-bottom:4px;caption-side:top}
th,td{border-bottom:1px solid #e0e0e0;padding:4px 6px;vertical-align:top}
thead th{border-bottom:1.5px solid #555;text-align:right;font-weight:600}
thead th:first-child,tbody th{text-align:left;font-weight:500}
td{text-align:right;white-space:nowrap}
.ok{color:#1a6b2a}.fail{color:#b00020;font-weight:600}
.alert{border-left:5px solid #b00020;background:#fdecee;padding:10px 14px;margin:14px 0}
.headline{font-size:18px;font-weight:600;margin:8px 0 4px}
.absent,.small{color:#555}.small{font-size:12px}
figure{margin:10px 0 16px}figure img{max-width:100%;height:auto}figcaption{color:#555;font-size:12px}
details{margin:6px 0 14px}summary{cursor:pointer;color:#1a1a1a}
@page{size:A4;margin:14mm 12mm}
@media print{body{margin:0;max-width:none;font-size:11px}table{font-size:10px}h2{break-after:avoid}
tr,figure,.alert{break-inside:avoid}summary{display:none}}
"""

PRINT_JS = ("<script>addEventListener('beforeprint',function(){document.querySelectorAll('details')"
            ".forEach(function(d){d.open=true})})</script>")


def render(doc: dict, source: str | None = None) -> str:
    body = [header(doc, source), banners(doc), summary(doc), plates_section(doc), bolts_section(doc),
            welds_section(doc), contacts_section(doc), equilibrium_section(doc), history_section(doc),
            notes_section(doc)]
    return (f'<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>Расчёт узла {_e(doc.get('joint'))}</title><style>{CSS}</style></head>"
            f"<body>{''.join(body)}{PRINT_JS}</body></html>")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m steeljoint.report",
                                 description="HTML-отчёт по result.json ядра steeljoint")
    ap.add_argument("result", help="путь к result.json")
    ap.add_argument("--out", help="путь к HTML-отчёту (по умолчанию report.html рядом с result.json)")
    args = ap.parse_args(argv)
    src = Path(args.result)
    try:
        doc = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"не удалось прочитать {src}: {exc}", file=sys.stderr)
        return 1
    if not isinstance(doc, dict):
        print(f"{src}: ожидался JSON-объект результата", file=sys.stderr)
        return 1
    out = Path(args.out) if args.out else src.with_name("report.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(doc, source=str(src)), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
