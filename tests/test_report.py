import contextlib
import copy
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from steeljoint.report import main, render  # noqa: E402

# Synthetic result, written by hand for this test: not a solver output. It has the bolts[] and contacts[]
# shape the core will emit on the next stage, one weld with two segments and a two-step history.
SYNTHETIC_FIXTURE = {
    "schema_version": 1,
    "joint": "fixture_bolted",
    "mode": "forces",
    "combination": "C1",
    "units": {"length": "mm", "force": "N", "stress": "MPa", "moment": "N*mm"},
    "converged": True,
    "status": "ok",
    "multiplier": 1.0,
    "max_utilization": 0.8123,
    "governing": {"component": "bolt", "id": "B1", "criterion": "interaction", "value": 0.8123, "limit": 1.0,
                  "utilization": 0.8123},
    "welds": [{
        "id": "W1", "parts": ["plate", "beam"], "throat": 4.0, "length": 20.0,
        "force": [-1234.5, 0.0, 15000.0],
        "segments": [
            {"index": 0, "s_from": 0.0, "s_to": 10.0, "force": [0, 0, 0], "sigma_perp": -12.34, "tau_perp": 45.0,
             "tau_par": 3.0, "sigma_eq": 79.3, "plastic_strain": 0.0, "utilization": 0.2203},
            {"index": 1, "s_from": 10.0, "s_to": 20.0, "force": [0, 0, 0], "sigma_perp": 150.0, "tau_perp": 60.0,
             "tau_par": 5.0, "sigma_eq": 183.5, "plastic_strain": 0.00123, "utilization": 0.5097},
        ],
        "max_plastic_strain": {"value": 0.00123, "element": 7, "location": [1.0, 2.0, 3.0]},
        "utilization": 0.5097,
    }],
    "plates": [{
        "id": "plate", "max_von_mises": {"value": 230.04, "element": 1, "location": [0.0, 0.0, 0.0]},
        "max_plastic_strain": {"value": 0.0042, "element": 1, "location": [10.0, -5.0, 0.0]},
        "utilization": 0.084, "plastic_strain_limit": 0.05,
    }],
    "bolts": [
        {"id": "B1", "position": [0, 0, 0], "diameter": 20.0, "tension": 12345.0, "shear": 5000.0,
         "shear_vector": [3000.0, 4000.0, 0.0], "preload": 110000.0,
         "utilization": {"tension": 0.5, "shear": 0.25, "interaction": 0.8123},
         "limits": {"tension": 141120.0, "shear": 94100.0}},
        {"id": "B2", "position": [0, 60, 0], "diameter": 20.0, "tension": 8000.0, "shear": 4500.0,
         "shear_vector": [4500.0, 0.0, 0.0], "preload": None,
         "utilization": {"tension": 0.42, "shear": None, "interaction": None}, "limits": {}},
    ],
    "contacts": [{"id": "K1", "normal_force": 20500.0, "shear_force": 1500.0,
                  "force_vector": [0.0, -1500.0, 20500.0], "area_in_contact": None, "max_opening": 0.1234}],
    "supports": [{"id": "fix", "part": "beam", "force": [0.0, 0.0, -15000.0],
                  "moment_about_origin": [2.0e6, 0.0, 0.0]}],
    "equilibrium": {"applied_force": [0.0, 0.0, 15000.0], "applied_moment_about_origin": [-2.0e6, 0.0, 0.0],
                    "reaction_force": [0.0, 0.0, -15000.0], "reaction_moment_about_origin": [2.0e6, 0.0, 0.0],
                    "reaction_force_error": 1.2e-08, "reaction_moment_error": 3.4e-07,
                    "part_force_residual": {"plate": 5e-07}, "weld_force_residual": 6e-07, "max_error": 6e-07},
    "history": [
        {"multiplier": 0.5, "max_utilization": 0.4, "by_criterion": {"bolt.interaction": 0.4, "weld.equivalent_stress": 0.25}},
        {"multiplier": 1.0, "max_utilization": 0.8123, "by_criterion": {"bolt.interaction": 0.8123,
                                                                        "weld.equivalent_stress": 0.5097}},
    ],
    "solver": {"program": "CalculiX", "version": "2.24", "finished": True, "converged": True, "message": "",
               "output_increments": 2, "seconds": 1.0, "threads": 1, "weld_model": "throat",
               "mesh": {"nodes": 10, "elements": 2, "element_types": {"C3D20R": 2}}},
    "warnings": ["тестовое предупреждение <без разметки>"],
    "assumptions": ["синтетический результат для теста отчёта"],
}


def row_cells(page: str, row_id: str) -> list[str]:
    """Text of every cell of the table row with the given id, tags stripped."""
    m = re.search(rf'<tr id="{re.escape(row_id)}">(.*?)</tr>', page, re.S)
    if m is None:
        raise AssertionError(f"no row {row_id}")
    return [re.sub(r"<[^>]+>", "", c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", m.group(1), re.S)]


class ReportFromFixture(unittest.TestCase):
    page = render(SYNTHETIC_FIXTURE)

    def test_bolt_rows_in_kn_with_dash_for_missing(self):
        self.assertEqual(row_cells(self.page, "bolt-B1"),
                         ["B1", "20.0", "12.35", "5.00", "110.00", "50.0", "25.0", "81.2", "✓ выполнено"])
        self.assertEqual(row_cells(self.page, "bolt-B2"),
                         ["B2", "20.0", "8.00", "4.50", "—", "42.0", "—", "—", "✓ выполнено"])

    def test_summary_lines(self):
        self.assertEqual(row_cells(self.page, "summary-bolts"),
                         ["Болты", "B1", "Ft + Fv", "—", "—", "81.2", "✓ выполнено"])
        self.assertEqual(row_cells(self.page, "summary-plates"),
                         ["Пластины", "plate", "εpl", "0.42 %", "5.00 %", "8.4", "✓ выполнено"])
        self.assertEqual(row_cells(self.page, "summary-contacts"),
                         ["Контакт (справочно)", "K1", "Fn max", "20.50 кН", "—", "—", "справочно"])

    def test_weld_governing_segment_and_contact(self):
        self.assertEqual(row_cells(self.page, "weld-W1"),
                         ["W1", "plate – beam", "4.0", "20.0", "1 (10.0–20.0)", "150.0", "60.0", "5.0", "183.5",
                          "0.12", "51.0", "✓ выполнено"])
        self.assertEqual(row_cells(self.page, "contact-K1"),
                         ["K1", "20.50", "1.50", "0.00", "−1.50", "20.50", "—", "0.123"])

    def test_charts_are_embedded_and_described(self):
        self.assertEqual(self.page.count('src="data:image/png;base64,'), 3)  # bolt tension, weld W1, history
        self.assertIn('alt="Растяжение болтов, кН: B1 12.35; B2 8.00"', self.page)
        self.assertNotIn("http://", self.page.replace("http://www.w3.org", ""))

    def test_text_from_file_is_escaped(self):
        self.assertIn("тестовое предупреждение &lt;без разметки&gt;", self.page)
        self.assertNotIn('role="alert"', self.page)

    def test_hostile_strings_and_keys_never_become_markup(self):
        payload = "<img src=x onerror=1>\"'"

        def poison(x):
            if isinstance(x, str):
                return payload
            if isinstance(x, list):
                return [poison(i) for i in x]
            if isinstance(x, dict):
                return {k: poison(v) for k, v in x.items()}
            return x

        doc = poison(copy.deepcopy(SYNTHETIC_FIXTURE))
        doc["mode"] = "limit"
        doc["limit"] = {"multiplier": 1.1, "governing": doc.get("governing"), "bracket": [1.0, 1.2],
                        "by_criterion": {"weld." + payload: 1.1, payload: None}}
        for h in doc["history"]:
            h["by_criterion"] = {"weld." + payload: 0.5}
        page = render(doc)
        self.assertNotIn("<img src=x", page)
        self.assertNotIn("onerror=1&gt;\"", page)
        self.assertIn("&lt;img src=x onerror=1&gt;&quot;&#x27; (шов)", page)

    def test_failed_utilization_is_marked(self):
        doc = copy.deepcopy(SYNTHETIC_FIXTURE)
        doc["plates"][0]["utilization"] = 1.0006
        self.assertEqual(row_cells(render(doc), "plate-plate")[4:6], ["100.1", "✗ не выполнено"])
        doc["plates"][0]["utilization"] = 1.0004
        self.assertEqual(row_cells(render(doc), "plate-plate")[4:6], ["100.0", "✓ выполнено"])


class ReportEdgeCases(unittest.TestCase):
    def test_solver_stopped_in_limit_mode_is_not_a_resistance(self):
        doc = copy.deepcopy(SYNTHETIC_FIXTURE)
        doc.update(mode="limit", status="solver_stopped", converged=False, multiplier=0.731,
                   limit={"multiplier": None, "last_converged_multiplier": 0.731, "governing": None,
                          "by_criterion": {"bolt.interaction": None}})
        doc["solver"]["message"] = "*ERROR: increment size smaller than minimum"
        page = render(doc)
        self.assertIn('<div class="alert" role="alert"><strong>Внимание.</strong> CalculiX не дошёл до конца шага '
                      "нагрузки (сообщение: *ERROR: increment size smaller than minimum). Предельное состояние не "
                      "достигнуто. Последний сошедшийся множитель 0.731 не является сопротивлением узла;", page)
        self.assertIn('<p class="headline">Предельный множитель не определён</p>', page)
        self.assertNotIn("Предельный множитель α", page)
        self.assertIn("<td>не достигнут</td>", page)

    def test_limit_reached_headline(self):
        doc = copy.deepcopy(SYNTHETIC_FIXTURE)
        doc.update(mode="limit", status="limit_reached", limit={
            "multiplier": 1.0022884, "bracket": [1.0, 1.05], "bracket_utilization": [0.9986, 1.0284],
            "governing": {"component": "weld", "id": "W1", "segment": 1, "criterion": "equivalent_stress"},
            "by_criterion": {"weld.equivalent_stress": 1.0022884, "plate.plastic_strain": None}})
        page = render(doc)
        self.assertIn('<p class="headline">Предельный множитель α = 1.002</p>', page)
        self.assertIn("Определяет: шов W1, участок 1: σw,Ed.", page)
        self.assertNotIn('role="alert"', page)

    def test_old_schema_without_sections_still_renders(self):
        page = render({"joint": "bare", "mode": "forces"})
        for name in ("пластины", "болты", "швы", "контакт", "равновесие", "история нагружения"):
            self.assertIn(f"В файле результата нет раздела «{name}».", page)
        self.assertEqual(row_cells(page, "summary-welds"), ["Швы", "нет в файле", "—", "—", "—", "—", "—"])
        self.assertIn("В файле нет сведений о сходимости решателя.", page)


class Command(unittest.TestCase):
    def test_writes_report_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "result.json"
            src.write_text(json.dumps(SYNTHETIC_FIXTURE, ensure_ascii=False), encoding="utf-8")
            out = Path(tmp) / "out" / "report.html"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main([str(src), "--out", str(out)]), 0)
                self.assertEqual(main([str(Path(tmp) / "missing.json"), "--out", str(out)]), 1)
            self.assertIn("<title>Расчёт узла fixture_bolted</title>", out.read_text(encoding="utf-8"))
            self.assertIn("не удалось прочитать", err.getvalue())


if __name__ == "__main__":
    unittest.main()
