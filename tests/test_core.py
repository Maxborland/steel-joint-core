import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from steeljoint import InputError, parse_joint  # noqa: E402
from steeljoint.results import parse_dat  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
PY = sys.executable


def cli(*args: str) -> subprocess.CompletedProcess:
    env = {"PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
    import os
    return subprocess.run([PY, "-m", "steeljoint", *args], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", env={**os.environ, **env})


class DatParser(unittest.TestCase):
    def test_reads_stored_ccx_output(self):
        incs = parse_dat(DATA / "cube_model.dat")
        self.assertEqual([i.time for i in incs], [0.5, 1.0])
        ids, f = incs[0].forces["S1"]
        self.assertEqual(len(ids), 21)
        self.assertEqual(int(ids[0]), 1)
        self.assertAlmostEqual(f[0, 2], 203.9703)
        self.assertAlmostEqual(incs[1].forces["S1"][1][:, 2].sum(), -20000.0, places=2)
        el, s = incs[1].stresses["PLATES"]
        self.assertEqual(s.shape, (64, 6))
        self.assertEqual(sorted(set(el.tolist())), list(range(1, 9)))
        self.assertEqual(float(incs[1].peeq["PLATES"][1].max()), 0.0)

    def test_three_digit_exponent(self):
        text = ("\n forces (fx,fy,fz) for set W1A and time  0.1000000E+01\n\n"
                "         7  1.500000E+02 -2.000000-120  3.000000E+00\n\n")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.dat"
            p.write_text(text)
            ids, f = parse_dat(p)[0].forces["W1A"]
        self.assertEqual(ids.tolist(), [7])
        self.assertEqual(f.tolist(), [[150.0, -2e-120, 3.0]])


class InputValidation(unittest.TestCase):
    def base(self) -> dict:
        return json.loads((ROOT / "examples" / "cube.json").read_text(encoding="utf-8"))

    def errors(self, data) -> list[str]:
        with self.assertRaises(InputError) as cm:
            parse_joint(data)
        return cm.exception.errors

    def test_valid_example_passes(self):
        joint = parse_joint(self.base())
        self.assertEqual(list(joint.plates), ["block"])
        self.assertEqual(joint.supports[0].dofs, (3,))

    def test_reports_every_problem_in_plain_language(self):
        d = self.base()
        d["parts"][0]["thickness"] = -5
        d["parts"][0]["material"] = "S355"
        d["supports"][0]["dofs"] = ["uz", "rx"]
        d["combinations"][0]["loads"][0]["at"] = "nowhere"
        d["analysis"]["mode"] = "design"
        d["bolts"] = [{"id": "B1"}]
        errs = self.errors(d)
        self.assertEqual(errs, [
            "parts[0] (block): материал 'S355' не описан в 'materials'",
            "parts[0] (block): поле 'thickness' должно быть больше нуля, получено -5",
            "bolts[0] (B1): нет обязательного поля 'type'",
            "bolts[0] (B1): поле 'parts' должно быть списком не менее чем из 2 идентификаторов деталей",
            "bolts[0] (B1): нет обязательного поля 'position'",
            "supports[0]: поле 'dofs' должно быть непустым списком из ux, uy, uz",
            "combinations[0].loads[0]: точка приложения 'nowhere' не описана в 'load_points'",
            "analysis: поле 'mode' должно быть одним из forces, limit, получено 'design'",
        ])

    def test_weld_geometry_checks(self):
        d = self.base()
        d["parts"].append({"id": "lid", "material": "S235", "thickness": 5, "outline": [[0, 0], [10, 0], [10, 10]],
                           "origin": [0, 0, 10]})
        d["welds"] = [{"id": "W1", "parts": ["block", "lid"], "throat": 3, "start": [0, 0, 10], "end": [10, 0, 10],
                       "legs": [[1, 0, 0], [0, 0, 1]], "material": "S235"}]
        errs = self.errors(d)
        self.assertEqual(errs, [
            "welds[0] (W1): катет legs[0] должен быть перпендикулярен оси шва",
            "limits: нет предела для шва 'W1': задайте weld_equivalent_stress или weld_plastic_strain ('default' или 'W1')",
        ])

    def test_cli_validate(self):
        bad = self.base()
        del bad["supports"]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            r = cli("validate", str(p))
        self.assertEqual(r.returncode, 1)
        self.assertIn("найдено ошибок: 2", r.stdout)
        self.assertIn("supports: нет обязательного списка 'supports'", r.stdout)
        ok = cli("validate", "examples/cube.json")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

    def test_deck_injection_is_rejected(self):
        bad = self.base()
        bad["supports"][0]["id"] = "bottom\n*INCLUDE, INPUT=C:/secret.inp"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            r = cli("validate", str(p))
        self.assertEqual(r.returncode, 1)
        self.assertIn("supports[0]: поле 'id' может содержать только латинские буквы, цифры, '_', '-', '.' "
                      "(до 64 символов), получено 'bottom\\n*INCLUDE, INPUT=C:/secret.inp'", r.stdout)


class EndToEnd(unittest.TestCase):
    def run_case(self, path: Path) -> dict:
        with tempfile.TemporaryDirectory() as d:
            r = cli("run", str(path), "--out", d)
            self.assertIn(r.returncode, (0, 2), r.stdout + r.stderr)
            return json.loads((Path(d) / "result.json").read_text(encoding="utf-8"))

    def test_cube_smoke(self):
        doc = self.run_case(ROOT / "examples" / "cube.json")
        self.assertEqual(doc["status"], "ok")
        self.assertTrue(doc["converged"])
        bottom = doc["supports"][0]
        self.assertEqual(bottom["id"], "bottom")
        self.assertAlmostEqual(bottom["force"][2], -20000.0, delta=0.01)
        self.assertLess(doc["equilibrium"]["max_error"], 1e-6)
        self.assertEqual(doc["plates"][0]["max_plastic_strain"]["value"], 0.0)
        self.assertEqual(doc["solver"]["mesh"]["element_types"], {"C3D20R": 8})

    def test_transverse_weld_limit(self):
        sys.path.insert(0, str(ROOT / "examples" / "lap_joint"))
        from cases import lap_joint
        case = lap_joint(40, 0, size=20.0, weld_size=4.0, max_multiplier=1.2, increments=8, contact=False)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lap_T40.json"
            path.write_text(json.dumps(case, ensure_ascii=False), encoding="utf-8")
            doc = self.run_case(path)
        self.assertEqual(doc["status"], "limit_reached")
        gov = doc["limit"]["governing"]
        self.assertEqual((gov["component"], gov["id"], gov["criterion"]), ("weld", "transverse", "equivalent_stress"))
        # unit load = published CM 61 kN for the joint; measured 62.3 kN before (CBFEM 63)
        self.assertAlmostEqual(doc["limit"]["multiplier"] * 61, 62.3, delta=0.6)
        eq = doc["equilibrium"]
        for err in [eq["reaction_force_error"], eq["weld_force_residual"], *eq["part_force_residual"].values()]:
            self.assertLess(err, 1e-5)
        # the throat solid is tied to the plates off their surfaces, so the tie forces carry a small couple
        self.assertLess(eq["reaction_moment_error"], 5e-3)
        self.assertEqual(eq["max_error"], eq["reaction_moment_error"])
        weld = doc["welds"][0]
        total = [sum(s["force"][i] for s in weld["segments"]) for i in range(3)]
        for a, b in zip(total, weld["force"]):
            self.assertAlmostEqual(a, b, delta=1e-6 * abs(weld["force"][0]))


if __name__ == "__main__":
    unittest.main()
