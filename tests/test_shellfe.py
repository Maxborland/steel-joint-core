"""Shell solver: element patch tests, the plastic moment of a strip, one small joint of each kind through the
pipeline (weld, bolts with contact, preload), the CLI switch and the validation of the new input fields."""
import copy
import dataclasses
import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples" / "bolted"))

from joints import clamp, splice, tension_pair  # noqa: E402
from steeljoint.joint import InputError, parse_joint  # noqa: E402
from steeljoint.pipeline import analyze  # noqa: E402
from steeljoint.shellfe.material import ModalLaw  # noqa: E402
from steeljoint.shellfe.shell import ShellSet  # noqa: E402
from steeljoint.shellfe.system import Model, System, newton  # noqa: E402

# MacNeal and Harder (1985), "A proposed standard set of problems to test finite element accuracy": 5-element patch
PATCH_XY = np.array([[0, 0], [240, 0], [240, 120], [0, 120], [40, 20], [180, 30], [160, 80], [80, 80]], float)
PATCH_CONN = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]])


def _patch(E=1e6, nu=0.25, t=1.0):
    m = Model()
    m.add_nodes(np.column_stack([PATCH_XY, np.zeros(8)]))
    sh = ShellSet(PATCH_CONN, m.coords, [0, 0, 1], t, ModalLaw.plane(E, nu, 1e12, 0.0))
    m.shells.append(sh)
    return m, sh


class ElementTests(unittest.TestCase):
    def test_membrane_patch_reproduces_constant_strain(self):
        E, nu = 1e6, 0.25
        m, sh = _patch(E, nu)
        exact = lambda x, y: (1e-3 * (x + y / 2), 1e-3 * (y + x / 2))  # e_xx = e_yy = g_xy = 1e-3
        u = np.zeros(m.n_full)
        for n in range(4):
            u[6 * n], u[6 * n + 1] = exact(*PATCH_XY[n])
            m.fixed |= {6 * n + d for d in range(6)}
        for n in range(4, 8):
            m.fixed |= {6 * n + 2, 6 * n + 3, 6 * n + 4}
        system = System(m)
        u, _ = newton(m, system, u, np.zeros(m.n_full), tol=1e-3)
        system.release()
        for n in range(4, 8):
            np.testing.assert_allclose(u[6 * n:6 * n + 2], exact(*PATCH_XY[n]), rtol=1e-9)
            self.assertAlmostEqual(u[6 * n + 5], 0.0, delta=1e-12)
        s = sh.sig[:, :, :4]  # layer points of every element (local axes differ per element: compare invariants)
        sx = sy = E / (1 - nu) * 1e-3
        txy = E / (2 * (1 + nu)) * 1e-3
        np.testing.assert_allclose(s[..., 0] + s[..., 1], sx + sy, rtol=1e-9)
        vm = np.sqrt(s[..., 0] ** 2 + s[..., 1] ** 2 - s[..., 0] * s[..., 1] + 3 * s[..., 2] ** 2)
        np.testing.assert_allclose(vm, np.sqrt(sx ** 2 + sy ** 2 - sx * sy + 3 * txy ** 2), rtol=1e-9)

    def test_rigid_body_motion_gives_no_force(self):
        rng = np.random.default_rng(1)
        m, sh = _patch()
        X = m.coords
        a, w = rng.normal(size=3), rng.normal(size=3) * 1e-3
        u = np.zeros(m.n_full)
        for n in range(8):
            u[6 * n:6 * n + 3] = a + np.cross(w, X[n])
            u[6 * n + 3:6 * n + 6] = w
        f, K = sh.evaluate(u)
        scale = np.abs(K).max() * np.abs(u).max()
        self.assertLess(np.abs(f).max(), 1e-10 * scale)


def _strip(hardening=210.0):
    """Strip 200 x 40 x 20 S235 under an end moment; symmetry at x = 0 (ux and in-plane rotation held)."""
    big = 1e3
    return {
        "name": "strip", "materials": {"S235": {"E": 210000, "nu": 0.3, "fy": 235, "hardening": hardening}},
        "parts": [{"id": "P", "type": "plate", "material": "S235", "thickness": 20,
                   "outline": [[0, 0], [200, 0], [200, 40], [0, 40]], "origin": [0, 0, 0]}],
        "welds": [],
        "supports": [{"id": "sym", "region": {"part": "P", "box": [[0, -big, -big], [0, big, big]]}, "dofs": ["ux", "uz"]},
                     {"id": "side", "region": {"part": "P", "box": [[0, 0, -big], [0, 0, big]]}, "dofs": ["uy"]}],
        "load_points": [{"id": "end", "region": {"part": "P", "box": [[200, -big, -big], [200, big, big]]},
                         "point": [200, 20, 10]}],
        "combinations": [{"id": "M", "loads": [{"at": "end", "M": [0, 235 * 40 * 20 ** 2 / 4, 0]}]}],
        "limits": {"plate_plastic_strain": 0.05},
        "analysis": {"mode": "limit", "combination": "M", "max_multiplier": 1.2, "increments": 12, "solver": "shell",
                     "shell": {"elements_across": 4}},
    }


def _moment_at_surface_strain(eps_p, E=210000.0, fy=235.0, h=210.0, b=40.0, t=20.0):
    """Exact uniaxial moment of the rectangle when the surface plastic strain is eps_p (linear hardening)."""
    eps_s = (fy + h * eps_p) / E + eps_p
    z = np.linspace(0, t / 2, 200001)
    eps = eps_s * z / (t / 2)
    ey = fy / E
    sig = np.where(eps <= ey, E * eps, fy + (eps - ey) * E * h / (E + h))
    return 2 * b * np.trapezoid(sig * z, z)


class MeshTests(unittest.TestCase):
    def test_weld_lines_meeting_at_a_corner_give_valid_quads(self):
        # regression: main plate of the lap joint T300L500 with the root and toe lines of the transverse and parallel
        # welds; gmsh recombined an inverted quad at the corner where the lines meet, and the run stopped with
        # "вырожденный элемент оболочки"
        import gmsh

        from steeljoint.shellfe.mesh import Line, gauss_jacobians, mesh_plate
        plate = dataclasses.replace(parse_joint(_lap_t100()).plates["main"],
                                    outline=((0.0, -250.0), (700.0, -250.0), (700.0, 250.0), (0.0, 250.0)))
        lines = [Line((500.0, -150.0), (500.0, 150.0), 30), Line((504.24, -150.0), (504.24, 150.0), 30)]
        for y in (150.0, 154.24, -150.0, -154.24):
            lines.append(Line((0.0, y), (500.0, y), 50))
        gmsh.initialize(["-noenv"], readConfigFiles=False)
        gmsh.option.setNumber("General.Terminal", 0)
        try:
            pm = mesh_plate(plate, 50.0, lines, [])
        finally:
            gmsh.finalize()
        self.assertGreater(gauss_jacobians(pm.uv, pm.quads).min(), 0.0)
        for ln in lines:
            _, s = pm.on_segment(ln.p0, ln.p1)
            step = np.hypot(*np.subtract(ln.p1, ln.p0)) / ln.n
            for k in range(ln.n + 1):
                self.assertLess(np.abs(s - k * step).min(), 1e-3)


    def test_bolt_hole_whose_washer_crosses_a_weld_line_is_meshed_free(self):
        # regression: end plate combination 243, the washer circle of the bottom bolt row reached the flange weld
        # line; the structured washer ring overlapped it and gmsh never returned
        import gmsh

        from steeljoint.shellfe.mesh import Line, Ring, gauss_jacobians, mesh_plate
        plate = dataclasses.replace(parse_joint(_lap_t100()).plates["main"],
                                    outline=((0.0, 0.0), (300.0, 0.0), (300.0, 200.0), (0.0, 200.0)))
        lines = [Line((0.0, 80.0), (300.0, 80.0), 30)]
        rings = [Ring("B1", (150.0, 100.0), 13.0, 22.0, 16), Ring("B2", (60.0, 150.0), 13.0, 22.0, 16)]
        gmsh.initialize(["-noenv"], readConfigFiles=False)
        gmsh.option.setNumber("General.Terminal", 0)
        try:
            pm = mesh_plate(plate, 40.0, lines, rings)
        finally:
            gmsh.finalize()
        self.assertGreater(gauss_jacobians(pm.uv, pm.quads).min(), 0.0)
        self.assertEqual({k: v[2] for k, v in pm.rings.items()}, {"B1": False, "B2": True})


class StrainPatchTests(unittest.TestCase):
    def test_patch_strain_is_the_area_mean_of_the_face_strains(self):
        # four 10 x 10 elements in a row; the face strain of the first is 0.08 at every point
        xy = np.array([[x, y] for y in (0.0, 10.0) for x in (0.0, 10.0, 20.0, 30.0, 40.0)])
        conn = np.array([[i, i + 1, i + 6, i + 5] for i in range(4)])
        sh = ShellSet(conn, np.column_stack([xy, np.zeros(10)]), [0, 0, 1], 1.0, ModalLaw.plane(1e6, 0.25, 1e12, 0.0))
        sh.a_n[0, :, -1] = 0.08
        sh.a_n[0, 0, 0] = 0.2  # a point inside the thickness does not count once a patch is set
        np.testing.assert_allclose(sh.element_peeq(), [0.2, 0, 0, 0])
        sh.set_strain_patch(5.0)  # reaches no neighbour
        np.testing.assert_allclose(sh.element_peeq(), [0.08, 0, 0, 0])
        sh.set_strain_patch(10.5)  # the neighbours on either side
        np.testing.assert_allclose(sh.element_peeq(), [0.04, 0.08 / 3, 0, 0])
        sh.set_strain_patch(0.0)
        np.testing.assert_allclose(sh.element_peeq(), [0.2, 0, 0, 0])


class StripTests(unittest.TestCase):
    def test_moment_at_five_percent_surface_strain(self):
        res = analyze(_strip(), Path("."))
        self.assertEqual(res["status"], "limit_reached")
        mp = 235 * 40 * 20 ** 2 / 4
        exact = _moment_at_surface_strain(0.05) / mp
        self.assertAlmostEqual(res["limit"]["multiplier"], exact, delta=0.015 * exact)
        self.assertEqual(res["limit"]["governing"]["criterion"], "plastic_strain")


def _lap_t100(contact=False, case="T100"):
    doc = json.loads((REPO / f"examples/lap_joint/lap_{case}.json").read_text(encoding="utf-8"))
    if not contact:
        doc["contacts"] = []
    doc["limits"] = {"plate_plastic_strain": 0.05, "weld_plastic_strain": 0.05}
    doc["analysis"].update({"solver": "shell", "max_multiplier": 1.6, "increments": 16})
    return doc


def _end_plate(combo):
    # loaded under its own name: examples/lap_joint has a cases.py too (test_core)
    import importlib.util
    spec = importlib.util.spec_from_file_location("end_plate_cases", REPO / "examples/end_plate/cases.py")
    cases = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cases)
    doc = cases.end_plate(combo)
    doc["analysis"]["solver"] = "shell"
    return doc


class JointTests(unittest.TestCase):
    def test_lap_t100_weld_strain_limit(self):
        res = analyze(_lap_t100(), Path("."))
        self.assertEqual(res["status"], "limit_reached")
        g = res["limit"]["governing"]
        self.assertEqual((g["component"], g["id"], g["criterion"]), ("weld", "transverse", "plastic_strain"))
        # 2 x model resistance in kN: CM 152.7, IDEA CBFEM 159; this model 162.6 (see examples/lap_joint/verify_shell.py)
        self.assertAlmostEqual(res["limit"]["multiplier"] * 153, 162.6, delta=1.0)
        self.assertLess(res["equilibrium"]["max_error"], 1e-6)
        self.assertEqual(res["solver"]["program"], "steeljoint.shellfe")

    def test_lap_l100_parallel_welds_reach_the_strain_limit_at_the_ends(self):
        # regression: the weld arm used to turn with the soft drilling dof, which gave 203 kN here
        res = analyze(_lap_t100(case="L100"), Path("."))
        g = res["limit"]["governing"]
        self.assertEqual((g["component"], g["criterion"]), ("weld", "plastic_strain"))
        self.assertIn(g["segment"], (0, 9))
        self.assertAlmostEqual(res["limit"]["multiplier"] * 249, 254.3, delta=1.5)
        self.assertLess(res["equilibrium"]["max_error"], 1e-6)

    def test_splice_bolts_share_load_and_contact_balances_tension(self):
        res = analyze(splice(force=60000.0), Path("."), solver="shell")
        self.assertEqual(res["status"], "ok")
        v = [b["shear_vector"][0] for b in res["bolts"]]
        self.assertAlmostEqual(v[0], 30000.0, delta=300.0)
        self.assertAlmostEqual(v[1], 30000.0, delta=300.0)
        self.assertAlmostEqual(sum(v), 60000.0, delta=60.0)
        tension = sum(b["tension"] for b in res["bolts"])
        self.assertAlmostEqual(res["contacts"][0]["normal_force"], tension, delta=1e-3 * tension)

    def test_preload_is_carried_by_the_contact(self):
        res = analyze(clamp(preload=50000.0), Path("."), solver="shell")
        self.assertEqual(res["status"], "ok")
        pre = res["preload_state"]
        self.assertAlmostEqual(pre["bolts"][0]["tension"], 50000.0, delta=50.0)
        self.assertAlmostEqual(pre["contacts"][0]["normal_force"], 50000.0, delta=50.0)
        self.assertAlmostEqual(res["bolts"][0]["tension"], 50000.0, delta=50.0)

    def test_pulled_plates_open_at_the_corners(self):
        # CalculiX gives 0.176 mm for the same joint (tests/test_bolts.py)
        res = analyze(tension_pair(force=40000.0, contact=True), Path("."), solver="shell")
        contact = res["contacts"][0]
        self.assertEqual(contact["area_in_contact"], 0.0)
        self.assertAlmostEqual(contact["max_opening"], 0.171, delta=0.005)

    def test_end_plate_182_bolt_row_1_governs(self):
        # bolted end plate, half model: member plates joined at mid-surfaces, end plate welded, 5 bolt rows with
        # contact. Moment = multiplier x 234 kNm (IDEA CBFEM, bolt collapse); this model 242.2 kNm, R1 tension
        # (examples/end_plate/verify_shell.py)
        res = analyze(_end_plate(182), Path("."))
        self.assertEqual(res["status"], "limit_reached")
        g = res["limit"]["governing"]
        self.assertEqual((g["component"], g["id"], g["criterion"]), ("bolt", "R1", "tension"))
        self.assertAlmostEqual(res["limit"]["multiplier"] * 234, 242.2, delta=1.5)
        self.assertEqual(res["solver"]["shell"]["subdivided_plates"], [])
        self.assertLess(res["equilibrium"]["max_error"], 1e-6)

    def test_friction_after_slip_stays_within_mu_n(self):
        # regression: open contact pairs pulled the faces together with 1e-6 of the penalty times their gap, which
        # lowered the reported normal force; friction came out at 1.02 mu N after slip (functional_shell.py)
        mu = 0.3
        res = analyze(splice(force=90000.0, preload=87920.0, friction=mu, increments=18), Path("."), solver="shell")
        self.assertEqual(res["status"], "ok")
        c = res["contacts"][0]
        self.assertGreater(c["sliding_pairs"], 0)
        self.assertLessEqual(c["shear_force"], mu * c["normal_force"] * (1 + 1e-6))


class InputTests(unittest.TestCase):
    def test_shell_fields_are_validated(self):
        doc = _lap_t100()
        doc["analysis"]["solver"] = "abaqus"
        doc["analysis"]["shell"] = {"washer": "glued", "hole_nodes": 12, "mesh": 3, "min_size": 60}
        with self.assertRaises(InputError) as e:
            parse_joint(doc)
        text = "\n".join(e.exception.errors)
        for part in ("solver", "washer", "hole_nodes должно делиться на 8", "неизвестные поля 'mesh'",
                     "min_size (60) больше max_size (50)"):
            self.assertIn(part, text)

    def test_members_are_validated(self):
        doc = _end_plate(182)
        doc["members"].append({"id": "beam", "parts": ["beam_web", "nope"], "section_height": 0})
        with self.assertRaises(InputError) as e:
            parse_joint(doc)
        text = "\n".join(e.exception.errors)
        self.assertIn("beam", text)
        self.assertIn("nope", text)
        self.assertIn("section_height", text)
        doc["members"].pop()
        self.assertEqual([m.id for m in parse_joint(doc).members], ["beam", "column"])
        del doc["members"]
        self.assertEqual(parse_joint(doc).members, ())

    def test_forces_mode_refuses_a_load_multiplier(self):
        doc = _lap_t100()
        doc["analysis"].update(mode="forces", max_multiplier=1.5)
        with self.assertRaises(InputError) as e:
            parse_joint(doc)
        self.assertIn("max_multiplier = 1.5 задаётся только в режиме limit", "\n".join(e.exception.errors))
        doc["analysis"]["max_multiplier"] = 1.0
        self.assertEqual(parse_joint(doc).analysis.max_multiplier, 1.0)

    def test_cli_mode_forces_applies_the_combination_as_given(self):
        import contextlib
        import io
        import tempfile

        from steeljoint.cli import main
        doc = _lap_t100()  # limit mode, max_multiplier 1.6
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lap.json"
            path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            out, err = (io.TextIOWrapper(io.BytesIO(), encoding="utf-8") for _ in range(2))  # main reconfigures them
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(["run", str(path), "--out", d, "--mode", "forces"])
            res = json.loads((Path(d) / "result.json").read_text(encoding="utf-8"))
        err.flush()
        self.assertEqual(code, 0)
        self.assertIn("max_multiplier из файла относится к режиму limit", err.buffer.getvalue().decode("utf-8"))
        self.assertEqual((res["status"], res["multiplier"]), ("ok", 1.0))
        applied = doc["combinations"][0]["loads"][0]["F"][0]
        self.assertAlmostEqual(res["equilibrium"]["applied_force"][0], applied, delta=1e-9 * applied)
        self.assertAlmostEqual(sum(w["force"][0] for w in res["welds"]), applied, delta=1e-6 * applied)

    def test_defaults_keep_ccx(self):
        doc = copy.deepcopy(_lap_t100())
        del doc["analysis"]["solver"]
        an = parse_joint(doc).analysis
        self.assertEqual((an.solver, an.shell.washer, an.shell.hole_nodes), ("ccx", "rigid", 16))


if __name__ == "__main__":
    unittest.main()
