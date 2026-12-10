import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "bolted"))

from joints import clamp, splice, tension_pair  # noqa: E402
from test_core import cli  # noqa: E402


def run(case: dict) -> dict:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "case.json"
        path.write_text(json.dumps(case), encoding="utf-8")
        r = cli("run", str(path), "--out", d)
        assert r.returncode in (0, 2), r.stdout + r.stderr
        return json.loads((Path(d) / "result.json").read_text(encoding="utf-8"))


class WasherBesideWeld(unittest.TestCase):
    def test_washer_keeps_its_ring_next_to_a_weld(self):
        # end plate combination 147: an M27 washer 5 mm from the toe of the flange weld. The washer may leave out only
        # plate nodes the weld loads; with the whole tie surface left out it lost half its ring (87 nodes of 196)
        import importlib.util
        from steeljoint.assemble import assemble
        from steeljoint.joint import parse_joint
        spec = importlib.util.spec_from_file_location("end_plate_cases", ROOT / "examples" / "end_plate" / "cases.py")
        cases = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cases)
        with tempfile.TemporaryDirectory() as d:
            fe = assemble(parse_joint(cases.end_plate(147)), Path(d))
        (_, _, head), (_, _, nut) = fe.bolts[0].washer_sets
        self.assertEqual(fe.bolts[0].bolt.id, "R1")
        self.assertGreater(len(head), 0.9 * len(nut))


class BoltedJoints(unittest.TestCase):
    def test_bolt_is_the_only_path_in_tension(self):
        doc = run(tension_pair(force=40000.0))
        self.assertEqual(doc["status"], "ok")
        bolt = doc["bolts"][0]
        self.assertAlmostEqual(bolt["tension"], 40000.0, delta=0.5)
        self.assertLess(bolt["shear"], 1.0)
        self.assertLess(doc["equilibrium"]["max_error"], 1e-5)

    def test_splice_bolts_share_the_load(self):
        doc = run(splice(force=20000.0, contact=False, load_z=15.0))
        shears = [b["shear_vector"][0] for b in doc["bolts"]]
        self.assertAlmostEqual(sum(shears), 20000.0, delta=0.5)
        self.assertAlmostEqual(shears[0], 10000.0, delta=50.0)
        self.assertAlmostEqual(shears[1], 10000.0, delta=50.0)
        self.assertLess(doc["equilibrium"]["max_error"], 1e-5)

    def test_preload_is_carried_by_the_contact(self):
        doc = run(clamp(preload=50000.0))
        self.assertAlmostEqual(doc["preload_state"]["bolts"][0]["tension"], 50000.0, delta=0.5)
        self.assertAlmostEqual(doc["bolts"][0]["tension"], 50000.0, delta=0.5)
        self.assertEqual(doc["bolts"][0]["preload"], 50000.0)
        self.assertAlmostEqual(doc["contacts"][0]["normal_force"], 50000.0, delta=0.5)
        self.assertLess(doc["equilibrium"]["max_error"], 1e-5)

    def test_contact_reaction_equals_applied_compression(self):
        doc = run(clamp(preload=None, push=30000.0))
        bolt, contact = doc["bolts"][0], doc["contacts"][0]
        # the nut pulls B down with the bolt tension, so the contact carries push + tension. B bends over the
        # contact (pushed at its edges) and stretches the bolt a little: 1004 N with the default penalty E/20
        self.assertAlmostEqual(contact["normal_force"], 30000.0 + bolt["tension"], delta=0.5)
        self.assertGreater(bolt["tension"], 0.0)
        self.assertLess(bolt["tension"], 0.05 * 30000.0)
        self.assertLess(doc["equilibrium"]["max_error"], 1e-5)

    def test_pulled_plates_open_by_more_than_the_bolt_stretch(self):
        doc = run(tension_pair(force=40000.0, contact=True))
        bolt, contact = doc["bolts"][0], doc["contacts"][0]
        self.assertEqual(contact["area_in_contact"], 0.0)
        # the plates part at the bolt by its stretch (0.046 mm) and bend away from it: the largest opening is at a
        # corner of the pulled plate. The shell solver gives 0.171 mm for the same joint (tests/test_shellfe.py)
        self.assertGreater(contact["max_opening"], bolt["tension"] / bolt["stiffness"]["axial"])
        self.assertAlmostEqual(contact["max_opening"], 0.176, delta=0.005)
        x, y, z = contact["opening_location"]
        self.assertIn((x, y), [(0.0, 0.0), (0.0, 60.0), (60.0, 0.0), (60.0, 60.0)])
        self.assertEqual(z, 10.0)


if __name__ == "__main__":
    unittest.main()
