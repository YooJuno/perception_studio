import copy
import unittest

import numpy as np

from tools.vehicle_study_quality import score


class VehicleStudyQualityTests(unittest.TestCase):
    def setUp(self):
        key = dict(scene="scene", profile="tracking", track_id="a", frame="123")
        source = dict(**key, source_scan_sha256="1234", method="icp")
        box = dict(center_m=[0, 0, 0], orientation_xyzw=[0, 0, 0, 1], size_m=[4., 2., 1.])
        transform = np.eye(4)
        transform[0, 3] = -0.1
        self.changes = [dict(**source, before=box, corrected_from_crop=transform.tolist())]
        original = dict(**source, start="original", skipped=False, edits=1, seconds=2.,
                        initial_box=box, final_box=dict(box, orientation_xyzw=[0, 0, 1, 0]), paired=True)
        proposed = dict(**source, start="proposed", skipped=False, edits=1, seconds=1.,
                        initial_box=dict(box, center_m=[.1, 0, 0]), final_box=box, paired=True)
        proposed["pass"], original["pass"] = 1, 2
        self.study = dict(attempts=[proposed, original], summary=dict(pairs=1))
        ref = dict(**key, instance="x", motion="stationary_box",
                   lidar_from_adjusted_box=np.linalg.inv(transform).tolist(), reference_box=box)
        track = dict(**key, scans=[dict(frame="123", anchor_from_crop=transform.tolist())])
        self.report = dict(tracks=[track], observations=[ref], oriented=dict(observations=[]),
                           stationary=dict(observations=[]))

    def test_same_reference_and_heading_flip(self):
        result = score(self.study, self.changes, self.report)
        self.assertEqual(result["summary"]["pairs"], 1)
        self.assertEqual(result["by_method"]["icp"], result["summary"])
        self.assertEqual(result["by_method"]["oriented"], {"pairs": 0})
        raw, adjusted = (result["summary"][k] for k in ("original", "proposed"))
        self.assertEqual(raw["final"]["heading_deg"], 180.)
        self.assertEqual(raw["final"]["axis_deg"], 0.)
        self.assertEqual(raw["final"]["opposite_heading"], 1)
        self.assertAlmostEqual(adjusted["initial"]["center_m"], .1)
        self.assertEqual(adjusted["final"]["center_m"], 0.)
        self.assertEqual(adjusted["seconds"], 1.)

    def test_no_match_and_skip_have_separate_denominators(self):
        self.report["observations"].clear()
        result = score(self.study, self.changes, self.report)
        self.assertEqual(result["summary"], {"pairs": 0})
        self.assertEqual(result["excluded"], {"no_verified_association": 1})
        self.study["summary"]["pairs"] = 0
        for trial in self.study["attempts"]:
            trial["paired"] = False
        self.study["attempts"][0].update(skipped=True, final_box=None)
        self.assertEqual(score(self.study, self.changes, self.report)["excluded"], {"skipped": 1})

    def test_reject_crossed_pairs_or_changes_to_input(self):
        for field, value in (("frame", "other"), ("pass", 1), ("method", "oriented"),
                             ("paired", False), ("start", "proposed"), ("source_scan_sha256", "other"),
                             ("seconds", float("nan")), ("edits", -1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                study = copy.deepcopy(self.study)
                study["attempts"][1][field] = value
                score(study, self.changes, self.report)
        self.changes[0]["corrected_from_crop"][0][3] = -.15
        with self.assertRaises(ValueError):
            score(self.study, self.changes, self.report)

    def test_only_yaw_and_bounded_translation(self):
        for field, value in (("size_m", [1, 1, 1]), ("orientation_xyzw", [1, 0, 0, 0]),
                             ("orientation_xyzw", [0, 0, 0, 0]), ("center_m", [1.1, 0, 0])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                study = copy.deepcopy(self.study)
                trial = study["attempts"][1]
                trial["final_box"] = dict(trial["final_box"], **{field: value})
                score(study, self.changes, self.report)
