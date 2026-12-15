"""Counterfactual sensor checks for the grasp review adapter. No external runtime needed."""

import unittest
from types import SimpleNamespace

import numpy as np

from tools import grasp_validation as validation
from tools.grasp_reachability import first_reachable, retry_order


def status(collision=False, empty=False):
    return {"collision": collision, "empty": empty, "occupied_fraction": float(collision)}


def view(sensor, offset):
    pose = np.eye(4)
    pose[1, 3] = offset
    grasp = np.eye(4)
    grasp[2, 3] = 1.
    target = np.asarray([[0., y - offset, 1.] for y in (-.012, 0., .012)])
    checker = SimpleNamespace(sensor=sensor, blocked=False, finger_length=.06,
                              scene_points=np.vstack((target, [[50., 0., 0.]])))
    return dict(id="camera-" + sensor, sensor=sensor, model="ggcnn", capture=0,
                input_sha256={"depth": sensor}, world_from_camera=pose, target=target,
                intrinsics=np.diag([500., 500., 1.]), collision_detector=checker,
                proposals=[{"camera_from_grasp": grasp, "score": .9, "width_m": .03,
                            "insertion_m": .03, "self": status()}])


class GraspValidationTests(unittest.TestCase):
    def setUp(self):
        self.views = [view("A", 0.), view("B", .2), view("C", -.1)]

    def check(self, checker, choices, transform):
        self.assertEqual(len(checker.scene_points), 3)
        self.assertAlmostEqual(transform[1, 3], {"A": 0., "B": -.2, "C": .1}[checker.sensor])
        return [status(checker.blocked or (checker.sensor == "B" and
                       (c["insertion_m"] > .02 or c["width_m"] < .04))) for c in choices]

    def run_folds(self):
        return validation.evaluate_source(self.views[0], self.views, self.check, (.01, .02, .03, .04), .03, .1, .02)

    def test_test_camera_cannot_select_insertion_or_opening(self):
        folds = self.run_folds()
        self.assertEqual(len(folds), 2)
        initial = folds[0]["policies"]
        self.assertEqual(initial["paired_depth"]["outcome"], "no_selection")
        self.assertEqual(initial["source"]["insertion_m"], .03)
        self.assertEqual(initial["paired_opening"]["width_m"], .04)
        self.assertEqual(initial["paired_opening"]["insertion_m"], .02)
        self.assertEqual(initial["paired_opening"]["outcome"], "clear")
        self.assertEqual(initial["paired_opening"]["evidence"]["test"]["target_voxels"], 3)
        self.views[2]["collision_detector"].blocked = True
        self.views[2]["target"] = np.empty((0, 3))
        changed = self.run_folds()[0]["policies"]["paired_opening"]
        self.assertEqual(changed["outcome"], "collision")
        for key in ("world_from_grasp", "width_m", "insertion_m", "candidate"):
            self.assertEqual(changed[key], initial["paired_opening"][key])
        for key in ("source", "support"):
            self.assertEqual(changed["evidence"][key], initial["paired_opening"]["evidence"][key])
        self.assertEqual(len(self.views[0]["collision_detector"].scene_points), 4)

    def test_alternatives_use_two_input_views_and_skip_duplicate_arm_targets(self):
        group = self.run_folds()[0]
        others = retry_order(self.views[0], group)
        self.assertEqual([(p["width_m"], p["insertion_m"]) for p in others], [(.04, .01)])
        self.assertEqual(others[0]["outcome"], "clear")
        self.views[2]["collision_detector"].blocked = True
        new = retry_order(self.views[0], self.run_folds()[0])
        self.assertEqual(new[0]["outcome"], "collision")
        for field in ("candidate", "width_m", "insertion_m", "world_from_grasp"):
            self.assertEqual(others[0][field], new[0][field])
        results = iter([(0, {"status": "blocked"}), (1, {"status": "reachable"})])
        # Even a failed test sensor cannot make a later arm candidate win.
        selected = first_reachable([others[0], new[0], others[0]], lambda _: next(results))
        self.assertEqual(selected, (1, 1))
        self.assertIsNone(first_reachable([], lambda _: self.fail("Unexpected arm query")))

    def test_reject_corrupt_alternatives(self):
        group = self.run_folds()[0]
        group["arm_alternatives"].append(group["policies"]["paired_opening"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            retry_order(self.views[0], group)
        group = self.run_folds()[0]
        group["arm_alternatives"][0]["evidence"]["support"]["collision"] = True
        with self.assertRaisesRegex(ValueError, "input sensors"):
            retry_order(self.views[0], group)
        group = self.run_folds()[0]
        group["arm_alternatives"][0]["world_from_grasp"][0][3] += .1
        with self.assertRaisesRegex(ValueError, "geometry"):
            retry_order(self.views[0], group)

    def test_unseen_target_and_no_pick_are_distinct(self):
        self.views[2]["target"] = np.asarray([[0., 0., 0.]])
        folds = self.run_folds()
        self.assertEqual(folds[0]["policies"]["paired_opening"]["outcome"], "insufficient_target")
        self.assertEqual(validation.outcome(status(empty=True), 0), "empty")
        self.views[0]["proposals"] = []
        for counts in validation.summarize(self.run_folds()).values():
            self.assertEqual(counts["no_selection"], 2)
            self.assertEqual(sum(counts.values()), 2)

    def test_repeated_depth_cross_capture_and_bad_pose(self):
        self.views[1]["capture"] = 1
        with self.assertRaisesRegex(ValueError, "one capture"):
            self.run_folds()
        self.views[1]["capture"] = 0
        self.views[1]["input_sha256"]["depth"] = "C"
        with self.assertRaisesRegex(ValueError, "Repeated depth"):
            self.run_folds()
        self.views[1]["input_sha256"]["depth"] = "B"
        self.views[1]["world_from_camera"][0, 0] = -1.
        with self.assertRaisesRegex(ValueError, "rigid camera"):
            self.run_folds()

    def test_geometry_and_ranking(self):
        candidates = [dict(score=.8, camera_from_grasp=np.eye(4), width_m=.095),
                      dict(score=.9, camera_from_grasp=np.eye(4), width_m=.085)]
        choices = list(validation.options(candidates, [.01, .03], .1))
        self.assertEqual(len(choices), 6)
        checks = [status()] * len(choices)
        best = validation.select(choices, checks, checks, .03, True)
        self.assertEqual(best, 3)
        self.assertIsNone(validation.project_jaws(np.eye(4), np.eye(3), .05, .03, .06))
        pose = np.eye(4)
        pose[2, 3] = 1.
        jaw = validation.project_jaws(pose, np.eye(3), .05, .03, .06)
        np.testing.assert_allclose(jaw, [[.03, -.025], [-.03, -.025], [-.03, .025], [.03, .025]])
