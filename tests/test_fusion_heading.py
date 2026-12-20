from copy import deepcopy
from math import cos, pi, sin
import unittest
from unittest.mock import patch

import numpy as np

from tools import fusion_heading as review
from tools import fusion_vehicle_face as face
from tools import train_fusion_vehicle_face as training
from test_fusion_offline import vehicle
from test_fusion_replay import camera


def recording(angles, speed=0., stamps=None):
    frames, groups, scans = [], [], []
    for i, angle in enumerate(angles):
        stamp = int(stamps[i]*1.e9) if stamps else i * 500_000_000
        frames.append(dict(timestamp_ns=stamp, world_from_lidar=np.eye(4)))
        box = dict(vehicle("a", 14. + speed*i*.5), velocity=[speed, 0.],
                   orientation_xyzw=[0., 0., sin(angle/2), cos(angle/2)])
        groups.append([box])
        scans.append(({"a": dict(box, id="measurement")}, np.eye(4), []))
    return frames, groups, scans


def empty(_):
    return np.empty((0, 3))


class HeadingTests(unittest.TestCase):
    def test_parked_car_across_an_occlusion_corrects_only_yaw_and_matched_detection(self):
        frames, groups, scans = recording([.02, -.01, pi, .01, .015], stamps=[0., .5, 1., 5., 5.5])
        detected = [[vehicle("other", 18.), deepcopy(scan[0]["a"])] for scan in scans]
        before = deepcopy(groups)
        stats = review.refine(frames, groups, scans, empty, detected)
        self.assertEqual(stats["flipped"], 1)
        self.assertEqual(stats["sections"], 1)
        self.assertEqual(groups[2][0]["heading_review"]["source"], "consensus")
        for i, group in enumerate(groups):
            self.assertLess(abs(review.heading(group[0])), .03)
            self.assertAlmostEqual(review.heading(detected[i][1]), review.heading(group[0]))
            self.assertEqual(detected[i][0], vehicle("other", 18.))
            for key in ("velocity", "id", "size", "center", "confidence"):
                self.assertEqual(before[i][0][key], group[0][key])

    def test_consistent_reverse_does_not_reverse_a_cars_heading(self):
        frames, groups, scans = recording([0.] * 6, speed=-3.)
        stats = review.refine(frames, groups, scans, empty)
        self.assertEqual(stats["flipped"], 0)
        self.assertTrue(all(abs(review.heading(g[0])) < .01 for g in groups))

    def test_continuous_motion_breaks_a_tie_but_unknown_direction_abstains(self):
        for speed, flipped in [(4., 2), (0., 0)]:
            frames, groups, scans = recording([0., pi, 0., pi], speed)
            for f in frames:
                f["cameras"] = [camera(f["timestamp_ns"])]
            with patch.object(face, "crop", side_effect=AssertionError("Rejected camera was read")):
                stats = review.refine(frames, groups, scans, empty)
            self.assertEqual(stats["flipped"], flipped)
            self.assertEqual(stats["undecided"], int(not speed))
            self.assertTrue(all(bool(g[0].get("heading_uncertain")) == (speed == 0.) for g in groups))

    def test_does_not_read_images_when_only_shape_can_change_the_decision(self):
        frames, groups, _ = recording([0., 0., pi, 0., 0.])
        scans = [({}, np.eye(4), [camera(f["timestamp_ns"])]) for f in frames]
        with patch.object(face, "load_model", side_effect=AssertionError("Unneeded classifier loaded")):
            stats = review.refine(frames, groups, scans, empty)
        self.assertEqual(stats["flipped"], 1)

    def test_camera_votes_cannot_overrule_conflicting_shape(self):
        frames, groups, _ = recording([0., pi, 0., pi])
        plan = review.HeadingSection(next(review.sections(groups, np.arange(len(frames)) * .5)))
        plan.views = [1.8, 1.9]
        self.assertEqual(plan.decide(), (1, "image"))
        plan.heights = {(1, 0): [[.45, .5]]*2, (-1, 0): [[.05, .1]]*2}
        self.assertEqual(plan.decide(), (0, None))
        plan.views = []
        self.assertEqual(plan.decide(), (-1, "shape"))

    def test_motion_gap_splits_and_irregular_constant_rate_turn_is_preserved(self):
        times = np.array([0., .4, .9, 1.6, 2.1])
        angles = times * .3 + 3.
        np.testing.assert_allclose(review.smooth_axis(times, angles), angles, atol=1.e-10)
        _, groups, _ = recording(angles, speed=3.)
        self.assertEqual(len(list(review.sections(groups, times))), 1)
        times[2:] += 3.
        self.assertEqual(len(list(review.sections(groups, times))), 2)

    def test_face_is_rectified_only_for_valid_visible_ends(self):
        view = camera(0)
        box = vehicle("a", 14.)
        i, quad, side = face.visible_end(box, np.eye(4), [view], 0)
        self.assertEqual((i, side), (0, -1))
        crop = face.crop(view, quad, {"CAM_FRONT": np.zeros((400, 640, 3), np.uint8)})
        self.assertEqual(crop.shape, (32, 48, 3))
        self.assertTrue(np.isfinite(face.logit(face.load_model(), face.features(crop))))
        self.assertIsNone(face.visible_end(box, np.eye(4), [view], 200_000_000))
        box["orientation_xyzw"] = [0., 0., sin(pi/4), cos(pi/4)]
        self.assertIsNone(face.visible_end(box, np.eye(4), [view], 0))

    def test_training_never_uses_validation_scenes(self):
        with self.assertRaisesRegex(ValueError, "Mini training"):
            list(training.examples("scene-0103", [], [], None))
        with self.assertRaisesRegex(ValueError, "Mini training"):
            training.train([("scene-0916", np.ones(face.FEATURE_COUNT), 1)])
