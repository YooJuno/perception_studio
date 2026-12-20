import unittest

import numpy as np

from tools.fusion_surface import SurfaceReview, repeated_surfaces, surface_points
from tools.fusion_visibility import SweepVisibility
from test_fusion_replay import camera
from test_fusion_sweeps import person


class SurfaceReviewTests(unittest.TestCase):
    def setUp(self):
        self.box = dict(person(12., .56), id="track-4", coasting=False)
        self.points = np.array([[11.7, y, z] for y in np.linspace(-.12, .12, 6)
                                for z in np.linspace(.28, 1., 6)])
        self.stamps = [i * 500_000_000 for i in range(7)]

    def collect(self, *, supported=(), missing=(), blocked=False, strong=False):
        review = SurfaceReview()
        for i, stamp in enumerate(self.stamps):
            pose = np.eye(4)
            pose[0, 3] = i * .2
            points = self.points - pose[:3, 3]
            if blocked:
                points = points * .5
            view = camera(stamp)
            if i in supported:
                view["detections"] = [dict(class_name="person", bbox_xyxy=[300., 190., 340., 280.], confidence=.9)]
            box = dict(self.box, confidence=.91 if i == 2 and strong else .56)
            review.observe(stamp, [box], pose, (0., 0.), [view] if i not in missing else [], points)
        return review

    def test_filter_and_interactive_review_preserve_separate_results(self):
        for retain in (True, False):
            review = self.collect()
            groups = [[self.box.copy(), dict(self.box, id="track-2")],
                      [dict(self.box, coasting=True)]]
            stats = {}
            review.finish(groups, stats, retain=retain)
            self.assertEqual(stats["surface_review"]["track-4"],
                             dict(observed=7, visible=7, repeated=7, camera_support=0))
            if retain:
                self.assertTrue(groups[0][0]["surface_review"])
                self.assertTrue(groups[1][0]["surface_review"])
                self.assertNotIn("surface_review", groups[0][1])
            else:
                self.assertEqual([len(row) for row in groups], [1, 0])
            self.assertFalse(review.samples)

    def test_positive_camera_or_strong_track_and_camera_loss_preserve_objects(self):
        for params in (dict(supported=(1, 3)), dict(missing=(3,)), dict(strong=True), dict(blocked=True)):
            with self.subTest(**params):
                self.assertEqual(self.collect(**params).candidates(), {})

    def test_predictions_do_not_vote(self):
        review = SurfaceReview()
        for stamp in self.stamps:
            review.observe(stamp, [dict(self.box, coasting=True)], np.eye(4), (0., 0.), [camera(stamp)], self.points)
        self.assertFalse(review.samples)

    def test_unseen_or_fast_repeats_and_moving_surfaces_do_not_count(self):
        self.assertIsNone(surface_points(SweepVisibility(self.points * .5, np.eye(4)), self.box))
        self.assertEqual(repeated_surfaces([(i * 30_000_000, self.points) for i in range(10)]), 0)
        self.assertEqual(repeated_surfaces([(t, self.points + [0., i, 0.]) for i, t in enumerate(self.stamps)]), 0)
