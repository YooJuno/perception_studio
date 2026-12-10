import math
import unittest

import numpy as np

from tools.static_scene import motion_for_track, points_inside_boxes


class StaticSceneTests(unittest.TestCase):
    def test_motion_uses_observations_and_leaves_long_gaps_unclassified(self):
        observed = [{"timestamp_ns": t * 200_000_000, "center_world_m": [0, .4 * t, 0], "evidence": "observed"}
                    for t in range(8)]
        predicted = {**observed[-1], "timestamp_ns": 2_000_000_000, "evidence": "predicted_gap"}
        distant = {**observed[-1], "timestamp_ns": 5_000_000_000}
        results = list(motion_for_track([*observed, predicted, distant], .3, 1.))
        self.assertEqual(len(results), 9)
        self.assertEqual({state for _, state, _ in results[:-1]}, {"moving"})
        self.assertEqual(results[-1][1:], ("unknown", None))

    def test_oriented_box_matches_only_its_intersecting_points(self):
        box = {"center_m": [5, 0, 0], "size_m": [4, 2, 2],
               "orientation_xyzw": [0, 0, math.sqrt(.5), math.sqrt(.5)]}
        points = np.array([[5, 1.5, 0], [6.5, 0, 0], [5, 0, 1.5]])
        np.testing.assert_array_equal(points_inside_boxes(points, [box], 0), [True, False, False])
