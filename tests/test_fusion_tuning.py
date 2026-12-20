import unittest
import numpy as np

from tools.fusion_tracker import CuboidTrack, TrackerPolicy
from tools.fusion_tuning import IdentityScore, measures, policies


def observation(x, y, orientation=(0., 0., 0., 1.), name="car"):
    return dict(center=[x, y, 0.], orientation_xyzw=list(orientation), confidence=.9, class_name=name)


class TuningTests(unittest.TestCase):
    def test_vehicle_heading_is_axial_and_does_not_constrain_pedestrians(self):
        def speed(policy, orientation, kind):
            track = CuboidTrack("a", observation(0., 0., orientation, kind), 0, policy)
            track.predict(500_000_000)
            track.observe_lidar(observation(2., .5, orientation, kind))
            return track.state[3:]
        normal, constrained = TrackerPolicy(), TrackerPolicy(lateral_sigma=.15)
        forward = (0., 0., 0., 1.)
        reference = speed(normal, forward, "car")
        filtered = speed(constrained, forward, "car")
        self.assertAlmostEqual(reference[0], filtered[0])
        self.assertLess(abs(filtered[1]), abs(reference[1]))
        np.testing.assert_allclose(filtered, speed(constrained, (0., 0., 1., 0.), "car"))
        np.testing.assert_allclose(speed(normal, forward, "pedestrian"), speed(constrained, forward, "pedestrian"))

    def test_identity_assignment_penalizes_fragmentation(self):
        score = IdentityScore()
        target = dict(kind="car", xy=[10., 2.], id="true")
        for identity in ["1", "1", "2", "2"]:
            score.add([target], [dict(target, id=identity)])
        result = measures(score.counts())
        self.assertEqual(result["recall"], 1.)
        self.assertEqual(result["precision"], 1.)
        self.assertEqual(result["idf1"], .5)
        self.assertEqual(result["switches"], 1)
        self.assertEqual(measures(IdentityScore().counts())["idf1"], 0.)

    def test_reproducible_policies_and_rejected_configurations(self):
        baseline = list(policies(12))
        self.assertEqual(len(baseline), 12)
        self.assertEqual(baseline[0], TrackerPolicy())
        self.assertEqual(baseline, list(policies(20))[:12])
        for invalid in (dict(birth_score=.1), dict(heading_cost=float("inf")), dict(lateral_sigma=-1.),
                        dict(coast_s=1.7), dict(camera_scale=float("nan")), dict(weak_score=True)):
            with self.assertRaises(ValueError):
                TrackerPolicy(**invalid)
