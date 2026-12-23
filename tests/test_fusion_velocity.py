import unittest

import numpy as np

from tools.fusion_velocity import VelocityReview, reference_velocities


class VelocityTests(unittest.TestCase):
    def test_reference_uses_adjacent_truth_ids_and_elapsed_seconds(self):
        frames = [dict(timestamp_ns=t*1_000_000) for t in (0, 400, 1000, 2100, 2500)]
        targets = [[dict(id="p", kind="person", xy=[x, -2*x])] for x in (0., .4, 1., 2.1, 2.5)]
        reference = reference_velocities(frames, targets)
        self.assertEqual([len(row) for row in reference], [0, 1, 0, 0, 0])
        np.testing.assert_allclose(reference[1]["person", "p"], [1., -2.])
        targets[1][0]["id"] = "another"
        self.assertFalse(any(reference_velocities(frames, targets)))

    def test_pairs_by_identity_even_when_track_numbers_change(self):
        reference = [{}, {("car", "a"): [1., 0.], ("person", "p"): [0., 1.]},
                     {("car", "a"): [1., 0.], ("person", "p"): [0., 1.]}]
        a, b = VelocityReview(reference), VelocityReview(reference)
        a.record(1, {"a": "1", "p": "2"}, [dict(id="1", velocity=[1., 0.]), dict(id="2", velocity=[4., 3.])])
        b.record(1, {"a": "2"}, [dict(id="2", velocity=[-1., 0.])])
        a.record(2, {"a": "1", "p": "3"}, [dict(id="1", velocity=[2., 0.]), dict(id="3", velocity=[1., 1.])])
        b.record(2, {"a": "9", "p": "8"}, [dict(id="9", velocity=[1., 0.]), dict(id="8", velocity=[0., 1.])])
        summary = b.compare(a)
        car, ped = summary["car"], summary["pedestrian"]
        self.assertEqual((car["pairs"], car["mean_a"], car["mean_b"]), (2, .5, 1.))
        self.assertAlmostEqual(car["p95_b"], 1.9)
        self.assertEqual(car["largest_increase"], dict(frame=2, track_a="1", track_b="2", error_a=0., error_b=2.))
        self.assertEqual((ped["pairs"], ped["mean_a"], ped["mean_b"]), (1, 1., 0.))
        self.assertNotIn("largest_increase", ped)
        self.assertEqual(b.compare(VelocityReview(reference)), {})

    def test_shape_relinks_only_score_paired_measured_returns_in_candidate(self):
        reference = [{("car", target): [2., 0.] for target in ("same", "baseline", "coasting", "only_b")}]
        a, b = VelocityReview(reference), VelocityReview(reference)
        a.record(0, {"same": "old", "baseline": "first", "coasting": "coast"}, [
            dict(id="old", velocity=[2., 0.]),
            dict(id="first", velocity=[2., 0.], vehicle_shape_relink={}),
            dict(id="coast", velocity=[2., 0.]),
        ])
        b.record(0, {"same": "restored", "baseline": "new", "coasting": "guess", "only_b": "extra"}, [
            dict(id="restored", velocity=[2., 1.5], vehicle_shape_relink={}, coasting=False),
            dict(id="new", velocity=[2., 4.]),
            dict(id="guess", velocity=[2., 3.], vehicle_shape_relink={}, coasting=True),
            dict(id="extra", velocity=[2., 7.], vehicle_shape_relink={}),
        ])
        result = b.compare(a)
        self.assertEqual(result["car"]["pairs"], 3)
        returns = result["lidar_shape_relink"]
        self.assertEqual((returns["pairs"], returns["mean_a"], returns["mean_b"]), (1, 0., 1.5))
        self.assertEqual(returns["largest_increase"], dict(frame=1, track_a="old", track_b="restored",
                                                          error_a=0., error_b=1.5))


if __name__ == "__main__":
    unittest.main()
