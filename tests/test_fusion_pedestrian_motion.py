from copy import deepcopy
import unittest

import numpy as np

from tools import fusion_pedestrian_motion as motion


def sample(i, key="a", *, offset=0., confidence=.8):
    return dict(class_name="pedestrian", id=key, center=[i * .5, offset, 1.], velocity=[1., 0.],
                coasting=False, confidence=confidence, camera_evidence=[{"camera": "CAM_FRONT"}])


def frames(n):
    return [dict(timestamp_ns=i * 500_000_000) for i in range(n)]


class PedestrianMotionTests(unittest.TestCase):
    def test_local_fit_corrects_a_noisy_position_without_feedback(self):
        groups = [[sample(i)] for i in range(9)]
        center = groups[4][0]
        center.update(center=[2., .5, 1.1], velocity=[.1, .3], confidence=.4, previous_sweep=True)
        saved = deepcopy(groups)
        stats = motion.refine(frames(9), groups)
        self.assertGreaterEqual(stats["positions"], 1)
        self.assertGreaterEqual(stats["velocities"], 1)
        self.assertAlmostEqual(center["velocity"][0], 1.)
        self.assertLess(center["center"][1], .06)
        self.assertEqual(center["center"][2], 1.1)
        self.assertEqual(center["camera_evidence"], saved[4][0]["camera_evidence"])
        self.assertEqual(center["confidence"], .4)
        self.assertEqual(center["pedestrian_motion"]["observed"], 8)
        self.assertEqual(groups[0], saved[0])
        self.assertEqual(groups[-1], saved[-1])

    def test_coasts_do_not_vote_and_outside_frames_do_not_extrapolate(self):
        groups = [[sample(i)] for i in range(9)]
        for i in (0, 3, 4, 5, 8):
            groups[i][0].update(coasting=True, center=[i * .5, .6, 1.])
        saved = deepcopy(groups)
        motion.refine(frames(9), groups)
        self.assertEqual(groups[0], saved[0])
        self.assertEqual(groups[-1], saved[-1])
        self.assertTrue(groups[3][0]["coasting"])
        self.assertEqual(groups[3][0]["pedestrian_motion"]["observed"], 4)
        self.assertAlmostEqual(groups[3][0]["center"][1], 0.)
        self.assertEqual(groups[4], saved[4])

    def test_do_not_straighten_a_stop_a_start_or_a_turn(self):
        for speed in (.6, 1., 1.5):
            for kind in ("stop", "start", "turn"):
                with self.subTest(speed=speed, kind=kind):
                    groups = [[sample(i, confidence=.35)] for i in range(9)]
                    for i, (box,) in enumerate(groups):
                        box["center"] = [0. if kind == "start" else speed * min(i, 4) * .5,
                                         0. if kind == "stop" else speed * max(0, i - 4) * .5, 1.]
                    saved = deepcopy(groups)
                    motion.refine(frames(9), groups)
                    self.assertEqual(groups[3:6], saved[3:6])

    def test_collision_veto_is_symmetric_and_rechecked_for_neighbors(self):
        people = [sample(0, key=k, offset=y) for k, y in zip("abc", (0., .7, 1.4))]
        for order in ([0, 1, 2], [2, 0, 1]):
            selected = [people[i] for i in order]
            positions = [[0., .55], [0., 1.], [0., 1.2]]
            # The first two proposals are too close and so are the other two.
            proposed = {i: (positions[j],) for i, j in enumerate(order)}
            np.testing.assert_allclose(motion.resolve(selected, proposed), [p["center"][:2] for p in selected])
        # Rejecting the two at the right makes the left correction unsafe too.
        chain = {0: ([0., .3],), 1: ([0., .95],), 2: ([0., 1.25],)}
        np.testing.assert_allclose(motion.resolve(people, chain), [[0., 0.], [0., .7], [0., 1.4]])
        # A correction can be safe only if the adjacent person also moves.
        result = motion.resolve(people[:2], {0: ([0., .3],), 1: ([0., .9],)})
        np.testing.assert_allclose(result, [[0., .3], [0., .9]])
        result = motion.resolve(people[:2], {0: ([0., .8],), 1: ([0., 0.],)})
        np.testing.assert_allclose(result, [[0., 0.], [0., .7]])

    def test_keeps_wavelet_velocity_and_excludes_nonpedestrian_and_filtered(self):
        groups = [[sample(i), dict(sample(i), class_name="car"), dict(sample(i), surface_review={})]
                  for i in range(7)]
        groups[3][0].update(center=[1.6, 0., 1.], velocity_refined=True, velocity=[1.1, 0.])
        saved = deepcopy(groups)
        motion.refine(frames(7), groups)
        self.assertEqual(groups[3][0]["velocity"], [1.1, 0.])
        self.assertFalse(groups[3][0]["pedestrian_motion"]["velocity"])
        self.assertEqual([g[1:] for g in groups], [g[1:] for g in saved])

    def test_irregular_timing_is_in_seconds_and_one_side_is_not_enough(self):
        t = np.array([-1.4, -.91, -.35, .03, .61, 1.])
        xy = np.c_[4 + .7 * t, 10. - 1.2 * t]
        p, v, residual = motion.fit(t, xy, np.full(6, .8))
        np.testing.assert_allclose(p, [4., 10.])
        np.testing.assert_allclose(v, [.7, -1.2])
        self.assertLess(residual.max(), 1.e-9)
        self.assertIsNone(motion.fit(t + 2., xy, np.full(6, .8)))
        self.assertIsNone(motion.fit(t, xy, np.zeros(6)))


if __name__ == "__main__":
    unittest.main()
