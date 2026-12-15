import unittest
import numpy as np

from tools.surround_pose_tracking import align_for_scoring, common_interval, compensate, planar
from tools.surround_motion import measurements, estimate


class PoseTrackingTests(unittest.TestCase):
    def setUp(self):
        self.params = dict(radius=0.3, wheelbase=2.59, track=1.51, ratio=15)
        self.samples = [
            dict(
                utime=t,
                steer_corrected=0,
                **{w + "_wheel_speed": 100 / np.pi for w in ("FL", "FR", "RL", "RR")},
            )
            for t in (100000, 200000, 300000, 400000)
        ]

    def test_common_time_requires_every_camera(self):
        rows = [
            dict(
                timestamp_ns=t * 1000,
                cameras=[dict(timestamp_ns=(t + d) * 1000) for d in (-1, 0, 2, 10, 20, 50000)],
            )
            for t in (100000, 150000, 350000, 400000)
        ]
        frames, poses = common_interval(rows, self.samples, self.params)
        self.assertEqual(frames, rows[1:3])
        for model in poses.values():
            self.assertAlmostEqual(model[400000][0, 3] - model[350000][0, 3], 0.05)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            common_interval(rows[:2], self.samples, self.params)

    def test_camera_skew_compensated_without_recorded_pose(self):
        # Deliberately invalid recorded poses and precomputed camera projection.
        lidar = planar(2, 0, 0)
        frame = dict(
            timestamp_ns=1000,
            world_from_ego=None,
            world_from_lidar=None,
            ego_from_lidar=lidar,
            cameras=[dict(timestamp_ns=2000, T_camera_lidar_same_time=planar(1, 0, 0), T_camera_source=None)],
        )
        poses = {1: planar(20, 0, np.pi / 2), 2: planar(20, 0.4, np.pi / 2)}
        result = compensate(frame, poses)
        np.testing.assert_allclose(result["world_from_lidar"][:2, 3], [20, 2])
        np.testing.assert_allclose(result["cameras"][0]["T_camera_source"], planar(0.6, 0, 0), atol=1.0e-12)
        self.assertIsNone(frame["cameras"][0]["T_camera_source"])

    def test_scoring_changes_coordinates_without_translating_velocity(self):
        trail = [[1.0, 0.0], [2.0, 0.0]]
        state = dict(xy=[2.0, 0.0], velocity=[1.0, 0.0], trail=trail)
        align_for_scoring([state], planar(3, 5, np.pi / 2))
        np.testing.assert_allclose(state["velocity"], [0.0, 1.0], atol=1.0e-10)
        np.testing.assert_allclose(state["xy"], [3.0, 7.0])
        np.testing.assert_allclose(state["trail"], [[3, 6], [3, 7]])
        self.assertEqual(trail, [[1.0, 0.0], [2.0, 0.0]])

    def test_no_extrapolation_or_duplicate_sensor_times(self):
        data = measurements(self.samples)
        for stamps in ([99999, 200000], [200000, 400001], [200000, 200000]):
            with self.assertRaises(ValueError):
                estimate(data, np.array(stamps), self.params)
        with self.assertRaisesRegex(ValueError, "distinct"):
            measurements([self.samples[0]] * 2)
