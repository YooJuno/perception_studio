import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial import cKDTree

from tools.driving_mask_fusion import PedestrianMaskRecovery, planar_depth_rejections
from tools.driving_pedestrian_sweeps import (
    Observation, PedestrianSweeps, Sweep, TrackAnchor, match_history, motion_fit, track_proposal,
)
from tools.pedestrian_label_recovery import ObstacleSweep
from tools.pedestrian_mask_detection import MaskGeometry


def observation(x, *, score=.83):
    return Observation("front", (50., 40., 80., 145.), score, np.array([x, 0., 1.]),
                       np.array([[x - .15, 0., .65], [x + .15, 0., 1.37]]), 1.68, 0.)


class PedestrianSweepTests(unittest.TestCase):
    def test_mask_geometry_projects_each_sweep_once_per_camera(self):
        points = np.array([[2., 3., 4.]])
        earlier = np.array([[1., 3., 4.]])
        sweeps = [ObstacleSweep(0, points, points, np.zeros(1)),
                  ObstacleSweep(50_000_000, earlier, earlier, np.zeros(1))]
        geometry = MaskGeometry(points, sweeps)
        front = dict(camera_id="front", T_camera_source=np.eye(4), K=np.eye(3), image_size=(10, 10))
        transform = np.eye(4)
        transform[0, 3] = 1.
        left = dict(front, camera_id="left", T_camera_source=transform)

        projected = geometry.project(front)
        self.assertIs(geometry.project(front), projected)
        np.testing.assert_allclose(projected, [[[.5, .75, 4., 0.]], [[.25, .75, 4., 0.]]])
        np.testing.assert_allclose(geometry.project(left), [[[.75, .75, 4., 0.]], [[.5, .75, 4., 0.]]])

    def test_mask_recovery_rejects_a_future_link_before_reading_it(self):
        recovery = PedestrianMaskRecovery()
        read_points = Mock()
        frame = dict(timestamp_ns=100_000_000, world_from_lidar=np.eye(4), detector_from_lidar=np.eye(4))
        with self.assertRaisesRegex(ValueError, "earlier LiDAR sweep"):
            recovery.recover(frame, np.empty((0, 3)), [], [], [dict(detections=[{}])],
                             [SimpleNamespace(age_ns=-1)], read_points)
        read_points.assert_not_called()

    def test_mask_depth_background_rejection_needs_sides_and_earlier_scans(self):
        candidate = dict(center=[9., 0., 1.], camera_evidence=[{"camera": "front"}], depth_review={"current_returns": 2})
        wall = np.array([[8.8, y, z] for y in np.linspace(-1., 1., 12) for z in (.5, .75, 1., 1.25, 1.5)])
        compact = wall[np.abs(wall[:, 1]) < .4]
        confirmed = dict(candidate, camera_evidence=[{"camera": "front"}, {"camera": "left"}])
        self.assertEqual(planar_depth_rejections([wall] * 3, [candidate, confirmed]), {id(candidate)})
        self.assertFalse(planar_depth_rejections([wall] * 2, [candidate]))
        self.assertFalse(planar_depth_rejections([compact] * 3, [candidate]))

    def test_mask_recovery_aligns_only_recent_processed_scans(self):
        recovery = PedestrianMaskRecovery()
        points = np.array([[10., 1., 1.]])
        old = dict(timestamp_ns=100_000_000, world_from_lidar=np.eye(4), detector_from_lidar=np.eye(4))
        recovery.recover(old, points, [], [], [], [], Mock())
        pose = np.eye(4)
        pose[0, 3] = 1
        recorded_scans = []
        def hypotheses(*args, sweeps, **kwargs):
            recorded_scans.append(sweeps)
            return []
        with (
            patch("tools.driving_mask_fusion.obstacle_returns",
                  side_effect=lambda scan, _: (scan, scan, np.zeros(len(scan)))),
            patch("tools.driving_mask_fusion.new_pedestrians", return_value=[]),
            patch("tools.driving_mask_fusion.recover_missed_depths", side_effect=hypotheses),
            patch("tools.driving_mask_fusion.recover_sparse_depths", return_value=[]),
        ):
            current = dict(old, timestamp_ns=200_000_000, world_from_lidar=pose)
            _, ages = recovery.recover(current, points, [], [], [dict(detections=[{}])], [], Mock())
            later = dict(current, timestamp_ns=500_000_000)
            _, later_ages = recovery.recover(later, points, [], [], [dict(detections=[{}])], [], Mock())
        self.assertEqual(ages, [100_000_000])
        self.assertEqual(later_ages, [])
        np.testing.assert_allclose(recorded_scans[0][1].points, [[9., 1., 1.]])

    def test_ego_pose_and_track_motion_align_earlier_returns(self):
        fusion = PedestrianSweeps()
        for index, x in enumerate((8.8, 8.9, 9.0)):
            pose = np.eye(4)
            pose[0, 3] = index * .25
            frame = dict(index=index, timestamp_ns=(index + 1) * 100_000_000,
                         world_from_lidar=pose, detector_from_lidar=np.eye(4))
            with patch("tools.driving_pedestrian_sweeps.scene_observations", return_value=(observation(x),)):
                proposals = fusion.supplement(frame, np.empty((0, 3)), [], [], [])
            if index < 2:
                self.assertFalse(proposals)
        proposal, = proposals
        self.assertEqual(proposal["lidar_returns"], 2)
        self.assertEqual([s["frame_index"] for s in proposal["sweep_support"]], [2, 0, 1])
        self.assertEqual([s["age_ms"] for s in proposal["sweep_support"]], [0., 200., 100.])
        np.testing.assert_allclose(proposal["center"], [8.5, 0., 1.])
        for sweep in proposal["sweep_support"]:
            np.testing.assert_allclose(sweep["points"], [[8.35, 0., .65], [8.65, 0., 1.37]])

    def test_future_and_fast_inconsistent_returns_do_not_support_a_proposal(self):
        current = observation(9.)
        history = [Sweep(6, 600_000_000, (observation(7.),)),
                   Sweep(8, 800_000_000, (observation(8.91),)),
                   Sweep(9, 900_000_000, (observation(8.89),)),
                   Sweep(11, 1_100_000_000, (observation(9.),))]
        matched = match_history(current, history, 1_000_000_000)
        self.assertEqual([sweep.index for sweep, _, _ in matched], [8, 9])
        self.assertIsNone(motion_fit(current, matched[:1]))
        inconsistent = [(matched[0][0], .2, observation(9.6)), matched[1]]
        self.assertIsNone(motion_fit(current, inconsistent))

    def test_discontinuous_input_discards_earlier_sweeps(self):
        fusion = PedestrianSweeps()
        with patch("tools.driving_pedestrian_sweeps.scene_observations", return_value=(observation(9.),)):
            for index, timestamp in enumerate((100_000_000, 200_000_000, 850_000_000)):
                frame = dict(index=index, timestamp_ns=timestamp, world_from_lidar=np.eye(4),
                             detector_from_lidar=np.eye(4))
                self.assertFalse(fusion.supplement(frame, np.empty((0, 3)), [], [], []))
        self.assertEqual([sweep.index for sweep in fusion.history], [2])

    def test_track_recovery_needs_current_points_and_two_measured_sweeps(self):
        def scan(index, rows):
            points = np.array(rows).reshape(-1, 3)
            return Sweep(index, index * 100_000_000, (), points, cKDTree(points[:, :2]))

        anchor = TrackAnchor(900_000_000, 800_000_000, np.array([8.9, 0., 1.]),
                             np.array([1., 0.]), 1.7, 0., .82, 2)
        history = [scan(8, [[8.8, 0., .65], [8.8, 0., 1.25]]),
                   scan(9, [[8.9, 0., .65], [8.9, 0., 1.25]])]
        current = scan(10, [[9., 0., 1.]])
        proposal = track_proposal(anchor, current, history, np.eye(4))
        self.assertEqual(proposal["lidar_returns"], 1)
        self.assertEqual([s["frame_index"] for s in proposal["sweep_support"]], [10, 8, 9])
        np.testing.assert_allclose(proposal["center"], [9., 0., 1.])
        self.assertIsNone(track_proposal(anchor, scan(10, []), history, np.eye(4)))
        self.assertIsNone(track_proposal(anchor, current, history[:1], np.eye(4)))
