import unittest
from unittest.mock import patch

import numpy as np

from tools.driving_evaluation import center_ap
from tools.driving_pedestrian_sweeps import Observation, Sweep
from tools.driving_perception import SceneTracker
from tools.driving_temporal import TemporalFusion, aligned_pedestrian


def frame(i, *, scene="recording", spacing=500_000_000):
    return dict(index=i, scene=scene, timestamp_ns=(i + 1) * spacing, world_from_lidar=np.eye(4),
                world_from_ego=np.eye(4), detector_from_lidar=np.eye(4))


def person(x, points=3):
    samples = np.column_stack((np.full(points, x), np.zeros(points), np.linspace(.65, 1.37, points)))
    return Observation("front", (50., 40., 80., 145.), .83, np.array([x, 0., 1.]), samples, 1.68, 0.)


def box(x, **extra):
    return dict(class_name="pedestrian", center=[x, 0., 1.], size=[.6, .6, 1.7],
                confidence=.75, camera_evidence=[], camera_recovered=False, orientation_xyzw=[0., 0., 0., 1.], **extra)


class TemporalTests(unittest.TestCase):
    def test_ego_motion_and_walking_at_two_hz_with_one_current_return(self):
        model = TemporalFusion()
        for i in range(3):
            f = frame(i)
            f["world_from_lidar"][0, 3] = .2 * i
            obs = person(8. + .5 * i, 1 if i == 2 else 3)
            with patch("tools.driving_temporal.scene_observations", return_value=(obs,)):
                out = model.supplement(f, np.empty((0, 3)), [], [], [], [])
            if i < 2:
                self.assertFalse(out)
        proposal, = out
        np.testing.assert_allclose(proposal["center"], [8.6, 0., 1.])
        self.assertEqual(proposal["lidar_returns"], 1)
        self.assertEqual([s["age_ms"] for s in proposal["sweep_support"]], [0., 500., 1000.])
        for layer in proposal["sweep_support"]:
            np.testing.assert_allclose(np.array(layer["points"])[:, 0], 8.6)

    def test_future_stale_and_ambiguous_observations_do_not_confirm(self):
        stamp = 2_000_000_000
        now = Sweep(4, stamp, (person(9.),))
        old = Sweep(3, stamp - 500_000_000, (person(8.5),))
        for other in [Sweep(5, stamp + 500_000_000, (person(9.5),)),
                      Sweep(0, stamp - 2_000_000_000, (person(7.),)),
                      Sweep(2, stamp - 1_000_000_000, (person(8.), person(8.02)))]:
            self.assertIsNone(aligned_pedestrian(person(9.), now, [old, other], np.eye(4), None))

    def test_history_cannot_cross_recordings_or_large_time_gaps(self):
        model = TemporalFusion()
        for f in [frame(0), frame(1), frame(2, scene="other"), frame(8, scene="other")]:
            with patch("tools.driving_temporal.scene_observations", return_value=(person(10.),)):
                self.assertFalse(model.supplement(f, np.empty((0, 3)), [], [], [], []))
        self.assertEqual(len(model.history), 1)

    def test_weak_update_cannot_create_steal_or_duplicate_a_track(self):
        tracker = SceneTracker(0)
        self.assertFalse(tracker.update(frame(0), [box(10., temporal_track="1")]))
        first, = tracker.update(frame(1), [box(10.)])
        direct, = tracker.update(frame(2), [box(10., temporal_track=first["id"]), box(10.1)])
        self.assertEqual(direct["id"], first["id"])
        self.assertNotIn("temporal_track", direct)
        weak, = tracker.update(frame(3), [box(10., temporal_track=first["id"])])
        self.assertEqual(weak["id"], weak["temporal_track"])
        # A weak update must not extend the 550 ms direct-observation timeout.
        self.assertFalse(tracker.update(frame(4), [box(10., temporal_track="99")]))

    def test_weak_update_needs_current_support_and_does_not_renew_priors(self):
        model = TemporalFusion()
        tracker = SceneTracker(0)
        points = person(10.).points
        with patch("tools.driving_temporal.obstacle_returns", side_effect=lambda scan, _: (scan, scan, np.zeros(len(scan)))):
            for i in range(2):
                f = frame(i, spacing=100_000_000)
                proposals = model.supplement(f, points, [], [box(10.)], [], [])
                model.observe_tracks(f, tracker.update(f, proposals))
            weak = dict(box(10.), confidence=.23)
            f = frame(2, spacing=100_000_000)
            self.assertFalse(model.supplement(f, np.empty((0, 3)), [weak], [], [], []))
            f = frame(3, spacing=100_000_000)
            proposals = model.supplement(f, points[:1], [weak], [], [], [])
            self.assertEqual([b["temporal_track"] for b in proposals], ["1"])
            hit, = model.observe_tracks(f, tracker.update(f, proposals))
            self.assertEqual(hit["id"], "1")
            self.assertFalse(hit["coasting"])
            self.assertEqual(model.priors["1"].stamp, 200_000_000)

    def test_one_image_region_cannot_birth_two_tracks_at_different_depths(self):
        model = TemporalFusion()
        with patch("tools.driving_temporal.scene_observations", return_value=(person(8.), person(12.))):
            for i in range(3):
                out = model.supplement(frame(i), np.empty((0, 3)), [], [], [], [])
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0]["confirmed_birth"])

    def test_center_ap_ranks_predictions_and_handles_unlabeled_class(self):
        boxes = [dict(xy=[1., 0.], confidence=.9), dict(xy=[1., 0.], confidence=.8),
                 dict(xy=[8., 0.], confidence=.7), dict(xy=[100., 0.], confidence=1.)]
        row = dict(ego=[0., 0.], gt=[dict(xy=[1., 0.]), dict(xy=[6., 0.])], test=boxes)
        self.assertAlmostEqual(center_ap([row], "test", 50), (1. + 2. / 3.) / 2.)
        self.assertIsNone(center_ap([dict(row, gt=[])], "test", 50))
        self.assertEqual(center_ap([dict(row, test=[])], "test", 50), 0.)
        self.assertIsNone(center_ap([dict(row, test=[dict(xy=[1., 0.])])], "test", 50))
