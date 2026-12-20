import argparse
import unittest

import numpy as np

from tools.fusion_replay import tracker_settings
from tools.fusion_tracker import FusionTracker, PedestrianMotion, TrackerPolicy
from test_fusion_sweeps import person


class PedestrianMotionTests(unittest.TestCase):
    def test_static_track_does_not_jump_to_a_passerby(self):
        tracker = FusionTracker(TrackerPolicy(pedestrian_motion=True))
        for i, x in enumerate((12., 11.91, 12.05, 12.02)):
            prior, = tracker.lidar(i * 500_000_000, [person(x)], [])
        strong = dict(person(13.1), id="walker")
        weak = dict(person(12.06, .27), id="stationary")
        observed = tracker.lidar(2_000_000_000, [strong], [weak])
        self.assertEqual(len(observed), 2)
        old = next(t for t in observed if t["id"] == prior["id"])
        self.assertAlmostEqual(old["center"][0], 12.06, delta=.1)
        self.assertFalse(old["coasting"])
        self.assertEqual(tracker.live[0].box["id"], "stationary")
        self.assertEqual(tracker.live[1].box["id"], "walker")

    def test_fast_motion_is_allowed_during_start_and_steady_travel(self):
        tracker = FusionTracker(TrackerPolicy(pedestrian_motion=True))
        for i in range(7):
            track, = tracker.lidar(i * 500_000_000, [person(10. + 1.8 * i)], [])
            self.assertEqual(track["id"], "track-1")
            self.assertFalse(track["coasting"])
        self.assertFalse(tracker.live[0].motion.stationary())
        self.assertGreater(track["velocity"][0], 3.)

    def test_uncertainty_and_elapsed_time_control_the_static_decision(self):
        def consistent(score, dt):
            motion = PedestrianMotion(0, person(12., score))
            for i, x in enumerate((12., 12.4, 12.4), 1):
                motion.observe(dt * i, person(x, score))
            return motion
        self.assertFalse(consistent(.95, 500_000_000).stationary())
        uncertain = consistent(.35, 500_000_000)
        self.assertTrue(uncertain.stationary())
        self.assertTrue(uncertain.accepts([13.5, 0.], [0., 0.], 1.))
        self.assertFalse(uncertain.accepts([13.5, 0.], [0., 0.], .5))
        self.assertFalse(consistent(.35, 1_000_000_000).stationary())

    def test_predictions_are_not_an_extra_measurement(self):
        tracker = FusionTracker(TrackerPolicy(pedestrian_motion=True))
        for i in range(3):
            tracker.scan(i * 500_000_000, [person()], np.eye(4))
        tracker.scan(1_500_000_000, [], np.eye(4))
        self.assertEqual(len(tracker.live[0].motion.samples), 3)
        self.assertFalse(tracker.live[0].motion.stationary())

    def test_only_the_two_scan_offline_preset_uses_the_gate(self):
        for preset in ("mini", "mini-offline"):
            for paired in (False, True):
                args = argparse.Namespace(tracker_preset=preset, previous_sweep=paired)
                self.assertEqual(tracker_settings(args)[1].pedestrian_motion, paired and preset == "mini-offline")
        with self.assertRaises(ValueError):
            TrackerPolicy(pedestrian_motion=1)
