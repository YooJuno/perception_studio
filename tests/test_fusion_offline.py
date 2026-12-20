import argparse
from copy import deepcopy
import unittest

import numpy as np

from tools import fusion_replay
from tools.fusion_offline import refine
from test_fusion_replay import car


def vehicle(identity, x, score=.95, *, coasting=False):
    return dict(car(x, score), id=identity, coasting=coasting, velocity=[0., 0.])


def recorded(rows, early=None):
    stamps = [i * 500_000_000 for i in range(len(rows))]
    return refine(stamps, rows, early or [[] for _ in rows])


class OfflineTrackingTests(unittest.TestCase):
    def test_joins_motion_across_short_gap_without_fabricating_evidence(self):
        rows = [[vehicle("a", 10)], [vehicle("a", 11)], [], [vehicle("b", 13)], [vehicle("b", 14)]]
        original = deepcopy(rows)
        result, stats = recorded(rows)
        self.assertEqual(rows, original)
        self.assertEqual((stats["joined"], stats["interpolated"]), (1, 1))
        self.assertEqual([group[0]["id"] for group in result], ["a"] * 5)
        gap, = result[2]
        self.assertTrue(gap["coasting"] and gap["interpolated"])
        self.assertFalse(gap["camera_evidence"])
        np.testing.assert_allclose(gap["center"], [12., 0., .7])
        self.assertEqual(result[-1][0]["input_id"], "b")

    def test_parked_vehicle_reuses_id_across_long_gap_without_filling_it(self):
        rows = [[vehicle("a", x)] for x in (15., 15.1, 14.95)]
        rows += [[] for _ in range(10)]
        rows += [[vehicle("b", x)] for x in (15.3, 15.25, 15.2)]
        result, stats = recorded(rows)
        self.assertEqual(stats["joined"], 1)
        self.assertEqual(result[-1][0]["id"], "a")
        self.assertFalse(any(result[3:-3]))
        rows[-1] = [vehicle("b", 19.)]
        self.assertEqual(recorded(rows)[1]["joined"], 0)

    def test_ambiguous_successors_and_overlapping_tracks_stay_distinct(self):
        rows = [[vehicle("a", 10.)], [vehicle("a", 10.)], [],
                [vehicle("b", 9.9), vehicle("c", 10.1)], [vehicle("b", 9.9), vehicle("c", 10.1)]]
        result, stats = recorded(rows)
        self.assertFalse(stats["joined"])
        self.assertEqual({b["id"] for b in result[-1]}, {"b", "c"})

    def test_only_confirmed_early_observations_are_counted(self):
        rows = [[vehicle("transient", 22., .7)], [vehicle("a", 11.)], [vehicle("a", 12.)],
                [vehicle("a", 13., .2, coasting=True)]]
        pending = [[vehicle("a", 10., .4), vehicle("b", 20., .4)], [], [], []]
        results, stats = recorded(rows, pending)
        self.assertEqual((stats["backfilled"], stats["discarded"]), (1, 1))
        self.assertEqual([t["id"] for t in results[0]], ["a"])
        self.assertTrue(results[0][0]["backfilled"])
        self.assertEqual(results[-1], [])

    def test_replay_keeps_detector_output_and_separates_offline_policy(self):
        preset, policy = fusion_replay.tracker_settings(argparse.Namespace(tracker_preset="mini-offline"))
        self.assertEqual(preset, "mini-offline")
        frames = [dict(timestamp_ns=i*500_000_000, frame=str(i), cameras=[],
                       world_from_lidar=np.eye(4), world_from_ego=np.eye(4)) for i in range(4)]
        boxes = [[car(10., score=.42)]] + [[car(10.)] for _ in range(3)]
        args = (frames, [[] for _ in frames], {"lidar": boxes}, None, ("all", 1, 1, 0., 180), "lidar", policy)
        online, _ = fusion_replay.replay(*args)
        offline, summary = fusion_replay.replay(*args, offline=True)
        self.assertFalse(online[0]["tracks"])
        self.assertTrue(offline[0]["tracks"][0]["backfilled"])
        self.assertEqual(summary["backfilled"], 1)
        self.assertEqual([r["detected"] for r in online], [r["detected"] for r in offline])

    def test_does_not_filter_or_smooth_pedestrians(self):
        rows = [[dict(vehicle("p", x, .55), class_name="pedestrian")] for x in (8., 9.)]
        refined, stats = recorded(rows)
        self.assertEqual(refined, rows)
        self.assertEqual(sum(stats.values()), 0)

    def test_nonuniform_timestamps_use_elapsed_time(self):
        rows = [[vehicle("a", 10.)], [], [vehicle("a", 13.)], [vehicle("a", 14.)]]
        result, _ = refine([0, 100_000_000, 600_000_000, 800_000_000], rows, [[] for _ in rows])
        self.assertAlmostEqual(result[1][0]["center"][0], 10.5)
        np.testing.assert_allclose(result[1][0]["velocity"], [5., 0.], atol=1.e-9)

    def test_rejects_reversed_timestamps_and_duplicated_ids(self):
        with self.assertRaisesRegex(ValueError, "increasing"):
            refine([2, 1], [[], []], [[], []])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            recorded([[vehicle("a", 10.), vehicle("a", 11.)]])
