from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from tools.driving_perception import atomic_json
from tools.driving_road_geometry import lane_traces
from tools.driving_road_pairs import PaintScan, pair_at, write_pairs


def scene(sparse=False, slope=.04, width=3.5, turn=.0):
    scans = []
    for i in range(3):
        pose = np.eye(4)
        a = (i - 1)*turn
        pose[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        pose[:2, 3] = [(i - 1)*1.5, (i - 1)*.05]
        frame = dict(index=i + 22, world_from_ego=pose, timestamp_ns=i*500_000_000)
        matches = []
        for side in (-1, 1):
            # Only two distinct rings on the right in the center frame.
            xs = (8.5, 11.) if side == -1 and sparse and i == 1 else np.arange(4.5, 18., 2.)
            for x in xs:
                y = side * width*.5 + (slope if side > 0 else .04)*(x - 10.)
                for jitter in (-.03, .03):
                    point = (np.array([x, y + jitter]) - pose[:2, 3]) @ pose[:2, :2]
                    matches.append([0., 0., *point])
        markings = [dict(matches=matches)]
        scans.append(PaintScan.collect(frame, dict(markings=markings, traces=lane_traces(markings))))
    return scans


class RoadPairs(unittest.TestCase):
    def test_both_neighbors_confirm_a_direct_pair_during_a_turn(self):
        scans = scene(turn=.07)
        pair = pair_at(scans, 1)
        self.assertNotIn("extra", pair)
        self.assertEqual((pair["earlier"], pair["later"]), (22, 24))
        self.assertGreaterEqual(pair["left_hits"], 7)
        self.assertGreaterEqual(pair["right_hits"], 7)
        self.assertIsNone(pair_at(scans, 0))
        self.assertIsNone(pair_at(scans, 2))

    def test_restore_only_side_with_current_paint_and_independent_time_support(self):
        scans = scene(sparse=True, turn=.06)
        original = deepcopy(scans[1].traces)
        self.assertEqual(len(original), 1)
        pair = pair_at(scans, 1)
        self.assertEqual(pair["extra"]["side"], "right")
        self.assertAlmostEqual(pair["extra"]["offset_m"], -1.75, places=2)
        self.assertEqual(pair["right_hits"], 4)
        self.assertEqual(scans[1].traces, original)
        # Reprojected samples alone cannot create a current observation.
        scans[1].xy = scans[1].xy[scans[1].xy[:, 1] > 0.]
        self.assertIsNone(pair_at(scans, 1))

    def test_wrong_geometry_stale_scan_and_copied_pose_are_rejected(self):
        for param in (dict(width=2.), dict(width=5.), dict(slope=-.14), dict(turn=.4)):
            with self.subTest(param=param):
                self.assertIsNone(pair_at(scene(**param), 1))
        scans = scene()
        scans[2].stamp += 2_000_000_000
        self.assertIsNone(pair_at(scans, 1))
        scans = scene()
        scans[0].origin = scans[1].origin
        self.assertIsNone(pair_at(scans, 1))
        scans[0] = None
        self.assertIsNone(pair_at(scans, 1))

    def test_pair_navigation_preserves_raw_frame_and_trace(self):
        scans = scene(sparse=True)
        with TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "frames").mkdir()
            original = dict(frame="token", objects=[{"kind": "signal"}], traces=scans[1].traces)
            path = folder / "frames" / "23.json"
            atomic_json(path, original)
            events = [dict(index=23, kinds=["signal", "trace"])]
            counts = write_pairs(folder, scans, events, atomic_json)
            self.assertEqual(counts, dict(confirmed_pairs=1, completed_pairs=1))
            published = json.loads(path.read_text())
            self.assertEqual(published.pop("marking_pair")["extra"]["side"], "right")
            self.assertEqual(published, original)
            self.assertEqual(events[0]["kinds"], ["signal", "trace", "pair"])
