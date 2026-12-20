from copy import deepcopy
import unittest

import numpy as np

from tools.fusion_offline import refine
from tools.fusion_vehicle_overlap import repair, check_gaps
from test_fusion_offline import vehicle


class OverlapTests(unittest.TestCase):
    def setUp(self):
        self.stamps = np.arange(9) * .5
        self.rows = [[vehicle("a", 10. if i < 4 else 16.)] for i in range(9)]
        for row in self.rows[5:]:
            row.append(vehicle("b", 10.25))
        self.early = [[] for _ in self.rows]

    def scans(self):
        return [({b["id"]: dict(b, id="raw-" + b["id"]) for b in row if not b["coasting"]}, None, [])
                for row in self.rows]

    def test_swaps_only_the_two_distinct_tails_and_preserves_inputs(self):
        baseline = deepcopy(self.rows)
        rows, stats = refine([int(x * 1.e9) for x in self.stamps], self.rows, self.early, vehicle_scans=self.scans())
        self.assertEqual(self.rows, baseline)
        self.assertEqual(stats["vehicle_reassignments"], 1)
        for i, row in enumerate(rows):
            by_id = {b["id"]: b for b in row}
            self.assertEqual(len(by_id), len(row))
            self.assertLess(abs(by_id["a"]["center"][0] - 10.), .3)
            if i >= 5:
                self.assertEqual(by_id["a"]["input_id"], "b")
                self.assertEqual(by_id["b"]["input_id"], "a")
                self.assertAlmostEqual(by_id["b"]["center"][0], 16.)
                self.assertAlmostEqual(by_id["a"]["identity_repair"]["step_m"], 6.)

    def test_moving_object_ambiguous_registration_and_short_overlap_are_not_repaired(self):
        for cause in ("movement", "competing", "short", "camera", "pause", "size"):
            with self.subTest(cause=cause):
                self.setUp()
                for i, row in enumerate(self.rows[5:]):
                    if cause == "movement":
                        row[0]["center"][0] += i * 3.
                    if cause == "competing":
                        row.append(vehicle("c", 10.3))
                    if cause == "short" and i < 2:
                        row.pop()
                    if cause == "camera":
                        row[1]["frustum"] = True
                    if cause == "pause":
                        self.stamps[5+i] += 2.
                    if cause == "size":
                        row[1]["size"][0] = 8.
                rows, _, count = repair(self.stamps, self.rows, self.early, self.scans())
                self.assertEqual(count, 0)
                self.assertEqual(rows, self.rows)

    def test_boundary_requires_current_scan_support_and_preserves_forward_predictions(self):
        frames = [dict(timestamp_ns=i * 500_000_000, world_from_lidar=np.eye(4), i=i) for i in range(4)]
        rows = [[vehicle("a", 10.)], [vehicle("a", 13., coasting=True)],
                [dict(vehicle("a", 10.), coasting=True, interpolated=True)],
                [dict(vehicle("a", 10.), identity_repair=dict(step_m=4., overlap=.8))]]
        empty = np.empty((0, 3))
        copy = deepcopy(rows)
        stats = check_gaps(frames, copy, lambda f: empty)
        self.assertEqual(stats, {"supported": 0, "withheld": 1})
        self.assertEqual(copy[1], rows[1])
        self.assertEqual(copy[2], [])
        cloud = np.array([[10., 0., h] for h in (.25, .45, .6, .7, .0, 1.4)])
        stats = check_gaps(frames, rows, lambda f: cloud)
        self.assertEqual(stats, {"supported": 2, "withheld": 0})
        for i in (1, 2):
            self.assertEqual(rows[i][0]["repair_returns"], 4)
            self.assertTrue(rows[i][0]["interpolated"])
            self.assertEqual(rows[i][0]["center"][0], 10.)
            self.assertFalse(rows[i][0]["camera_evidence"])
