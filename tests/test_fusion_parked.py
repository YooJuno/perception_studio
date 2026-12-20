from copy import deepcopy
import unittest

import numpy as np

from tools.fusion_parked import link
from test_fusion_offline import vehicle


def scan(x):
    return np.array([[x, y, z] for y in (-.1, .1) for z in (.25, .35, .45)])


class ParkedVehicleTests(unittest.TestCase):
    def setUp(self):
        self.frames = [dict(world_from_lidar=np.eye(4), timestamp_ns=i * 500_000_000, index=i) for i in range(12)]
        self.groups = [[vehicle("a", 12.)] if i < 4 else [vehicle("b", 12.4)] if i >= 8 else []
                       for i in range(12)]
        self.points = [scan(5.) for _ in self.frames]

    def run_pass(self):
        return link(self.frames, self.groups, lambda f: self.points[f["index"]])

    def test_preserves_observations_and_does_not_fill_occlusion(self):
        before = deepcopy(self.groups)
        self.points[4] = scan(11.)
        self.points[6] = np.empty((0, 3))
        self.assertEqual(self.run_pass(), 1)
        self.assertEqual(self.groups[:8], before[:8])
        for i in range(8, 12):
            old = before[i][0]
            self.assertEqual(self.groups[i][0], dict(old, id="a", input_id="b",
                             parked_link=dict(scans=4, blocked=2, surface=1)))

    def test_free_space_or_insufficient_scans_prevent_link(self):
        self.points[5] = scan(16.)
        self.assertEqual(self.run_pass(), 0)
        self.points[5] = self.points[7] = np.empty((0, 3))
        self.assertEqual(self.run_pass(), 0)

    def test_nearby_car_or_competing_successor_prevents_link(self):
        self.groups[6].append(vehicle("other", 12.8))
        self.assertEqual(self.run_pass(), 0)
        self.groups[6].clear()
        for row in self.groups[8:]:
            row.append(vehicle("c", 11.9))
        self.assertEqual(self.run_pass(), 0)

    def test_rejects_movement_cross_lane_long_pause_or_overlapping_coast(self):
        for what in ("moving", "sideways", "pause", "overlap", "class", "frustum"):
            with self.subTest(what=what):
                self.setUp()
                for i, row in enumerate(self.groups[8:]):
                    if what == "moving":
                        row[0]["velocity"] = [.9, -.4]
                    elif what == "sideways":
                        row[0]["center"][1] = 1.3
                    elif what == "pause":
                        self.frames[8 + i]["timestamp_ns"] += 3_000_000_000
                    elif what == "overlap":
                        row.append(vehicle("a", 12., coasting=True))
                    elif what == "class":
                        row[0]["class_name"] = "bus"
                    else:
                        row[0]["frustum"] = True
                self.assertEqual(self.run_pass(), 0)
