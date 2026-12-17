import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.boreas_gnss import GPS_EPOCH_UNIX, capture_clock
from tools.pose_graph import optimize
from tools.pose_graph_gnss import (associate_positions, initialize_world, is_withheld, outage_windows,
                                  position_factors)


class GnssGraphTests(unittest.TestCase):
    def test_wheel_pulses_disambiguate_gps_and_utc_capture_clocks(self):
        wheel = np.array([[101., 250.], [102., 300.], [103., 450.]])
        epoch = GPS_EPOCH_UNIX + 2168 * 604800
        with TemporaryDirectory() as directory:
            filename = Path(directory) / "wheel.csv"
            with filename.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("GPSTime", "pulse_count"))
                writer.writerows((epoch + stamp - 18, int(pulses)) for stamp, pulses in wheel)
            self.assertEqual(capture_clock(wheel, filename, 2168, 18), (18, 3))

    def test_association_does_not_bridge_segments_or_accept_duplicate_fixes(self):
        manifest = str(Path("recording.jsonl").resolve())
        nodes = [(manifest, "road", str(i), stamp, "clock") for i, stamp in enumerate((0, 10, 30, 40))]
        sample = {"recording": manifest, "scene": "road", "timestamp_domain": "clock",
                  "position_m": [1, 2, 3], "lidar_to_antenna_m": [1, 0, 0], "sigma_m": [.1, .2, .3]}
        samples = [{**sample, "timestamp_ns": x} for x in (5, 20, 35)]
        captures, indexed = associate_positions(nodes, [[0, 1], [2, 3]], samples)
        self.assertEqual([(row[1], row[2], row[3]) for row in indexed], [(5, (0, 1), .5), (35, (2, 3), .5)])
        windows = outage_windows(captures, indexed, 20e-9)
        self.assertFalse(is_withheld(indexed[0][0], 5, windows))
        self.assertTrue(is_withheld(indexed[0][0], 20, windows))
        with self.assertRaisesRegex(ValueError, "unique"):
            associate_positions(nodes, [[0, 1], [2, 3]], [samples[0], samples[0]])

    def test_absolute_constraints_recover_a_global_frame_with_the_antenna_offset(self):
        poses = np.repeat(np.eye(4)[None], 5, axis=0)
        poses[:, :3, 3] = [(0, 0, 0), (3, 0, 0), (5, 2, 0), (5, 4, 0), (3, 6, 0)]
        angles = np.array([0, 10, 45, 90, 120])[:, None]
        poses[:, :3, :3] = Rotation.from_euler("z", angles, degrees=True).as_matrix()
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("z", 44, degrees=True).as_matrix()
        transform[:3, 3] = [100, 350, 10]
        world = transform @ poses
        antenna = np.array([.38, .52, -.13])
        fixes = []
        for i in (0, 1, 3):
            a, b = i, i + 1
            a_rot, b_rot = world[a, :3, :3], world[b, :3, :3]
            midpoint = a_rot @ Rotation.from_rotvec(.5 * Rotation.from_matrix(a_rot.T @ b_rot).as_rotvec()).as_matrix()
            position = .5 * (world[a, :3, 3] + world[b, :3, 3]) + midpoint @ antenna
            fixes.append((None, 0, (a, b), .5, [antenna, position, [.1, .1, .2]]))
        factors = position_factors(fixes, .15)
        placement = initialize_world(poses, factors)
        np.testing.assert_allclose(placement, world, atol=1e-8)
        odometry = [(a, a + 1, np.linalg.solve(poses[a], poses[a + 1])) for a in range(len(poses) - 1)]
        placement[:, 0, 3] -= 2
        optimized, solver = optimize(placement, odometry, [], (.1, .03, .25, .06), factors)
        self.assertTrue(solver.success)
        np.testing.assert_allclose(optimized, world, atol=1e-5)
