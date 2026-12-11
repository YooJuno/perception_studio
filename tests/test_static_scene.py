import math
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.static_scene import generate, motion_for_track, points_inside_boxes


class StaticSceneTests(unittest.TestCase):
    def test_motion_uses_observations_and_leaves_long_gaps_unclassified(self):
        observed = [{"timestamp_ns": t * 200_000_000, "center_world_m": [0, .4 * t, 0], "evidence": "observed"}
                    for t in range(8)]
        predicted = {**observed[-1], "timestamp_ns": 2_000_000_000, "evidence": "predicted_gap"}
        distant = {**observed[-1], "timestamp_ns": 5_000_000_000}
        results = list(motion_for_track([*observed, predicted, distant], .3, 1.))
        self.assertEqual(len(results), 9)
        self.assertEqual({state for _, state, _ in results[:-1]}, {"moving"})
        self.assertEqual(results[-1][1:], ("unknown", None))

    def test_oriented_box_matches_only_its_intersecting_points(self):
        box = {"center_m": [5, 0, 0], "size_m": [4, 2, 2],
               "orientation_xyzw": [0, 0, math.sqrt(.5), math.sqrt(.5)]}
        points = np.array([[5, 1.5, 0], [6.5, 0, 0], [5, 0, 1.5]])
        np.testing.assert_array_equal(points_inside_boxes(points, [box], 0), [True, False, False])

    def test_review_removes_only_approved_moving_detection_in_capture_coordinates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            records, moving, stationary = [], [], []
            for i in range(8):
                stamp = 1_000_000_000 + i * 200_000_000
                token = str(i)
                pose = np.eye(4)
                pose[0, 3] = .3 * i
                moving_center, parked_center = 10. + .2 * i, 16. - .3 * i
                scan = root / f"{token}.bin"
                np.array([[moving_center, 0, 0, .1], [parked_center, 0, 0, .2], [20, 2, 0, .3]], dtype="<f4").tofile(scan)
                capture = {"frame": token, "timestamp_ns": stamp, "timestamp_domain": "boreas_unix"}
                records.append({**capture, "scene": "town", "dataset": "boreas-objects-v1", "cameras": [],
                               "lidar": scan.name, "ego_timestamp_ns": stamp, "world_from_lidar": pose.tolist()})
                for observations, center, decision in (
                    (moving, moving_center, "accepted" if i == 5 else "rejected" if i == 3 else "unreviewed"),
                    (stationary, parked_center, "accepted"),
                ):
                    observations.append({**capture, "evidence": "observed", "state": decision,
                        "class_name": "car", "box_lidar": {"center_m": [center, 0, 0], "size_m": [1, 1, 1],
                                                          "orientation_xyzw": [0, 0, 0, 1]}})
            (root / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            review = root / "tracks.json"
            review.write_text(json.dumps({"type": "ReviewedTracklets", "schema_version": 1, "frame_id": "lidar_flu",
                "units": "meters", "tracks": [
                    {"scene": "town", "profile": "studio", "track_id": "1", "observations": moving},
                    {"scene": "town", "profile": "studio", "track_id": "2", "observations": stationary},
                ]}), encoding="utf-8")
            result = root / "filtered"
            report = generate(root, review, result, .3, 1., 0., scene="town", profile="studio", approved_only=True)
            self.assertEqual((report["changed_scans"], report["removed_points"], report["posed_frames"]), (1, 1, 8))
            self.assertEqual((report["stationary_observations"], report["rejected_observations"]), (8, 1))
            derived = [json.loads(line) for line in (result / "frames.jsonl").read_text().splitlines()]
            self.assertEqual(derived[3]["lidar"], str((root / "3.bin").resolve()))
            np.testing.assert_allclose(np.fromfile(derived[5]["lidar"], dtype="<f4").reshape(-1, 4),
                                       [[14.5, 0, 0, .2], [20, 2, 0, .3]])
            self.assertEqual(len((result / "map-poses.jsonl").read_text().splitlines()), 8)
