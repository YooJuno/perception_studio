import csv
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

    def test_motion_window_includes_an_observation_exactly_at_its_stop(self):
        stamps = [0, 375_000_000, 750_000_000, 1_125_000_000, 1_500_000_000]
        for beyond, expected in ((0, ("moving", 2.)), (1, ("unknown", None))):
            with self.subTest(nanoseconds_beyond_boundary=beyond):
                observed = [{"timestamp_ns": 1_710_000_000_000_000_000 + stamp,
                             "center_world_m": [2 * stamp / 1e9, 0, 0], "evidence": "observed"}
                            for stamp in [*stamps[:-1], stamps[-1] + beyond]]
                self.assertEqual(next(motion_for_track(observed, .3, 1.))[1:], expected)

    def test_motion_pair_span_endpoints_use_inclusive_integer_nanoseconds(self):
        cases = (
            ([0, 900_000_000, 1_200_000_000, 1_300_000_000, 1_400_000_000, 1_500_000_000], 4, -1, 1.4, 1.35),
            ([0, 700_000_000, 1_000_000_000, 1_300_000_000, 1_600_000_000, 2_200_000_000], 5, 1, 2.45, 2.3),
        )
        for stamps, edge, outside, exact_speed, outside_speed in cases:
            for delta, expected in ((0, exact_speed), (outside, outside_speed)):
                with self.subTest(edge=stamps[edge], nanosecond_delta=delta):
                    timestamps = stamps.copy()
                    timestamps[edge] += delta
                    observed = [{"timestamp_ns": 1_710_000_000_000_000_000 + stamp,
                                 "center_world_m": [(stamp / 1e9) ** 2, 0, 0], "evidence": "observed"}
                                for stamp in timestamps]
                    _, state, speed = list(motion_for_track(observed, .3, 1.))[2]
                    self.assertEqual(state, "moving")
                    self.assertAlmostEqual(speed, expected)

    def test_oriented_box_matches_only_its_intersecting_points(self):
        box = {"center_m": [5, 0, 0], "size_m": [4, 2, 2],
               "orientation_xyzw": [0, 0, math.sqrt(.5), math.sqrt(.5)]}
        points = np.array([[5, 1.5, 0], [6.5, 0, 0], [5, 0, 1.5]])
        np.testing.assert_array_equal(points_inside_boxes(points, [box], 0), [True, False, False])

    def test_review_removes_only_approved_moving_detection_in_capture_coordinates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            records, moving, stationary = [], [], []
            mount = np.eye(4)
            mount[2, 3] = 2.
            for i in range(8):
                stamp = 1_000_000_000 + i * 200_000_000
                token = str(i)
                pose = np.eye(4)
                pose[0, 3] = .3 * i
                moving_center, parked_center = 10. + .2 * i, 16. - .3 * i
                scan = root / f"{token}.bin"
                cloud = root / f"detector-{token}.bin"
                points = np.array([[moving_center, 0, 0, .1], [parked_center, 0, 0, .2], [20, 2, 0, .3]], dtype="<f4")
                points.tofile(scan)
                np.pad(points, ((0, 0), (0, 1))).tofile(cloud)
                capture = {"frame": token, "timestamp_ns": stamp, "timestamp_domain": "boreas_unix"}
                records.append({**capture, "scene": "town", "dataset": "boreas-objects-v1", "cameras": [],
                               "lidar": scan.name, "ego_timestamp_ns": stamp, "world_from_lidar": pose.tolist(),
                               "cloud": cloud.name, "detector_from_lidar": mount.tolist()})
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
            self.assertEqual(derived[5]["lidar"], "scans/00000006.bin")
            self.assertEqual(derived[5]["cloud"], "detector-input/00000006.bin")
            with (result / "scans.tsv").open() as stream:
                detector = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(Path(detector[3]["cloud"]), root / "detector-3.bin")
            self.assertEqual(Path(detector[5]["cloud"]), result / derived[5]["cloud"])
            self.assertTrue(all(Path(row["cloud"]).is_absolute() and Path(row["cloud"]).is_file() for row in detector))
            moved = root / "moved result"
            result.rename(moved)
            self.assertFalse(result.exists())
            self.assertTrue((moved / derived[3]["lidar"]).is_file())
            np.testing.assert_allclose(np.fromfile(moved / derived[5]["lidar"], dtype="<f4").reshape(-1, 4),
                                       [[14.5, 0, 0, .2], [20, 2, 0, .3]])
            np.testing.assert_allclose(np.fromfile(moved / derived[5]["cloud"], dtype="<f4").reshape(-1, 5),
                                       [[14.5, 0, 0, .2, 0], [20, 2, 0, .3, 0]])
            self.assertEqual(len((moved / "map-poses.jsonl").read_text().splitlines()), 8)

    def test_raw_tracklets_use_current_scan_poses_instead_of_cached_world_centers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            frames, moving, parked = [], [], []
            for i in range(8):
                stamp = 1_000_000_000 + i * 200_000_000
                pose = np.eye(4)
                pose[0, 3] = .3 * i
                capture = {"frame": str(i), "timestamp_ns": stamp, "timestamp_domain": "boreas_unix"}
                scan = root / f"{i}.bin"
                moving_x, parked_x = 6. - .05 * i, 14. - .3 * i
                np.array([[moving_x, 0, 0, .1], [parked_x, 0, 0, .2], [20, 2, 0, .3]], dtype="<f4").tofile(scan)
                frames.append({**capture, "scene": "town", "dataset": "boreas-objects-v1", "cameras": [],
                               "lidar": scan.name, "ego_timestamp_ns": stamp, "world_from_lidar": pose.tolist()})
                for track, center in ((moving, moving_x), (parked, parked_x)):
                    # Cached centers were exported with an identity pose for every scan.
                    track.append({**capture, "evidence": "observed", "class_name": "car",
                                  "center_world_m": [center, 0, 0], "box_lidar": {
                                      "center_m": [center, 0, 0], "size_m": [1, 1, 1],
                                      "orientation_xyzw": [0, 0, 0, 1]}})
            (root / "frames.jsonl").write_text("".join(json.dumps(frame) + "\n" for frame in frames), encoding="utf-8")
            tracklets = root / "tracklets.jsonl"
            tracklets.write_text("".join(json.dumps({"scene": "town", "profile": "studio", "track_id": identity,
                "pose_alignment": "scan_time", "observations": track}) + "\n"
                for identity, track in (("moving", moving), ("parked", parked))), encoding="utf-8")
            result = root / "filtered"
            report = generate(root, tracklets, result, .3, 1., 0.)
            self.assertEqual((report["moving_observations"], report["stationary_observations"]), (8, 8))
            self.assertEqual((report["changed_scans"], report["removed_points"]), (8, 8))
            motion = [json.loads(line) for line in (result / "motion.jsonl").read_text().splitlines()]
            self.assertEqual({(row["track_id"], row["state"]) for row in motion},
                             {("moving", "moving"), ("parked", "stationary")})
            filtered = [json.loads(line) for line in (result / "frames.jsonl").read_text().splitlines()]
            for i, frame in enumerate(filtered):
                np.testing.assert_allclose(np.fromfile(result / frame["lidar"], dtype="<f4").reshape(-1, 4),
                                           [[14. - .3 * i, 0, 0, .2], [20, 2, 0, .3]])
