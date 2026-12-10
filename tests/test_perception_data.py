import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.perception_data import CAMERAS, lidar_pose_at, nusc_frames, project, rectified_camera, transform, write_recording


class PerceptionDataTests(unittest.TestCase):
    def test_pose_interpolation_respects_time_coverage_and_shortest_rotation(self):
        def rotation(degrees):
            turn = np.deg2rad(degrees)
            c, s = np.cos(turn), np.sin(turn)
            return [[c, -s, 0], [s, c, 0], [0, 0, 1]]

        epoch = 1_532_401_191_234_567_890
        future = epoch + 100_000_000
        track = ([epoch, future], {epoch: transform(rotation(170), (0, 0, 0)),
                                  future: transform(rotation(-170), (2, 0, 0))})
        mid = lidar_pose_at(track, epoch + 50_000_000, 100_000_000)
        np.testing.assert_allclose(mid, transform(rotation(180), (1, 0, 0)), atol=1e-12)
        self.assertIsNone(lidar_pose_at(track, epoch - 1, 100_000_000))
        self.assertIsNone(lidar_pose_at(track, epoch + 50_000_000, 99_000_000))

    def test_nuscenes_cameras_use_their_own_ego_pose_and_exact_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            version = root / "v1.0-mini"
            version.mkdir()
            identity = [1, 0, 0, 0]
            lidar_token = "a" * 32
            channels = ("LIDAR_TOP", *CAMERAS)
            pose_rows = [
                {"token": "ego-scan", "translation": [0, 0, 0], "rotation": identity},
                {"token": "ego-camera", "translation": [2, 0, 0], "rotation": identity},
            ]
            sensors = [{"token": name, "channel": name} for name in channels]
            calibration = [
                {"token": name, "sensor_token": name, "rotation": identity,
                 "translation": [1, 0, 2] if name == "LIDAR_TOP" else [0, 0, 2],
                 "camera_intrinsic": [[500, 0, 320], [0, 500, 240], [0, 0, 1]]}
                for name in channels
            ]
            capture = []
            for name in channels:
                lidar = name == "LIDAR_TOP"
                (root / name).write_bytes(b"\x00" * 20)
                capture.append({"token": lidar_token if lidar else name, "filename": name,
                    "sample_token": "sample", "is_key_frame": True, "calibrated_sensor_token": name,
                    "ego_pose_token": "ego-scan" if lidar else "ego-camera",
                    "timestamp": 1_532_401_191_234_567 + (0 if lidar else 23_000), "width": 640, "height": 480})
            tables = {
                "scene": [{"token": "scene", "name": "scene-0103", "first_sample_token": "sample",
                           "last_sample_token": "sample", "nbr_samples": 1}],
                "sample": [{"token": "sample", "scene_token": "scene", "prev": "", "next": "", "timestamp": 1}],
                "sensor": sensors, "calibrated_sensor": calibration, "sample_data": capture, "ego_pose": pose_rows,
            }
            for table, data in tables.items():
                (version / f"{table}.json").write_text(json.dumps(data))
            frame, = nusc_frames(root, version.name, ["scene-0103"], None)
            self.assertEqual(frame["timestamp_ns"], 1_532_401_191_234_567_000)
            self.assertEqual(len(frame["cameras"]), 6)
            self.assertEqual(frame["cameras"][0]["timestamp_ns"] - frame["timestamp_ns"], 23_000_000)
            self.assertEqual(frame["cameras"][0]["T_camera_source"][0][3], -1)
            self.assertEqual(frame["detector_from_lidar"][0][3], 0)
            self.assertEqual(frame["detector_from_lidar"][2][3], 2)

    def test_predictions_stay_unreviewed_and_timestamps_filter_cameras(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            recording = root / "recording"
            recording.mkdir()
            output = root / "out"
            output.mkdir()
            run = root / "run"
            run.mkdir()
            token = "b" * 32
            ns = 1_532_401_191_234_567_890
            optical_from_lidar = transform([[0, -1, 0], [0, 0, -1], [1, 0, 0]], (0, 0, 0))
            cameras = [
                rectified_camera(name, "fixture", root / "frame.png", ns + delta, "fixture_clock",
                    [[500, 0, 320], [0, 500, 240], [0, 0, 1]], (640, 480), optical_from_lidar)
                for name, delta in (("front", 0), ("late", 60_000_000))
            ]
            record = {"scene": "scene-example", "frame": token, "dataset": "fixture",
                "timestamp_ns": ns, "timestamp_domain": "fixture_clock", "cloud": str(root / "scan.bin"),
                "detector_from_lidar": transform(np.eye(3), (0, 0, 2)).tolist(), "cameras": cameras}
            self.assertEqual(write_recording(recording, iter([record])), 1)
            with (run / "detections.tsv").open("w", newline="") as file:
                writer = csv.writer(file, delimiter="\t")
                writer.writerow("scene frame class_id score x y z length width height yaw".split())
                writer.writerow(("scene-example", token, 0, .88, 10, 0, 2, 4, 2, 2, 0))
            (run / "timings.tsv").write_text(f"scene\tframe\tdetector_ms\nscene-example\t{token}\t1\n")
            report = project(recording, run, output, "test-model", 50_000_000, .35, False)
            self.assertEqual(report, {"frames": 1, "camera_views": 1, "candidates": 1, "skipped_camera_views": 1})
            review = json.loads((output / "scene-example" / token / "front.json").read_text())
            self.assertTrue(review["time_alignment_verified"])
            item, = review["candidates"]
            self.assertEqual(item["review_state"], "unreviewed")
            self.assertFalse(item["human_ground_truth"])
            np.testing.assert_allclose(item["bbox_xyxy"], [257.5, 177.5, 382.5, 302.5])
            (run / "timings.tsv").write_text("scene\tframe\tdetector_ms\n")
            with self.assertRaisesRegex(ValueError, "same processed scans"):
                project(recording, run, output, "test-model", 50_000_000, .35, False)

    def test_kitti_projection_uses_lidar_and_camera_measurement_times(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            recording, run, output = (root / name for name in ("recording", "run", "out"))
            for directory in (recording, run, output):
                directory.mkdir()
            stamp = 1_000_000_000
            optical = transform([[0, -1, 0], [0, 0, -1], [1, 0, 0]], (0, 0, 0))
            frame = {"scene": "drive", "frame": "aaa", "dataset": "kitti-raw", "timestamp_ns": stamp,
                     "ego_timestamp_ns": stamp, "timestamp_domain": "fixture_clock",
                     "cloud": str(root / "scan.bin"), "detector_from_lidar": transform(np.eye(3), (0, 0, 2)).tolist(),
                     "world_from_lidar": np.eye(4).tolist(), "cameras": [
                         rectified_camera("front", "fixture", root / "frame.png", stamp + 40_000_000,
                                          "fixture_clock", np.eye(3), (640, 480), optical)]}
            after = dict(frame, frame="bbb", timestamp_ns=stamp + 100_000_000, ego_timestamp_ns=stamp + 100_000_000,
                         world_from_lidar=transform(np.eye(3), (0, 2, 0)).tolist(), cameras=[])
            write_recording(recording, (frame, after))
            (run / "detections.tsv").write_text("scene\tframe\tclass_id\tscore\tx\ty\tz\tlength\twidth\theight\tyaw\n")
            (run / "timings.tsv").write_text("scene\tframe\tdetector_ms\ndrive\taaa\t1\ndrive\tbbb\t1\n")
            report = project(recording, run, output, "test-model", 50_000_000, .35, False, compensate_ego_motion=True)
            self.assertEqual(report["ego_motion_compensated_views"], 1)
            review = json.loads((output / "drive/aaa/front.json").read_text())
            self.assertAlmostEqual(review["calibration"]["T_camera_source"][0][3], .8)
