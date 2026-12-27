import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools import sensor_fault_ab as ab
from tools.driving_mask_faults import MeasuredReview, false_positive_case, replay_fault


CAMERA_TRANSFORM = [[0, -1, 0, 0], [0, 0, -1, 1.5], [1, 0, 0, 0], [0, 0, 0, 1]]
DETECTION = dict(class_name="car", bbox_xyxy=[270., 155., 370., 276.], confidence=.9)


def recording(root):
    scene = "scene-0103"
    scan = root / "scan.bin"
    np.array([[9., y, z, 1., 0.] for y in np.linspace(-.35, .35, 10)
              for z in np.linspace(.6, 1.2, 6)], dtype="<f4").tofile(scan)
    (root / "camera.jpg").touch()
    frames = []
    for index in range(1, 8):
        token = f"scan-{index}"
        stamp = 1_000_000_000 + (index - 1) * 500_000_000
        camera = dict(camera_id="CAM_FRONT", image="camera.jpg", calibrated=True,
                      K=[[500, 0, 320], [0, 500, 200], [0, 0, 1]], image_size=[640, 400],
                      T_camera_source=CAMERA_TRANSFORM, timestamp_domain="nuscenes_unix", timestamp_ns=stamp)
        frames.append(dict(frame=token, scene=scene, dataset="nuscenes", lidar=scan.name,
                           timestamp_ns=stamp, timestamp_domain="nuscenes_unix", cameras=[camera],
                           world_from_ego=np.eye(4).tolist(), world_from_lidar=np.eye(4).tolist()))
        folder = root / "labels" / scene / token
        folder.mkdir(parents=True)
        (folder / "scene.json").write_text(json.dumps(dict(
            type="SceneSnapshot", source="ground_truth", frame_id="lidar_flu", units="meters",
            scene_id=token, timestamp_ns=stamp, timestamp_domain="nuscenes_unix",
            boxes=[dict(id="car-1", class_name="vehicle.car", center=[10., 0., .7])])))
    manifest = root / "frames.jsonl"
    manifest.write_text("".join(json.dumps(frame) + "\n" for frame in frames))
    return scene, manifest


class SensorFaultABTests(unittest.TestCase):
    def test_scene_camera_fault_applies_only_inside_window(self):
        front = dict(camera_id="CAM_FRONT", T_camera_source=CAMERA_TRANSFORM, timestamp_ns=15)
        back = dict(front, camera_id="CAM_BACK")
        views = [front, back]
        dropout = replay_fault("dropout", "CAM_FRONT", 2, 3, 2.)
        yaw = replay_fault("yaw", "CAM_FRONT", 2, 3, 2.)
        self.assertIs(dropout(1, views), views)
        self.assertEqual(dropout(4, views), [back])
        self.assertIs(yaw(5, views), views)
        rotated, preserved = yaw(2, views)
        self.assertEqual(rotated["timestamp_ns"], front["timestamp_ns"])
        self.assertIs(preserved, back)
        self.assertFalse(np.array_equal(rotated["T_camera_source"], front["T_camera_source"]))

    def test_scene_comparison_keeps_id_regressions_after_fault_window(self):
        tracker = MeasuredReview()
        truth = [dict(id="pedestrian", kind="pedestrian", xy=[9., 0.])]
        first = [dict(id=5, kind="pedestrian", xy=[9., 0.])]
        later = [dict(id=15, kind="pedestrian", xy=[9., 0.])]
        tracker.step(dict(frame="before"), first, truth)
        missed = tracker.step(dict(frame="during"), [], truth)
        after = tracker.step(dict(frame="after"), later, truth)
        self.assertEqual(missed["missed"], {"pedestrian"})
        self.assertEqual(after["id_switch"], {"pedestrian": "before"})

    def test_false_positive_cases_match_geometry_across_independent_track_ids(self):
        frame = dict(frame="capture", timestamp_ns=21)
        original = [dict(id=5, kind="pedestrian", xy=[9., 0.]), dict(id=6, kind="car", xy=[15., 0.])]
        moved_id = dict(original[0], id=10, xy=[9.2, 0.])
        substituted = dict(original[1], xy=[20., 0.])
        self.assertIsNone(false_positive_case(frame, "yaw", original, [moved_id, original[1]]))
        finding = false_positive_case(frame, "yaw", original, [moved_id, substituted])
        self.assertEqual((finding["normal"], finding["fault"], finding["introduced"], finding["resolved"]), (2, 2, 1, 1))
        self.assertEqual(finding["new_ids"], ["6"])

    def test_full_replay_compares_misses_and_post_dropout_id_change(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene, manifest = recording(root)
            original = manifest.read_bytes()
            report = root / "run" / "result" / "summary.json"

            def detect(_cache, frames):
                for frame in frames:
                    frame["cameras"][0]["detections"] = [DETECTION]
                return "fixture-weights"

            with patch.object(ab, "detect_frames", side_effect=detect) as detector:
                ab.run(manifest, scene, "CAM_FRONT", 3, 3, 15., report, root / "cache")
                self.assertEqual(detector.call_count, 1)
            data = json.loads(report.read_text())
            self.assertEqual(manifest.read_bytes(), original)
            self.assertEqual(data["totals"]["normal"], {"missed": 0, "id_switch": 0})
            self.assertEqual(data["totals"]["dropout"], {"missed": 3, "id_switch": 1})
            self.assertEqual(data["totals"]["yaw"]["missed"], 3)
            by_key = {(row["mode"], row["kind"], row["frame"]): row for row in data["cases"]}
            self.assertEqual(by_key["dropout", "id_switch", "scan-6"]["previous_frames"], {"car-1": "scan-4"})
            self.assertEqual(by_key["yaw", "missed", "scan-3"]["new_ids"], ["car-1"])
            self.assertNotIn(("dropout", "missed", "scan-6"), by_key)

    def test_camera_selection_and_yaw_preserve_other_views_and_camera_center(self):
        front = dict(camera_id="CAM_FRONT", T_camera_source=CAMERA_TRANSFORM, detections=[DETECTION])
        back = {**front, "camera_id": "CAM_BACK"}
        frame = dict(cameras=[front, back])
        rotated, untouched = ab.fault_frame(frame, "yaw", "CAM_FRONT", 3.)["cameras"]
        self.assertIs(untouched, back)
        np.testing.assert_allclose(np.linalg.inv(rotated["T_camera_source"])[:3, 3],
                                   np.linalg.inv(front["T_camera_source"])[:3, 3], atol=1e-12)
        self.assertFalse(np.array_equal(rotated["T_camera_source"], CAMERA_TRANSFORM))
        self.assertEqual(front["detections"], [DETECTION])
        self.assertEqual([cam["detections"] for cam in ab.fault_frame(frame, "dropout", "all", 3.)["cameras"]],
                         [[], []])

    def test_rejects_invalid_settings_before_running_detector(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene, manifest = recording(root)
            for camera, first, count, yaw in [("CAM_FRONT", 7, 2, 3), ("CAM_BACK", 1, 2, 3),
                                               ("CAM_FRONT", 1, 2, 0)]:
                with self.subTest(camera=camera, first=first, count=count, yaw=yaw):
                    with patch.object(ab, "detect_frames") as detector, self.assertRaises(ValueError):
                        ab.run(manifest, scene, camera, first, count, yaw, root / "report.json", root / "cache")
                    detector.assert_not_called()
