import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from tools.imitate import weight_sensors
from tools.planner_benchmark import benchmark
from tools.planner_sensors import RIG, causal_targets, cloud, lidar_features


class SensorPlanningTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.scan = self.root / "scan.bin"
        np.array([[3, 0, -1, 0, 0]], dtype="<f4").tofile(self.scan)
        pose = np.eye(4)
        pose[:3, 3] = [12, -2, 0]
        sensor = pose.copy()
        sensor[:3, 3] += [1, 0, 2]
        self.frame = {
            "dataset": "nuscenes", "scene": "scene-1", "frame": "token", "lidar": str(self.scan),
            "timestamp_ns": 1_000_000_000, "timestamp_domain": "ns", "ego_timestamp_ns": 1_000_000_000,
            "world_from_lidar": sensor.tolist(), "world_from_ego": pose.tolist(),
            "cameras": [{"camera_id": name, "timestamp_domain": "ns", "timestamp_ns": 950_000_000}
                        for name in sorted(RIG)]}

    def test_causal_cutoff_and_invalid_channels(self):
        frame = self.frame
        self.assertEqual(causal_targets([frame], [frame]), [frame])
        camera = frame["cameras"][0]
        camera["timestamp_ns"] = frame["timestamp_ns"] + 1
        self.assertEqual(causal_targets([frame], [frame]), [])
        camera["timestamp_ns"] = frame["timestamp_ns"] - 50_000_001
        with self.assertRaises(ValueError):
            causal_targets([frame], [frame])
        camera["timestamp_ns"] = frame["timestamp_ns"]
        camera["camera_id"] = frame["cameras"][1]["camera_id"]
        with self.assertRaises(ValueError):
            causal_targets([frame], [frame])

    def test_lidar_to_ego_and_bad_scans(self):
        np.testing.assert_allclose(cloud(self.frame)[1], [[4, 0, 1]])
        elevated = lidar_features(self.frame)
        self.assertEqual(np.count_nonzero(elevated), 1)
        np.array([[3, 0, -2, 0, 0]], dtype="<f4").tofile(self.scan)
        self.assertFalse(np.array_equal(elevated, lidar_features(self.frame)))
        self.scan.write_bytes(b"x")
        with self.assertRaises(ValueError):
            lidar_features(self.frame)

    def test_sensor_weight_uses_only_motion_prior(self):
        x = np.ones((3, 4))
        targets = [{"constant_velocity_xy": [[d, 0]]} for d in (0., .25, 2.)]
        weight_sensors(x, targets, [500_000_000], 2, 1.)
        np.testing.assert_allclose(x[:, :2], 1.)
        np.testing.assert_allclose(x[:, 2:], [[0., 0.], [.5, .5], [1., 1.]])

    def test_equal_scene_folds_and_joint_weights(self):
        rows = []
        for scene in range(2):
            for index in range(14):
                moment = 1_000_000_000 + index * 500_000_000
                image = self.root / f"{index}.png"
                self.assertTrue(cv2.imwrite(str(image), np.full((6, 12), index * 12, np.uint8)))
                scan = self.root / f"{index}.bin"
                np.tile(np.array([3, 0, -1, 0, 0], dtype="<f4"), (index + 1, 1)).tofile(scan)
                pose = np.eye(4)
                pose[0, 3] = index + .001 * index**3
                sensor = pose.copy()
                sensor[2, 3] += 2.
                cameras = [dict(c, timestamp_ns=moment + int(index == 5), image=str(image), image_size=[12, 6])
                           for c in self.frame["cameras"]]
                rows.append(dict(self.frame, frame=f"{scene}-{index}", scene=f"scene-{scene}", cameras=cameras,
                                 timestamp_ns=moment, ego_timestamp_ns=moment, world_from_ego=pose.tolist(),
                                 world_from_lidar=sensor.tolist(), lidar=str(scan)))
        (self.root / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        out = self.root / "results"
        benchmark([self.root], out, 6, 500, 0, .1, sensor_ablation=True)
        report = json.loads((out / "comparison.json").read_text())
        self.assertEqual(report["excluded_future_camera_frames"], 2)
        self.assertEqual({m["frames"] for m in report["models"].values()}, {8})
        for fold in report["folds"]:
            with np.load(out / fold["models"]["motion_fused_residual"]["checkpoint"]) as model:
                self.assertNotIn(fold["test_scene"], model["scenes"][:, 1])
                start = model["sensor_start"].item()
                split = start + len(RIG) * 12 * 6
                self.assertGreater(np.linalg.norm(model["weights"][start:split]), 0.)
                self.assertGreater(np.linalg.norm(model["weights"][split:]), 0.)
