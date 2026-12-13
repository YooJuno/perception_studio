from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json

import numpy as np

from tools.occ3d_inputs import SHAPE, audit_labels, ground_truth_scene, matching_pose, sha256


class Occ3DInputTests(unittest.TestCase):
    def test_ground_truth_display_requires_exact_capture_and_preserves_observation_mask(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / "labels"
            name = "gts/scene-1/sample/labels.npz"
            path = labels / name
            path.parent.mkdir(parents=True)
            semantics = np.full(SHAPE, 17, dtype=np.uint8)
            semantics[0, 0, :2] = [4, 3]
            camera = np.zeros(SHAPE, dtype=bool)
            camera[0, 0, 0] = True
            np.savez(path, semantics=semantics, mask_camera=camera, mask_lidar=np.ones(SHAPE, dtype=bool))
            micros = 1533151600000000
            (labels / "annotations-mini.json").write_text(json.dumps({"scene_infos": {"scene-1": {"sample": {
                "timestamp": micros, "ego_pose": {"rotation": [1, 0, 0, 0], "translation": [0, 0, 0]}}}}}))
            (labels / "provenance.json").write_text(json.dumps({"type": "Occ3DMiniInputs", "schema_version": 1,
                "artifacts": {member: sha256(labels / member) for member in (name, "annotations-mini.json")}}))
            recording = root / "recording"
            recording.mkdir()
            frame = {"dataset": "nuscenes", "frame": "lidar", "sample_token": "sample", "scene": "scene-1",
                     "timestamp_ns": micros * 1000, "timestamp_domain": "nuscenes_unix", "world_from_ego": np.eye(4).tolist()}
            manifest = recording / "frames.jsonl"
            manifest.write_text(json.dumps(frame) + "\n")
            scene = ground_truth_scene(recording, labels, "sample")
            self.assertEqual(scene["source"], "ground_truth")
            self.assertEqual(scene["timestamp_ns"], micros * 1000)
            self.assertNotIn("model_id", scene["provenance"])
            self.assertEqual([cell["class_id"] for cell in scene["occupancy"]["cells"]], [4])
            for key, value in (("timestamp_ns", micros * 1000 + 1), ("timestamp_domain", "other_clock"),
                                ("world_from_ego", [[1, 0, 0, .1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])):
                manifest.write_text(json.dumps({**frame, key: value}) + "\n")
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "time and ego pose"):
                    ground_truth_scene(recording, labels, "sample")
            manifest.write_text(json.dumps(frame) + "\n")
            path.write_bytes(path.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                ground_truth_scene(recording, labels, "sample")

    def test_voxel_audit_retains_visibility_and_semantic_counts(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "labels.npz"
            labels = np.full(SHAPE, 17, dtype=np.uint8)
            labels[0, 0, :2] = 4
            lidar = np.zeros(SHAPE, dtype=bool)
            camera = lidar.copy()
            lidar[0, 0, :3] = True
            camera[0, 0, :2] = True
            np.savez(path, semantics=labels, mask_lidar=lidar, mask_camera=camera)
            result = audit_labels(path)
            self.assertEqual(result["camera_visible_voxels"], 2)
            self.assertEqual(result["lidar_visible_voxels"], 3)
            self.assertEqual(result["camera_visible_class_counts"][4], 2)
            self.assertEqual(sum(result["camera_visible_class_counts"]), 2)
            labels[0, 0, 0] = 18
            np.savez(path, semantics=labels, mask_lidar=lidar, mask_camera=camera)
            with self.assertRaisesRegex(ValueError, "original Occ3D"):
                audit_labels(path)
            labels[0, 0, 0] = 4
            nonbinary = camera.astype(np.uint8)
            nonbinary[0, 0, 0] = 2
            np.savez(path, semantics=labels, mask_lidar=lidar, mask_camera=nonbinary)
            with self.assertRaisesRegex(ValueError, "binary"):
                audit_labels(path)

    def test_pose_audit_accepts_equivalent_quaternion_signs_and_rejects_motion(self):
        official = {"rotation": [1., 0., 0., 0.], "translation": [12., 30., 1.]}
        equivalent = {"rotation": [-1., 0., 0., 0.], "translation": [12., 30., 1.]}
        self.assertTrue(matching_pose(equivalent, official))
        self.assertFalse(matching_pose({**equivalent, "translation": [12.1, 30., 1.]}, official))
        self.assertFalse(matching_pose({**equivalent, "rotation": [0., 0., 0., 0.]}, official))
        self.assertFalse(matching_pose({**equivalent, "translation": [float("nan"), 30., 1.]}, official))


if __name__ == "__main__":
    unittest.main()
