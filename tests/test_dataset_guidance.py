"""Validate offline TCP guidance against source-bound BOP reports."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from study_guidance import evaluate_guidance
from study_neural import digest


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def prepare(root):
    scene = root / "val/000030"
    scene.mkdir(parents=True)
    (root / "models").mkdir()
    model = root / "models/obj_000005.ply"
    model.write_bytes(b"fixed CAD hash required, geometry unused for TCP scoring")
    K = np.array([[80., 0., 8.], [0., 80., 8.], [0., 0., 1.]])
    reports = []
    for index, (sensor, error, angle) in enumerate((("middle", .002, 3.), ("left", -.003, -1.), ("right", .005, 1.))):
        rgb, depth, mask = (scene / f"{folder}_{sensor}" for folder in ("rgb", "depth", "mask_visib"))
        for path in (rgb, depth, mask):
            path.mkdir()
        color_file, depth_file = rgb / "000012.png", depth / "000012.png"
        cv2.imwrite(str(color_file), np.full((16, 16, 3), 30 * (index + 1), dtype=np.uint8))
        cv2.imwrite(str(depth_file), np.full((16, 16), 900 + index, dtype=np.uint16))
        binary = np.zeros((16, 16), dtype=np.uint8)
        binary[:, index:index + 4] = 1
        cv2.imwrite(str(mask / "000012_000002.png"), binary * 255)
        camera_to_world_x = .1 * index
        write(scene / f"scene_camera_{sensor}.json", {"12": {"cam_K": K.flatten().tolist(), "depth_scale": 1.,
            "cam_R_w2c": np.eye(3).flatten().tolist(), "cam_t_w2c": [-100. * index, 0., 0.]}})
        write(scene / f"scene_gt_{sensor}.json", {"12": [{}, {}, {"obj_id": 5,
            "cam_R_m2c": np.eye(3).flatten().tolist(), "cam_t_m2c": [-100. * index, 0., 900.]}]})
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
        pose[:3, 3] = [error - camera_to_world_x, 0., .9]
        report_file = root / f"{sensor}-report.json"
        write(report_file, {"schema_version": 1, "units": "meters",
            "object": {"pose_method": "foundationpose", "accepted": True, "model": model.name, "T_camera_object": pose.tolist()},
            "inference": {"inputs": {"camera_matrix": K.tolist(), "depth_scale_m": .001, "model_scale_m": .001,
                "mask_shape": list(binary.shape), "mask_sha256": sha256(binary.tobytes()).hexdigest(),
                "files": {"color": {"sha256": digest(color_file)}, "depth": {"sha256": digest(depth_file)},
                          "model": {"sha256": digest(model)}}}}})
        reports.append({"sensor": sensor, "report": str(report_file)})
    offset = np.eye(4)
    offset[1, 3] = .1
    return {"root": str(root), "scene": "val/000030", "image": 12, "instance": 2,
            "views": reports, "T_object_tcp": offset.tolist()}, scene


class DatasetGuidanceTests(unittest.TestCase):
    def test_references_change_scores_and_do_not_enter_fusion_or_gates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            options, scene = prepare(root)
            original, _, _ = evaluate_guidance(options, root)
            self.assertEqual(original["status"], "ready")
            self.assertEqual(original["reference_validation"]["position_spread_m"], 0.)
            first = original["views"][0]
            self.assertEqual(first["leave_one_sensor_out"]["sources"], ["left", "right"])
            self.assertAlmostEqual(first["leave_one_sensor_out"]["rotation_error_deg"], 0., places=10)
            self.assertAlmostEqual(first["leave_one_sensor_out"]["position_error_m"], .001, places=10)
            self.assertNotEqual(first["single"]["position_error_m"], first["single"]["object_position_error_m"])
            for path in scene.glob("scene_gt_*.json"):
                metadata = json.loads(path.read_text())
                metadata["12"][2]["cam_t_m2c"][1] += 1.0
                write(path, metadata)
            changed, _, _ = evaluate_guidance(options, root)
            self.assertEqual(original["all_views_estimate"], changed["all_views_estimate"])
            other = changed["views"][0]["leave_one_sensor_out"]
            self.assertEqual(first["leave_one_sensor_out"]["T_world_tcp"], other["T_world_tcp"])
            self.assertNotEqual(first["leave_one_sensor_out"]["position_error_m"], other["position_error_m"])

            disagreement, _, _ = evaluate_guidance({**options, "max_rotation_difference_deg": 3.}, root)
            self.assertEqual(disagreement["all_views_estimate"]["status"], "rejected")
            self.assertEqual(disagreement["views"][0]["leave_one_sensor_out"]["status"], "measured")

    def test_a_mismatched_report_cannot_enter_the_consensus_but_its_sensor_can_be_scored(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            options, _ = prepare(root)
            options["views"][0]["report"] = options["views"][1]["report"]
            metrics, _, _ = evaluate_guidance(options, root)
            excluded = metrics["views"][0]
            self.assertEqual(excluded["single"]["status"], "unavailable")
            self.assertIn("different color capture", excluded["reason"])
            self.assertEqual(excluded["leave_one_sensor_out"]["sources"], ["left", "right"])
            self.assertEqual(excluded["leave_one_sensor_out"]["status"], "measured")
            self.assertEqual(metrics["summary"]["leave_one_sensor_out"]["measured"], 1)
            self.assertEqual(metrics["paired"]["leave_one_sensor_out"]["measured"], 0)

    def test_a_different_annotated_part_prevents_reference_scoring(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            options, scene = prepare(root)
            path = scene / "scene_gt_left.json"
            data = json.loads(path.read_text())
            data["12"][2]["cam_t_m2c"][1] += 100.
            write(path, data)
            metrics, _, _ = evaluate_guidance(options, root)
            self.assertEqual(metrics["status"], "unscored")
            self.assertEqual(metrics["all_views_estimate"]["status"], "estimated")
            self.assertIn("same stationary part", metrics["reference_validation"]["reason"])
            self.assertNotIn("position_error_m", metrics["views"][0]["all_views"])

    def test_no_eligible_pose_retains_each_sensor_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            options, _ = prepare(root)
            for view in options["views"]:
                path = Path(view["report"])
                report = json.loads(path.read_text())
                report["object"]["accepted"] = False
                write(path, report)
            metrics, *_ = evaluate_guidance(options, root)
            self.assertEqual(metrics["status"], "unscored")
            self.assertIsNone(metrics["object_id"])
            self.assertEqual(metrics["all_views_estimate"]["sources"], [])
            for row in metrics["views"]:
                self.assertEqual(row["single"]["status"], "unavailable")
                self.assertIn("accepted FoundationPose estimate", row["single"]["reason"])


if __name__ == "__main__":
    unittest.main()
