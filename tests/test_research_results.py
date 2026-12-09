import unittest

import numpy as np

from tools.perception_data import transform
from tools.imitate import train_joint
from tools.planner_diagnostics import compare
from tools.research_results import (
    OCC_SHAPE, detection_scene, future_trajectory_targets, map_scene, occupancy_metrics,
    occupancy_scene, trajectory_metrics, vla_trajectory,
)


class ResearchResultsTests(unittest.TestCase):
    def setUp(self):
        self.frame = {
            "dataset": "nuscenes", "scene": "scene-1", "frame": "lidar-token", "sample_token": "sample",
            "timestamp_ns": 1_532_401_191_234_567_890, "timestamp_domain": "nuscenes_unix",
            "world_from_lidar": transform(np.eye(3), (100, 0, 2)).tolist(),
            "world_from_ego": transform(np.eye(3), (100, 0, 0)).tolist(),
        }

    def test_detection_and_map_use_lidar_coordinates(self):
        prediction = {"sample_token": "sample", "translation": [110, 1, 3], "size": [2, 5, 1.5],
                      "rotation": [1, 0, 0, 0], "detection_name": "car", "detection_score": .7}
        detection = detection_scene(self.frame, {"results": {"sample": [prediction]}}, "camera-model")
        self.assertEqual(detection["frame_id"], "lidar_flu")
        self.assertEqual(detection["boxes"][0]["center"], [10, 1, 1])
        self.assertEqual(detection["boxes"][0]["size"], [5, 2, 1.5])
        vectors = {"results": [{"sample_token": "sample", "vectors": [
            {"pts": [[1, 0], [9, 0]], "pts_num": 2, "cls_name": "divider", "confidence_level": .8}]}]}
        mapped = map_scene(self.frame, vectors, "MapTRv2")
        self.assertEqual(mapped["vector_map"][0]["points"], [[1, 0, 0], [9, 0, 0]])

    def test_occupancy_scores_camera_visible_voxels_only(self):
        gt = np.full(OCC_SHAPE, 17, dtype=np.uint8)
        predicted = gt.copy()
        mask = np.zeros(OCC_SHAPE, dtype=bool)
        gt[0, 0, :2] = 4
        predicted[0, 0, 0] = 4
        predicted[0, 0, 2] = 4  # This wrong prediction is outside the camera mask.
        mask[0, 0, :2] = True
        result = occupancy_metrics(predicted, gt, mask)
        self.assertEqual(result, {"visible_voxels": 2, "semantic_iou": {"car": .5}, "miou": .5})
        self.assertEqual(len(occupancy_scene(self.frame, predicted, "Occ3D-model")["occupancy"]["cells"]), 2)

    def test_trajectories_keep_scene_boundaries_and_reject_wrong_time(self):
        frames = []
        for scene in ("scene-1", "scene-2"):
            for index in range(5):
                t = self.frame["timestamp_ns"] + index * 500_000_000
                frames.append(dict(self.frame, scene=scene, frame=f"frame{index}", ego_timestamp_ns=t,
                    timestamp_ns=t, world_from_ego=transform(np.eye(3), (float(index), 0, 0)).tolist()))
        targets = list(future_trajectory_targets(frames, 2, 500_000_000))
        self.assertEqual(len(targets), 6)
        self.assertEqual(targets[-1]["recorded_xy"], [[1, 0], [2, 0]])
        prediction = [dict(target, predicted_xy=target["recorded_xy"]) for target in targets]
        self.assertEqual(trajectory_metrics(targets, prediction, "fixture")["ade_m"], 0)
        prediction[0]["timestamp_ns"] += 1
        with self.assertRaisesRegex(ValueError, "Timestamp"):
            trajectory_metrics(targets, prediction, "fixture")

    def test_alpamayo_selects_explicit_candidate_and_interpolates_timed_points(self):
        frame = dict(self.frame, frame_id="ego_flu", units="meters",
                     future_offset_ns=[50_000_000, 150_000_000])
        value = np.zeros((1, 2, 1, 2, 3))
        value[0, 1, 0, :, :2] = [[1, 2], [2, 4]]
        result = vla_trajectory(frame, value, 100_000_000, 1, 0)
        self.assertEqual(result["predicted_xy"], [[.5, 1], [1.5, 3]])
        with self.assertRaisesRegex(ValueError, "cover"):
            vla_trajectory(frame, value, 20_000_000, 1, 0)

    def test_planner_diagnostics_use_the_same_frames_and_horizon(self):
        times = [500_000_000, 1_000_000_000]
        target = dict(self.frame, frame_id="ego_flu", units="meters", future_offset_ns=times,
                      recorded_xy=[[5, 0], [10, 0]], constant_velocity_xy=[[5, 0], [10, 0]])
        prediction = dict(target, predicted_xy=[[2, 0], [5, 0]])
        report = compare([target], {"camera": [prediction]})["models"]["camera"]
        self.assertEqual(report["final_forward_bias_m"], -5)
        self.assertEqual(report["by_start_speed"]["8_mps_and_up"]["frames"], 1)
        self.assertEqual(report["worst_vs_constant_velocity"][0]["ade_delta_vs_velocity_m"], 4)
        with self.assertRaisesRegex(ValueError, "horizon mismatch"):
            compare([target], {"camera": [dict(prediction, future_offset_ns=[1, 2])]})

    def test_joint_encoder_and_planner_reduce_the_supervised_loss(self):
        rng = np.random.default_rng(5)
        features = rng.normal(0, 1, (64, 12))
        targets = features[:, :4] - features[:, -4:]
        initial, _ = train_joint(features, targets, 2, 0, .01)
        fitted, losses = train_joint(features, targets, 2, 200, .01)
        self.assertLess(losses["normalized_loss_end"], losses["normalized_loss_start"] * .3)
        for name in ("encoder", "planner"):
            self.assertFalse(np.allclose(initial[name], fitted[name]))
