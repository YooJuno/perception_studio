import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.perception_data import transform
from tools.imitate import train_joint
from tools.planner_diagnostics import compare
from tools.research_results import (
    OCC_SHAPE, detection_scene, future_trajectory_targets, map_scene, motion_labels, occupancy_metrics,
    import_alpamayo, occupancy_scene, trajectory_metrics, vla_trajectory,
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

    def test_map_display_threshold_preserves_unfiltered_evaluation_input(self):
        vector = {"pts": [[1, 0], [9, 0]], "pts_num": 2, "cls_name": "divider"}
        payload = {"results": [{"sample_token": "sample", "vectors": [
            {**vector, "confidence_level": .8}, {**vector, "confidence_level": .1}]}]}
        before = json.dumps(payload, sort_keys=True)
        self.assertEqual(len(map_scene(self.frame, payload, "MapTRv2")["vector_map"]), 1)
        self.assertEqual(len(map_scene(self.frame, payload, "MapTRv2", min_score=0)["vector_map"]), 2)
        self.assertEqual(json.dumps(payload, sort_keys=True), before)
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            map_scene(self.frame, payload, "MapTRv2", min_score=2)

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

    def test_long_horizon_cannot_skip_a_gap_between_waypoints(self):
        frames = []
        for index, seconds in enumerate((0., .5, 1., 2.5, 3., 3.5, 4.)):
            timestamp = self.frame["timestamp_ns"] + round(seconds * 1e9)
            world = transform(np.eye(3), (seconds, 0., 0.)).tolist()
            frames.append(dict(self.frame, frame=str(index), timestamp_ns=timestamp, ego_timestamp_ns=timestamp,
                               world_from_ego=world))
        targets = list(future_trajectory_targets(frames, 1, 1_000_000_000))
        self.assertEqual([row["frame"] for row in targets], ["0", "3", "4"])
        self.assertIsNone(targets[1]["past_speed_mps"])
        self.assertAlmostEqual(targets[-1]["past_speed_mps"], 1.)

    def test_required_history_stays_before_prediction_origin_and_after_pose_gaps(self):
        frames = []
        for index, seconds in enumerate((0., .5, 1., 1.5, 2., 3.5, 4., 4.5, 5., 5.5)):
            stamp = self.frame["timestamp_ns"] + round(seconds * 1e9)
            frames.append(dict(self.frame, frame=str(index), timestamp_ns=stamp, ego_timestamp_ns=stamp,
                               world_from_ego=transform(np.eye(3), (seconds, 0, 0))))
        options = {"history_offsets_ns": (-1_000_000_000, -500_000_000)}
        targets = list(future_trajectory_targets(frames, 1, 500_000_000, **options))
        self.assertEqual([row["frame"] for row in targets], ["2", "3", "7", "8"])
        self.assertEqual(targets[0]["history_xy_yaw"], [[-1, 0, 0], [-.5, 0, 0]])
        frames[3]["world_from_ego"][0, 3] += 10
        updated = next(future_trajectory_targets(frames, 1, 500_000_000, **options))
        self.assertEqual(updated["history_xy_yaw"], targets[0]["history_xy_yaw"])
        self.assertNotEqual(updated["recorded_xy"], targets[0]["recorded_xy"])

    def test_motion_labels_keep_stationary_separate_from_stopping_and_restarting(self):
        offsets = np.arange(1, 5) * 500_000_000
        straight = np.zeros(4)
        xy = lambda forward: np.column_stack((forward, straight))
        self.assertEqual(motion_labels(xy([0, 0, 0, 0]), straight, offsets, None), ["stationary"])
        self.assertEqual(motion_labels(xy([2, 3, 3, 3]), straight, offsets, 4.), ["stop"])
        self.assertEqual(motion_labels(xy([0, 0, 1, 3]), straight, offsets, .3), ["restart"])
        self.assertEqual(motion_labels(xy([0, 0, 1, 3]), straight, offsets, None), [])
        self.assertEqual(motion_labels(xy([0, 0, 1, 3]), np.deg2rad([0, 0, 5, 17]), offsets, .3),
                         ["restart", "left_turn"])

    def test_alpamayo_selects_explicit_candidate_and_interpolates_timed_points(self):
        frame = dict(self.frame, frame_id="ego_flu", units="meters",
                     future_offset_ns=[50_000_000, 150_000_000])
        value = np.zeros((1, 2, 1, 2, 3))
        value[0, 1, 0, :, :2] = [[1, 2], [2, 4]]
        result = vla_trajectory(frame, value, 100_000_000, 1, 0)
        self.assertEqual(result["predicted_xy"], [[.5, 1], [1.5, 3]])
        with self.assertRaisesRegex(ValueError, "cover"):
            vla_trajectory(frame, value, 20_000_000, 1, 0)

    def test_alpamayo_explanation_uses_the_same_hypothesis_as_the_trajectory(self):
        try:
            from safetensors.numpy import save_file
        except ImportError:
            self.skipTest("Alpamayo import needs safetensors")
        target = dict(self.frame, frame_id="ego_flu", units="meters", future_offset_ns=[100_000_000, 200_000_000])
        trajectory = np.zeros((1, 2, 2, 2, 3), dtype=np.float32)
        trajectory[0, 1, 1, :, 0] = [1, 2]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps(dict(target, output="output.safetensors", sample_id="sample")) + "\n")
            save_file({"pred_xyz": trajectory}, root / "output.safetensors")
            text = {"cot": [[["set 0, sample 0", "set 0, sample 1"], ["set 1, sample 0", "selected"]]]}
            report = {"sample_id": "sample", "finite": True, "pred_xyz_shape": list(trajectory.shape), "text": text,
                      "input_source": {"nav_text": "Continue straight"}}
            (root / "output.json").write_text(json.dumps(report))
            row = next(import_alpamayo([target], manifest, 100_000_000, 1, 1))
            self.assertEqual(row["predicted_xy"], [[1, 0], [2, 0]])
            self.assertEqual(row["vla"]["causal_explanation"], "selected")
            self.assertEqual(row["vla"]["navigation_instruction"], "Continue straight")
            text["cot"][0].pop()
            (root / "output.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "does not align"):
                next(import_alpamayo([target], manifest, 100_000_000, 1, 1))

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

    def test_planner_motion_metrics_separate_runs_of_labeled_frames(self):
        timestamp = self.frame["timestamp_ns"]
        samples = [(0, "stop", 1.), (100, "stop", 3.), (200, None, 0.),
                   (300, "stop", 8.), (1300, "stop", 5.)]
        targets = [dict(self.frame, frame=str(i), timestamp_ns=timestamp + offset * 1_000_000,
                        frame_id="ego_flu", units="meters", future_offset_ns=[500_000_000],
                        recorded_xy=[[0, 0]], constant_velocity_xy=[[error, 0]], motion_labels=[event] if event else [])
                   for i, (offset, event, error) in enumerate(samples)]
        report = compare(targets[::-1], {})["models"]["constant_velocity"]["by_motion"]["stop"]
        self.assertEqual((report["frames"], report["episodes"]), (4, 3))
        self.assertAlmostEqual(report["ade_m"], 17 / 4)
        self.assertAlmostEqual(report["episode_macro_ade_m"], (2 + 8 + 5) / 3)

    def test_stationary_drift_counts_departures_that_return_before_the_endpoint(self):
        stationary = dict(self.frame, frame_id="ego_flu", units="meters", future_offset_ns=[500_000_000, 1_000_000_000],
                          recorded_xy=[[0, 0], [0, 0]], constant_velocity_xy=[[0, 0], [0, 0]], motion_labels=["stationary"])
        rolling = dict(stationary, frame="rolling", recorded_xy=[[.4, 0], [.65, 0]])
        targets = [stationary, rolling]
        paths = [dict(row, predicted_xy=[[1, 0], [0, 0]]) for row in targets]
        report = compare(targets, {"model": paths})["models"]["model"]["stationary_drift"]
        self.assertEqual(report, {"frames": 1, "frames_above_threshold": 1, "threshold_m": .5,
                                  "p95_max_displacement_m": 1.})

    def test_joint_encoder_and_planner_reduce_the_supervised_loss(self):
        rng = np.random.default_rng(5)
        features = rng.normal(0, 1, (64, 12))
        targets = features[:, :4] - features[:, -4:]
        initial, _ = train_joint(features, targets, 2, 0, .01)
        fitted, losses = train_joint(features, targets, 2, 200, .01)
        self.assertLess(losses["normalized_loss_end"], losses["normalized_loss_start"] * .3)
        for name in ("encoder", "planner"):
            self.assertFalse(np.allclose(initial[name], fitted[name]))
