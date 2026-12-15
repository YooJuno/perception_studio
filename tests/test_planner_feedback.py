from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.feedback_observations import View, move_points, relative_pose
from tools.feedback_simulation import command, key, run_segment, segments, sensor_effects, simulated_input
from tools.planner_feedback import checkpoints


class FeedbackTests(unittest.TestCase):
    def test_ego_geometry_and_angle_wrap(self):
        pose = relative_pose(np.array([5., 1., np.pi]), np.array([3., 2., -np.pi + .1]))
        np.testing.assert_allclose(pose, [2., -1., .1])
        moved = move_points(np.array([[2., 3., 1.]]), np.array([2., 1., np.pi/2]))
        np.testing.assert_allclose(moved, [[2., 0., 1.]], atol=1e-7)

    def test_view_identity_and_translation_with_depth(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "camera.png"
            image = np.tile(np.arange(144, dtype=np.uint8), (72, 1))
            self.assertTrue(cv2.imwrite(str(path), image))
            camera = {"K": [[100., 0., 72.], [0., 100., 36.], [0., 0., 1.]],
                      "image_size": [144, 72], "image": str(path), "T_camera_source": np.eye(4).tolist()}
            y, x = np.indices(image.shape)
            points = np.column_stack(((x.ravel()-71.5)/10., (y.ravel()-35.5)/10., np.full(image.size, 10.)))
            view = View(camera, points, np.eye(4))
            features, support, unchanged = view.observe(np.zeros(3))
            self.assertEqual(support, 1.)
            np.testing.assert_array_equal(features, view.features)
            np.testing.assert_array_equal(unchanged, image)
            features, support, moved = view.observe(np.array([1., 0., 0.]))
            np.testing.assert_array_equal(moved[:, :-10], image[:, 10:])
            self.assertAlmostEqual(support, 134/144)
            self.assertFalse(np.array_equal(features, view.features))

    @patch("tools.feedback_simulation.plan")
    def test_plan_shift_isolates_each_sensor(self, predictor):
        predictor.side_effect = lambda model, row, rig, pixels, lidar, blend: np.tile([pixels[0], lidar[0]], (6, 1))
        obs = unittest.mock.Mock(pixels=np.array([1.]), lidar=np.array([2.]))
        xy = np.tile([4., 6.], (6, 1))
        effects = sensor_effects({}, {}, [], obs, xy[0, :1], xy[0, 1:], True, xy)
        self.assertEqual(effects, dict(camera_delta_m=3., lidar_delta_m=4.))
        self.assertTrue(all(call.args[-1] for call in predictor.call_args_list))

    def test_gaps_and_duplicates(self):
        rows = [{"timestamp_ns": i * 500_000_000} for i in [0, 1, 2, 3, 4, 7, 8, 9, 10]]
        self.assertEqual(list(segments(rows)), [rows[:5]])
        self.assertEqual(list(segments([])), [])
        with self.assertRaises(ValueError):
            list(segments(rows + [rows[-1]]))

    def test_no_reference_pose_in_future_history(self):
        states = [np.array([x, 0., 0., 2.]) for x in range(5)]
        row = simulated_input({"scene": "s", "dataset": "d", "frame": "f"}, states, [-1.5, -1., -.5, 0., .5])
        np.testing.assert_allclose(row["constant_velocity_xy"][-1], [6., 0.])
        np.testing.assert_allclose(row["history_xy_yaw"][0], [-3., 0., 0.])
        braking = command(.3, np.array([[0., 0.], [-1., 4.]]), .5)
        self.assertAlmostEqual(braking[0], -.6)
        self.assertEqual(braking[1], 0.)

    def test_invalid_held_out_checkpoint(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            name = "fold-01-motion_residual.npz"
            np.savez(folder/name, scenes=[["dataset", "held-out"]], velocity_residual=True)
            fold = {"test_scene": "held-out", "test_dataset": "dataset",
                    "models": {"motion_residual": {"checkpoint": name}}}
            with self.assertRaisesRegex(ValueError, "split"):
                checkpoints(folder, 1, fold, ["held-out", "train"])

    @patch("tools.feedback_simulation.plan")
    @patch("tools.feedback_simulation.Observation")
    def test_separate_termination_and_warmup_clock(self, observation, predictor):
        targets = [dict(scene="s", dataset="d", frame=str(i), timestamp_ns=i * 500_000_000) for i in range(5)]
        targets[0].update(history_xy_yaw=[[-3., 0., 0.], [-2., 0., 0.], [-1., 0., 0.]],
                          constant_velocity_xy=[[1., 0.]])
        frames = {}
        for i, target in enumerate(targets):
            pose = np.eye(4)
            pose[0, 3] = i
            frames[key(target)] = dict(world_from_ego=pose)
        predictor.return_value = np.column_stack([np.arange(1, 7), np.zeros(6)])
        obs = observation.return_value
        obs.views = {"image_02": unittest.mock.Mock()}
        obs.lidar = obs.pixels = np.zeros(3)
        obs.observe.side_effect = lambda offset: (obs.pixels, obs.lidar, 1. if offset[0] < .1 else .55, None, None)

        def advance(states, controls, dt):
            result = np.array(states)
            result[:, 0] += dt * 2
            result[2:, 0] += .2
            return result

        result = run_segment(targets, frames, {"motion": {}, "fusion": {}}, [], {}, advance, lambda *_: None)
        self.assertEqual(result["common_s"], .5)
        self.assertEqual(result["summaries"][0]["seconds"], 2.)
        self.assertEqual(result["summaries"][0]["outcome"], "complete")
        self.assertEqual(result["summaries"][2]["outcome"], "view limit")
        self.assertAlmostEqual(result["summaries"][2]["ade_m"], .2)
        self.assertEqual(len(result["traces"][3]), 2)
