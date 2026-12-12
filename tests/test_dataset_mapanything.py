"""MapAnything scores measured depth after its color-and-camera-only worker."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from mapanything_assets import MODEL_ID, runtime_python
from study_data import View
from study_mapanything import align_reference_depth, reconstruct_mapanything


class MapAnythingStudyTests(unittest.TestCase):
    def test_reference_is_sampled_on_the_preprocessed_camera_grid(self):
        reference = np.array([[1, 2, 3, 4], [5, 6, 0, 8]], dtype=np.float32)
        original = np.array([[60., 0., 2.], [0., 60., 1.], [0., 0., 1.]])
        cropped = original.copy()
        cropped[0, 2] -= 1
        actual = align_reference_depth(reference, original, cropped, (2, 3))
        np.testing.assert_array_equal(actual, reference[:, 1:])

    def test_bridge_withholds_depth_and_scores_metric_predictions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            python = runtime_python(root / MODEL_ID)
            python.parent.mkdir(parents=True)
            python.touch()
            depth = np.array([[1., 1., 0.], [1., 1., 1.]], dtype=np.float32)
            rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
            valid = np.array([[True, False, True], [True, True, True]])
            camera = np.array([[60., 0., 1.], [0., 60., 1.], [0., 0., 1.]])
            pose = np.eye(4)
            views = [View(f"scene/sensor/{n}", "sensor", n, rgb, depth, np.ones(depth.shape, dtype=bool),
                          camera, pose, {}, None) for n in (12, 37)]

            def recorded_worker(command, log, timeout):
                request = Path(command[-3])
                inputs = json.loads(request.read_text())["views"]
                self.assertEqual(len(inputs), 2)
                for index, observation in enumerate(inputs):
                    self.assertEqual(set(observation), {"image", "intrinsics", "camera_to_world"})
                    np.testing.assert_array_equal(np.load(request.parent / observation["image"], allow_pickle=False), rgb)
                    np.savez_compressed(output / f"prediction-{index:02}.npz", depth_z_m=depth + .01,
                                        points_m=np.ones_like(rgb, dtype=float), mask=valid,
                                        colors=np.zeros_like(rgb, dtype=float), input_intrinsics=camera,
                                        predicted_intrinsics=camera, predicted_camera_to_world=pose)
                (output / "mapanything-runtime.json").write_text('{"device": "cpu"}')
                return 0

            with patch("study_mapanything.run_isolated", side_effect=recorded_worker):
                metrics, cloud, measured = reconstruct_mapanything(views, {"model_cache": str(root)}, output)
            self.assertEqual(metrics["measured"], 2)
            self.assertEqual(metrics["reference_pixels"], 10)
            self.assertEqual(metrics["valid_pixels"], 8)
            self.assertEqual(metrics["coverage"], .8)
            self.assertAlmostEqual(metrics["depth_rmse_mm"], 10., places=4)
            self.assertTrue(len(cloud) and len(measured))
            self.assertTrue((output / "mapanything.ply").is_file())
            self.assertEqual(metrics["views"][0]["prediction"], "prediction-00.npz")


if __name__ == "__main__":
    unittest.main()
