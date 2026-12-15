"""Local input and replay contracts. Set NAVSIM_TEST_PYTHON to run the upstream CPU training check."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from tools.feedback_neural import NeuralPlanner, bev, images
from tools.feedback_simulation import active_policies


class NeuralFeedbackTests(unittest.TestCase):
    def test_grid_half_open_bounds_and_height(self):
        points = np.asarray([[-12., -20., -1.], [39.99, 19.99, .25], [40., 5., .1], [0., 20., 1.],
                             [0., 0., 3.5], [1., 0., -1.1]])
        raster = bev(points)
        self.assertEqual(raster.shape, (2, 26, 20))
        self.assertEqual(np.count_nonzero(raster), 2)
        self.assertEqual(raster[0, 0, 0], .125)
        self.assertEqual(raster[1, -1, -1], .125)
        with self.assertRaisesRegex(ValueError, "No LiDAR"):
            bev(points[2:])

    def test_rig_order_and_policy_count(self):
        for n in [4, 6]:
            tensor = images([np.full((72, 144), c, np.uint8) for c in range(n)])
            self.assertEqual(tensor.shape, (n, 24, 48))
            np.testing.assert_array_equal(tensor[:, 0, 0], np.arange(n))
        self.assertEqual(active_policies(True), (*active_policies(False), "neural"))

    def test_prediction_sends_current_inputs_only(self):
        worker = NeuralPlanner(Mock())
        row = dict(history_xy_yaw=np.zeros((3, 3)), constant_velocity_xy=np.ones((6, 2)),
                   recorded_xy=np.full((6, 2), 50.))
        worker.request = Mock(return_value={"residual": np.full((6, 2), .1)})
        xy = worker.predict(row, np.zeros((4, 24, 48), np.uint8), np.ones((2, 26, 20)))
        np.testing.assert_allclose(xy, 1.1)
        self.assertEqual(set(worker.request.call_args.kwargs), {"history", "camera", "lidar"})
        worker.request.return_value["residual"][1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "trajectory"):
            worker.predict(row, np.zeros(1), np.ones(1))

    @unittest.skipUnless(os.environ.get("NAVSIM_TEST_PYTHON"), "Needs the isolated NAVSIM runtime")
    def test_upstream_fit_is_independent_of_held_out_data(self):
        rng = np.random.default_rng(9)
        data = dict(camera=rng.integers(0, 256, (12, 4, 24, 48), dtype=np.uint8),
                    lidar=rng.random((12, 2, 26, 20), dtype=np.float32),
                    rig=["a", "b", "c", "d"], history=rng.random((12, 21)), prior=np.zeros((12, 6, 2)),
                    reference=rng.random((12, 6, 2)), scene=["train"]*9 + ["held"]*3, frame=list(map(str, range(12))))
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            worker = Path(__file__).resolve().parents[1] / "tools/feedback_transfuser.py"
            path = directory / "input.npz"

            def train(split):
                np.savez(path, **data)
                output = subprocess.run([os.environ["NAVSIM_TEST_PYTHON"], "-IBu", str(worker), str(path),
                                         str(directory), "cpu"], check=True, text=True, capture_output=True,
                                        input=json.dumps({"scene": "held", "fold": split}) + "\n")
                return json.loads(output.stdout)

            a = train(1)
            data["reference"][9:] += 500.
            data["history"][9:] += 50.
            data["camera"][9:] = 0
            data["lidar"][9:] = 0.
            b = train(2)
            self.assertEqual(set(a["metrics"]["input_check"]), {"camera", "lidar", "both"})
            self.assertGreater(b["metrics"]["input_check"]["both"]["ade_m"], 400.)
            self.assertNotEqual(a["predictions"], b["predictions"])
            self.assertGreater(b["metrics"]["ade_m"], 400.)
            self.assertEqual(a["metrics"]["training_scenes"], ["train"])
            self.assertTrue(all(x > 0 for x in a["metrics"]["update_l2"].values()))
            with np.load(directory / "fusion-01.npz") as first, np.load(directory / "fusion-02.npz") as second:
                for name in first.files:
                    np.testing.assert_array_equal(first[name], second[name])
