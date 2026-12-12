"""Numerical projection and capture isolation for the CPU Gaussian experiment."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools/industrial/python"
sys.path.insert(0, str(TOOLS))
from study_data import View
from study_gaussian_cpu import run_gaussian_cpu
from study_neural import digest, export_neural


class GaussianCpuWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = Path.home() / ".local/share/perception-studio/datasets/industrial/nerf-pytorch-cpu/runtime"
        cls.python = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not cls.python.is_file():
            raise unittest.SkipTest("Optional isolated CPU PyTorch runtime is not installed")

    def test_projected_covariance_and_depth_sorted_composite(self):
        # Align both means with the focal point. Each contributes its peak opacity.
        code = """
import sys
import torch
sys.path.insert(0, sys.argv[1])
from gaussian_cpu_worker import project_gaussians, render_pixels
centers = torch.tensor([[0., 0., 2.], [0., 0., 1.]], requires_grad=True)
scales = torch.tensor([[.01, .02, .03], [.01, .02, .03]], requires_grad=True)
opacity = torch.tensor([.8, .5], requires_grad=True)
rgb = torch.tensor([[0., 0., 1.], [1., 0., 0.]], requires_grad=True)
K = torch.tensor([[100., 0., 20.], [0., 50., 10.], [0., 0., 1.]])
projection = project_gaussians(centers, scales, torch.eye(4), K)
pixel_centers, covariances, z, order = projection
assert order.tolist() == [1, 0]
torch.testing.assert_close(pixel_centers, torch.tensor([[20., 10.], [20., 10.]]))
torch.testing.assert_close(covariances[0], torch.eye(2) * 1.35)
torch.testing.assert_close(covariances[1], torch.eye(2) * .60)
color, depth, alpha = render_pixels(torch.tensor([[20., 10.], [21., 10.]]), projection, opacity, rgb)
torch.testing.assert_close(color[0], torch.tensor([.5, 0., .4]))
torch.testing.assert_close(depth[0], torch.tensor((.5 + .4 * 2.) / .9))
torch.testing.assert_close(alpha[0], torch.tensor(.9))
color[1].sum().backward()
for parameter in (centers, scales, opacity, rgb):
 assert parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0
bad_K = K.clone()
bad_K[0, 0] = 1e32
try:
 project_gaussians(centers, scales, torch.eye(4), bad_K)
except ValueError as error:
 assert "numeric range" in str(error)
else:
 raise AssertionError("non-finite projected covariance must not produce a black render")
"""
        self.run_isolated(["-I", "-c", code, str(TOOLS)])

    def run_isolated(self, args):
        result = subprocess.run([str(self.python), *args], text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_training_outputs_do_not_depend_on_heldout_rgb_and_depth(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export = root / "export"
            export.mkdir()
            shape = (24, 28)
            K = np.array([[85., 0., 13.], [0., 90., 11.], [0., 0., 1.]])
            rgb = np.zeros((*shape, 3), dtype=np.uint8)
            rgb[3:20, 5:24] = [180, 95, 45]
            mask = np.zeros(shape, dtype=bool)
            mask[3:20, 5:24] = True
            sources = [View(f"sensor/{capture}", "sensor", capture, rgb, np.ones(shape, np.float32),
                            mask, K, np.eye(4), {}, None) for capture in (0, 1)]
            export_neural(sources, {}, export)
            manifest_path = export / "neural-manifest.json"
            request = root / "job.json"
            request.write_text(json.dumps({"export_manifest": str(manifest_path), "training_steps": 20,
                                           "gaussians": 24, "train_batch_rays": 64}))
            worker = str(TOOLS / "gaussian_cpu_worker.py")
            first, second = root / "first", root / "second"
            first.mkdir()
            second.mkdir()
            self.run_isolated([worker, str(request), str(first)])
            meta = json.loads((first / "gaussian-result.json").read_text())
            self.assertEqual(meta["optimizer_updates"], 20)
            self.assertEqual(meta["fit_capture_ids"], [1])
            self.assertEqual(meta["heldout_capture_ids"], [0])
            self.assertEqual(meta["settings"]["rgb_fit_updates_by_view"], [{"source": "sensor/1", "capture_id": 1, "updates": 20}])
            self.assertLess(meta["fixed_foreground_train_probe"]["after_mse"],
                            meta["fixed_foreground_train_probe"]["before_mse"])
            weights = first / meta["checkpoint_file"]
            self.assertEqual(digest(weights), meta["checkpoint_sha256"])
            with np.load(weights, allow_pickle=False) as data:
                self.assertEqual(data["centers_m"].shape, (meta["actual_gaussians"], 3))
                self.assertGreater(np.max(np.abs(data["centers_m"] - data["initial_centers_m"])), 1e-6)
                self.assertLessEqual(np.max(np.abs(data["centers_m"] - data["initial_centers_m"])), .03)
            manifest = json.loads(manifest_path.read_text())
            held = next(frame for frame in manifest["frames"] if frame["split"] == "test")
            for key, replacement in (("file_path", np.zeros((*shape, 3), np.uint8)),
                                     ("depth_file_path", np.full(shape, 1234, np.uint16))):
                changed = export / held[key]
                self.assertTrue(cv2.imwrite(str(changed), replacement))
                held["sha256"][key] = digest(changed)
            manifest_path.write_text(json.dumps(manifest))
            self.run_isolated([worker, str(request), str(second)])
            self.assertEqual(digest(weights), digest(second / weights.name))
            for name in ("000000.png", "000000-depth.npy", "000000-opacity.png"):
                self.assertEqual(digest(first / name), digest(second / name))

            # Move both the model bundle and its complete, unchanged input export.
            moved_export = root / "moved-export"
            export.rename(moved_export)
            moved_model = root / "moved-model"
            source_metrics = json.loads((second / "gaussian-result.json").read_text())
            source_metrics["worker_sha256"] = digest(TOOLS / "gaussian_cpu_worker.py")
            (second / "report.json").write_text(json.dumps({
                "schema_version": 1, "units": "meters", "dataset_study": {
                    "operation": "train_gaussian_cpu", "dataset_only": True, "result_bundle": True,
                    "output": str(second), "metrics": source_metrics,
                    "inputs": {"export_manifest": str(manifest_path)},
                },
            }))
            second.rename(moved_model)
            replay = root / "replay"
            replay.mkdir()
            relocated_manifest = moved_export / manifest_path.name
            options = {"operation": "render_gaussian_cpu", "source_report": str(moved_model / "report.json"),
                       "export_manifest": str(relocated_manifest)}
            replay_metrics, learned, initial = run_gaussian_cpu(options, replay)
            self.assertEqual(replay_metrics["optimizer_updates"], 0)
            self.assertEqual(replay_metrics["status"], "rendered_saved_model")
            self.assertEqual(replay_metrics["settings"], source_metrics["settings"])
            self.assertEqual(replay_metrics["heldout_capture_ids"], [0])
            self.assertEqual(replay_metrics["evaluation"]["views"][0]["view"], "sensor/0")
            with np.load(weights, allow_pickle=False) as data:
                np.testing.assert_array_equal(learned, data["centers_m"])
                np.testing.assert_array_equal(initial, data["initial_centers_m"])
            for name in (weights.name, "000000.png", "000000-depth.npy", "000000-opacity.png"):
                self.assertEqual(digest(first / name), digest(replay / name))

            cameras = moved_export / "transforms.json"
            original_cameras = cameras.read_bytes()
            camera_data = json.loads(original_cameras)
            camera_data["frames"][0]["transform_matrix"][0][3] += .01
            cameras.write_text(json.dumps(camera_data))
            with self.assertRaisesRegex(ValueError, "camera calibration"):
                run_gaussian_cpu(options, replay)
            cameras.write_bytes(original_cameras)
            with (moved_model / weights.name).open("ab") as stream:
                stream.write(b"modified")
            with self.assertRaisesRegex(ValueError, "differ from the saved hash"):
                run_gaussian_cpu(options, replay)


if __name__ == "__main__":
    unittest.main()
