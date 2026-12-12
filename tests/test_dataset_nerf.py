"""Check metric rays, camera provenance and held-out isolation during learning."""

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from foundationpose_inputs import digest
from study_data import View
from study_neural import export_neural
from study_nerf_data import open_export, rays, evaluation_region, visible_training_rays


def views():
    K = np.array([[100., 0, 20], [0, 100, 16], [0, 0, 1.]])
    return [View(f"camera/{number}", "camera", number, np.full((32, 40, 3), [180, 60, 30], np.uint8),
                 np.ones((32, 40), np.float32), np.ones((32, 40), bool), K, np.eye(4), {}, None) for number in (0, 1)]


class DatasetNerfTests(unittest.TestCase):
    def test_background_visibility_does_not_carve_behind_measured_occluders(self):
        batch = np.zeros((4, 11), np.float32); batch[:, 6] = 1.; batch[:, 7] = 2.
        clipped, hit, count, ignored = visible_training_rays(batch, np.ones(4, bool), np.array([False, False, False, True]),
                                                           np.array([.1, .75, 1.5, .75]), .5)
        np.testing.assert_array_equal(hit, [False, True, True, True])
        self.assertAlmostEqual(float(clipped[0, 7]), 1.494, places=5)
        np.testing.assert_array_equal(clipped[1:, 7], [2, 2])
        self.assertEqual((count, ignored), (2, 1))
    def test_finite_box_optical_density_does_not_inherit_an_infinite_terminal_surface(self):
        model = Path.home() / ".local/share/perception-studio/datasets/industrial/nerf-pytorch-cpu"
        if not (model / "SOURCE.json").is_file(): self.skipTest("Optional CPU NeRF runtime is not installed")
        helper = Path(__file__).resolve().parents[1] / "tools/industrial/python"
        code = "import sys,torch,math; from pathlib import Path; sys.path.insert(0,sys.argv[1]); from nerf_worker import load_source,finite_terminal,opacity_supervision; source=load_source(Path(sys.argv[2])); raw=torch.zeros((1,32,4)); raw[:,:,3]=.7; z=torch.linspace(1,2,32)[None]; rgb,disp,alpha,weights,depth=source.raw2outputs(finite_terminal(raw),z,torch.tensor([[0.,0.,1.]])); expected=1-math.exp(-.7); assert abs(float(alpha[0])-expected)<1e-6; assert torch.allclose(rgb,torch.full((1,3),expected*.5),atol=1e-6); assert torch.isfinite(disp).all(); assert 1<float(depth[0]/alpha[0])<2; opaque=torch.zeros((1,32,4),dtype=torch.float64); opaque[:,:,3]=100; opaque.requires_grad_(); loss=opacity_supervision(opaque,z.double(),torch.tensor([[0.,0.,1.]],dtype=torch.float64),torch.tensor([False])); assert abs(float(loss.detach())-100)<1e-5; loss.backward(); assert opaque.grad[0,0,3]>0"
        subprocess.run([model / "runtime/bin/python", "-I", "-c", code, helper, model], check=True, capture_output=True, timeout=30)
    def test_evaluation_rays_cover_holes_and_background_instead_of_clipping_to_the_annotation(self):
        mask = np.zeros((40, 50), bool); mask[10:30, 15:35] = True; mask[18:22, 23:27] = False
        left, top, right, bottom = evaluation_region(mask)
        self.assertGreater((right - left) * (bottom - top), mask.sum())
        self.assertTrue(left < 23 < right and top < 18 < bottom)
    def test_camera_z_rays_keep_metric_scale_and_parallel_slab_bounds(self):
        frame = {"world_camera": np.eye(4), "K": np.array([[100., 0, 2], [0, 100, 2], [0, 0, 1.]])}
        bounds = {"center_m": [0, 0, 0], "scale_m": 2., "lower": [-1, -1, 1], "upper": [1, 1, 2]}
        batch, hit = rays(frame, [[2, 2], [52, 2], [102, 2]], bounds)
        np.testing.assert_array_equal(hit, [True, True, False])
        np.testing.assert_allclose(batch[:, 6:8], [[1, 2], [1, 2]], atol=1e-7)
        np.testing.assert_allclose(batch[:, 3:6], [[0, 0, 1], [.5, 0, 1]])
        self.assertEqual(batch[0, 6] * bounds["scale_m"], 2.)
        moved = copy.deepcopy(frame); moved["world_camera"][0, 3] = 3.
        _, outside = rays(moved, [[2, 2]], bounds)
        self.assertFalse(outside[0])

    def test_camera_edits_are_rejected_and_bounds_ignore_held_out_depth(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = views(); source[0].depth[:] = 2.
            export_neural(source, {}, root)
            _, manifest, bounds = open_export(root / "neural-manifest.json")
            self.assertAlmostEqual(bounds["center_m"][2], 1.)
            train = next(frame for frame in manifest["frames"] if frame["split"] == "train")
            np.testing.assert_allclose(train["K"], source[1].K)
            (root / "transforms.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "camera"):
                open_export(root / "neural-manifest.json")

    def test_changing_held_out_rgb_and_depth_does_not_change_trained_parameters(self):
        self._check_held_out_isolation(False)

    def test_rgbd_training_keeps_held_out_values_out_of_depth_loss_and_visibility(self):
        self._check_held_out_isolation(True)

    def _check_held_out_isolation(self, rgbd):
        model = Path.home() / ".local/share/perception-studio/datasets/industrial/nerf-pytorch-cpu"
        python = model / "runtime/bin/python"
        if not (model / "SOURCE.json").is_file(): self.skipTest("Optional CPU NeRF runtime is not installed")
        worker = Path(__file__).resolve().parents[1] / "tools/industrial/python/nerf_worker.py"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); exported = root / "export"; exported.mkdir()
            export_neural(views(), {}, exported)
            checkpoints = []
            for index in (0, 1):
                if index:
                    manifest = json.loads((exported / "neural-manifest.json").read_text())
                    for frame in manifest["frames"]:
                        if frame["split"] != "test": continue
                        cv2.imwrite(str(exported / frame["file_path"]), np.full((32, 40, 3), [20, 80, 240], np.uint8))
                        cv2.imwrite(str(exported / frame["depth_file_path"]), np.full((32, 40), 2500, np.uint16))
                        for key in ("file_path", "depth_file_path"): frame["sha256"][key] = digest(exported / frame[key])
                    (exported / "neural-manifest.json").write_text(json.dumps(manifest))
                output = root / f"run-{index}"; output.mkdir()
                request = root / f"request-{index}.json"
                request.write_text(json.dumps({"export_manifest": str(exported / "neural-manifest.json"),
                                               "training_steps": 5, "training_rays": 32, "ray_samples": 16,
                                               "depth_loss_weight": .1 if rgbd else 0., "opacity_loss_weight": .05 if rgbd else 0.}))
                result = subprocess.run([python, worker, model, request, output], text=True, capture_output=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr + (output / "nerf-result.json").read_text())
                learned = json.loads((output / "nerf-result.json").read_text())["fixed_foreground_train_probe"]
                if not rgbd: self.assertLess(learned["after_mse"], learned["before_mse"])
                else: self.assertGreater(json.loads((output / "nerf-result.json").read_text())["depth_supervised_rays"], 0)
                checkpoints.append(output / "nerf-checkpoint.pt")
            check = "import torch,sys; a=torch.load(sys.argv[1],weights_only=True); b=torch.load(sys.argv[2],weights_only=True); assert all(torch.equal(a['state_dict'][key],b['state_dict'][key]) for key in a['state_dict']); assert a['bounds']==b['bounds']; assert a['training_inputs']==b['training_inputs']"
            subprocess.run([python, "-I", "-c", check, *checkpoints], check=True, capture_output=True, timeout=30)
            for name in ("000000.png", "000000-depth.npy", "000000-opacity.png"):
                self.assertEqual(digest(root / "run-0" / name), digest(root / "run-1" / name), "Held-out values changed the model prediction")
            rerender = root / "reloaded"; rerender.mkdir()
            data = json.loads(request.read_text())
            data.update(render_checkpoint=str(checkpoints[-1]), checkpoint_sha256=digest(checkpoints[-1]))
            reload_request = root / "reload.json"; reload_request.write_text(json.dumps(data))
            replay = subprocess.run([python, worker, model, reload_request, rerender], text=True, capture_output=True, timeout=60)
            self.assertEqual(replay.returncode, 0, replay.stdout + replay.stderr + (rerender / "nerf-result.json").read_text())
            replay_metrics = json.loads((rerender / "nerf-result.json").read_text())
            self.assertEqual(replay_metrics["optimizer_updates"], 0)
            self.assertEqual(replay_metrics["checkpoint_sha256"], digest(checkpoints[-1]))
            self.assertEqual(digest(rerender / "000000.png"), digest(root / "run-1/000000.png"))


if __name__ == "__main__":
    unittest.main()
