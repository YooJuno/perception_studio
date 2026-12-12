"""Metric NeRF density queries, threshold geometry and portable checkpoint integrity."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from foundationpose_inputs import digest
from study_data import View
from study_neural import export_neural
from study_nerf_surface import density_surface, saved_checkpoint, extract_nerf_surface
from study_nerf_surface_holdout import nerf_surface_holdout


class DatasetNerfSurfaceTests(unittest.TestCase):
    def test_density_threshold_preserves_anisotropic_metric_coordinates_and_open_edges(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            field = np.broadcast_to((100 - np.arange(9) * 10.)[None, None], (5, 7, 9))
            metrics, vertices = density_surface(field, [1, 2, 3], [.01, .02, .03], 65., root)
            self.assertEqual(metrics["status"], "ready")
            np.testing.assert_allclose(vertices[:, 2], 3.105, atol=1e-8)
            np.testing.assert_allclose(vertices.min(axis=0), [1, 2, 3.105], atol=1e-8)
            np.testing.assert_allclose(vertices.max(axis=0), [1.04, 2.12, 3.105], atol=1e-8)
            self.assertGreater(metrics["boundary_vertices"], 0)
            from study_mesh import observed_mesh
            local, faces, _ = observed_mesh(65. - field, np.ones(field.shape, bool), [0, 0, 0], 1.)
            normals = np.cross(local[faces[:, 1]] - local[faces[:, 0]], local[faces[:, 2]] - local[faces[:, 0]])
            self.assertTrue(np.all(normals[:, 2] > 0), "Normals point toward lower density")
            empty, points = density_surface(field, [1, 2, 3], [.01, .02, .03], 110., root)
            self.assertEqual(empty["status"], "no_surface_at_threshold"); self.assertEqual(len(points), 0)

    def test_moved_model_bundle_uses_local_checkpoint_and_rejects_changed_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); model = root / "nerf-checkpoint.pt"; model.write_bytes(b"model bytes")
            report = {"units": "meters", "dataset_study": {"dataset_only": True, "operation": "nerf_surface", "result_bundle": True,
                "output": "/no-longer-present", "metrics": {"checkpoint_file": model.name, "checkpoint_sha256": digest(model)}}}
            path = root / "report.json"; path.write_text(json.dumps(report))
            self.assertEqual(saved_checkpoint(path)[0], model)
            model.write_bytes(b"changed bytes")
            with self.assertRaisesRegex(ValueError, "changed"): saved_checkpoint(path)

    def test_changing_threshold_reuses_verified_grid_without_the_model_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root / "source"; source.mkdir()
            model = source / "nerf-checkpoint.pt"; model.write_bytes(b"unchanged checkpoint")
            field = np.broadcast_to((100 - np.arange(9) * 10.)[None, None], (5, 7, 9))
            metrics, _ = density_surface(field, [1, 2, 3], [.01, .02, .03], 65., source)
            metrics.update(checkpoint_file=model.name, checkpoint_sha256=digest(model), surface_resolution=16,
                bounds={}, settings={}, source_provenance={}, density_policy="fixture density field")
            report = {"units":"meters","dataset_study":{"dataset_only":True,"operation":"nerf_surface","output":str(source),"metrics":metrics}}
            path = source / "report.json"; path.write_text(json.dumps(report))
            output = root / "next"; output.mkdir()
            options = {"source_report":str(path),"surface_resolution":16,"density_threshold_m_inv":55.,"nerf_directory":str(root / "absent-runtime")}
            changed, vertices, _ = extract_nerf_surface(options, output)
            self.assertTrue(changed["grid_reused"]); self.assertEqual(changed["network_queries"], 0)
            np.testing.assert_allclose(vertices[:, 2], 3.135, atol=1e-8)
            self.assertEqual(digest(output / model.name), digest(model))
            with (source / "density-grid.npz").open("ab") as stream: stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "grid changed"): extract_nerf_surface(options, output)

    def test_holdout_uses_moved_bound_surface_and_rejects_changed_inputs_or_mesh(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export, surface, output = (root / name for name in ("moved-inputs", "moved-surface", "evaluation"))
            for folder in (export, surface, output):
                folder.mkdir()
            shape = (20, 24)
            K = np.array([[80., 0., 12.], [0., 80., 10.], [0., 0., 1.]])
            views = [View(f"sensor/{i}", "sensor", i, np.zeros((*shape, 3), np.uint8), np.ones(shape, np.float32),
                          np.ones(shape, bool), K, np.eye(4), {}, None) for i in (0, 1)]
            export_neural(views, {}, export)
            manifest_path = export / "neural-manifest.json"
            manifest = json.loads(manifest_path.read_text())
            training = [{key: row[key] for key in ("source", "capture_id", "sha256")}
                        for row in manifest["frames"] if row["split"] == "train"]
            field = np.broadcast_to(np.array([0., 100., 200.])[None, None, :], (5, 7, 3))
            metrics, _ = density_surface(field, [-.3, -.3, .9], [.15, .1, .1], 100., surface)
            checkpoint = surface / "nerf-checkpoint.pt"
            checkpoint.write_bytes(b"fixture checkpoint identity")
            metrics.update(checkpoint_file=checkpoint.name, checkpoint_sha256=digest(checkpoint),
                           mesh_validation={"export_manifest": str(root / "old-location/neural-manifest.json"),
                                            "export_manifest_sha256": digest(manifest_path),
                                            "checkpoint_transforms_sha256": manifest["transforms_sha256"],
                                            "training_inputs": training})
            report = {"units": "meters", "dataset_study": {"dataset_only": True, "operation": "nerf_surface",
                "result_bundle": True, "output": "/old-location", "metrics": metrics}}
            report_path = surface / "report.json"
            report_path.write_text(json.dumps(report))
            options = {"source_report": str(report_path), "export_manifest": str(manifest_path)}
            evaluated, vertices, _ = nerf_surface_holdout(options, output)
            np.testing.assert_allclose(vertices[:, 2], 1.)
            self.assertEqual(evaluated["fit_capture_ids"], [1])
            self.assertEqual(evaluated["heldout_capture_ids"], [0])
            self.assertEqual(evaluated["evaluation"]["source_kind"], "nerf_isosurface")
            self.assertEqual(evaluated["evaluation"]["depth_rmse_m"], 0.)
            self.assertEqual(digest(output / evaluated["mesh"]["file"]), metrics["mesh_sha256"])

            with manifest_path.open("a") as stream:
                stream.write(" ")
            with self.assertRaisesRegex(ValueError, "matching manifest hash"):
                nerf_surface_holdout(options, output)
            manifest_path.write_text(manifest_path.read_text().removesuffix(" "))
            with (surface / metrics["mesh_file"]).open("a") as stream:
                stream.write(" ")
            with self.assertRaisesRegex(ValueError, "mesh changed"):
                nerf_surface_holdout(options, output)
            del metrics["mesh_validation"]
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Re-extract density"):
                nerf_surface_holdout(options, output)

    def test_constant_network_density_has_metric_units_without_ray_terminal_clipping(self):
        directory = Path.home() / ".local/share/perception-studio/datasets/industrial/nerf-pytorch-cpu"
        python = directory / "runtime/bin/python"
        if not (directory / "SOURCE.json").is_file(): self.skipTest("Optional CPU NeRF runtime is not installed")
        helper = Path(__file__).resolve().parents[1] / "tools/industrial/python"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); model = root / "checkpoint.pt"
            code = '''import sys,torch
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from nerf_worker import load_source
from nerf_assets import provenance
source=load_source(Path(sys.argv[2]))
_,channels=source.get_embedder(6,0); _,directions=source.get_embedder(4,0)
model=source.NeRF(D=4,W=64,input_ch=channels,input_ch_views=directions,output_ch=4,skips=[4],use_viewdirs=True)
with torch.no_grad():
 for parameter in model.parameters(): parameter.zero_()
 model.alpha_linear.bias.fill_(1.)
torch.save({'state_dict':model.state_dict(),'settings':{'layers':4,'width':64,'position_frequencies':6,'direction_frequencies':4,'density_activation':'softplus'},'bounds':{'scale_m':.1,'center_m':[1,2,3],'lower':[-1,-.5,-1],'upper':[1,.5,1]},'provenance':provenance()},sys.argv[3])
'''
            subprocess.run([python, "-I", "-c", code, helper, directory, model], check=True, capture_output=True, timeout=30)
            request = root / "request.json"
            request.write_text(json.dumps({"render_checkpoint":str(model),"checkpoint_sha256":digest(model),
                "surface_resolution":16,"density_threshold_m_inv":10.}))
            result = subprocess.run([python, helper / "nerf_surface_worker.py", directory, request, root], capture_output=True, text=True, timeout=40)
            self.assertEqual(result.returncode, 0, result.stderr + (root / "surface-result.json").read_text())
            grid = np.load(root / "density-grid.npz")
            np.testing.assert_allclose(grid["density_m_inv"], np.log(2) / .1, rtol=1e-6)
            np.testing.assert_allclose(grid["origin_m"], [.9, 1.95, 2.9])
            metrics = json.loads((root / "surface-result.json").read_text())
            self.assertEqual(metrics["optimizer_updates"], 0)
            self.assertEqual(metrics["status"], "no_surface_at_threshold")
            self.assertEqual(metrics["grid_shape"], [16, 9, 16])


if __name__ == "__main__": unittest.main()
