"""Verify held-out depth cannot change TSDF fitting or projected geometry."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from study_data import View
from study_neural import digest, export_neural
from study_surface_compare import compare_surface_depth
from study_tsdf_holdout import rasterize_mesh_depth, tsdf_holdout


def plane_view(capture, sensor):
    height, width = 30, 36
    rgb = np.zeros((height, width, 3), np.uint8)
    depth = np.ones((height, width), np.float32)
    pose = np.eye(4)
    pose[0, 3] = .01 if sensor == "second" else 0.
    K = np.array([[100., 0., 18.], [0., 100., 15.], [0., 0., 1.]])
    return View(f"{sensor}/{capture}", sensor, capture, rgb, depth, np.ones(depth.shape, bool), K, pose, {}, None)


def different_surface_exports(root, change=None):
    reports = []
    for index, label in enumerate(("baseline", "candidate")):
        export, output = root / (label + "-export"), root / label
        export.mkdir(); output.mkdir()
        fit_sensor = "second" if index else "first"
        fit = [plane_view(number, fit_sensor) for number in (1, 3)]
        held = [plane_view(number, "first") for number in (0, 2)]
        options = {}
        if index:
            for view in fit:
                view.depth[:] = 1.02
            for view in held:
                view.rgb[:] = 50
            if change:
                change(held[0])
            held.reverse()
            options.update(neural_evaluation_sensor="first", neural_fit_sensors=["second"])
        export_neural(held + fit, options, export)
        metrics, *_ = tsdf_holdout({"export_manifest": str(export / "neural-manifest.json"), "voxel_m": .01}, output)
        report = {"units": "meters", "dataset_study": {"operation": "tsdf_holdout", "dataset_only": True,
                  "output": str(output), "metrics": metrics}}
        path = output / "report.json"
        path.write_text(json.dumps(report))
        reports.append(path)
    return {"baseline_report": str(reports[0]), "candidate_report": str(reports[1])}


class DatasetTsdfHoldoutTests(unittest.TestCase):
    def test_mesh_comparison_scores_only_common_depth_and_reopens_moved_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export, baseline, original, output = (root / name for name in ("export", "baseline", "original", "comparison"))
            for folder in (export, baseline, original, output):
                folder.mkdir()
            export_neural([plane_view(number, "first") for number in (0, 1)], {}, export)
            manifest = export / "neural-manifest.json"
            metrics, *_ = tsdf_holdout({"export_manifest": str(manifest), "voxel_m": .01}, baseline)
            first = metrics["evaluation"]["views"][0]
            path = baseline / "report.json"
            report = {"units": "meters", "dataset_study": {"operation": "tsdf_holdout", "dataset_only": True,
                      "output": str(baseline), "metrics": metrics}}
            path.write_text(json.dumps(report))

            second = original / first["file"]
            second.parent.mkdir()
            prediction = np.load(baseline / first["file"], allow_pickle=False)
            prediction[:, ::2] = 0
            prediction[prediction > 0] += .02
            np.save(second, prediction)
            study = report["dataset_study"]
            study.update(operation="nerf_surface_holdout", output=str(original), result_bundle=True)
            metrics["density_threshold_m_inv"] = 50.
            first["depth_sha256"] = digest(second)
            (original / "report.json").write_text(json.dumps(report))
            moved = original.rename(root / "moved")

            options = {"baseline_report": str(path), "candidate_report": str(moved / "report.json")}
            result, *_ = compare_surface_depth(options, output)
            self.assertEqual(result["reference_match"], "same_export")
            row = result["views"][0]
            self.assertEqual(row["common_depth_pixels"], np.count_nonzero(prediction))
            self.assertLess(row["candidate_depth_coverage"], row["baseline_depth_coverage"])
            self.assertLess(row["baseline_common_rmse_m"], 1e-6)
            self.assertAlmostEqual(row["candidate_common_rmse_m"], .02, places=6)
            self.assertTrue(Path(result["preview_frames"][0]["depth_file"]).is_file())

            np.save(moved / first["file"], np.zeros_like(prediction))
            with self.assertRaisesRegex(ValueError, "depth file changed"):
                compare_surface_depth(options, output)

    def test_surfaces_use_identical_heldout_depth_across_training_exports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = different_surface_exports(root)
            candidate = root / "candidate-export"
            manifest = json.loads((candidate / "neural-manifest.json").read_text())
            self.assertNotEqual(manifest["frames"][0]["source"], "first/0")
            (candidate / manifest["frames"][0]["file_path"]).unlink()
            moved = candidate.rename(root / "moved-export")
            output = root / "comparison"; output.mkdir()
            result, *_ = compare_surface_depth({**options, "export_manifest": str(moved / "neural-manifest.json")}, output)
            self.assertEqual(result["reference_match"], "identical_heldout_views")
            self.assertEqual(len(result["heldout_reference_sha256"]), 64)
            self.assertEqual((result["baseline_fit"]["sensors"], result["candidate_fit"]["sensors"]), (["first"], ["second"]))
            self.assertNotEqual(result["baseline_fit"]["seed_pointcloud_sha256"], result["candidate_fit"]["seed_pointcloud_sha256"])
            self.assertEqual(result["measured"], 2)
            for row in result["views"]:
                self.assertGreater(row["common_depth_pixels"], 0)
                self.assertLess(row["baseline_common_rmse_m"], 1e-6)
                self.assertAlmostEqual(row["candidate_common_rmse_m"], .02, places=6)

    def test_cross_export_surfaces_reject_different_heldout_depth_mask_and_cameras(self):
        changes = {"depth": lambda view: view.depth.fill(1.1),
                   "mask": lambda view: view.mask.__setitem__((0, 0), False),
                   "camera": lambda view: view.K.__setitem__((0, 0), 101.)}
        for kind, change in changes.items():
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                options = different_surface_exports(root, change)
                with self.assertRaisesRegex(ValueError, "identical held-out depth, masks and camera calibration"):
                    compare_surface_depth(options, root)

    def test_projection_uses_reciprocal_depth_and_nearest_surface(self):
        vertices = np.array([[0., 0., 1.], [8., 0., 2.], [0., 16., 4.],
                             [0., 0., 3.], [12., 0., 3.], [0., 12., 3.]])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        depth = rasterize_mesh_depth(vertices, faces, np.eye(4), np.eye(3), (6, 6))
        self.assertAlmostEqual(depth[1, 1], 1 / (.5 / 1 + .25 / 2 + .25 / 4), places=6)
        self.assertEqual(depth[4, 0], 3.)
        self.assertEqual(depth[5, 5], 0.)

    def test_projection_clips_a_triangle_that_crosses_the_camera_plane(self):
        vertices = np.array([[-3., -3., 1.], [3., -3., 1.], [0., 1., -1.]])
        K = np.array([[1., 0., 3.], [0., 1., 5.], [0., 0., 1.]])
        depth = rasterize_mesh_depth(vertices, np.array([[0, 1, 2]]), np.eye(4), K, (8, 7))
        self.assertAlmostEqual(depth[1, 3], .5, places=6)
        self.assertEqual(depth[5, 3], 0.)

    def test_heldout_depth_changes_scores_but_not_fitted_mesh_or_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            export, first, second = (directory / name for name in ("export", "first", "second"))
            for folder in (export, first, second):
                folder.mkdir()
            views = [plane_view(capture, sensor) for capture in range(4) for sensor in ("first", "second")]
            export_neural(views, {}, export)
            path = export / "neural-manifest.json"
            options = {"export_manifest": str(path), "voxel_m": .01}
            original, *_ = tsdf_holdout(options, first)
            self.assertEqual(original["fit_capture_ids"], [1, 3])
            self.assertEqual(original["heldout_capture_ids"], [0, 2])
            self.assertEqual(original["fit_views"], 4)
            measurements = original["evaluation"]
            self.assertEqual(measurements["measured"], 4)
            self.assertGreater(measurements["depth_coverage"], .75)
            self.assertLess(measurements["depth_rmse_m"], 1e-6)

            manifest = json.loads(path.read_text())
            for frame in manifest["frames"]:
                if frame["split"] == "test":
                    depth_file = export / frame["depth_file_path"]
                    self.assertTrue(cv2.imwrite(str(depth_file), np.full((30, 36), 1040, np.uint16)))
                    frame["sha256"]["depth_file_path"] = digest(depth_file)
            path.write_text(json.dumps(manifest))
            changed, *_ = tsdf_holdout(options, second)
            for name in ("surface.ply", "surface-mesh.ply", "tsdf.npz"):
                self.assertEqual(digest(first / name), digest(second / name))
            predictions = sorted((first / "surface-depth").glob("*.npy"))
            self.assertEqual(len(predictions), 4)
            for prediction in predictions:
                self.assertEqual(digest(prediction), digest(second / "surface-depth" / prediction.name))
            self.assertAlmostEqual(changed["evaluation"]["depth_rmse_m"], .04, places=6)
            self.assertEqual(changed["evaluation"]["depth_inlier_ratio"], 0.)

            test_frame = next(frame for frame in manifest["frames"] if frame["split"] == "test")
            test_frame["capture_id"] = 1
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "capture-disjoint"):
                tsdf_holdout(options, second)
