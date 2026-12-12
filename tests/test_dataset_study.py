"""Verify dataset geometry, held-out scoring and neural export conventions."""

import json
import os
import subprocess
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from study_data import View, load_views, transform
from study_geometry import registration, tsdf, calibrate
from study_neural import export_neural, evaluate_render, preview_depth, preview_image
from study_progress import configure, checkpoint
from study_analysis import analyze, comparable
from study_point_render import splat, render_baseline


def view(number=0, sensor="a", shift=0.):
    rgb = np.zeros((32, 40, 3), np.uint8)
    rgb[..., 0] = np.arange(40)
    rgb[..., 1] = np.arange(32)[:, None] * 3
    pose = np.eye(4)
    pose[0, 3] = shift
    return View(f"{sensor}/{number}", sensor, number, rgb, np.ones((32, 40), np.float32),
                np.ones((32, 40), bool), np.array([[100., 0, 20], [0, 100, 16], [0, 0, 1.]]), pose, {}, None)


class DatasetStudyTests(unittest.TestCase):
    def _score_optional_depth(self, root, prediction, missing_reference=False):
        source = [view(0), view(1)]
        if missing_reference: source[0].depth[:] = 0
        export = root / "export"; export.mkdir()
        export_neural(source, {}, export)
        renders = root / "renders"; renders.mkdir()
        shutil.copyfile(export / "images/000000.png", renders / "000000.png")
        file = renders / "000000-depth.npy"
        if isinstance(prediction, bytes): file.write_bytes(prediction)
        elif isinstance(prediction, dict):
            with file.open("wb") as stream: np.savez(stream, **prediction)
        else: np.save(file, prediction)
        output = root / "scores"; output.mkdir()
        metrics, *_ = evaluate_render({"export_manifest":str(export / "neural-manifest.json"),"render_directory":str(renders)}, output)
        return metrics

    def test_empty_depth_keeps_valid_rgb_scores_and_reports_zero_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            prediction = np.zeros((32, 40), np.float32); prediction[0, :2] = [np.nan, np.inf]
            metrics = self._score_optional_depth(Path(temporary), prediction)
            row = metrics["views"][0]
            self.assertEqual((metrics["measured"],metrics["failed"],metrics["depth_provided"],metrics["depth_measured"]), (1,0,1,0))
            self.assertTrue(row["exact_rgb_match"]); self.assertEqual(row["depth_status"], "no_valid_overlap")
            self.assertEqual(row["depth_coverage"], 0); self.assertIsNone(row["depth_rmse_m"])
            self.assertEqual(metrics["status"], "incomplete")
            self.assertTrue(Path(metrics["preview_frames"][0]["depth_file"]).is_file())
            json.dumps(metrics,allow_nan=False)

    def test_invalid_optional_depth_files_keep_rgb_measurements(self):
        for prediction in (np.ones((2,2)),np.full((32,40),"depth"),b"truncated NPY",{"wrong_container":np.ones((32,40))}):
            with self.subTest(kind=type(prediction).__name__), tempfile.TemporaryDirectory() as temporary:
                metrics = self._score_optional_depth(Path(temporary), prediction)
                row = metrics["views"][0]
                self.assertEqual(row["status"], "measured"); self.assertEqual(row["depth_status"], "invalid")
                self.assertAlmostEqual(row["ssim"], 1.); self.assertEqual(metrics["depth_unavailable"], 1)
                self.assertIn("depth_sha256", row); self.assertNotIn("depth_file", metrics["preview_frames"][0])

    def test_missing_reference_depth_is_unavailable_instead_of_zero_error_or_failed_rgb(self):
        with tempfile.TemporaryDirectory() as temporary:
            metrics = self._score_optional_depth(Path(temporary), np.ones((32,40)), missing_reference=True)
            row = metrics["views"][0]
            self.assertEqual(row["status"], "measured"); self.assertEqual(row["depth_status"], "no_reference_depth")
            self.assertIsNone(row["depth_coverage"]); self.assertIsNone(row["depth_rmse_m"])
            self.assertEqual(row["reference_depth_pixels"],0)

    def test_depth_previews_share_reference_scale_and_mark_missing_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            measured = np.full((32, 40), 1.2)
            rendered = measured + .03; rendered[16, 20] = 0
            result = preview_depth(measured, rendered, np.ones(measured.shape, bool), "depth.png", output)
            np.testing.assert_allclose(result["depth_range_m"], [1.19, 1.21])
            self.assertEqual(result["depth_error_limit_m"], .05)
            saved = cv2.imread(result["depth_file"])
            self.assertTrue(np.any(np.all(saved == [255, 0, 255], axis=-1)))

    def test_preview_preserves_the_opencv_image_color_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = np.zeros((32, 40, 3)); source[..., 2] = 1.
            result = preview_image(source, source, np.ones((32, 40), bool), "red.png", Path(temporary))
            saved = cv2.imread(result["file"])
            np.testing.assert_array_equal(saved[40, 20], [0, 0, 255])
    def test_point_renderer_keeps_front_depth_and_rejects_occluded_colors(self):
        points = np.array([[0., 0, 1], [0, 0, 2.]])
        colors = np.array([[255., 0, 0], [0, 0, 255.]])
        K = np.array([[100., 0, 2], [0, 100, 2], [0, 0, 1.]])
        rgb, depth = splat(points, colors, np.eye(4), K, 5, 5, 1)
        np.testing.assert_array_equal(rgb[2, 2], [255, 0, 0])
        self.assertEqual(depth[2, 2], 1.)

    def test_rendered_baseline_uses_training_depth_instead_of_held_out_depth(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); export = root / "export"; export.mkdir()
            sources = [view(0), view(1)]
            sources[0].depth[:] = 2.
            export_neural(sources, {}, export)
            output = root / "renders"; output.mkdir()
            metrics, *_ = render_baseline({"export_manifest": str(export / "neural-manifest.json")}, output)
            row = metrics["evaluation"]["views"][0]
            self.assertEqual(row["status"], "measured")
            self.assertAlmostEqual(row["depth_rmse_m"], 1., places=6)
            self.assertGreater(row["depth_coverage"], .9)
            self.assertIn("no learned", metrics["model_type"])

    def test_failure_analysis_keeps_failed_cases_and_rejects_changed_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = {"files": {key: {"sha256": key + "-fixed"} for key in ("color", "depth", "model")},
                      "camera_matrix": [[100, 0, 20], [0, 100, 16], [0, 0, 1]],
                      "depth_scale_m": .001, "model_scale_m": .001, "mask_shape": [32, 40]}
            cases = []
            for index, (passed, iou) in enumerate(((True, .8), (False, .2), (False, .9))):
                cases.append({"name": "set", "scene": "000001", "sensor": "a", "image": index,
                    "instance": 0, "object_id": 1, "inputs": inputs, "mask_iou": iou,
                    "foundationpose": {"within_20mm_15deg": passed, "position_mm": 1. if passed else 50., "rotation_deg": 2.}})
            cases.append({"name": "set", "scene": "000001", "sensor": "a", "image": 3,
                          "instance": 0, "object_id": 1, "error": "No mask at target pixel"})
            current = root / "current.json"; current.write_text(json.dumps({"cases": cases, "summary": {}}))
            reference = json.loads(current.read_text())
            reference["cases"][1]["inputs"]["files"]["model"]["sha256"] = "changed-model"
            prior = root / "reference.json"; prior.write_text(json.dumps(reference))
            metrics, *_ = analyze({"benchmark_summary": str(current), "reference_summary": str(prior)}, root)
            self.assertEqual(metrics["total"], 4)
            self.assertEqual(metrics["buckets"], {"passed": 1, "segmentation_failure": 1,
                                                 "pose_failure": 1, "missing_mask_or_inference": 1})
            self.assertEqual(metrics["comparable_cases"], 2)
            self.assertEqual(metrics["cases"][1]["comparison"], "different_inputs")
            self.assertNotIn("position_change_mm", metrics["cases"][1])

    def test_comparison_requires_camera_provenance(self):
        source = {"inputs": {"files": {key: {"sha256": key} for key in ("color", "depth", "model")}}}
        self.assertEqual(comparable(source, source), "unverified_inputs")

    def test_analysis_rejects_a_saved_report_from_a_different_case(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            row = {"name": "set", "scene": "000001", "sensor": "a", "image": 3, "instance": 0,
                   "object_id": 1, "report": "case.json", "foundationpose": {"within_20mm_15deg": True}}
            (root / "case.json").write_text(json.dumps({"dataset": {**row, "image": 4}}))
            (root / "summary.json").write_text(json.dumps({"cases": [row], "summary": {}}))
            metrics, *_ = analyze({"benchmark_summary": str(root / "summary.json")}, root)
            self.assertEqual(metrics["buckets"], {"inconsistent_report": 1})
            self.assertEqual(metrics["cases"][0]["report"], "")

    def test_cancellation_is_cooperative_and_leaves_sources_untouched(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.json"; source.write_text("fixed")
            (root / "cancel.request").write_text("cancel")
            configure(root)
            try:
                with self.assertRaisesRegex(InterruptedError, "cancelled"):
                    checkpoint("Processing")
                self.assertEqual(source.read_text(), "fixed")
            finally:
                configure(None)

    def test_tsdf_keeps_metric_surface_and_unknown_volume(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            metrics, surface, observed = tsdf([view(), view(1)], {"voxel_m": .01, "min_observations": 2}, output)
            self.assertEqual(metrics["status"], "ready")
            self.assertTrue(np.all(np.abs(surface[:, 2] - 1.) < 1e-6))
            volume = np.load(output / "tsdf.npz")
            self.assertTrue((volume["weight"] == 0).any())
            self.assertTrue((volume["weight"] == 2).any())
            self.assertTrue(np.allclose(observed[:, 2], 1.))

    def test_tsdf_rejects_unbounded_dense_grid(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "increase voxel size"):
                tsdf([view(), view(1, shift=30.)], {"voxel_m": .0005}, Path(temporary))

    def test_neural_export_separates_capture_ids_and_training_geometry(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            views = [view(number, sensor, shift=.02 if sensor == "b" else 0.)
                     for number in (0, 1) for sensor in ("a", "b")]
            for item in views: item.K[:2, 2] -= 2
            # A held-out surface at z=2 must not initialize the training point cloud.
            for item in views:
                if item.number == 0: item.depth[:] = 2.
            metrics, points, _ = export_neural(views, {}, output)
            self.assertEqual((metrics["train_views"], metrics["evaluation_views"]), (2, 2))
            self.assertTrue(np.allclose(points[:, 2], 1.))
            self.assertIn("property float nx", (output / "sparse/0/points3D.ply").read_text())
            manifest = json.loads((output / "neural-manifest.json").read_text())
            for frame, source in zip(manifest["frames"], views):
                H = np.asarray(frame["source_to_colmap_homography"])
                camera = np.asarray(frame["colmap_camera_matrix"])
                pixel = H @ [7, 9, 1]
                np.testing.assert_allclose(np.linalg.inv(camera) @ pixel, np.linalg.inv(source.K) @ [7, 9, 1])
            groups = [{row["capture_id"] for row in manifest["frames"] if row["split"] == split}
                      for split in ("train", "test")]
            self.assertFalse(groups[0] & groups[1])
            transforms = json.loads((output / "transforms.json").read_text())
            for frame, source in zip(transforms["frames"], views):
                opengl = np.asarray(frame["transform_matrix"])
                np.testing.assert_allclose(opengl @ np.diag([1, -1, -1, 1]), source.world_camera)
                ns_ray = np.array([(7.5 - frame["cx"]) / frame["fl_x"],
                                   -(9.5 - frame["cy"]) / frame["fl_y"], -1.])
                cv_ray = np.linalg.inv(source.K) @ [7, 9, 1]
                np.testing.assert_allclose(opengl[:3, :3] @ ns_ray, source.world_camera[:3, :3] @ cv_ray)
            text = (output / "sparse/0/images.txt").read_text()
            self.assertIn("000002.png", text)
            self.assertNotIn("000000.png", text)

    def test_render_scoring_counts_missing_views_and_validates_metric_depth(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export = root / "export"; export.mkdir()
            export_neural([view(0, "a"), view(0, "b"), view(1, "a"), view(1, "b")], {}, export)
            renders = root / "renders"; renders.mkdir()
            shutil.copyfile(export / "images/000000.png", renders / "000000.png")
            np.save(renders / "000000-depth.npy", np.full((32, 40), 1.02, np.float32))
            options = {"export_manifest": str(export / "neural-manifest.json"), "render_directory": str(renders)}
            metrics, *_ = evaluate_render(options, root)
            self.assertEqual((metrics["total"], metrics["measured"], metrics["failed"]), (2, 1, 1))
            row = metrics["views"][0]
            self.assertTrue(row["exact_rgb_match"])
            self.assertAlmostEqual(row["ssim"], 1.)
            self.assertAlmostEqual(row["depth_rmse_m"], .02, places=6)
            with self.assertRaisesRegex(ValueError, "separate render"):
                evaluate_render({**options, "render_directory": str(export / "images")}, root)
            # Detect reference edits rather than silently scoring a different input.
            cv2.imwrite(str(export / "images/000000.png"), np.zeros((32, 40, 3), np.uint8))
            changed, *_ = evaluate_render(options, root)
            self.assertEqual(changed["measured"], 0)
            self.assertIn("input changed", changed["views"][0]["reason"])

    def test_export_matches_original_3dgs_raster_and_colmap_text_projection(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            views = [view(0), view(1)]
            for index, source in enumerate(views):
                if index:
                    source.rgb = source.rgb[:-1, :-1]
                    source.depth = source.depth[:-1, :-1]
                    source.mask = source.mask[:-1, :-1]
                source.K[0, 2], source.K[1, 2] = 14.25, 16.75
            export_neural(views, {}, output)
            manifest = json.loads((output / "neural-manifest.json").read_text())
            self.assertEqual(manifest["colmap_raster_pixel_convention"], "integer_pixel_centers")
            cameras = {}
            for file in ("sparse/0/cameras.txt", "heldout-cameras.txt"):
                for line in (output / file).read_text().splitlines():
                    index, model, width, height, fx, fy, cx, cy = line.split()
                    self.assertEqual(model, "PINHOLE")
                    cameras[int(index)] = (np.array([int(width), int(height)]),
                                           np.array([float(fx), float(fy)]), np.array([float(cx), float(cy)]))
            rays = np.array([[0., 0., 1.], [.1, -.08, 1.], [-.06, .11, 1.]])
            for index, (source, frame) in enumerate(zip(views, manifest["frames"]), 1):
                dimensions, focal, principal = cameras[index]
                # The pinned 3DGS loader uses focal2fov. The rasterizer maps NDC to array indexes.
                half_fov = np.arctan(dimensions / (2 * focal))
                ndc = rays[:, :2] / np.tan(half_fov)
                original_pixels = ((ndc + 1) * dimensions - 1) / 2
                source_pixels = rays @ source.K.T
                homography = np.asarray(frame["source_to_colmap_homography"])
                raster_camera = np.asarray(frame["colmap_camera_matrix"])
                np.testing.assert_allclose((source_pixels @ homography.T)[:, :2], original_pixels, atol=1e-12)
                np.testing.assert_allclose((rays @ raster_camera.T)[:, :2], original_pixels, atol=1e-12)
                np.testing.assert_allclose(rays[:, :2] * focal + principal, original_pixels + .5, atol=1e-12)

    def test_centered_colmap_render_uses_its_rectified_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); export = root / "export"; export.mkdir()
            views = [view(0), view(1)]
            for item in views: item.K[:2, 2] -= 1.25
            export_neural(views, {}, export)
            renders = root / "renders"; renders.mkdir()
            shutil.copyfile(export / "gs_images/000000.png", renders / "000000.png")
            metrics, *_ = evaluate_render({"export_manifest": str(export / "neural-manifest.json"),
                "render_directory": str(renders), "render_grid": "centered_colmap"}, root)
            row = metrics["views"][0]
            self.assertTrue(row["exact_rgb_match"])
            self.assertAlmostEqual(row["ssim"], 1.)
            self.assertEqual(metrics["render_grid"], "centered_colmap")

    def test_native_job_and_saved_report_reopen(self):
        executable = Path(__file__).resolve().parents[1] / "build/perception_studio"
        if not executable.exists():
            self.skipTest("native application is not built")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); scene = root / "bop/val/000001"; scene.mkdir(parents=True)
            for stream in ("rgb", "depth"): (scene / stream).mkdir()
            source = view()
            cameras = {}
            for number in (0, 1):
                cv2.imwrite(str(scene / f"rgb/{number:06}.png"), source.rgb)
                cv2.imwrite(str(scene / f"depth/{number:06}.png"), np.full((32, 40), 1000, np.uint16))
                cameras[str(number)] = {"cam_K": source.K.ravel().tolist(), "depth_scale": 1.,
                    "R_w2c": np.eye(3).ravel().tolist(), "t_w2c": [-number * 2., 0., 0.]}
            (scene / "scene_camera.json").write_text(json.dumps(cameras))
            job = root / "job.json"
            job.write_text(json.dumps({"schema_version": 1, "units": "meters", "dataset_study": {
                "operation": "tsdf", "root": str(root / "bop"), "scene": "val/000001", "image": 0, "voxel_m": .01}}))
            environment = {**os.environ, "PERCEPTION_STUDY_CACHE": str(root / "runs")}
            completed = subprocess.run([executable, "--industrial-job", job], env=environment,
                capture_output=True, text=True, timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            self.assertTrue(report["dataset_study"]["dataset_only"])
            self.assertEqual(report["dataset_study"]["metrics"]["status"], "ready")
            saved = Path(report["dataset_study"]["output"]) / "report.json"
            replay = json.loads(subprocess.check_output([executable, "--industrial-job", saved], env=environment, text=True))
            self.assertEqual(replay, report)

    def test_global_registration_anchors_first_camera_and_reduces_error(self):
        random = np.random.default_rng(7)
        directions = random.normal(size=(1600, 3)); directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        points = directions * [.08, .05, .03] + [0, 0, .7]
        second = points + [.0012, -.0007, .0008]

        class Points:
            def __init__(self, label, rows):
                self.label, self.rows, self.world_camera = label, rows, np.eye(4)
            def points(self): return self.rows, np.zeros_like(self.rows, dtype=np.uint8)

        with tempfile.TemporaryDirectory() as temporary:
            metrics, *_ = registration([Points("anchor", points), Points("shifted", second)],
                                       {"voxel_m": .001, "iterations": 3}, Path(temporary))
            self.assertEqual(metrics["status"], "ready")
            self.assertLess(metrics["after_rmse_m"], metrics["before_rmse_m"] * .4)
            np.testing.assert_allclose(metrics["camera_poses"][0]["T_world_camera_optimized"], np.eye(4))
        with tempfile.TemporaryDirectory() as temporary:
            metrics, *_ = registration([Points("anchor", points), Points("shifted", second)],
                {"voxel_m": .001, "iterations": 2, "max_camera_shift_m": .0001}, Path(temporary))
            self.assertEqual(metrics["status"], "rejected_large_correction")
            np.testing.assert_allclose(metrics["camera_poses"][1]["T_world_camera_optimized"], np.eye(4))

    def test_sensor_calibration_does_not_fit_held_out_or_reference_poses(self):
        random = np.random.default_rng(9)
        source, target = view(), view(sensor="b")
        source.rgb = np.zeros((400, 500, 3), np.uint8)
        source.depth = np.zeros((400, 500), np.float32)
        source.mask = np.ones((400, 500), bool)
        target.rgb, target.depth, target.mask = source.rgb.copy(), source.depth.copy(), source.mask.copy()
        source.K = target.K = np.array([[300., 0, 250], [0, 300, 200], [0, 0, 1.]])
        xyz = random.uniform([-.25, -.2, .6], [.25, .2, 1.2], (80, 3))
        expected = np.eye(4)
        expected[:3, :3] = Rotation.from_rotvec([.01, -.02, .01]).as_matrix()
        expected[:3, 3] = [.03, -.01, .02]
        first = xyz @ source.K.T; first = first[:, :2] / first[:, 2, None]
        other = transform(xyz, expected) @ target.K.T; other = other[:, :2] / other[:, 2, None]
        for (u, v), z in zip(first, xyz[:, 2]): source.depth[int(round(v)), int(round(u))] = z
        for (u, v), z in zip(other, transform(xyz, expected)[:, 2]): target.depth[int(round(v)), int(round(u))] = z
        descriptors = np.eye(len(xyz), dtype=np.float32)

        class Features:
            def __init__(self): self.count = 0
            def detectAndCompute(self, *_):
                pixels = first if self.count == 0 else other
                self.count += 1
                return [cv2.KeyPoint(float(x), float(y), 4) for x, y in pixels], descriptors.copy()

        # Deliberately wrong dataset reference: it must change the score, not the fit.
        target.world_camera[0, 3] = 1.
        with tempfile.TemporaryDirectory() as temporary, patch("study_geometry.cv2.SIFT_create", return_value=Features()):
            metrics, *_ = calibrate([source, target], {}, Path(temporary))
            row = metrics["pairs"][0]
            self.assertEqual(row["status"], "accepted")
            np.testing.assert_allclose(row["T_target_source"], expected, atol=1e-5)
            self.assertGreater(row["held_out"], 0)
            self.assertGreater(row["reference_position_error_m"], .9)
            self.assertGreater(row["held_out_target_depth_matches"], 0)
            self.assertLess(row["held_out_3d_median_m"], 1e-5)
            self.assertTrue(Path(metrics["preview_frames"][0]["file"]).is_file())
        # Held-out target depth may reject a result, but it must never change its fit.
        for index, ((u, v), z) in enumerate(zip(other, transform(xyz, expected)[:, 2])):
            if index % 5 == 0: target.depth[int(round(v)), int(round(u))] = z + .2
        with tempfile.TemporaryDirectory() as temporary, patch("study_geometry.cv2.SIFT_create", return_value=Features()):
            rejected, *_ = calibrate([source, target], {}, Path(temporary))
            row = rejected["pairs"][0]
            self.assertEqual(row["status"], "outside_depth_limits")
            np.testing.assert_allclose(row["T_target_source"], expected, atol=1e-5)

    def test_sensor_calibration_preserves_capture_split_without_heldout_matches(self):
        random = np.random.default_rng(19)
        expected = np.eye(4)
        expected[:3, :3] = Rotation.from_rotvec([.01, -.02, .01]).as_matrix()
        expected[:3, 3] = [.03, -.01, .02]
        views, correspondences = [], {}
        for number in (20, 10, 30, 40):
            source, target = view(number), view(number, "b")
            for image in (source, target):
                image.rgb = np.zeros((300, 400, 3), np.uint8)
                image.depth = np.zeros((300, 400), np.float32)
                image.mask = np.ones((300, 400), bool)
                image.K = np.array([[250., 0, 200], [0, 230, 150], [0, 0, 1.]])
            if number == 20:
                target.K[0, 0] = 120.
                target.world_camera[0, 3] = 1.
            xyz = random.uniform([-.25, -.2, .6], [.25, .2, 1.2], (80, 3))
            transformed = transform(xyz, expected)
            keypoints = []
            for image, points in ((source, xyz), (target, transformed)):
                projected = points @ image.K.T
                keypoints.append(projected[:, :2] / projected[:, 2, None])
            first, second = [np.unique(np.rint(pixels).astype(int), axis=0, return_index=True)[1]
                             for pixels in keypoints]
            unique = np.intersect1d(first, second)
            for image, points, pixels in zip((source, target), (xyz, transformed), keypoints):
                for (x, y), depth in zip(np.rint(pixels[unique]).astype(int), points[unique, 2]):
                    image.depth[y, x] = depth
            correspondences[number] = list(zip(unique, keypoints[0][unique], keypoints[1][unique]))
            views.extend((source, target))

        missing = set()
        requests = []

        class Features:
            method = "sift"
            provenance = {"method": method}

            def __init__(self, pairs, *_):
                requests.append([source.number for source, target in pairs])

            def pair(self, source, target):
                if source.number in missing:
                    return []
                return correspondences[source.number]

        def run(selected_views, options):
            with tempfile.TemporaryDirectory() as temporary, patch("study_features.FeaturePairs", Features):
                result, *_ = calibrate(selected_views, options, Path(temporary))
            json.dumps(result, allow_nan=False)
            return result["pairs"][0]

        complete = run(views, {"calibration_fit_capture_ids": [10], "calibration_holdout_capture_ids": [20, 30]})
        self.assertEqual(requests[-1], [10, 20, 30])
        self.assertEqual((complete["status"], complete["split_status"]), ("accepted", "complete"))
        self.assertTrue(complete["eligible_for_acceptance"])
        self.assertEqual(complete["shared_capture_ids"], [10, 20, 30, 40])
        np.testing.assert_allclose(complete["T_target_source"], expected, atol=1e-5)

        missing.add(20)
        automatic = run(views[:4], {})
        self.assertEqual((automatic["split_mode"], automatic["split_status"]),
                         ("capture_disjoint", "insufficient_heldout_capture_matches"))
        self.assertEqual(automatic["fit_capture_ids"], [10])
        self.assertEqual(automatic["held_out_capture_ids"], [20])
        self.assertEqual(automatic["held_out"], 0)
        self.assertNotIn("held_out_reprojection_median_px", automatic)
        self.assertFalse(automatic["eligible_for_acceptance"])
        np.testing.assert_array_equal(automatic["T_target_source"], complete["T_target_source"])

        explicit = run(views, {"calibration_fit_capture_ids": [10], "calibration_holdout_capture_ids": [20, 30]})
        self.assertEqual((explicit["status"], explicit["split_status"]), ("failed", "insufficient_heldout_capture_matches"))
        self.assertFalse(explicit["eligible_for_acceptance"])
        self.assertGreater(explicit["held_out"], 4)
        np.testing.assert_array_equal(explicit["T_target_source"], complete["T_target_source"])
        captures = {row["capture_id"]: row for row in explicit["capture_checks"]}
        self.assertEqual((captures[20]["available"], captures[20]["feature_matches"], captures[20]["held_out_matches"]),
                         (True, 0, 0))
        self.assertLess(captures[30]["held_out_3d_median_m"], 1e-5)
        self.assertEqual(captures[40]["status"], "not_selected")

        absent = run(views[2:], {"calibration_fit_capture_ids": [10], "calibration_holdout_capture_ids": [20, 30]})
        self.assertEqual(absent["split_status"], "insufficient_heldout_capture_matches")
        absent_capture = next(row for row in absent["capture_checks"] if row["capture_id"] == 20)
        self.assertEqual((absent_capture["status"], absent_capture["available"], absent_capture["held_out_matches"]),
                         ("missing_capture", False, 0))

    def test_sensor_calibration_rejects_invalid_capture_selection(self):
        invalid = (
            ({"calibration_fit_capture_ids": [1]}, "calibration_holdout_capture_ids"),
            ({"calibration_holdout_capture_ids": [1]}, "calibration_fit_capture_ids"),
            ({"calibration_fit_capture_ids": [True], "calibration_holdout_capture_ids": [2]}, "integer capture IDs"),
            ({"calibration_fit_capture_ids": [2, 2], "calibration_holdout_capture_ids": [1]}, "unique"),
            ({"calibration_fit_capture_ids": [1], "calibration_holdout_capture_ids": []}, "nonempty"),
            ({"calibration_fit_capture_ids": [1], "calibration_holdout_capture_ids": [1]}, "disjoint"),
        )
        for options, message in invalid:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                calibrate([view(), view(sensor="b")], options, Path("."))

    def test_dataset_extrinsics_are_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); scene = root / "val/000001"; scene.mkdir(parents=True)
            for stream in ("rgb", "depth"): (scene / stream).mkdir()
            source = view()
            cv2.imwrite(str(scene / "rgb/000000.png"), source.rgb)
            cv2.imwrite(str(scene / "depth/000000.png"), np.ones((32, 40), np.uint16))
            (scene / "scene_camera.json").write_text(json.dumps({"0": {"cam_K": source.K.ravel().tolist(), "depth_scale": 1.}}))
            with self.assertRaisesRegex(ValueError, "world-to-camera extrinsics"):
                load_views({"root": str(root), "scene": "val/000001", "image": 0})

    def test_sensor_without_a_shared_capture_is_a_pair_failure(self):
        source, target = view(), view(sensor="b")
        target.number = source.number + 1
        with tempfile.TemporaryDirectory() as temporary:
            metrics, *_ = calibrate([source, target], {}, Path(temporary))
            self.assertEqual(metrics["status"], "no_accepted_pairs")
            self.assertIn("No shared capture", metrics["pairs"][0]["reason"])

    def test_selected_sensor_keeps_capture_views_without_mixing_other_streams(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); scene = root / "val/000001"; scene.mkdir(parents=True)
            source = view()
            camera = {"cam_K": source.K.ravel().tolist(), "depth_scale": 1.,
                      "R_w2c": np.eye(3).ravel().tolist(), "t_w2c": [0, 0, 0]}
            for sensor in ("a", "b"):
                for stream in ("rgb", "depth"): (scene / f"{stream}_{sensor}").mkdir()
                for number in (0, 1):
                    cv2.imwrite(str(scene / f"rgb_{sensor}/{number:06}.png"), source.rgb)
                    cv2.imwrite(str(scene / f"depth_{sensor}/{number:06}.png"), np.full((32, 40), 1000, np.uint16))
                (scene / f"scene_camera_{sensor}.json").write_text(json.dumps({"0": camera, "1": camera}))
            options = {"root": str(root), "scene": "val/000001", "image": 0, "sensor": "a", "max_frames": 4}
            all_views, _ = load_views(options)
            selected, provenance = load_views({**options, "selected_sensor_only": True})
            self.assertEqual(len(all_views), 4)
            self.assertEqual({item.sensor for item in selected}, {"a"})
            self.assertEqual({item.number for item in selected}, {0, 1})
            self.assertEqual(provenance["sensor_policy"], "selected sensor only")


if __name__ == "__main__":
    unittest.main()
