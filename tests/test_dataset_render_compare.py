"""Check paired render provenance and comparisons on identical depth pixels."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from study_data import View
from study_neural import digest, export_neural, evaluate_render
from study_render_compare import common_depth, compare_renders


def prepared(root, missing=False):
    export = root / "export"; export.mkdir()
    K = np.array([[100., 0, 20], [0, 100, 16], [0, 0, 1.]])
    views = [View(str(number), "a", number, np.full((32, 40, 3), 100, np.uint8), np.ones((32, 40), np.float32),
                  np.ones((32, 40), bool), K, np.eye(4), {}, None) for number in (0, 1)]
    export_neural(views, {}, export)
    reports = []
    for index, label in enumerate(("baseline", "candidate")):
        folder = root / label; folder.mkdir()
        if not missing or not index:
            shutil.copyfile(export / "images/000000.png", folder / "000000.png")
            depth = np.full((32, 40), 1.03 if index == 0 else 1.02, np.float32)
            if not index: depth[:, :20] = 0
            np.save(folder / "000000-depth.npy", depth)
        evaluation, *_ = evaluate_render({"export_manifest": str(export / "neural-manifest.json"), "render_directory": str(folder)}, folder)
        report = {"schema_version": 1, "units": "meters", "dataset_study": {"dataset_only": True,
            "operation": "evaluate_render", "output": str(folder), "metrics": evaluation}}
        path = folder / "report.json"; path.write_text(json.dumps(report)); reports.append(path)
    return reports


def replace_depth(report, prediction):
    np.save(report.parent / "000000-depth.npy", prediction)
    data = json.loads(report.read_text())
    metrics = data["dataset_study"]["metrics"]
    metrics, *_ = evaluate_render({"export_manifest":metrics["export_manifest"], "render_directory":str(report.parent)}, report.parent)
    data["dataset_study"]["metrics"] = metrics
    report.write_text(json.dumps(data))


def different_exports(root, grid="dataset", reference_change=None, missing_candidate=False):
    def view(number, sensor, brightness, shift):
        K = np.array([[100., 0, 20], [0, 100, 16], [0, 0, 1.]])
        pose = np.eye(4); pose[0, 3] = shift
        return View(f"recording/{sensor}/{number}", sensor, number, np.full((32, 40, 3), brightness, np.uint8),
                    np.ones((32, 40), np.float32), np.ones((32, 40), bool), K, pose, {}, None)

    reports = []
    for index, label in enumerate(("baseline", "candidate")):
        export = root / (label + "-export"); export.mkdir()
        folder = root / label; folder.mkdir()
        test = view(0, "photoneo", 100, 0.)
        train = view(3 if index else 1, "realsense" if index else "photoneo", 180, .1 + .1 * index)
        train.depth[:] = .8
        if index and reference_change:
            reference_change(test)
        options = {"neural_evaluation_sensor": "photoneo", "neural_fit_sensors": ["realsense"]} if index else {}
        export_neural([train, test] if index else [test, train], options, export)
        filename = f"{index:06}.png"
        if not (index and missing_candidate):
            shutil.copyfile(export / ("gs_images" if grid == "centered_colmap" else "images") / filename, folder / filename)
            np.save(folder / f"{index:06}-depth.npy", np.full((32, 40), 1.02 if index else 1.03))
        evaluated, *_ = evaluate_render({"export_manifest": str(export / "neural-manifest.json"),
            "render_directory": str(folder), "render_grid": grid}, folder)
        report = {"schema_version": 1, "units": "meters", "dataset_study": {"dataset_only": True,
                   "operation": "evaluate_render", "output": str(folder), "metrics": evaluated}}
        path = folder / "report.json"; path.write_text(json.dumps(report)); reports.append(path)
    return {"baseline_report": str(reports[0]), "candidate_report": str(reports[1])}


class RenderComparisonTests(unittest.TestCase):
    def test_common_depth_uses_intersection_and_does_not_reward_missing_pixels(self):
        reference = np.ones((2, 2))
        baseline = np.array([[1.01, 0], [1.03, 0]])
        candidate = np.array([[0, 1.01], [1.02, 1.01]])
        result = common_depth(reference, baseline, candidate, np.ones((2, 2), bool))
        self.assertEqual(result["common_depth_pixels"], 1)
        self.assertEqual(result["baseline_depth_coverage"], .5)
        self.assertEqual(result["candidate_depth_coverage"], .75)
        self.assertAlmostEqual(result["baseline_common_rmse_m"], .03)
        self.assertAlmostEqual(result["candidate_common_rmse_m"], .02)
        result = common_depth(reference, baseline, np.where(baseline == 0, 1, 0), np.ones((2, 2), bool))
        self.assertEqual(result["common_depth_pixels"], 0)
        self.assertIsNone(result["baseline_common_rmse_m"])
        result = common_depth(np.zeros((2,2)), baseline, candidate, np.ones((2,2),bool))
        self.assertIsNone(result["baseline_depth_coverage"])

    def test_empty_depth_keeps_rgb_comparison_and_reports_no_common_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); baseline, candidate = prepared(root)
            replace_depth(candidate, np.zeros((32,40)))
            output = root / "comparison"; output.mkdir()
            metrics, *_ = compare_renders({"baseline_report":str(baseline),"candidate_report":str(candidate)},output)
            row = metrics["views"][0]
            self.assertEqual((metrics["measured"],metrics["depth_compared"],metrics["depth_requested"]),(1,0,1))
            self.assertEqual(row["status"],"measured"); self.assertEqual(row["depth_pair_status"],"no_common_depth")
            self.assertEqual(row["candidate_depth_coverage"],0); self.assertEqual(row["common_depth_pixels"],0)
            self.assertIsNone(row["candidate_common_rmse_m"])
            self.assertTrue(Path(metrics["preview_frames"][0]["depth_file"]).is_file())

    def test_invalid_depth_does_not_remove_available_rgb_from_paired_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); baseline, candidate = prepared(root)
            replace_depth(candidate, np.ones((2,2)))
            output = root / "comparison"; output.mkdir()
            metrics, *_ = compare_renders({"baseline_report":str(baseline),"candidate_report":str(candidate)},output)
            self.assertEqual(metrics["measured"],1); self.assertEqual(metrics["status"],"incomplete")
            self.assertEqual(metrics["views"][0]["candidate_depth_status"],"invalid")
            self.assertNotIn("depth_file",metrics["preview_frames"][0])

    def test_legacy_failed_depth_row_still_verifies_its_saved_rgb_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); baseline, candidate = prepared(root)
            data = json.loads(candidate.read_text()); row = data["dataset_study"]["metrics"]["views"][0]
            row.update(status="failed",reason="Legacy depth failure"); row.pop("depth_sha256")
            candidate.write_text(json.dumps(data))
            output = root / "comparison"; output.mkdir()
            metrics, *_ = compare_renders({"baseline_report":str(baseline),"candidate_report":str(candidate)},output)
            self.assertFalse(metrics["candidate_depth_original_hashes"]); self.assertEqual(metrics["measured"],1)
            cv2.imwrite(str(candidate.parent / "000000.png"),np.zeros((32,40,3),np.uint8))
            with self.assertRaisesRegex(ValueError,"RGB render changed"):
                compare_renders({"baseline_report":str(baseline),"candidate_report":str(candidate)},output)

    def test_saved_comparison_has_paired_previews_and_rejects_modified_renders(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); baseline, candidate = prepared(root)
            output = root / "comparison"; output.mkdir()
            metrics, *_ = compare_renders({"baseline_report": str(baseline), "candidate_report": str(candidate)}, output)
            self.assertEqual((metrics["total"], metrics["measured"]), (1, 1))
            row = metrics["views"][0]
            self.assertEqual(row["common_depth_pixels"], 640)
            self.assertAlmostEqual(row["baseline_common_rmse_m"], .03, places=6)
            self.assertAlmostEqual(row["candidate_common_rmse_m"], .02, places=6)
            self.assertTrue(Path(metrics["preview_frames"][0]["depth_file"]).is_file())
            self.assertTrue(metrics["candidate_depth_original_hashes"])
            np.save(candidate.parent / "000000-depth.npy", np.ones((32, 40), np.float32))
            with self.assertRaisesRegex(ValueError, "depth render changed"):
                compare_renders({"baseline_report": str(baseline), "candidate_report": str(candidate)}, root)

    def test_unavailable_candidate_stays_in_the_denominator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); baseline, candidate = prepared(root, missing=True)
            output = root / "comparison"; output.mkdir()
            metrics, *_ = compare_renders({"baseline_report": str(baseline), "candidate_report": str(candidate)}, output)
            self.assertEqual((metrics["total"], metrics["measured"]), (1, 0))
            self.assertEqual(metrics["views"][0]["status"], "unavailable")

    def test_different_render_pixel_grids_are_not_compared(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); baseline, candidate = prepared(root)
            data = json.loads(candidate.read_text())
            data["dataset_study"]["metrics"]["render_grid"] = "centered_colmap"
            candidate.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "same pixel grid"):
                compare_renders({"baseline_report": str(baseline), "candidate_report": str(candidate)}, root)

    def test_different_training_exports_compare_identical_references_with_different_filenames(self):
        for grid in ("dataset", "centered_colmap"):
            with self.subTest(grid=grid), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                options = different_exports(root, grid)
                output = root / "comparison"; output.mkdir()
                metrics, *_ = compare_renders(options, output)
                self.assertEqual(metrics["reference_match"], "identical_heldout_views")
                self.assertEqual(len(metrics["heldout_reference_sha256"]), 64)
                self.assertNotEqual(metrics["baseline_export_manifest_sha256"], metrics["candidate_export_manifest_sha256"])
                self.assertEqual((metrics["baseline_fit"]["sensors"], metrics["candidate_fit"]["sensors"]), (["photoneo"], ["realsense"]))
                self.assertEqual((metrics["baseline_fit"]["capture_ids"], metrics["candidate_fit"]["capture_ids"]), ([1], [3]))
                self.assertNotEqual(metrics["baseline_fit"]["seed_pointcloud_sha256"], metrics["candidate_fit"]["seed_pointcloud_sha256"])
                self.assertEqual((metrics["total"], metrics["measured"], metrics["depth_compared"]), (1, 1, 1))
                row = metrics["views"][0]
                self.assertEqual(row["view"], "recording/photoneo/0")
                self.assertAlmostEqual(row["baseline_ssim"], 1.)
                self.assertAlmostEqual(row["candidate_ssim"], 1.)
                self.assertAlmostEqual(row["baseline_common_rmse_m"], .03)
                self.assertAlmostEqual(row["candidate_common_rmse_m"], .02)
                self.assertTrue(Path(metrics["preview_frames"][0]["depth_file"]).is_file())

    def test_cross_export_compares_the_entire_heldout_reference(self):
        differences = {
            "rgb": lambda view: view.rgb.fill(50),
            "depth": lambda view: view.depth.fill(1.2),
            "mask": lambda view: view.mask.__setitem__((0, 0), False),
            "intrinsics": lambda view: view.K.__setitem__((0, 0), 101.),
            "pose": lambda view: view.world_camera.__setitem__((1, 3), .02),
            "capture_id": lambda view: setattr(view, "number", 2),
        }
        for key, change in differences.items():
            with self.subTest(difference=key), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                options = different_exports(root, reference_change=change)
                with self.assertRaisesRegex(ValueError, "identical held-out views, reference bytes and camera calibration"):
                    compare_renders(options, root)

    def test_cross_export_keeps_missing_render_in_the_denominator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = different_exports(root, missing_candidate=True)
            output = root / "comparison"; output.mkdir()
            result, *_ = compare_renders(options, output)
            self.assertEqual(result["reference_match"], "identical_heldout_views")
            self.assertEqual((result["status"], result["total"], result["measured"]), ("incomplete", 1, 0))
            self.assertEqual(result["views"][0]["candidate_status"], "failed")

    def test_cross_export_rejects_changed_calibration_and_missing_report_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = different_exports(root)
            transforms = root / "candidate-export/transforms.json"
            saved = transforms.read_bytes()
            transforms.write_bytes(saved + b" ")
            with self.assertRaisesRegex(ValueError, "changed: transforms.json"):
                compare_renders(options, root)
            transforms.write_bytes(saved)
            path = Path(options["candidate_report"])
            data = json.loads(path.read_text()); evaluation = data["dataset_study"]["metrics"]
            del evaluation["export_manifest_sha256"]
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "original exports and recorded manifest hashes"):
                compare_renders(options, root)

    def test_cross_export_rejects_modified_centered_camera_and_unbound_render_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = different_exports(root, "centered_colmap")
            path = Path(options["candidate_report"])
            data = json.loads(path.read_text()); evaluation = data["dataset_study"]["metrics"]
            manifest = Path(evaluation["export_manifest"])
            export = json.loads(manifest.read_text())
            heldout = next(row for row in export["frames"] if row["split"] == "test")
            heldout["source_to_colmap_homography"][0][2] += 1.
            manifest.write_text(json.dumps(export))
            evaluation["export_manifest_sha256"] = digest(manifest)
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "identical held-out views, reference bytes and camera calibration"):
                compare_renders(options, root)
            evaluation["views"] = []
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "complete held-out view list"):
                compare_renders(options, root)

    def test_matching_peer_reference_recovers_a_moved_export_without_hiding_changed_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, candidate = prepared(root)
            old_export = root / "export"
            moved_export = root / "moved"
            old_export.rename(moved_export)
            manifest = moved_export / "neural-manifest.json"
            data = json.loads(candidate.read_text())
            evaluation = data["dataset_study"]["metrics"]
            evaluation["export_manifest"] = str(manifest)
            candidate.write_text(json.dumps(data))
            for index, (a, b) in enumerate(((baseline, candidate), (candidate, baseline))):
                output = root / f"comparison-{index}"
                output.mkdir()
                result, *_ = compare_renders({"baseline_report": str(a), "candidate_report": str(b)}, output)
                self.assertEqual(result["export_manifest"], str(manifest))
                self.assertEqual(result["measured"], 1)
                self.assertEqual(result["views"][0]["common_depth_pixels"], 640)

            options = {"baseline_report": str(baseline), "candidate_report": str(candidate)}
            old_export.mkdir()
            changed = old_export / manifest.name
            changed.write_bytes(manifest.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "reference export changed"):
                compare_renders(options, root)
            changed.unlink()
            data = json.loads(baseline.read_text())
            del data["dataset_study"]["metrics"]["export_manifest_sha256"]
            baseline.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "no recorded manifest hash"):
                compare_renders(options, root)


if __name__ == "__main__":
    unittest.main()
