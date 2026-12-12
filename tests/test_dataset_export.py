"""Check complete result exports, relocation and cancellation cleanup."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from study_data import View
from study_analysis import analyze, open_saved_case
from study_export import export_results
from study_nerf_data import open_export
from study_neural import digest, evaluate_render, export_neural
from study_progress import configure
from study_tsdf_holdout import open_depth_export


def sample(root):
    source = root / "run"; source.mkdir()
    (source / "previews").mkdir(); (source / "previews/pair.png").write_bytes(b"fixed preview")
    case = root / "pose.json"; case.write_text(json.dumps({"dataset": {"name": "test"}}))
    report = {"schema_version": 1, "units": "meters", "dataset_study": {"operation": "calibration",
        "dataset_only": True, "output": str(source), "elapsed_ms": 1, "inputs": {},
        "metrics": {"status": "ready", "method": "test", "cases": [{"report": str(case)}],
                    "preview_frames": [{"file": str(source / "previews/pair.png"), "label": "pair"}]}},
        "study_preview": {"frame": "dataset_world", "points_m": [[1, 2, 3]], "comparison_m": []}}
    (source / "report.json").write_text(json.dumps(report))
    return source, report


def benchmark_sample(root):
    source, report = sample(root)
    case_file = root / "pose.json"
    case = {"name": "itodd", "scene": "000001", "sensor": "default", "image": 206, "instance": 1, "object_id": 15}
    pose = {"schema_version": 1, "units": "meters", "dataset": case, "pose_comparison": {}}
    case_file.write_text(json.dumps(pose))
    summary = root / "summary.json"
    summary.write_text(json.dumps({"summary": {}, "cases": [{**case, "report": case_file.name,
        "foundationpose": {"within_20mm_15deg": True, "position_mm": 1., "rotation_deg": 2.}}]}))
    metrics, *_ = analyze({"benchmark_summary": str(summary)}, source)
    report["dataset_study"].update(operation="analyze_perception", metrics=metrics,
                                   inputs={"benchmark_summary": str(summary)})
    (source / "report.json").write_text(json.dumps(report))
    return source, report, summary, case_file


class DatasetExportTests(unittest.TestCase):
    def test_benchmark_case_hash_and_identity_are_checked_for_export_and_open(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, report, _, case = benchmark_sample(root)
            row = report["dataset_study"]["metrics"]["cases"][0]
            original = case.read_bytes()
            with case.open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "Saved pose report changed after analysis"):
                export_results(report, root)
            with self.assertRaisesRegex(ValueError, "Saved pose report changed after analysis"):
                open_saved_case(row, source)
            self.assertFalse(list(root.glob("dataset-study-*")))

            wrong = json.loads(original)
            wrong["dataset"]["object_id"] = 12
            case.write_text(json.dumps(wrong))
            row.pop("report_sha256")
            with self.assertRaisesRegex(ValueError, "does not match the benchmark case"):
                open_saved_case(row, source)
            with self.assertRaisesRegex(ValueError, "does not match the benchmark case"):
                export_results(report, root)
            case.write_bytes(original)
            self.assertEqual(open_saved_case(row, source).read_bytes(), original)

    def test_moved_benchmark_bundle_keeps_verified_comparison_inputs(self):
        app = Path(__file__).resolve().parents[1] / "build/perception_studio"
        if not app.is_file(): self.skipTest("Native app is not built")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, report, original_summary, original_case = benchmark_sample(root)
            original_sha = digest(original_summary)
            summary_bytes = original_summary.read_bytes()
            original_summary.write_bytes(summary_bytes + b" ")
            with self.assertRaisesRegex(ValueError, "Benchmark summary changed after analysis"):
                export_results(report, root)
            original_summary.write_bytes(summary_bytes)
            exported = export_results(report, root)
            moved = root / "moved"; exported.parent.rename(moved)
            shutil.rmtree(source)
            original_case.unlink()
            original_summary.unlink()
            opened = json.loads(subprocess.check_output([app, "--industrial-job", moved / "report.json"], text=True,
                                                        timeout=30))["dataset_study"]["metrics"]
            summary = Path(opened["benchmark_summary"])
            row = opened["cases"][0]
            case = Path(row["report"])
            self.assertTrue(summary.is_relative_to(moved))
            self.assertTrue(case.is_relative_to(moved))
            self.assertEqual(opened["benchmark_source_sha256"], original_sha)
            self.assertEqual(opened["benchmark_sha256"], digest(summary))
            self.assertEqual(row["report_sha256"], digest(case))
            reopened = root / "verified"; reopened.mkdir()
            self.assertEqual(open_saved_case(row, reopened).read_bytes(), case.read_bytes())
            compared, *_ = analyze({"benchmark_summary": str(summary), "benchmark_sha256": opened["benchmark_sha256"],
                                    "reference_summary": str(summary)}, root)
            self.assertEqual(compared["cases"][0]["status"], "passed")
            case.write_bytes(case.read_bytes() + b"\n")
            compared, *_ = analyze({"benchmark_summary": str(summary), "benchmark_sha256": opened["benchmark_sha256"]}, root)
            self.assertEqual(compared["cases"][0]["status"], "inconsistent_report")
            summary.write_bytes(summary.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Benchmark summary changed after analysis"):
                analyze({"benchmark_summary": str(summary), "benchmark_sha256": opened["benchmark_sha256"]}, root)

    def test_hashed_relative_neural_manifests_keep_their_original_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, report = sample(root)
            manifest = source / "neural-manifest.json"
            manifest.write_bytes(b'{"label":"\\ucd2c\\uc601","camera":"transforms.json"}\n')
            exported = export_results(report, root)
            self.assertEqual((exported.parent / manifest.name).read_bytes(), manifest.read_bytes())

    def _external_render(self, root):
        source, report = sample(root)
        render = root / "external-renders"; render.mkdir()
        (render / "000000.png").write_bytes(b"fixed RGB render")
        (render / "000000-depth.npy").write_bytes(b"fixed metric depth array")
        def checksum(path): return hashlib.sha256(path.read_bytes()).hexdigest()
        report["dataset_study"]["operation"] = "evaluate_render"
        report["dataset_study"]["metrics"].update(render_directory=str(render),views=[{"file":"000000.png","status":"measured",
            "render_sha256":checksum(render / "000000.png"),"depth_sha256":checksum(render / "000000-depth.npy")}])
        (source / "report.json").write_text(json.dumps(report))
        return source, report, render

    def test_external_render_outputs_are_copied_and_relocated_with_the_bundle(self):
        app = Path(__file__).resolve().parents[1] / "build/perception_studio"
        if not app.is_file(): self.skipTest("Native app is not built")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source, report, render = self._external_render(root)
            exported = export_results(report, root)
            moved = root / "moved"; exported.parent.rename(moved)
            shutil.rmtree(source); shutil.rmtree(render)
            result = json.loads(subprocess.check_output([app,"--industrial-job",moved / "report.json"],text=True,timeout=30))["dataset_study"]
            folder = Path(result["metrics"]["render_directory"])
            self.assertTrue(folder.is_relative_to(moved))
            self.assertEqual((folder / "000000.png").read_bytes(),b"fixed RGB render")
            self.assertEqual((folder / "000000-depth.npy").read_bytes(),b"fixed metric depth array")
            self.assertEqual(result["render_assets"]["copied"],2)
            self.assertEqual(result["render_assets"]["missing"],[])

    def test_export_rejects_changed_external_renders_and_removes_partial_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); _, report, render = self._external_render(root)
            (render / "000000-depth.npy").write_bytes(b"changed depth")
            with self.assertRaisesRegex(ValueError,"render changed"): export_results(report,root)
            self.assertFalse(list(root.glob("dataset-study-*")))

    def test_missing_raw_files_are_recorded_and_empty_render_folders_survive_reexport(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); _, report, render = self._external_render(root)
            for path in render.iterdir(): path.unlink()
            exported = json.loads(export_results(report,root).read_text())
            study = exported["dataset_study"]
            self.assertEqual(study["render_assets"]["copied"],0)
            self.assertEqual(set(study["render_assets"]["missing"]),{"000000.png","000000-depth.npy"})
            self.assertTrue(Path(study["metrics"]["render_directory"]).is_dir())
            again = json.loads(export_results(exported,root).read_text())["dataset_study"]
            self.assertTrue(Path(again["metrics"]["render_directory"]).is_dir())

    def test_render_folder_mapping_does_not_relocate_unrelated_reference_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); _, report, render = self._external_render(root)
            # The render directory can be an ancestor of the reference export.
            for path in render.iterdir(): path.rename(root / path.name)
            report["dataset_study"]["metrics"]["render_directory"] = str(root)
            reference = str(root / "reference/neural-manifest.json")
            report["dataset_study"]["inputs"]["export_manifest"] = reference
            parent = root / "exports"; parent.mkdir()
            exported = json.loads(export_results(report,parent).read_text())["dataset_study"]
            self.assertEqual(exported["inputs"]["export_manifest"],reference)
            self.assertTrue(Path(exported["metrics"]["render_directory"]).is_relative_to(parent))

    def test_export_keeps_previews_cases_hashes_and_existing_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source, report = sample(root)
            first = export_results(report, root); second = export_results(report, root)
            self.assertNotEqual(first, second)
            exported = json.loads(first.read_text())
            self.assertTrue(Path(exported["dataset_study"]["metrics"]["preview_frames"][0]["file"]).is_file())
            self.assertTrue(Path(exported["dataset_study"]["metrics"]["cases"][0]["report"]).is_file())
            for name, digest in json.loads((first.parent / "bundle-index.json").read_text())["files_sha256"].items():
                self.assertEqual(hashlib.sha256((first.parent / name).read_bytes()).hexdigest(), digest)
            # Exporting a previously exported folder must not duplicate/collide with its case files.
            again = export_results(exported, root)
            self.assertTrue(again.is_file())
            with self.assertRaisesRegex(ValueError, "outside"):
                export_results(report, source)

    def test_cancellation_removes_partial_output_and_keeps_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source, report = sample(root)
            progress = root / "progress"; progress.mkdir(); (progress / "cancel.request").write_text("cancel")
            configure(progress)
            try:
                with self.assertRaises(InterruptedError): export_results(report, root)
            finally:
                configure(None)
            self.assertTrue((source / "previews/pair.png").is_file())
            self.assertFalse(list(root.glob("dataset-study-*")))

    def test_native_reopens_a_moved_bundle_after_original_results_are_removed(self):
        app = Path(__file__).resolve().parents[1] / "build/perception_studio"
        if not app.is_file(): self.skipTest("Native app is not built")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source, report = sample(root)
            environment = dict(os.environ, PERCEPTION_STUDY_CACHE=str(root / "native-cache"))
            reply = subprocess.check_output([app, "--industrial-export", source / "report.json", "--output", root],
                                            env=environment, text=True, timeout=30)
            exported = Path(json.loads(reply)["report"])
            moved = root / "moved"; exported.parent.rename(moved)
            shutil.rmtree(source); (root / "pose.json").unlink()
            output = subprocess.check_output([app, "--industrial-job", moved / "report.json"], env=environment, text=True, timeout=30)
            result = json.loads(output)["dataset_study"]
            self.assertEqual(Path(result["output"]), moved)
            self.assertTrue(Path(result["metrics"]["preview_frames"][0]["file"]).is_file())
            self.assertTrue(Path(result["metrics"]["cases"][0]["report"]).is_file())


class NeuralSensorHoldoutTests(unittest.TestCase):
    @staticmethod
    def views():
        K = np.array([[44., 0., 16.], [0., 44., 16.], [0., 0., 1.]])
        return [View(f"scene/{sensor}/{capture}", sensor, capture,
                     np.full((32, 32, 3), 45, dtype=np.uint8), np.full((32, 32), .8, dtype=np.float32),
                     np.ones((32, 32), dtype=bool), K, np.eye(4), {}, 0)
                for capture in range(4) for sensor in ("fit", "target")]

    def test_sensor_and_capture_holdout_excludes_evaluation_depth_from_seed_and_colmap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            views = self.views()
            options = {"neural_evaluation_sensor": "target", "neural_fit_sensors": ["fit"],
                       "sensor": "fit", "image": 1, "instance": 0}
            output = root / "first"
            metrics, _, _ = export_neural(views, options, output)
            self.assertEqual(metrics["fit_sensors"], ["fit"])
            self.assertEqual(metrics["evaluation_sensor"], "target")
            self.assertEqual(metrics["fit_capture_ids"], [1, 3])
            self.assertEqual(metrics["heldout_capture_ids"], [0, 2])
            manifest_path = output / "neural-manifest.json"
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual({(row["sensor"], row["capture_id"], row["split"]) for row in manifest["frames"]},
                             {("fit", 1, "train"), ("fit", 3, "train"), ("target", 0, "test"), ("target", 2, "test")})
            train_names = {Path(frame["file_path"]).name for frame in manifest["frames"] if frame["split"] == "train"}
            listed = {line.split()[-1] for line in (output / "sparse/0/images.txt").read_text().splitlines() if line}
            self.assertEqual(listed, train_names)
            self.assertEqual(open_depth_export(manifest_path)[3:5], ([1, 3], [0, 2]))
            open_export(manifest_path)
            for view in views:
                if view.sensor == "target":
                    view.depth *= 2.
                    view.rgb[:] = 5
            perturbed = root / "perturbed"
            export_neural(views, options, perturbed)
            self.assertEqual(digest(perturbed / "sparse/0/points3D.ply"), manifest["seed_pointcloud_sha256"])

    def test_holdout_keeps_the_annotation_anchor_capture_and_legacy_roles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            views = self.views()
            options = {"neural_evaluation_sensor": "target", "sensor": "fit", "image": 0, "instance": 0}
            metrics, _, _ = export_neural(views, options, root / "holdout")
            self.assertEqual(metrics["fit_capture_ids"], [0, 1, 3])
            self.assertEqual(metrics["heldout_capture_ids"], [2])
            with self.assertRaisesRegex(ValueError, "anchor from a fitting sensor"):
                export_neural(views, {**options, "sensor": "target"}, root / "wrong-anchor")
            export_neural(views, {}, root / "legacy")
            legacy = json.loads((root / "legacy/neural-manifest.json").read_text())
            self.assertNotIn("sensor_holdout", legacy)
            for row in legacy["frames"]:
                self.assertEqual(row["split"], "test" if row["capture_id"] in (0, 2) else "train")

    def test_saved_export_rejects_seed_sources_and_transform_lists_that_leak_heldout_views(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "export"
            renders = root / "renders"; renders.mkdir()
            export_neural(self.views(), {"neural_evaluation_sensor": "target"}, output)
            manifest_path = output / "neural-manifest.json"
            transform_path = output / "transforms.json"
            manifest = json.loads(manifest_path.read_text())
            leaked = manifest["sensor_holdout"]["seed_source_views"]
            leaked.append("scene/target/0")
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "depth seed sources"):
                open_export(manifest_path)
            leaked.pop()
            transforms = json.loads(transform_path.read_text())
            transforms["train_filenames"].append(transforms["test_filenames"][0])
            transform_path.write_text(json.dumps(transforms))
            manifest["transforms_sha256"] = digest(transform_path)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "transform file does not preserve"):
                open_depth_export(manifest_path)
            with self.assertRaisesRegex(ValueError, "transform file does not preserve"):
                evaluate_render({"export_manifest": manifest_path, "render_directory": renders}, root / "scores")


if __name__ == "__main__":
    unittest.main()
