import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools import occupancy_coverage as coverage, occupancy_workflow as workflow
from tools.occupancy_review import project
from tools.processing_queue import read_json, write_json


class CoverageTests(unittest.TestCase):
    def test_ego_motion_compensation_deduplicates_returns_and_clips_range(self):
        ego = np.eye(4)
        ego[0, 3] = 1.2
        old = np.array([[3.1, 0, 0], [2.1, 0, 0], [41.2, 0, 0], [-60, 0, 0]])
        current = np.array([[1.9, 0, 0], [1.9, 0, 0]])
        single, combined = coverage.aligned_hits([(old, np.eye(4)), (current, ego)], ego)
        self.assertEqual(single.sum(), 1)
        self.assertEqual(combined.sum(), 2)
        self.assertTrue(combined[102, 100, 2])
        self.assertTrue(single[104, 100, 2])
        with self.assertRaisesRegex(ValueError, "current"):
            coverage.aligned_hits([], ego)

    def test_measures_observed_free_separately_and_ignores_unknown(self):
        labels = np.array([4, 7, 7, coverage.FREE, coverage.FREE, coverage.UNKNOWN])
        single = np.array([True, False, False, True, False, True])
        hits = coverage.metrics(coverage.counts(labels, single, np.ones_like(single)))
        self.assertEqual(hits.pop("by_class")[7], [2, 0, 2])
        self.assertEqual(hits, dict(occupied=3, current=1, combined=3, current_free=1, combined_free=2, visible=5))

    def test_rejects_corrupt_scans(self):
        with TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.bin"
            for bad in (b"", bytes(16), np.array([1, 2, np.nan, 1, 1], dtype="<f4").tobytes()):
                scan.write_bytes(bad)
                with self.assertRaises(ValueError):
                    coverage.read_scan(scan)

    def test_capture_time_transform_before_camera_clipping(self):
        transform = np.eye(4)
        transform[0, 3] = 1
        camera = dict(T_camera_source=transform, K=np.diag([4, 4, 1]), image_size=[8, 6])
        points = np.array([[1, 2, 2], [0, 0, -1], [0, 0, 0], [1, 1, 1], [-2, 1, 2]])
        xy, depth = project(points, camera, 4, 3)
        np.testing.assert_array_equal(xy, [[2, 2]])
        np.testing.assert_array_equal(depth, [2])


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.raw = self.root / "raw"
        self.can = self.root / "can_bus"
        self.can.mkdir()
        scenes = [{"name": f"scene-{i:04}"} for i in range(10)]
        write_json(self.raw / "v1.0-mini/scene.json", scenes)
        for scene in scenes:
            write_json(self.can / (scene["name"] + "_pose.json"), [{"utime": 1}])

    def test_can_bus_parent_or_child_and_all_ten_logs_required(self):
        self.assertEqual(workflow.can_inputs(self.can, self.raw), workflow.can_inputs(self.root, self.raw))
        (self.can / "scene-0001_pose.json").unlink()
        with self.assertRaisesRegex(ValueError, "scene-0001"):
            workflow.can_inputs(self.can, self.raw)

    def test_invalid_environment_is_detected_before_asset_download(self):
        with self.assertRaisesRegex(ValueError, "Python"):
            workflow.model_environment(self.root, "cpu")

    def test_drive_quota_is_not_mistaken_for_a_checkpoint(self):
        with patch.object(workflow.original, "original_checkout"), \
                patch.object(workflow.shutil, "disk_usage", return_value=SimpleNamespace(free=10**10)), \
                patch.object(workflow.nuscenes_download, "download",
                             side_effect=lambda path, *_a, **_k: path.write_bytes(b"<title>Quota exceeded</title>")):
            with self.assertRaisesRegex(ValueError, "Model files"):
                workflow.model_assets(self.root, self.raw)
        self.assertFalse(list(self.root.glob("*.part")))
        self.assertFalse(list(self.root.glob("*.pth")))

    def test_existing_weights_still_require_official_digest(self):
        path = self.root / "wrong.pth"
        path.write_bytes(b"not the model")
        with patch.object(workflow.original, "original_checkout"), \
                self.assertRaisesRegex(ValueError, "24 epoch"):
            workflow.model_assets(self.root, self.raw, path)

    def test_original_runner_forwards_environment_and_resume_with_matching_can(self):
        args = SimpleNamespace(output=self.root, datasets=self.root, environment=self.root,
                               device="cuda:0", canbus=self.can, upstream=self.raw, checkpoint=self.root / "weights",
                               resume=False)
        with patch.object(workflow, "model_environment", return_value="original-python"), \
                patch.object(workflow, "model_assets", return_value=(args.upstream, args.checkpoint)), \
                patch.object(workflow.subprocess, "run") as convert, patch.object(workflow, "monitor") as monitor:
            workflow.run_model(args, self.raw, self.root, self.raw)
            prepare = convert.call_args.args[0]
            self.assertEqual(prepare[0], "original-python")
            self.assertIn("prepare", prepare)
            self.assertEqual(prepare[prepare.index("--canbus-root") + 1], self.root)
            command = monitor.call_args.args[0]
            self.assertIn("run", command)
            self.assertEqual(command[command.index("--device") + 1], "cuda:0")
            self.assertNotIn("--resume", command)
            args.resume = True
            with self.assertRaisesRegex(ValueError, "history"):
                workflow.run_model(args, self.raw, self.root, self.raw)
            (self.root / "evaluation").mkdir()
            (self.root / "evaluation/history.pth").touch()
            workflow.run_model(args, self.raw, self.root, self.raw)
            self.assertIn("--resume", monitor.call_args.args[0])
            convert.assert_called_once()
            write_json(self.can / "scene-0005_pose.json", [{"utime": 2}])
            with self.assertRaisesRegex(ValueError, "logs changed"):
                workflow.run_model(args, self.raw, self.root, self.raw)
            self.assertEqual(monitor.call_count, 2)

    def test_rejected_resume_keeps_existing_report_and_cancellation_marks_only_new_frames(self):
        args = SimpleNamespace(output=self.root, resume=True)
        report = self.root / "review.json"
        write_json(report, {"status": "interrupted", "samples": 2})
        before = report.read_bytes()
        with patch.object(workflow, "execute", side_effect=ValueError("invalid environment")), \
                self.assertRaises(ValueError):
            workflow.run_locked(args)
        self.assertEqual(report.read_bytes(), before)

        def cancel(_):
            write_json(report, {"status": "running", "samples": 3})
            raise KeyboardInterrupt

        with patch.object(workflow, "execute", side_effect=cancel), self.assertRaises(KeyboardInterrupt):
            workflow.run_locked(args)
        self.assertEqual(read_json(report), {"status": "interrupted", "samples": 3})

    def test_monitor_requires_complete_export_and_ignores_stale_resume(self):
        args = SimpleNamespace(run=self.root)
        write_json(self.root / "evaluation.json", {"frames": [1], "samples": 1, "expected_samples": 81})
        with patch.object(workflow.occupancy_review, "export", return_value="partial") as export, \
                self.assertRaisesRegex(ValueError, "did not finish"):
            workflow.monitor([sys.executable, "-c", "pass"], args)
        export.assert_called_once_with(args)
