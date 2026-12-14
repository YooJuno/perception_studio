import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.nuscenes_download import install_lock
from tools.session_queue import DEPENDENCIES, read_json, run_queue, stable_hash, write_json
from tools.nuscenes_detection import native_hashes, reuse_native, scan_hashes


class Processor:
    def __init__(self):
        keys = set.union(*DEPENDENCIES.values())
        self.data = {scene: {"fingerprints": dict.fromkeys(keys, "original"), "implementation": "author-source"}
                     for scene in ("scene-0001", "scene-0002")}
        self.calls = []
        self.failure = None
        self.interrupt = False
        self.mutate = False

    def snapshot(self, scene):
        return copy.deepcopy(self.data[scene])

    def execute(self, scene, stage, folder, parent):
        self.calls.append((scene, stage))
        if self.failure == (scene, stage):
            if self.interrupt:
                raise KeyboardInterrupt
            raise RuntimeError("Fixture stage failed")
        if self.mutate and stage == "camera_labels":
            self.data[scene]["fingerprints"]["camera_calibration"] = "edited-during-processing"
        content = {k: self.data[scene]["fingerprints"][k] for k in DEPENDENCIES[stage]}
        if parent:
            content["parent"] = (parent / "result.json").read_text()
        write_json(folder / "result.json", content)


class SessionQueueTests(unittest.TestCase):
    def request(self):
        return {"recording": "/fixture/recording", "scenes": ["scene-0001", "scene-0002"],
                "settings": {"model": "tiny", "score": .35, "sweeps": True}}

    def run_work(self, root, p):
        return run_queue(root, self.request(), p.snapshot, p.execute)

    def test_calibration_refresh_reuses_detector_and_leaves_other_scene_untouched(self):
        with TemporaryDirectory() as temporary:
            root, p = Path(temporary), Processor()
            first = self.run_work(root, p)
            self.assertEqual(len(p.calls), 4)
            before = [job["output"] for job in first["jobs"]]
            p.calls.clear()
            self.assertTrue(all(j["status"] == "cached" for j in self.run_work(root, p)["jobs"]))
            self.assertFalse(p.calls)
            p.data["scene-0001"]["fingerprints"]["camera_calibration"] = "recalibrated"
            result = self.run_work(root, p)
            self.assertEqual(p.calls, [("scene-0001", "camera_labels")])
            self.assertEqual([j["status"] for j in result["jobs"]],
                             ["complete", "cached", "complete", "cached", "cached", "cached"])
            self.assertTrue(all(Path(folder).is_dir() for folder in before))

    def test_model_update_rebuilds_inference_and_dependent_labels(self):
        with TemporaryDirectory() as temporary:
            root, p = Path(temporary), Processor()
            self.run_work(root, p)
            p.calls.clear()
            p.data["scene-0001"]["fingerprints"]["detector_runtime"] = "new-checkpoint"
            result = self.run_work(root, p)
            self.assertEqual(p.calls, [("scene-0001", "detector"), ("scene-0001", "camera_labels")])
            self.assertEqual(result["jobs"][0]["status"], "cached")

    def test_modified_prediction_is_rebuilt_without_deleting_previous_artifact(self):
        with TemporaryDirectory() as temporary:
            root, p = Path(temporary), Processor()
            first = self.run_work(root, p)
            folder = Path(first["jobs"][1]["output"])
            (folder / "result.json").write_text("altered prediction")
            p.calls.clear()
            result = self.run_work(root, p)
            self.assertEqual(p.calls, [("scene-0001", "detector")])
            self.assertNotEqual(result["jobs"][1]["output"], str(folder))
            self.assertEqual((folder / "result.json").read_text(), "altered prediction")

    def test_review_revisions_remain_editable_and_survive_reuse(self):
        with TemporaryDirectory() as temporary:
            root, p = Path(temporary), Processor()
            first = self.run_work(root, p)
            revision = Path(first["jobs"][2]["output"]) / "result/track-review/reviews/v1/tracks.json"
            write_json(revision, {"reviewed": True})
            p.calls.clear()
            self.assertTrue(all(j["status"] == "cached" for j in self.run_work(root, p)["jobs"]))
            self.assertFalse(p.calls)
            self.assertEqual(read_json(revision), {"reviewed": True})

    def test_failed_run_resumes_completed_steps_and_only_retries_failed_work(self):
        with TemporaryDirectory() as temporary:
            root, p = Path(temporary), Processor()
            p.failure = ("scene-0002", "camera_labels")
            with self.assertRaisesRegex(RuntimeError, "Fixture"):
                self.run_work(root, p)
            self.assertEqual(read_json(root / "queue.json")["status"], "failed")
            p.failure = None
            p.calls.clear()
            result = self.run_work(root, p)
            self.assertEqual(p.calls, [("scene-0002", "camera_labels")])
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(list((root / "history").glob("*.json"))), 2)

    def test_cancellation_and_unclean_shutdown_keep_reusable_steps(self):
        with TemporaryDirectory() as temporary:
            root, p = Path(temporary), Processor()
            p.failure, p.interrupt = ("scene-0001", "camera_labels"), True
            with self.assertRaises(KeyboardInterrupt):
                self.run_work(root, p)
            state = read_json(root / "queue.json")
            self.assertEqual(state["status"], "cancelled")
            # A force-stopped GUI cannot write its final state; a new worker archives it.
            state["status"] = state["jobs"][2]["status"] = "running"
            write_json(root / "queue.json", state)
            p.failure = None
            p.calls.clear()
            self.run_work(root, p)
            self.assertNotIn(("scene-0001", "detector"), p.calls)
            self.assertTrue(list((root / "history").glob("*-interrupted.json")))

    def test_input_edit_during_processing_prevents_stale_publication(self):
        with TemporaryDirectory() as temporary:
            root, p = Path(temporary), Processor()
            p.mutate = True
            with self.assertRaisesRegex(ValueError, "inputs changed during"):
                self.run_work(root, p)
            state = read_json(root / "queue.json")
            self.assertEqual(state["jobs"][2]["status"], "failed")
            self.assertNotIn("output", state["jobs"][2])
            p.mutate = False
            p.calls.clear()
            self.run_work(root, p)
            self.assertNotIn(("scene-0001", "detector"), p.calls)

    def test_second_worker_cannot_replace_active_queue(self):
        with TemporaryDirectory() as temporary:
            root, p = Path(temporary), Processor()
            with install_lock(root / ".worker.lock"):
                with self.assertRaises(OSError):
                    self.run_work(root, p)
            self.assertFalse((root / "queue.json").exists())

    def test_input_edit_after_an_earlier_stage_is_reported_before_queue_completion(self):
        with TemporaryDirectory() as temporary:
            root, p = Path(temporary), Processor()
            execute = p.execute

            def edit_after_detection(scene, stage, folder, parent):
                execute(scene, stage, folder, parent)
                if stage == "detector":
                    p.data[scene]["fingerprints"]["camera_calibration"] = "edited-after-input-check"

            with self.assertRaisesRegex(ValueError, "inputs changed after"):
                run_queue(root, self.request(), p.snapshot, edit_after_detection)
            state = read_json(root / "queue.json")
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["jobs"][0]["status"], "outdated")
            p.calls.clear()
            self.assertEqual(self.run_work(root, p)["status"], "complete")
            self.assertFalse(p.calls)  # Only the internal QA report needs updating.


class NativeReuseTests(unittest.TestCase):
    def test_native_reprojection_rejects_changed_point_files_and_predictions(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            (source / "native").mkdir(parents=True)
            cloud = root / "scan.bin"
            cloud.write_bytes(b"measured-scan")
            manifest = source / "scans.tsv"
            manifest.write_text("cloud\n" + str(cloud) + "\n")
            (source / "native/detections.tsv").write_text("recorded-native-output")
            report = {"type": "NuScenesNativeDetection", "version": 1, "scene": "scene-0001",
                      "model": "tiny", "score": .35, "sweeps": True,
                      "native_sha256": native_hashes(source / "native"), "scan_sha256": scan_hashes(manifest)}
            write_json(source / "summary.json", report)
            reuse_native(source, root / "copy", manifest, "scene-0001", "tiny", .35, True)
            self.assertEqual(native_hashes(root / "copy"), report["native_sha256"])
            cloud.write_bytes(b"changed-scan")
            with self.assertRaisesRegex(ValueError, "differs"):
                reuse_native(source, root / "bad", manifest, "scene-0001", "tiny", .35, True)
            cloud.write_bytes(b"measured-scan")
            (source / "native/detections.tsv").write_text("changed-output")
            with self.assertRaisesRegex(ValueError, "differs"):
                reuse_native(source, root / "bad2", manifest, "scene-0001", "tiny", .35, True)
