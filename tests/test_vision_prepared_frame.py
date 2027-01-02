import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.vision_input_worker import SceneDetectionCache


ROOT = Path(__file__).resolve().parents[1]
VISION = ROOT / "modules/vision"


class VisionPreparedFrameTests(unittest.TestCase):
    def test_scene_detection_cache_separates_models_and_image_revisions(self):
        with TemporaryDirectory() as directory:
            frame = Path(directory) / "frame.png"
            frame.write_bytes(b"first image")
            cache = SceneDetectionCache()
            with patch("tools.vision_input_worker.scene_camera",
                       return_value=({"info": {"count": 2}}, b"rgba")) as detect:
                request = {"current": str(frame), "detector": "rfdetr_boxes"}
                first = cache.detect(None, request)
                revisit = cache.detect(None, request)
                self.assertEqual(revisit[1], first[1])
                self.assertTrue(revisit[0]["info"]["cache_hit"])
                self.assertEqual(detect.call_count, 1)
                cache.detect(None, {**request, "detector": "nanodet"})
                frame.write_bytes(b"replacement camera image")
                cache.detect(None, request)
                self.assertEqual(detect.call_count, 3)

    def worker_requests(self, requests, root):
        payload = bytearray()
        for request in requests:
            encoded = json.dumps(request).encode()
            payload.extend(struct.pack("<I", len(encoded)))
            payload.extend(encoded)
        worker = subprocess.run([sys.executable, "-B", ROOT / "tools/vision_input_worker.py", VISION / "python"],
                                input=payload, capture_output=True, timeout=30,
                                env={**os.environ, "VISION_STUDIO_STATE_DIR": str(root / "state")})
        self.assertEqual(worker.returncode, 0, worker.stderr.decode())
        stream = io.BytesIO(worker.stdout)
        replies = []
        for _ in requests:
            metadata_size, = struct.unpack("<I", stream.read(4))
            metadata = json.loads(stream.read(metadata_size))
            replies.append((metadata, stream.read(metadata.get("image_bytes", 0))))
        self.assertEqual(stream.read(), b"")
        return replies

    def test_invalid_image_or_scene_preserves_the_previous_camera_and_scene(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second, corrupt_image = (root / name for name in ("first.png", "second.png", "corrupt.png"))
            self.assertTrue(cv2.imwrite(str(first), np.full((8, 12, 3), 47, np.uint8)))
            self.assertTrue(cv2.imwrite(str(second), np.full((8, 12, 3), 132, np.uint8)))
            corrupt_image.write_bytes(b"invalid camera bytes")
            corrupt_scene = root / "invalid-scene.json"
            corrupt_scene.write_text("{}", encoding="utf-8")
            fixture = json.loads((VISION / "config/demo_scene.json").read_text(encoding="utf-8"))
            fixture["frame_id"] = "lidar_flu"
            scene, wrong_scene = root / "scene.json", root / "other-scene.json"
            scene.write_text(json.dumps(fixture), encoding="utf-8")
            wrong_scene.write_text(json.dumps({**fixture, "scene_id": "other-recording-frame"}), encoding="utf-8")
            identity = {key: fixture[key] for key in ("scene_id", "timestamp_ns", "timestamp_domain", "frame_id", "units")}
            requests = [
                {"op": "prepared_frame", "path": str(first), "scene": str(scene), "scene_identity": identity},
                {"op": "prepared_frame", "path": str(corrupt_image), "scene": str(scene), "scene_identity": identity},
                {"op": "prepared_frame", "path": str(second), "scene": str(corrupt_scene), "scene_identity": identity},
                {"op": "prepared_frame", "path": str(second), "scene": str(wrong_scene), "scene_identity": identity},
                {"op": "prepared_frame", "path": str(second), "scene": str(scene)},
                {"op": "prepared_frame", "path": str(second), "scene": str(scene), "scene_identity": []},
                {"op": "frame", "index": 0},
                {"op": "workbench", "action": "scene_export"},
                {"op": "prepared_frame", "path": str(second)},
                {"op": "workbench", "action": "scene_export"},
            ]
            (opened, rejected_image, rejected_scene, wrong_identity, missing_identity, invalid_identity,
             unchanged, exported, cleared, rejected_export) = self.worker_requests(requests, root)
            self.assertEqual(opened[0]["source"]["input_path"], str(first.resolve()))
            self.assertEqual(opened[0]["frame"]["index"], 0)
            self.assertEqual(len(opened[1]), 8 * 12 * 4)
            self.assertEqual(opened[0]["workspace"]["kind"], "scene")
            self.assertEqual(opened[0]["workspace"]["recording_input"], str(first.resolve()))
            self.assertFalse(rejected_image[0]["ok"])
            self.assertFalse(rejected_scene[0]["ok"])
            self.assertFalse(wrong_identity[0]["ok"])
            self.assertIn("do not match", wrong_identity[0]["error"])
            self.assertFalse(missing_identity[0]["ok"])
            self.assertIn("needs its recording frame identity", missing_identity[0]["error"])
            self.assertFalse(invalid_identity[0]["ok"])
            self.assertEqual(unchanged[1], opened[1])
            self.assertEqual(exported[0]["workspace"]["report"]["scene_id"],
                             opened[0]["workspace"]["report"]["scene_id"])
            self.assertEqual(cleared[0]["workspace"]["kind"], "empty")
            self.assertNotEqual(cleared[1], opened[1])
            self.assertFalse(rejected_export[0]["ok"])

    def test_recording_scene_clears_on_input_change_and_manual_scene_stays(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.png", root / "second.png"
            self.assertTrue(cv2.imwrite(str(first), np.full((8, 12, 3), 47, np.uint8)))
            self.assertTrue(cv2.imwrite(str(second), np.full((8, 12, 3), 132, np.uint8)))
            scene = root / "scene.json"
            fixture = json.loads((VISION / "config/demo_scene.json").read_text(encoding="utf-8"))
            fixture["frame_id"] = "lidar_flu"
            scene.write_text(json.dumps(fixture), encoding="utf-8")
            open_first = {"op": "open", "path": str(first)}
            open_second = {"op": "open", "path": str(second)}
            manual_scene = {"op": "workbench", "action": "scene_open", "path": str(scene)}
            recording_scene = {**manual_scene, "recording_scene": True}
            export = {"op": "workbench", "action": "scene_export"}
            steps = {
                "open": open_first,
                "bound_scene": recording_scene,
                "failed_open": {"op": "open", "path": str(root / "missing" / "camera.png")},
                "export_after_failure": export,
                "same_source": open_first,
                "export_after_same_source": export,
                "changed_source": open_second,
                "stale_export": export,
                "rebound_scene": recording_scene,
                "demo": {"op": "demo"},
                "stale_export_after_demo": export,
                "restore_camera": open_first,
                "manual_scene": manual_scene,
                "change_with_manual_scene": open_second,
                "manual_export": export,
            }
            replies = self.worker_requests(list(steps.values()), root)
            results = {step: metadata for step, (metadata, _) in zip(steps, replies)}
            rejected = {"failed_open", "stale_export", "stale_export_after_demo"}
            for step, result in results.items():
                with self.subTest(step=step):
                    self.assertEqual(result["ok"], step not in rejected, result.get("error", ""))

            for step in ("bound_scene", "export_after_failure", "export_after_same_source"):
                workspace = results[step]["workspace"]
                self.assertEqual(workspace["kind"], "scene")
                self.assertEqual(workspace["recording_input"], str(first.resolve()))
                self.assertEqual(workspace["report"]["scene_id"], fixture["scene_id"])
            self.assertEqual(results["rebound_scene"]["workspace"]["recording_input"], str(second.resolve()))
            for step in ("changed_source", "demo"):
                workspace = results[step]["workspace"]
                self.assertEqual(workspace["kind"], "empty")
                self.assertFalse(workspace.get("recording_input"))
            self.assertEqual(results["changed_source"]["source"]["input_path"], str(second.resolve()))
            for step in ("manual_scene", "manual_export"):
                workspace = results[step]["workspace"]
                self.assertEqual(workspace["kind"], "scene")
                self.assertFalse(workspace.get("recording_input"))
                self.assertEqual(workspace["report"]["scene_id"], fixture["scene_id"])

    def test_live_mapping_preserves_progress_and_exports_when_resumed(self):
        from modules.vision.tests.test_rgbd import Fixture

        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            open_mapping = {"op": "workbench", "action": "mapping_open", "path": str(root), "max_frames": 3}
            advance = {"op": "workbench", "action": "mapping_advance", "frames": 1}
            result = {"op": "workbench", "action": "mapping_result"}
            save = {"op": "workbench", "action": "mapping_export"}
            requests = {
                "open": open_mapping,
                "first_frame": {**advance, "preview": True},
                "paused": result,
                "save_prefix": {**save, "output_dir": str(root / "prefix")},
                "invalid_advance": {**advance, "frames": 0},
                "still_paused": result,
                "resumed_preview": {**advance, "preview": True, "input_preview": True},
                "last_frame": advance,
                "resumed_result": result,
                "save_resumed": {**save, "output_dir": str(root / "resumed")},
                "open_baseline": open_mapping,
                "baseline_prefix": {**advance, "frames": 2},
                "finish_baseline": advance,
                "baseline_result": result,
                "save_baseline": {**save, "output_dir": str(root / "baseline")},
            }
            replies = dict(zip(requests, self.worker_requests(list(requests.values()), root)))
            for step, (metadata, _) in replies.items():
                self.assertEqual(metadata["ok"], step != "invalid_advance", f"{step} {metadata.get('error', '')}")

            def report_for(step):
                return replies[step][0]["workspace"]["report"]

            paused = report_for("paused")
            self.assertEqual((paused["processed_frames"], paused["next_frame"]), (1, 1))
            image_free_preview, pixels = replies["first_frame"]
            self.assertEqual(image_free_preview["workspace"]["preview_kind"], "live_mapping")
            self.assertEqual(image_free_preview["image_bytes"], 0)
            self.assertEqual(pixels, b"")
            prefix = report_for("save_prefix")["exports"]
            self.assertEqual(report_for("still_paused")["exports"], prefix)
            self.assertEqual(report_for("still_paused")["processed_frames"], 1)

            legacy, pixels = replies["baseline_prefix"]
            self.assertEqual(legacy, {"ok": True, "processed_frames": 2, "next_frame": 2, "image_bytes": 0})
            self.assertEqual(pixels, b"")
            live, pixels = replies["resumed_preview"]
            preview = live.pop("workspace")
            width, height = live.pop("width"), live.pop("height")
            self.assertEqual((width, height), (fixture.width, fixture.height))
            self.assertEqual(live["image_bytes"], width * height * 4)
            image = np.frombuffer(pixels, np.uint8).reshape(height, width, 4)
            expected_image = cv2.cvtColor(cv2.imread(str(root / "rgb1.png")), cv2.COLOR_BGR2RGBA)
            np.testing.assert_array_equal(image, expected_image)
            self.assertEqual(preview["mapping_input"],
                             {"index": 1, "timestamp_ns": fixture.manifest["frames"][1]["timestamp_ns"],
                              "camera": "RGB camera"})
            live["image_bytes"] = 0
            self.assertEqual(live, legacy)
            self.assertEqual((preview["kind"], preview["preview_kind"]), ("rgbd_mapping", "live_mapping"))
            self.assertNotIn("preview_frame", preview["report"])
            report, primitives = preview["report"], preview["primitives"]
            self.assertEqual((report["processed_frames"], report["next_frame"], report["accepted_poses"]), (2, 2, 2))
            self.assertEqual(report["exports"], {})
            self.assertIsNone(report["grid_status"])
            self.assertEqual((primitives["frame_id"], primitives["units"]), ("camera0_flu", "meters"))
            self.assertGreater(report["cloud_points"], 4000)
            self.assertGreater(len(primitives["points"]), 0)
            self.assertLessEqual(len(primitives["points"]), 4000)
            np.testing.assert_allclose([point["position"][0] for point in primitives["points"]], 3., atol=.05)
            self.assertEqual(len(primitives["lines"]), 1)
            segment, = primitives["lines"]
            self.assertEqual(segment["start"], [0., 0., 0.])
            self.assertEqual(segment["end"], report["last_pose"]["position"])
            np.testing.assert_allclose(segment["end"], [0., -7 * 3 / 220, 0.], atol=.025)
            self.assertEqual(report["last_pose"]["timestamp_ns"], fixture.manifest["frames"][1]["timestamp_ns"])

            final, pixels = replies["resumed_result"]
            baseline = report_for("baseline_result")
            self.assertTrue(pixels)
            self.assertEqual(final["workspace"]["preview_kind"], "frame")
            report = final["workspace"]["report"]
            self.assertEqual((report["processed_frames"], report["accepted_poses"], report["next_frame"]), (3, 3, None))
            self.assertEqual(report["exports"], {})
            for key in ("processed_frames", "next_frame", "accepted_poses", "cloud_points", "landmark_count", "grid_status"):
                self.assertEqual(report[key], baseline[key], key)
            saved = report_for("save_resumed")["exports"]
            baseline_saved = report_for("save_baseline")["exports"]
            for key in ("ply", "trajectory_tum"):
                self.assertEqual(Path(saved[key]).read_bytes(), Path(baseline_saved[key]).read_bytes(), key)
            with np.load(saved["landmarks_npz"]) as landmarks, np.load(baseline_saved["landmarks_npz"]) as baseline_landmarks:
                for key in ("points", "descriptors"):
                    np.testing.assert_array_equal(landmarks[key], baseline_landmarks[key])
            self.assertNotEqual(saved["directory"], prefix["directory"])
            prefix_metadata = json.loads(Path(prefix["metadata"]).read_text(encoding="utf-8"))
            self.assertEqual((prefix_metadata["processed_frames"], prefix_metadata["next_frame"]), (1, 1))
            self.assertEqual(len(Path(prefix["trajectory_tum"]).read_text(encoding="utf-8").splitlines()), 2)
            ply_header = Path(prefix["ply"]).read_text(encoding="ascii").split("end_header", 1)[0]
            self.assertIn(f"element vertex {paused['cloud_points']}\n", ply_header)
            with np.load(prefix["landmarks_npz"]) as landmarks:
                self.assertEqual(len(landmarks["points"]), paused["landmark_count"])
