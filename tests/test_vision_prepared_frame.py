import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VISION = ROOT / "modules/vision"


class VisionPreparedFrameTests(unittest.TestCase):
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

            (opened, rejected_image, rejected_scene, wrong_identity, missing_identity, invalid_identity,
             unchanged, exported, cleared, rejected_export) = replies
            self.assertEqual(opened[0]["source"]["input_path"], str(first.resolve()))
            self.assertEqual(opened[0]["frame"]["index"], 0)
            self.assertEqual(len(opened[1]), 8 * 12 * 4)
            self.assertEqual(opened[0]["workspace"]["kind"], "scene")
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
