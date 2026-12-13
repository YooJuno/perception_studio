import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from tools.monoia_inference import detection_box, frame_metadata, scene_helpers


class MonoiaGeometryTests(unittest.TestCase):
    def setUp(self):
        self.calibration = SimpleNamespace(
            R0=np.eye(3), V2C=np.array([[0., -1., 0., .2], [0., 0., -1., -.3], [1., 0., 0., .4]]))
        self.row = [1, 0, 400, 200, 600, 300, 2, 2, 4, 2.2, 1.7, 10.4, -math.pi / 2, 2.7]

    def test_bottom_center_dimensions_heading_and_unbounded_score(self):
        original = self.row[:]
        box = detection_box(self.row, self.calibration, 3)
        np.testing.assert_allclose(box["center"], [10, -2, -1], atol=1e-12)
        np.testing.assert_allclose(box["size"], [4, 2, 2])
        np.testing.assert_allclose(box["orientation_xyzw"], [0, 0, 0, 1], atol=1e-12)
        self.assertEqual(box["class_name"], "Car")
        self.assertEqual(box["id"], "prediction-3")
        self.assertNotIn("confidence", box)
        self.assertEqual(self.row, original)
        self.row[-1] = .73
        self.assertEqual(detection_box(self.row, self.calibration, 0)["confidence"], .73)
        validate = scene_helpers()[2]
        validate({"schema_version": 1, "type": "SceneSnapshot", "scene_id": "3", "timestamp_ns": 0,
                  "timestamp_domain": "unspecified", "frame_id": "lidar_flu", "units": "meters", "source": "prediction",
                  "provenance": {"producer": "fixture", "model_id": "MonoIA"}, "boxes": [box]})

    def test_invalid_box_geometry_is_rejected(self):
        for index, value in ((6, 0), (7, -1), (0, 1.5), (0, 3), (9, float("nan")), (13, float("inf"))):
            with self.subTest(index=index, value=value):
                row = self.row[:]
                row[index] = value
                with self.assertRaises(ValueError):
                    detection_box(row, self.calibration, 0)

    def test_optional_capture_metadata_keeps_exact_nanoseconds(self):
        self.assertEqual(frame_metadata(None), {})
        clock = {"frame": "000008", "timestamp_ns": 1317042272345808896, "timestamp_domain": "kitti_unix"}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "frames.jsonl"
            path.write_text(json.dumps(clock) + "\n")
            self.assertEqual(frame_metadata(path)["000008"]["timestamp_ns"], clock["timestamp_ns"])
            path.write_text(json.dumps(clock) + "\n" + json.dumps(clock) + "\n")
            with self.assertRaisesRegex(ValueError, "unique"):
                frame_metadata(path)
            for invalid in ({**clock, "timestamp_ns": float(clock["timestamp_ns"])},
                            {**clock, "timestamp_ns": True}, {**clock, "timestamp_ns": 2**63},
                            {**clock, "timestamp_domain": 1}, {**clock, "frame": "../image"}):
                with self.subTest(invalid=invalid):
                    path.write_text(json.dumps(invalid) + "\n")
                    with self.assertRaises(ValueError):
                        frame_metadata(path)


if __name__ == "__main__":
    unittest.main()
