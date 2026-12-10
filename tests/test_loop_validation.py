import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.loop_validation import ReferenceRecordings, reference_check
from tools.perception_data import transform


class LoopValidationTests(unittest.TestCase):
    def test_reference_uses_query_to_anchor_direction_and_exact_capture_id(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "frames.jsonl"
            first = {"dataset": "fixture", "scene": "drive", "frame": "one",
                     "timestamp_ns": 100, "ego_timestamp_ns": 100, "timestamp_domain": "clock",
                     "world_from_lidar": transform(np.eye(3), (30, 0, 0)).tolist()}
            second = {**first, "frame": "two", "timestamp_ns": 200, "ego_timestamp_ns": 200,
                      "world_from_lidar": transform(np.eye(3), (33, 0, 0)).tolist()}
            path.write_text("".join(json.dumps(row) + "\n" for row in (first, second)))
            endpoint = {"recording": str(path), "scene": "drive", "frame_id": "one",
                        "timestamp_ns": 100, "timestamp_domain": "clock"}
            pair = {"anchor": endpoint, "query": {**endpoint, "frame_id": "two", "timestamp_ns": 200},
                    "T_anchor_lidar_from_query_lidar": transform(np.eye(3), (3, 0, 0)).tolist()}
            references = ReferenceRecordings()
            self.assertEqual(reference_check(pair, references, 10, 2, 5)["status"], "consistent")
            pair["T_anchor_lidar_from_query_lidar"][0][3] = -3
            bad = reference_check(pair, references, 10, 2, 5)
            self.assertEqual((bad["status"], bad["translation_error_m"]), ("inconsistent", 6.))
            pair["query"]["timestamp_ns"] = 201
            with self.assertRaisesRegex(ValueError, "does not match"):
                reference_check(pair, references, 10, 2, 5)
