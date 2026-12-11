import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.loop_validation import ReferenceRecordings, reference_check
from tools.perception_data import transform
from tools.pose_graph import reference_metrics, reference_positions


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

    def test_shared_world_allows_revisit_validation_and_detects_session_offset(self):
        with TemporaryDirectory() as directory:
            nodes, endpoints, known_poses = [], [], []
            for capture, time in (("reference", 0), ("revisit", 10)):
                manifest = Path(directory) / (capture + ".jsonl")
                rows = []
                for index, point in enumerate(((0, 0, 0), (1, 0, 0), (0, 1, 0)), 1):
                    pose = transform(np.eye(3), point)
                    frame = {"dataset": "boreas", "scene": capture, "frame": str(index),
                             "timestamp_ns": time + index, "ego_timestamp_ns": time + index,
                             "timestamp_domain": "clock", "reference_world_frame": "shared_enu",
                             "world_from_lidar": pose.tolist()}
                    rows.append(frame)
                    nodes.append((str(manifest), capture, str(index), time + index, "clock"))
                    known_poses.append(pose)
                manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
                endpoints.append({"recording": str(manifest), "scene": capture, "frame_id": "1",
                                  "timestamp_ns": time + 1, "timestamp_domain": "clock"})

            pair = {"anchor": endpoints[0], "query": endpoints[1],
                    "T_anchor_lidar_from_query_lidar": np.eye(4).tolist()}
            self.assertEqual(reference_check(pair, ReferenceRecordings(), 10, 2, 5)["status"], "consistent")
            known = np.stack(known_poses)
            drifted = known.copy()
            drifted[3:, 2, 3] += 4.
            results = reference_metrics(reference_positions(nodes), known, drifted)
            self.assertTrue(all(row["optimized_ape_rmse_m"] < 1e-6 for row in results[:2]))
            self.assertEqual(results[-1]["scope"], "shared_world")
            self.assertAlmostEqual(results[-1]["optimized_ape_rmse_m"], 2., places=5)

            rows[0].pop("reference_world_frame")
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(reference_check(pair, ReferenceRecordings(), 10, 2, 5)["reason"],
                             "independent_world_frames")
