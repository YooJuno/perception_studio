import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.pose_graph import align_components, approved_edges, execute, graph_edges, loop_metrics, optimize
from tools.pose_graph_impact import evaluate


def poses_at(*values):
    poses = np.repeat(np.eye(4)[None], len(values), axis=0)
    poses[:, 0, 3] = values
    return poses


class PoseGraphTests(unittest.TestCase):
    def test_two_odometry_origins_join_and_refine_with_only_approved_edges(self):
        poses = poses_at(0., 1., 2.1, 0., 1., 2.)
        recording = Path.cwd() / "fixture.jsonl"
        nodes = [(str(recording), "scene", str(i), i, "clock") for i in range(len(poses))]

        def loop(a, b, distance):
            def capture(index):
                return {"recording": str(recording), "scene": "scene", "frame_id": str(index),
                        "timestamp_ns": index, "timestamp_domain": "clock"}
            return {"anchor": capture(a), "query": capture(b),
                    "T_anchor_lidar_from_query_lidar": poses_at(distance)[0].tolist()}

        candidates = [loop(0, 3, .1), loop(2, 5, .1), loop(1, 4, 50.)]
        revision = {"type": "ReviewedLoopClosures", "schema_version": 1,
                    "original_review": {"type": "LoopClosureReview", "schema_version": 1,
                                        "candidates": candidates},
                    "decisions": ["approved", "approved", "rejected"], "approved_candidates": candidates[:2]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "loops.json"
            path.write_text(json.dumps(revision))
            self.assertEqual(approved_edges(path), candidates[:2])
            segments = [[0, 1, 2], [3, 4, 5]]
            odometry, edges = graph_edges(poses, nodes, segments, approved_edges(path))
            initial, seed = align_components(poses, segments, edges)
            self.assertEqual(seed, [0])
            solved, info = optimize(initial, odometry, edges, (.1, .03, .25, .06))
            self.assertTrue(info.success)
            np.testing.assert_allclose(solved[0], poses[0])
            self.assertLess(sum(x["translation_m"] for x in loop_metrics(solved, edges)),
                            sum(x["translation_m"] for x in loop_metrics(initial, edges)))

            revision["approved_candidates"].append(candidates[2])
            path.write_text(json.dumps(revision))
            with self.assertRaisesRegex(ValueError, "approved loop selection"):
                approved_edges(path)

    def test_disconnected_odometry_cannot_be_implicitly_merged(self):
        poses = poses_at(0., 1., 0., 1.)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            align_components(poses, [[0, 1], [2, 3]], [(0, 1, poses_at(1.)[0])])

    def test_impact_preserves_candidate_numbers_and_detects_a_bridge(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            recording = root / "frames.jsonl"
            captures = [{"recording": str(recording), "scene": "drive", "frame_id": str(index),
                         "timestamp_ns": index + 1, "timestamp_domain": "clock"} for index in range(4)]
            recording.write_text("".join(json.dumps({**row, "frame": row["frame_id"]}) + "\n" for row in captures))
            estimates = [root / "prior.csv", root / "revisit.csv"]
            for segment, output in enumerate(estimates):
                with output.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("timestamp_ns", "status", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"))
                    writer.writerow((2 * segment + 1, "Origin", 0, 0, 0, 0, 0, 0, 1))
                    writer.writerow((2 * segment + 2, "Registered", 1, 0, 0, 0, 0, 0, 1))

            def candidate(anchor, query, x):
                return {"anchor": captures[anchor], "query": captures[query],
                        "T_anchor_lidar_from_query_lidar": poses_at(x)[0].tolist()}

            bridge, rejected, bad = candidate(0, 2, .1), candidate(1, 3, .1), candidate(0, 1, 4.)
            revision = {"type": "ReviewedLoopClosures", "schema_version": 1,
                        "original_review": {"type": "LoopClosureReview", "schema_version": 1,
                                            "candidates": [bridge, rejected, bad]},
                        "decisions": ["approved", "rejected", "approved"], "approved_candidates": [bridge, bad]}
            review = root / "loops.json"
            review.write_text(json.dumps(revision))
            graph = root / "graph"
            execute(review, [(recording, path) for path in estimates], graph, (.1, .03, .25, .06))
            baseline_file = (graph / "optimized.csv").read_bytes()
            tested = evaluate(graph)["candidates"]
            self.assertEqual([(row["candidate"], row["status"]) for row in tested],
                             [(1, "disconnects_graph"), (3, "evaluated")])
            self.assertAlmostEqual(tested[1]["held_out_residual"]["translation_m"], 3., places=5)
            self.assertEqual(tested[1]["reference_position_checks"], [])
            self.assertEqual(evaluate(graph, 3)["candidates"], [tested[1]])
            self.assertEqual((graph / "optimized.csv").read_bytes(), baseline_file)
            with self.assertRaisesRegex(ValueError, "approved candidate"):
                evaluate(graph, 2)
            revision["decisions"] = ["rejected", "approved", "approved"]
            revision["approved_candidates"] = [rejected, bad]
            review.write_text(json.dumps(revision))
            with self.assertRaisesRegex(ValueError, "approvals changed"):
                evaluate(graph)
