"""Verify BOP definitions, symmetry offsets, all-vertex loading and provenance."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from study_pose_metrics import distances, symmetries, ply_vertices, PoseMetrics


class PoseMetricTests(unittest.TestCase):
    def test_matches_pinned_upstream_definitions_with_offset_and_combined_symmetries(self):
        data = json.loads((Path(__file__).parent / "fixtures/bop_pose_metric_cases.json").read_text())
        scale = data["scale_m"]
        points = np.array(data["points_model_units"]) * scale
        estimated, reference = np.array(data["estimated_model_units"]), np.array(data["reference_model_units"])
        estimated[:3, 3] *= scale; reference[:3, 3] *= scale
        for case in data["cases"]:
            with self.subTest(case=case["name"]):
                equivalents = symmetries(case["model_info"], scale)
                self.assertEqual(len(equivalents), case["symmetry_count"])
                errors = distances(points, estimated, reference, data["K"], equivalents)
                for name, expected in case["expected"].items():
                    self.assertAlmostEqual(errors[name], expected, delta=1e-10)

    def test_ply_binary_byte_order_and_ascii_keep_every_vertex(self):
        points = np.array([(1, 2, 3), (4, 5, 6), (-7, 8, 9)], dtype=float)
        with tempfile.TemporaryDirectory() as temporary:
            for kind, dtype in (("binary_little_endian", "<f4"), ("binary_big_endian", ">f4"), ("ascii", None)):
                path = Path(temporary) / (kind + ".ply")
                header = f"ply\nformat {kind} 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
                body = "\n".join(" ".join(str(v) for v in row) for row in points).encode() if dtype is None else points.astype(dtype).tobytes()
                path.write_bytes(header.encode() + body)
                np.testing.assert_array_equal(ply_vertices(path), points)
            path.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 2000001\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
            with self.assertRaisesRegex(ValueError, "bounded"):
                ply_vertices(path)

    def test_hash_changes_fail_and_behind_camera_projection_is_unavailable(self):
        points = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]])
        pose = np.eye(4); pose[2, 3] = -1
        result = distances(points, pose, pose, np.eye(3), [np.eye(4)])
        self.assertEqual(result["mssd_m"], 0)
        self.assertIsNone(result["mspd_px"])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "obj_000001.ply"
            path.write_text("changed")
            report = {"dataset": {"object_id": 1}, "inference": {"inputs": {"model_scale_m": .001,
                "files": {"model": {"path": str(path), "sha256": hashlib.sha256(b"original").hexdigest()}}}}}
            failed = PoseMetrics().score(report)
            self.assertEqual(failed["status"], "unavailable")
            self.assertIn("changed", failed["reason"])


if __name__ == "__main__":
    unittest.main()
