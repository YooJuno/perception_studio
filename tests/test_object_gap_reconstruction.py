import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import object_gap_reconstruction as gap


def row(n, translation=0, ego=0, flip=False):
    pose = np.eye(4)
    pose[0, 3] = ego
    return {
        "timestamp_ns": 10**18 + n,
        "timestamp_domain": "clock",
        "frame": str(n),
        "world_from_lidar": pose.tolist(),
        "class_name": "car",
        "status": "measured",
        "evidence": "observed",
        "points": 3,
        "box_lidar": {
            "center_m": [translation, 0, 0],
            "orientation_xyzw": [0, 0, 1, 0] if flip else [0, 0, 0, 1],
        },
    }


class GapTests(unittest.TestCase):
    def test_moving_lidar_unequal_timing_and_axis_flip(self):
        left, right = row(0, 10), row(4, 12, 6, flip=True)
        points = np.array([[1.0, 0.0, 0.0]])
        # Box world x = 12 at t=1. Sensor x=2, original LiDAR box x=9.
        template, prediction, pose = gap.reconstruct(left, right, points, -points, row(1, 9, 2))
        np.testing.assert_allclose(template, [[1.0, 0.0, 0.0]] * 2)
        np.testing.assert_allclose(prediction, [[2.0, 0.0, 0.0]] * 2)
        np.testing.assert_allclose(pose[:3, 3], [1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            gap.reconstruct(left, right, points, points, row(4))

    def test_contiguous_scan_order_and_clock(self):
        rows = [row(0), row(1), row(2), row(3)]
        for r in rows[1:3]:
            r.update(status="unmeasured", visibility={})
        order = {str(i): i for i in range(4)}
        self.assertEqual(list(gap.brackets(rows, order)), [(0, 3)])
        self.assertFalse(list(gap.brackets(rows[:-1], order)))
        self.assertFalse(list(gap.brackets(rows, {**order, "3": 4})))
        rows[2]["timestamp_domain"] = "other"
        self.assertFalse(list(gap.brackets(rows, order)))

    def test_weak_ambiguous_and_same_class_id_switch(self):
        cats = {17: "vehicle.car", 23: "flat.driveable_surface"}
        self.assertEqual(gap.dominant([17007] * 3 + [23000] * 2, cats, "car"), 17007)
        for codes in [[17007] * 2, [17000] * 5, [17007] * 3 + [17002] * 3, [23001] * 4]:
            self.assertIsNone(gap.dominant(codes, cats, "car"))
        codes = np.array([17007, 17008])
        points = np.zeros((2, 3))
        for a, b, status in [
            (None, 17007, "uncertain"),
            (17007, 17008, "id_change"),
            (17009, 17009, "no_returns"),
        ]:
            result = gap.assess(a, b, codes, points, points, points)
            self.assertEqual(result["status"], status)
            self.assertNotIn("recovered_hits", result)
        result = gap.assess(17007, 17007, codes, points, points + 1, points)
        self.assertEqual((result["observed"], result["original_hits"], result["recovered_hits"]), (1, 0, 1))

    def test_preview_flags_follow_reference_sampling(self):
        points = np.column_stack((np.arange(4097), np.zeros((4097, 2))))
        codes = np.full(len(points), 17007)
        assessment = gap.assess(17007, 17007, codes, points, points[::2], points[1::2])
        self.assertEqual((assessment["original_hits"], assessment["recovered_hits"]), (2049, 2048))
        sampled = np.array(assessment["reference"])
        flags = np.array(assessment["reference_matches"])
        np.testing.assert_array_equal(flags[:, 0], sampled[:, 0] % 2 == 0)
        np.testing.assert_array_equal(flags[:, 1], sampled[:, 0] % 2 == 1)

    def test_no_gap_points_in_prediction_and_changed_scan_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "objects").mkdir()
            frames, rows = [], []
            for n in range(3):
                path = root / f"{n}.bin"
                np.full((3, 4), n, dtype="<f4").tofile(path)
                r = row(n)
                frames.append(
                    dict(
                        dataset="kitti-raw",
                        scene="s",
                        frame=str(n),
                        lidar=str(path),
                        timestamp_ns=r["timestamp_ns"],
                        timestamp_domain="clock",
                    )
                )
                r.update(source_scan=str(path), source_scan_sha256=gap.purity.digest(path))
                if n == 1:
                    r.update(status="unmeasured", evidence="predicted_gap", points=0, visibility={})
                    path.unlink()
                else:
                    np.save(root / f"{n}.npy", np.arange(3))
                    r["source_point_indices"] = f"{n}.npy"
                rows.append(r)
            manifest = root / "frames.jsonl"
            manifest.write_text("".join(json.dumps(f) + "\n" for f in frames))
            index = dict(
                type="ObjectClouds",
                schema_version=1,
                frame_id="object",
                units="meters",
                source_recording=str(manifest),
                source_manifest_sha256=gap.purity.digest(manifest),
                tracks=[dict(scene="s", observations=rows)],
            )
            (root / "objects/index.json").write_text(json.dumps(index))
            result = gap.build(root)["frames"][0]
            self.assertEqual(result["points"], 6)
            self.assertEqual(result["status"], "unverified")
            (root / "0.bin").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "scan changed"):
                gap.build(root)
