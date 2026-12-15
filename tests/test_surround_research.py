import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from tools.surround_near_field import ground_plane, evaluate_near_field

from tools.parking_data import TestArchive, TOTAL
from tools.parking_vision import score
from tools.surround_depth import load_scan, project, refine
from tools.surround_motion import twists, integrate, compare
from tools.surround_observations import observations
from tools.surround_semantics import paint


class NearFieldTests(unittest.TestCase):
    def test_sloped_ground_and_height_band(self):
        x, y = np.meshgrid(np.linspace(-10, 10, 85), np.linspace(-5, 5, 41))
        z = .07*x + .035*y + .02
        xyz = np.c_[x.ravel(), y.ravel(), z.ravel()]
        obstacle = np.array([[6., .2, .07 * 6 + .035 * .2 + .02 + .45]])
        points = np.vstack((xyz, obstacle))
        marked = np.r_[np.full(len(xyz), 24), 9]
        road = marked == 24
        np.testing.assert_allclose(ground_plane(points, road), [.07,.035,.02], atol=1e-8)
        result = evaluate_near_field(points, road, marked)
        self.assertEqual(result["front"]["ground"][:3], [1,0,0])
        self.assertGreater(result["front"]["ego"][1], 0)
        self.assertIsNone(ground_plane(points, np.zeros(len(points), bool)))


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.array(
            [[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0]]
        )
        self.box = dict(class_name="person", bbox_xyxy=[45.0, 40.0, 55.0, 70.0], confidence=0.8)
        self.camera = dict(
            K=[[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]],
            image_size=[100, 100],
            T_camera_source=np.linalg.inv(self.pose),
            detections=[self.box],
        )
        self.frame = dict(world_from_ego=np.eye(4), world_from_lidar=np.eye(4), cameras=[self.camera])

    def test_depth_rejects_single_return_and_outlier(self):
        xyz = np.array(
            [[6.0, 0.01, 1.1], [6.0, 0.03, 1.2], [6.0, -0.03, 1.3], [14.0, 0.0, 1.2], [-1.0, 0.0, 1.0]]
        )
        pixels = project(xyz, self.camera)
        self.assertEqual(len(pixels), 4)
        self.assertIsNone(refine(self.camera, self.pose, self.box, pixels[:1]))
        camera = observations(self.frame)
        fused = observations(self.frame, xyz)
        self.assertAlmostEqual(camera[0]["xy"][0], 10.0)
        self.assertAlmostEqual(fused[0]["xy"][0], 6.16, places=2)
        self.assertEqual(fused[0]["views"][0]["returns"], 3)
        self.assertNotIn("uv", camera[0]["views"][0])
        self.assertAlmostEqual(observations(self.frame, xyz[:1])[0]["xy"][0], 10.0)

    def test_scan_shape_and_occupancy_precedence(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "scan.bin"
            self.frame["lidar"] = file
            file.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                load_scan(self.frame)
            np.array([[6, 0, 0, 0, 0], [6, 0, 1, 0, 0], [9, 0, 0, 0, 0]], dtype="<f4").tofile(file)
            self.assertEqual(len(load_scan(self.frame)), 1)
            grid = paint(self.frame, [np.zeros((100, 100), dtype=np.uint8)])
            self.assertEqual(grid[240, 300], 2)
            self.assertEqual(grid[210, 300], 1)
            self.assertEqual(grid[211, 300], 0)
            sidewalk = paint(self.frame, [np.ones((100, 100), dtype=np.uint8)])
            self.assertEqual(sidewalk[210, 300], 0)


class VehicleTests(unittest.TestCase):
    def test_four_wheel_ackermann_and_reverse(self):
        length, width = 2.6, 1.6
        v = 5.0
        curvature = 0.1
        front = np.hypot(1 - np.array([1, -1]) * width / 2 * curvature, length * curvature)
        speeds = v * np.array([[*front, 0.92, 1.08]])
        for direction in (-1, 1):
            for x in twists(direction * speeds, np.array([np.arctan(length * curvature)]), length, width):
                np.testing.assert_allclose(x[0], direction * np.array([5, 0.5]), atol=1.0e-7)
                path = integrate(np.array([np.pi]), x)
                np.testing.assert_allclose(path[-1], [direction * 10, 10, direction * np.pi / 2], atol=1.0e-7)
        straight = integrate(np.array([1.0]), np.array([[3.0, 0.0]]))
        np.testing.assert_allclose(straight[-1], [3, 0, 0])

    def test_gap_at_first_pose_is_not_interpolated(self):
        samples = [
            dict(utime=us, steer_corrected=0, **{k + "_wheel_speed": 100 for k in ("FL", "FR", "RL", "RR")})
            for us in (0, 900000, 1000000)
        ]
        rows = [dict(timestamp_ns=t * 1000) for t in (1000, 990000)]
        with self.assertRaisesRegex(ValueError, "CAN gap"):
            compare(rows, samples, {})


class ParkingTests(unittest.TestCase):
    def test_orientation_uses_matched_order_and_excludes_unmatched(self):
        from tools.parking_geometry import score_angles

        row = dict(group="outdoor-slanted", angles=[129, 67, 90, 90],
                   truth_angles=[77, 125, 67], pairs=[[0, 1], [1, 0], [3, 2]])
        data = dict(frames=[row], metrics={"All": {}, "outdoor-slanted": {}})
        score_angles(data)
        self.assertEqual(row["angle_errors"], [3])
        for key in ("All", "outdoor-slanted"):
            self.assertEqual(data["metrics"][key]["angles"], dict(matched=3, within_10=2, total_error=37))

    def test_one_match_per_stall(self):
        self.assertEqual(len(score([1, 1, 2], [1, 2], lambda p, g: p == g)), 2)
        self.assertEqual(score([1], [2], lambda p, g: p == g), [])
        self.assertEqual(score([], [], None), [])

    def test_archive_refuses_training_range(self):
        stream = TestArchive(io.BytesIO(b"test"), b"index")
        self.assertEqual(stream.read(4), b"test")
        stream.seek(-5, 2)
        self.assertEqual(stream.read(2), b"in")
        self.assertEqual(stream.read(), b"dex")
        self.assertEqual(stream.tell(), TOTAL)
        stream.seek(500000000)
        with self.assertRaisesRegex(ValueError, "test split"):
            stream.read(32)

    def test_preview_balances_conditions_without_annotations(self):
        from tools.parking_vision import sample_conditions
        from collections import Counter

        rows = [(str(i), str(i % 6)) for i in range(84)]
        result = sample_conditions(rows)
        self.assertEqual(len(set(result)), 12)
        self.assertEqual(Counter(group for _, group in result), {str(i): 2 for i in range(6)})

    def test_occupancy_excludes_ego_and_missing_labels(self):
        from tools.parking_occupancy import evaluate_occupancy
        import zipfile
        from scipy.io import savemat
        from unittest.mock import patch

        points = np.array([[20.0, 5.0], [30.0, 10.0], [40.0, 10.0], [50.0, 10.0], [60.0, 10.0]])
        labels = dict(marks=points, slots=np.array([[1, 2, 0, 90], [2, 3, 1, 90], [3, 4, 2, 90]]))
        blob = io.BytesIO()
        savemat(blob, labels)
        inner = io.BytesIO()
        with zipfile.ZipFile(inner, "w") as z:
            z.writestr("ps2.0/testing_vps/all/0001.mat", blob.getvalue())
        outer = io.BytesIO()
        with zipfile.ZipFile(outer, "w") as z:
            z.writestr("annotation_vps/ps2.0.zip", inner.getvalue())
        frame = dict(
            image="0001.jpg",
            group="test",
            pairs=[[i, i] for i in range(4)],
            truth=[((points[i : i + 2] - 0.5) / 600).flatten() for i in range(4)],
            occupancy=[dict(state=s) for s in (1, 0, 0, 1)],
        )
        report = dict(frames=[frame], metrics={"All": {}, "test": {}})
        with patch("tools.parking_occupancy.acquire", return_value=outer):
            evaluate_occupancy(None, report)
        self.assertEqual(frame["errors"], [0, 1])
        for group in ("All", "test"):
            metric = report["metrics"][group]["occupancy"]
            self.assertEqual(
                [metric[k] for k in ("classified", "excluded", "false_free", "false_busy")], [2, 2, 1, 1]
            )
