import unittest
import numpy as np
from tools.reverse_tracking import signals, evaluate, visible_labels
from tools.reverse_data import Parts


class ManeuverTests(unittest.TestCase):
    def test_reverse_turn_and_causal_inputs(self):
        from tools.reverse_maneuver import Maneuvers, path

        speeds = np.full(20, -1.0)
        angle = np.full(20, -np.pi / 6)
        points = path(speeds, angle, 2.5)
        self.assertAlmostEqual(points[-1, 2], np.tan(np.pi/6)/2.5)
        self.assertLess(points[-1, 0], -.9)
        self.assertLess(points[-1, 1], 0)

        def runner(future_speed):
            times = range(0,1_041_000,20_000)
            pose = [
                dict(utime=t, pos=[-t*1e-6,0,0], orientation=[1,0,0,0],
                     vel=[-1.0 if t <= 20_000 else future_speed,0,0])
                for t in times
            ]
            steering = [dict(utime=t,value=0.2 if t <= 20_000 else -.7) for t in times]
            monitor = [dict(utime=0,gear_position=1),dict(utime=500_000,gear_position=1)]
            return Maneuvers(pose, steering, monitor, 2.5, 15)

        slower = runner(-.3).sample(20_000)
        faster = runner(-1.2).sample(20_000)
        self.assertEqual(slower["status"], "scored")
        self.assertEqual(slower["bicycle"], faster["bicycle"])
        self.assertNotEqual(slower["replay"], faster["replay"])
        self.assertEqual(runner(-.5).sample(80_000)["status"], "reference_gap")

    def test_stream_rejects_gaps_and_future_inputs(self):
        from tools.reverse_maneuver import Stream

        stream = Stream([dict(utime=100),dict(utime=200_000)])
        self.assertIsNone(stream.previous(99, 60_000))
        self.assertIsNone(stream.previous(199_000, 60_000))
        self.assertIsNone(stream.interpolate([100_000], [[0],[2]]))
        np.testing.assert_array_equal(stream.interpolate([100,200_000], [[0],[2]]), [[0],[2]])


class ReverseTests(unittest.TestCase):
    def test_direction_requires_two_fresh_signals(self):
        monitor = [dict(utime=0, gear_position=1)]

        def sample(t, v):
            return signals(t, monitor, [dict(utime=t, vel=[v, 0, 0])])["direction"]

        self.assertEqual(sample(20, -0.5), "reverse")
        self.assertEqual(sample(20, 0), "slow")
        self.assertEqual(sample(20, 0.5), "unknown")
        self.assertEqual(sample(260001, -0.5), "unknown")
        self.assertEqual(signals(0, monitor, [dict(utime=30001, vel=[-0.5, 0, 0])])["direction"], "unknown")
        monitor[0]["gear_position"] = 7
        self.assertEqual(sample(0, -0.8), "unknown")
        self.assertEqual(sample(0, 0.8), "forward")

    def test_one_to_one_and_no_credit_across_missed_frames(self):
        def prediction(i, kind="car"):
            return dict(id=i, xy=[1.0, 0], kind=kind, views=[dict(box=[0, 0, 10, 10])])

        labels = [dict(kind="car", xy=np.array([1, 0]), token="A", pixel=[10.0, 30.0])]
        r, h = evaluate([prediction(1), prediction(2), prediction(3, "person")], labels, {})
        self.assertEqual((r["matched"], r["kept"], r["switches"]), (1, 0, 0))
        r, h = evaluate([prediction(h["A"])], labels, h)
        self.assertEqual(r["kept"], 1)
        r, h = evaluate([prediction(4)], labels, h)
        self.assertEqual(r["switches"], 1)
        r, h = evaluate([dict(prediction(4), views=[])], labels, h)
        self.assertEqual(len(r["missed"]), 1)
        r, h = evaluate([prediction(5)], labels, h)
        self.assertEqual((r["kept"], r["switches"]), (0, 0))

    def test_labels_outside_front_view_are_excluded(self):
        rows = [
            dict(category="vehicle.car", translation=t, instance_token=str(i))
            for i, t in enumerate([[1, 1, 1], [1, 1, -1], [31, 2, 1], [-1, 0, 1], [0, 10, 0.001]])
        ]
        labels = visible_labels(dict(annotations=rows), np.eye(4), np.eye(4), np.eye(3))
        self.assertEqual([r["token"] for r in labels], ["0"])

    def test_unavailable_camera_ranges_are_rejected(self):
        parts = Parts({})
        parts.blocks = [(50, b"abc")]
        parts.seek(51)
        self.assertEqual(parts.read(2), b"bc")
        with self.assertRaises(ValueError):
            parts.read(3)

    def test_shared_target_in_two_views_scored_once(self):
        labels = [
            dict(kind="car", xy=np.array([1, 0]), token="A", pixel=[1, 4], projections={0: [1, 4], 1: [3, 7]})
        ]
        prediction = dict(
            kind="car",
            id=7,
            xy=[1, 0],
            views=[dict(camera=0, box=[0, 1, 2, 5]), dict(camera=1, box=[0, 2, 4, 8])],
        )
        result, history = evaluate([prediction], labels, {"A": 7}, 6)
        self.assertEqual(result["kept"], 1)
        self.assertEqual(len(result["boxes"]), 1)
        self.assertEqual(result["views"][1]["boxes"][0]["box"], [0, 2, 4, 8])
        result, _ = evaluate([], labels, history, 6)
        self.assertEqual(len(result["missed"]), 1)
        self.assertEqual(result["views"][0]["missed"], [[1, 4]])
        self.assertEqual(result["views"][1]["missed"], [[3, 7]])

    def test_reject_mismatched_camera_zip_member(self):
        import io
        from zipfile import ZipFile, ZIP_DEFLATED
        from tools.reverse_views import extract

        data = io.BytesIO()
        with ZipFile(data, "w", ZIP_DEFLATED) as z:
            z.writestr("front.jpg", b"camera")
            info = z.getinfo("front.jpg")
        self.assertEqual(extract(data.getvalue(), info), b"camera")
        with self.assertRaisesRegex(ValueError, "filename"):
            extract(data.getvalue().replace(b"front.jpg", b"right.jpg"), info)
        with self.assertRaisesRegex(ValueError, "CRC"):
            extract(data.getvalue()[:40], info)

    def test_scaled_boxes_and_sensor_exposure_motion(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        import cv2
        from tools.reverse_tracking import camera_group

        detector = Mock()
        detector.predict.side_effect = lambda image: ([dict(bbox_xyxy=[0, 0, 227.5, 128])], {})
        origin = dict(rotation=[1, 0, 0, 0], translation=[0, 0, 0])
        frame = dict(timestamp=123, pose=origin, annotations=[])
        group = [
            dict(
                pose=dict(origin, translation=[i, 0, 0]),
                calibration=dict(origin, camera_intrinsic=np.eye(3)),
                filename="test.jpg",
            )
            for i in range(6)
        ]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "views").mkdir()
            (root / "mosaic").mkdir()
            cv2.imwrite(str(root / "views/test.jpg"), np.zeros((256, 455, 3), dtype=np.uint8))
            model, labels = camera_group(frame, root, detector, group)
            self.assertEqual(labels, [])
            self.assertEqual(cv2.imread(str(root / "mosaic/123.jpg")).shape, (512, 1365, 3))
            sensor = model["cameras"][3]
            np.testing.assert_allclose(sensor["detections"][0]["bbox_xyxy"], [0, 0, 800, 450])
            np.testing.assert_allclose(sensor["T_camera_source"][:3, 3], [-3, 0, 0])
