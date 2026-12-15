import unittest
import cv2
import numpy as np

from tools.parking_markings import detect
from tools.parking_sequence import closest, reference, reference_geometry
from tools.parking_geometry_scores import geometry_error
from tools.parking_tracks import motion_prior, associate, registration, update, link, warp


def entrance(x=0.0):
    return dict(polygon=[[x, 2.0], [x + 100.0, 2.0]], state=0)


class SequenceTests(unittest.TestCase):
    def test_crop_reference_and_incomplete_labels(self):
        marks = [[47, 186], [677, 816], [0, 0]]
        labels = dict(slots=[[1, 2, 1, 90], [3, 1, 1, 90]], marks=marks)
        np.testing.assert_allclose(reference(labels), [[[0, 0], [300, 300]]])
        for idx in [0, 4]:
            self.assertIsNone(reference(dict(marks=marks, slots=[[1, idx, 1, 90]])))

    def test_directed_shape_and_incomplete_side_labels(self):
        labels = dict(marks=[[47, 500, 47, 250], [247, 500, 247, 250]], slots=[[1, 2, 1, 90]])
        entries, shapes = reference_geometry(labels)
        self.assertEqual(shapes[0][:2], entries[0])
        error = geometry_error(shapes[0], shapes[0], 45)
        self.assertEqual(error, dict(direction_deg=0, width_m=0))
        other = np.asarray(shapes[0])
        other[2:, 1] = 2 * other[0, 1] - other[2:, 1]
        self.assertEqual(geometry_error(other, shapes[0], 45)["direction_deg"], 180)
        labels["slots"][0][-1] = 45
        self.assertEqual(reference_geometry(labels), (entries, [None]))

    def test_wheel_data_missing_and_reverse(self):
        rows = np.array([[1, -4], [11, 4]])
        self.assertEqual(closest(rows, 6, 5)[0], -4)
        self.assertIsNone(closest(rows, 6, 4))
        self.assertIsNone(closest(rows, 17, 5))

    def test_vehicle_motion_direction_and_missing_data(self):
        for direction in (-1, 1):
            start = dict(timestamp_ns=0, wheel=[direction * 3.6] * 4, gyro_z=0.0)
            end = dict(start, timestamp_ns=100_000_000)
            prior = motion_prior(start, end, 45)
            np.testing.assert_allclose(warp([299.5, 299.5], prior), [299.5, 299.5 + direction * 4.5])
        for change in (
            dict(gyro_z=None),
            dict(wheel=None),
            dict(wheel=[3, -3, 0, 0]),
            dict(timestamp_ns=220_000_000),
            dict(gyro_z=20.0),
        ):
            self.assertIsNone(motion_prior(start, dict(end, **change), 45))

    def test_no_marks_on_featureless_surface(self):
        blank = np.zeros((600, 600), np.uint8)
        self.assertEqual(detect(blank, 45), [])
        self.assertIsNone(registration(blank, blank))

    def test_recovers_moving_texture_without_ego_silhouette(self):
        rng = np.random.default_rng(22)
        prev = rng.integers(0, 256, size=(600, 600), dtype=np.uint8)
        curr = cv2.warpAffine(prev, np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 8.0]]), (600, 600))
        m = registration(prev, curr)
        self.assertIsNotNone(m)
        np.testing.assert_allclose(warp([[100, 100]], m), [[103, 108]], atol=0.5)

    def test_association_is_directed_and_one_to_one(self):
        a = entrance()["polygon"]
        self.assertEqual(associate([a, a], [a, a[::-1]], 5), [(0, 0)])
        self.assertEqual(associate([a], [entrance(5.001)["polygon"]], 5), [])

    def test_motion_gap_recovery_expiry_and_reset(self):
        shift = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 0.0]])
        live, n = update({}, [entrance()], 0, None, 1, 2)
        live, n = update(live, [], 100_000_000, shift, n, 2)
        obj = entrance(20)
        live, n = update(live, [obj], 200_000_000, shift, n, 2)
        self.assertEqual(obj["id"], 1)
        self.assertTrue(obj["recovered"])
        other = entrance(30)
        live, n = update(live, [other], 700_000_001, shift, n, 2)
        self.assertEqual(other["id"], 2)
        last = entrance(30)
        update(live, [last], 800_000_000, None, n, 2)
        self.assertEqual(last["id"], 3)

    def test_incomplete_labels_do_not_reset_tracking_or_count_as_negatives(self):
        rows = [
            dict(
                timestamp_ns=i * 100_000_000,
                truth=None if i == 1 else [entrance()["polygon"]],
                detected=[entrance()],
            )
            for i in range(3)
        ]
        rows[1]["detected"][0]["state"] = 1
        report = link(rows, [None, np.eye(2, 3), np.eye(2, 3)], 45)
        self.assertEqual(report["predictions"], 2)
        self.assertEqual(report["excluded"], 1)
        self.assertEqual(report["tracks"], 1)
        self.assertEqual(report["flips"], 2)
        self.assertEqual(report["precision"], 1.0)
