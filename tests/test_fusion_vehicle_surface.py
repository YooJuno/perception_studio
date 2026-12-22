import unittest

import numpy as np

from tools.camera_cuboid_projection import image_box
from tools.fusion_moving_surface import firing_offsets
from tools.fusion_tracker import FusionTracker, TrackerPolicy


WORLD = np.eye(4)
LAST_LIDAR = 500_000_000
SCAN = 1_000_000_000
RETURNS = np.column_stack((np.full(6, 8.2), np.linspace(-.55, .55, 6), np.zeros(6)))


def vehicle(x=10., *, identity="lidar-0", kind="car"):
    return dict(id=identity, center=[x, 0., 0.], orientation_xyzw=[0., 0., 0., 1.],
                size=[4., 2., 2.], class_name=kind, confidence=.9, camera_recovered=False)


def tracker(enabled=True):
    tracking = FusionTracker(TrackerPolicy(vehicle_surface_update=enabled, global_assignment=True))
    tracking.scan(0, [vehicle()], WORLD)
    tracking.scan(LAST_LIDAR, [vehicle()], WORLD)
    return tracking


def camera(tracking, stamp, *, score=.93, clipped=False):
    view = dict(camera_id="front", timestamp_ns=stamp, image_size=(100, 80),
                T_camera_source=[[0., 1., 0., 0.], [0., 0., -1., 0.],
                                 [1., 0., 0., 0.], [0., 0., 0., 1.]],
                K=[[90., 0., 50.], [0., 90., 40.], [0., 0., 1.]])
    box = image_box(tracking.live[0].output(), view)
    if clipped:
        # The hit fits differently at the edge of a camera image.
        view["image_size"] = (int(box[2]) + 1, 80)
    view["detections"] = [dict(bbox_xyxy=box.tolist(), class_name="car", confidence=score)]
    tracking.camera(view, WORLD)


class VehicleSurfaceTests(unittest.TestCase):
    def test_updates_range_once_and_retains_id_and_full_measurement_history(self):
        tracking = tracker()
        camera(tracking, SCAN - 20_000_000)
        before = tracking.live[0].cov[0, 0]
        (row,), detected = tracking.scan(SCAN, [], WORLD, points=RETURNS)
        track = tracking.live[0]
        observation = row["vehicle_surface"]
        self.assertFalse(detected)
        self.assertEqual(row["id"], "track-1")
        self.assertFalse(row["coasting"])
        self.assertEqual(row["size"], vehicle()["size"])
        self.assertEqual(row["orientation_xyzw"], vehicle()["orientation_xyzw"])
        self.assertEqual(track.last_lidar, LAST_LIDAR)
        self.assertEqual(track.hits, 2)
        self.assertEqual(track.motion_hits, 2)
        self.assertEqual(observation["camera"], row["camera_evidence"][0]["camera"])
        self.assertEqual(observation["camera_age_ms"], 20.)
        self.assertEqual(observation["returns"], 6)
        self.assertAlmostEqual(observation["residual_m"], .2, places=3)
        self.assertGreater(row["center"][0], 10.1)
        self.assertEqual(row["center"][1:], [0., 0.])
        self.assertLess(track.cov[0, 0], before)

        later = SCAN + 100_000_000
        camera(tracking, later - 20_000_000)
        (prediction,), _ = tracking.scan(later, [], WORLD, points=RETURNS)
        self.assertTrue(prediction["coasting"])
        self.assertNotIn("vehicle_surface", prediction)
        (measured,), _ = tracking.scan(SCAN + 200_000_000, [vehicle()], WORLD, points=RETURNS)
        self.assertNotIn("vehicle_surface", measured)
        self.assertEqual(tracking.live[0].hits, 3)
        next_scan = SCAN + 700_000_000
        camera(tracking, next_scan - 20_000_000)
        (next_measurement,), _ = tracking.scan(next_scan, [], WORLD, points=RETURNS)
        self.assertIn("vehicle_surface", next_measurement)

    def test_rejects_missing_sensor_support_foreground_and_background(self):
        for name, kwargs, points in (
            ("no camera", None, RETURNS),
            ("stale camera", {"stamp": SCAN - 76_000_000}, RETURNS),
            ("low image confidence", {"score": .7}, RETURNS),
            ("clipped view", {"clipped": True}, RETURNS),
            ("no lidar", {}, None),
            ("too few returns", {}, RETURNS[:4]),
            ("too narrow", {}, RETURNS * [1., .3, 1.]),
            ("foreground", {}, np.vstack([RETURNS, RETURNS[:4] * .7])),
            ("background", {}, np.vstack([RETURNS, RETURNS[:4] * 1.7])),
        ):
            with self.subTest(case=name):
                tracking = tracker()
                if kwargs is not None:
                    when = {"stamp": SCAN - 20_000_000, **kwargs}
                    camera(tracking, **when)
                (row,), detected = tracking.scan(SCAN, [], WORLD, points=points)
                self.assertFalse(detected)
                self.assertTrue(row["coasting"])
                self.assertNotIn("vehicle_surface", row)

    def test_full_detection_and_another_measured_vehicle_take_precedence(self):
        for kind in ("car", "truck"):
            with self.subTest(kind=kind):
                tracking = tracker()
                camera(tracking, SCAN - 20_000_000)
                rows, detected = tracking.scan(SCAN, [vehicle(kind=kind)], WORLD, points=RETURNS)
                self.assertEqual(len(detected), 1)
                self.assertEqual(detected[0]["class_name"], kind)
                self.assertTrue(all("vehicle_surface" not in row for row in rows))

    def test_disabled_policy_keeps_coasting_with_same_inputs(self):
        tracking = tracker(enabled=False)
        camera(tracking, SCAN - 20_000_000)
        (row,), _ = tracking.scan(SCAN, [], WORLD, points=RETURNS)
        self.assertTrue(row["coasting"])
        self.assertNotIn("vehicle_surface", row)

    def test_fast_vehicle_keeps_motion_estimate_during_gap(self):
        tracking = tracker()
        tracking.live[0].state[3] = 8.
        camera(tracking, SCAN - 20_000_000)
        (row,), _ = tracking.scan(SCAN, [], WORLD, points=RETURNS + [4., 0., 0.])
        self.assertTrue(row["coasting"])
        self.assertNotIn("vehicle_surface", row)
        self.assertAlmostEqual(row["center"][0], 14.)

    def test_return_clock_requires_intact_firing_columns(self):
        rings = np.tile(np.arange(32, dtype=float), 1080)
        offsets = firing_offsets(rings).reshape(-1, 32)
        self.assertTrue(np.all(offsets == offsets[:, :1]))
        self.assertAlmostEqual(offsets[0, 0], -.050)
        self.assertAlmostEqual(offsets[540, 31], -.025)
        self.assertAlmostEqual(offsets[-1, 31], -.050 / 1080)
        self.assertIsNone(firing_offsets(rings[:-1]))
        rings[31] = 0.
        self.assertIsNone(firing_offsets(rings))

    def test_moving_surface_updates_horizontal_position_at_sweep_end(self):
        offsets = np.linspace(-.039, -.021, 12)
        surface = np.column_stack((np.full(12, -1.8), np.linspace(-.64, .64, 12), np.zeros(12)))
        reference_returns = surface + [16.5, 0., 0.] + offsets[:, None] * [9., 0., 0.]
        for name in ("timed", "disabled", "wrong camera phase", "no reference"):
            with self.subTest(case=name):
                policy = TrackerPolicy(vehicle_surface_update=True, vehicle_surface_motion=name != "disabled")
                tracking = FusionTracker(policy)
                tracking.scan(0, [vehicle(12.)], WORLD)
                tracking.scan(LAST_LIDAR // 2, [vehicle(14.25)], WORLD)
                tracking.scan(LAST_LIDAR, [vehicle(16.5)], WORLD, points=reference_returns,
                              point_offsets=None if name == "no reference" else offsets)
                camera(tracking, SCAN - 30_000_000)
                track = tracking.live[0]
                center = track.state[:3] + .030 * np.r_[track.state[3:], 0.]
                returns = center + [.22, 0., 0.] + surface + offsets[:, None] * np.r_[track.state[3:], 0.]
                velocity = track.state[3:].copy()
                (row,), detections = tracking.scan(SCAN, [], WORLD, points=returns,
                                                     point_offsets=np.full(12, -.049) if name == "wrong camera phase"
                                                     else offsets)
                self.assertEqual(row["id"], "track-1")
                self.assertFalse(detections)
                np.testing.assert_array_equal(row["velocity"], velocity)
                self.assertEqual(track.last_lidar, LAST_LIDAR)
                if name == "timed":
                    self.assertFalse(row["coasting"])
                    self.assertEqual(row["vehicle_surface"]["returns"], 12)
                    self.assertAlmostEqual(row["vehicle_surface"]["point_age_ms"], 30.)
                    self.assertAlmostEqual(row["vehicle_surface"]["residual_m"], .22, delta=.015)
                    self.assertGreater(row["center"][0], center[0] + .1)
                    self.assertAlmostEqual(row["center"][1], center[1])
                    self.assertEqual(row["center"][2], center[2])
                else:
                    self.assertNotIn("vehicle_surface", row)
                    self.assertTrue(row["coasting"])
