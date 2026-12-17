import unittest

import numpy as np

from tools.surround_filter import motion, Tracker
from tools.surround_detection_tracking import measurements
from tools.surround_metrics import CHI_SQUARE_95_POSITION, position_uncertainty
from tools.surround_observations import ground_point, observations


def measurement(x, camera=0, kind="car"):
    return dict(kind=kind, xy=np.array([float(x), 0.]), views=[dict(camera=camera)], sigma=.4)


class SurroundTrackingTests(unittest.TestCase):
    def test_camera_recovered_birth_requires_a_second_measurement(self):
        tracker = Tracker(False)
        weak = dict(measurement(0), views=[], tentative_birth=True)
        self.assertEqual(tracker.step(0., [weak]), [])
        self.assertEqual(tracker.step(.25, []), [])
        confirmed = tracker.step(.5, [dict(weak, xy=np.array([.1, 0.]))])
        self.assertEqual([track["id"] for track in confirmed], [1])
        self.assertFalse(confirmed[0]["coasting"])
        self.assertTrue(tracker.step(1., [])[0]["coasting"])

    def test_3d_box_geometry_is_world_aligned_and_camera_evidence_is_optional(self):
        pose = np.eye(4)
        pose[:3, 3] = [10, 20, 2]
        frame = dict(world_from_lidar=pose, cameras=[dict(camera_id="CAM_FRONT")])
        box = dict(center=[1, 3, 8], class_name="pedestrian")
        observed = measurements(frame, [box], confirm_birth=True)[0]
        np.testing.assert_allclose(observed["xy"], [11, 23])
        self.assertEqual(observed["views"], [])
        self.assertFalse(observed["tentative_birth"])
        actual = dict(box, camera_recovered=True,
                      camera_evidence=[dict(camera="CAM_FRONT", bounds=[1, 2, 3, 4], score=.9)])
        recovered = measurements(frame, [actual], confirm_birth=True)[0]
        self.assertEqual(recovered["views"], [dict(camera=0, box=[1, 2, 3, 4], score=.9)])
        self.assertTrue(recovered["tentative_birth"])

    def test_turn_jacobian_and_straight_limit(self):
        for rate in [0., 1.e-7, .3, -.4]:
            x = np.array([8., 3., 2., -3., rate])
            y, jac = motion(x, .45)
            eps = 1.e-6
            numeric = np.array([(motion(x + d, .45)[0] - motion(x - d, .45)[0]) / (2*eps)
                                for d in np.eye(5)*eps]).T
            np.testing.assert_allclose(jac, numeric, atol=1.e-6)
            self.assertAlmostEqual(np.linalg.norm(x[2:4]), np.linalg.norm(y[2:4]))
            if not rate:
                np.testing.assert_allclose(y[:4], motion(x[:4], .45)[0])

    def test_view_change_coasting_expiry_and_invalid_time(self):
        for turning in (False, True):
            tracker = Tracker(turning)
            tracker.step(0., [measurement(0)])
            both = tracker.step(.5, [measurement(1, 2), measurement(1, 1, "person")])
            self.assertEqual([t["id"] for t in both], [1, 2])
            self.assertEqual(both[0]["views"][0]["camera"], 2)
            coast = tracker.step(1., [])
            self.assertEqual(len(coast), 1)
            self.assertTrue(coast[0]["coasting"])
            self.assertGreater(coast[0]["xy"][0], both[0]["xy"][0])
            self.assertEqual(tracker.step(1.5, [measurement(3)])[0]["id"], 1)
            self.assertEqual(tracker.step(3., [measurement(6)])[0]["id"], 3)
            with self.assertRaises(ValueError):
                tracker.step(3., [])

    def test_position_covariance_for_updates_and_predictions(self):
        for turning in (False, True):
            tracker = Tracker(turning)
            self.assertNotIn("position_covariance", tracker.step(0., [measurement(0)])[0])
            observed = tracker.step(.5, [measurement(1)], include_covariance=True)[0]
            coast = tracker.step(1., [], include_covariance=True)[0]
            self.assertFalse(observed["coasting"])
            self.assertTrue(coast["coasting"])
            self.assertGreater(coast["position_covariance"][0], observed["position_covariance"][0])

    def test_position_error_uses_covariance_orientation(self):
        track = dict(xy=[0., 0.], position_covariance=[.5, .45, .5])
        along, axes, angle = position_uncertainty(track, [1., 1.])
        across, _, _ = position_uncertainty(track, [1., -1.])
        self.assertLess(along, CHI_SQUARE_95_POSITION)
        self.assertGreater(across, CHI_SQUARE_95_POSITION)
        np.testing.assert_allclose(np.square(axes), CHI_SQUARE_95_POSITION * np.array([.95, .05]))
        self.assertAlmostEqual(abs(np.cos(angle - np.pi/4)), 1.)

    def test_geometry_and_duplicate_views(self):
        # A calibrated camera looking forward, down is -Z.
        pose = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.], [0., -1., 0., 2.], [0., 0., 0., 1.]])
        box = dict(class_name="person", bbox_xyxy=[45., 40., 55., 70.], confidence=.9)
        cam = dict(K=[[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]], image_size=[100, 100],
                   T_camera_source=np.linalg.inv(pose), detections=[box])
        np.testing.assert_allclose(ground_point(cam, pose, 0, box), [10., 0.])
        for y in (45., 50., 100.):
            self.assertIsNone(ground_point(cam, pose, 0, dict(box, bbox_xyxy=[45., 40., 55., y])))
        frame = dict(world_from_ego=np.eye(4), world_from_lidar=np.eye(4), cameras=[cam, cam])
        merged = observations(frame)
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(merged[0]["views"]), 2)
        frame["cameras"] = [dict(cam, detections=[box, box])]
        self.assertEqual(len(observations(frame)), 2)


    def test_scene_resets_and_camera_sync(self):
        from tools.surround_tracking import track
        from pathlib import Path
        from unittest.mock import patch
        cameras = [dict(camera_id=str(i), image=f"/raw/{i}.jpg", timestamp_ns=0) for i in range(6)]
        first = dict(scene="a", frame="one", sample_token="a1", world_from_ego=np.eye(4),
                     cameras=cameras, timestamp_ns=0)
        second = dict(first, scene="b", sample_token="b1")
        with patch("tools.surround_tracking.observations", return_value=[measurement(1)]):
            rows = track([first, second], Path("/raw"))
            for model in ("kf", "ekf"):
                self.assertEqual([r[model][0]["hits"] for r in rows], [1, 1])
                for row in rows:
                    np.testing.assert_allclose(row[model][0]["position_covariance"], [.16, 0., .16])
            for invalid in (dict(camera_id="0"), dict(timestamp_ns=100_000_001)):
                bad = dict(first, cameras=cameras[:-1] + [dict(cameras[-1], **invalid)])
                with self.assertRaisesRegex(ValueError, "six distinct"):
                    track([bad], Path("/raw"))

    def test_stop_and_departure_does_not_fragment_id(self):
        tracker = Tracker(False,stop_mode=True)
        for i,x in enumerate([.1,0.,.2,0.,.1,0.,1.5,3.,5.,7.]):
            tracks = tracker.step(i/2,[measurement(x)])
            self.assertEqual([r["id"] for r in tracks],[1])
            if i == 5:
                self.assertTrue(tracker.live[0].slow)
                self.assertLess(abs(tracks[0]["velocity"][0]),.1)
            if i>=6:
                self.assertFalse(tracker.live[0].slow)
                self.assertGreater(tracks[0]["velocity"][0],1.)
