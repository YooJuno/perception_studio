import unittest

import numpy as np

from tools.surround_filter import motion, Tracker
from tools.surround_observations import ground_point, observations


def measurement(x, camera=0, kind="car"):
    return dict(kind=kind, xy=np.array([float(x), 0.]), views=[dict(camera=camera)], sigma=.4)


class SurroundTrackingTests(unittest.TestCase):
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
