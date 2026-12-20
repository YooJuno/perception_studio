from copy import deepcopy
import unittest

import numpy as np

from tools.fusion_gaps import bridge, stabilize_vehicles
from test_fusion_offline import vehicle
from test_fusion_replay import camera
from test_fusion_sweeps import person


class PedestrianGapTests(unittest.TestCase):
    def setUp(self):
        self.frames = [dict(timestamp_ns=i * 500_000_000, world_from_lidar=np.eye(4), world_from_ego=np.eye(4))
                       for i in range(5)]
        self.tracks = [[dict(person(11. + .5*i), id="track-1", coasting=False, camera_recovered=True,
                             camera_evidence=[{"old": True}])] if i != 2 else [] for i in range(5)]
        self.views = [[] for _ in self.frames]
        self.view = dict(camera(1_000_000_000), detections=[
            dict(class_name="pedestrian", bbox_xyxy=[300., 190., 340., 280.], confidence=.9)])
        self.points = np.array([[11.7, y, z] for y in np.linspace(-.12, .12, 6) for z in np.linspace(.28, 1., 6)])

    def run_pass(self, points):
        return bridge(self.frames, self.tracks, self.views, lambda _: points)

    def test_second_pass_checks_only_the_entrance_to_a_reconnected_fragment(self):
        def no_new_scan(_):
            self.fail("Unrelated gaps must not be retested")

        bridge(self.frames, self.tracks, self.views, no_new_scan, detail_only=True)
        self.tracks[3][0]["detail_link"] = dict(observations=3, gap_s=1.)
        before = deepcopy(self.tracks)
        stats = bridge(self.frames, self.tracks, self.views, lambda _: self.points, detail_only=True)
        self.assertEqual(stats["added"], 1)
        self.assertEqual(self.tracks[2][0]["gap_support"], "lidar")
        self.assertEqual(self.tracks[3:], before[3:])
        self.assertNotIn("detail_link", self.tracks[2][0])

    def test_camera_projection_supports_interpolation_without_copying_image_evidence(self):
        self.views[2] = [self.view]
        old = deepcopy(self.tracks)
        stats = self.run_pass(self.points[:0])
        self.assertEqual(stats, dict(added=1, corrected=0, camera=1, lidar=0, occluded=0))
        box, = self.tracks[2]
        self.assertEqual(box["gap_support"], "camera")
        self.assertEqual(box["center"], [12., 0., .7])
        self.assertEqual(box["velocity"], [1., 0.])
        self.assertEqual(box["id"], "track-1")
        self.assertTrue(box["coasting"] and box["interpolated"])
        self.assertFalse(box["camera_recovered"] or box["camera_evidence"])
        self.assertEqual(old[:2] + old[3:], self.tracks[:2] + self.tracks[3:])

    def test_lidar_corrects_coast_in_world_coordinates_with_original_score(self):
        self.frames[2]["world_from_lidar"][0, 3] = 1.
        self.frames[2]["timestamp_ns"] += 100_000_000
        self.tracks[2] = [dict(person(11.6, .23), coasting=True, id="track-1")]
        stats = self.run_pass(self.points - [.9, 0., 0.])
        self.assertEqual((stats["added"], stats["corrected"], stats["lidar"]), (0, 1, 1))
        box, = self.tracks[2]
        self.assertEqual(box["confidence"], .23)
        self.assertAlmostEqual(box["center"][0], 12.1)
        self.assertEqual(box["gap_support"], "lidar")

    def test_blocked_rays_require_consistent_motion_on_both_sides(self):
        last = self.tracks[4]
        self.tracks[4] = []
        self.assertEqual(self.run_pass(self.points * .5)["added"], 0)
        self.tracks[4] = last
        self.assertEqual(self.run_pass(self.points * .5)["occluded"], 1)
        self.assertEqual(self.tracks[2][0]["gap_support"], "occluded")

    def test_free_space_contradicts_camera_and_absent_rays_are_unknown(self):
        self.assertEqual(self.run_pass(self.points[:0])["added"], 0)
        self.views[2] = [self.view]
        self.assertEqual(self.run_pass(2. * self.points)["added"], 0)
        self.assertFalse(self.tracks[2])

    def test_other_pedestrian_and_observed_position_are_protected(self):
        for key in ("track-1", "track-2"):
            self.tracks[2] = [dict(person(12.3), coasting=False, id=key)]
            before = deepcopy(self.tracks)
            self.run_pass(self.points)
            self.assertEqual(self.tracks, before)

    def test_no_extrapolation_or_long_gap(self):
        self.tracks[3:] = [[], []]
        self.assertEqual(self.run_pass(self.points)["added"], 0)
        self.setUp()
        for f in self.frames[3:]:
            f["timestamp_ns"] += 1_200_000_000
        self.assertEqual(self.run_pass(self.points)["added"], 0)


class VehicleGapTests(unittest.TestCase):
    def setUp(self):
        self.frames = [dict(timestamp_ns=t) for t in (0, 400_000_000, 1_000_000_000)]
        self.tracks = [[vehicle("a", 12.)],
                       [dict(vehicle("a", 10., .4, coasting=True), previous_sweep=True,
                             camera_recovered=True, camera_evidence=[dict(channel="CAM_FRONT")])],
                       [dict(vehicle("a", 12.5), input_id="b")]]
        self.scans = [({"a": vehicle("first", 11.9)}, None, []), ({}, None, []),
                      ({"b": vehicle("last", 12.6)}, None, [])]

    def run_pass(self):
        return stabilize_vehicles(self.frames, self.tracks, self.scans)

    def test_repairs_prediction_using_measurement_ids_and_real_time(self):
        before = deepcopy(self.tracks)
        self.assertEqual(self.run_pass(), 1)
        self.assertEqual(self.tracks[::2], before[::2])
        box, = self.tracks[1]
        self.assertAlmostEqual(box["center"][0], 12.2)
        self.assertEqual(box["velocity"], [.5, 0.])
        self.assertTrue(box["coasting"] and box["interpolated"])
        self.assertEqual(box["gap_support"], "vehicle")
        self.assertEqual((box["id"], box["confidence"]), ("a", .4))
        self.assertFalse(box["camera_evidence"] or box["camera_recovered"] or box["previous_sweep"])

    def test_does_not_claim_another_car_or_create_detections(self):
        self.tracks[1].append(vehicle("other", 12.3))
        self.assertEqual(self.run_pass(), 0)
        self.tracks[1].clear()
        self.assertEqual(self.run_pass(), 0)
        self.assertFalse(self.tracks[1])

    def test_rejects_long_gap_and_unreliable_endpoints(self):
        self.frames[-1]["timestamp_ns"] = 2_200_000_000
        self.assertEqual(self.run_pass(), 0)
        for change in (dict(confidence=.4), dict(center=[15., 0., .7]), dict(frustum=True)):
            self.setUp()
            self.scans[2][0]["b"].update(change)
            self.assertEqual(self.run_pass(), 0)
        self.setUp()
        self.tracks[-1][0]["center"][0] = 14.
        self.assertEqual(self.run_pass(), 0)
