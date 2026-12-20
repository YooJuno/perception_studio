from copy import deepcopy
import unittest
from unittest.mock import Mock

import numpy as np

from tools import fusion_crowd as crowd, fusion_detail
from test_fusion_detail import candidate, pixel, view


def close_people():
    # The left and right boxes overlap on the image. The middle ray is
    # ambiguous and must not count for either pedestrian.
    camera = view()
    camera["detections"] = [pixel((767, 440, 803, 530)), pixel((797, 440, 833, 530))]
    ground = [[19.7, y, 0.] for y in np.linspace(-.8, .8, 80)]
    scan = np.array(ground + [[19.77, y, z] for y in (.3, -.3, 0.) for z in (.27, .55, .85, 1.23)])
    return dict(world_from_lidar=np.eye(4), detector_from_lidar=np.eye(4)), camera, scan


class NeighborTests(unittest.TestCase):
    def test_distinct_returns_and_one_existing_measurement(self):
        f, cam, scan = close_people()
        original = deepcopy(cam)
        left = candidate(.3, .8)
        right = candidate(-.3, .7)
        read = Mock(return_value=scan)
        for fixed in ([], [left, right]):
            self.assertEqual(crowd.recover(f, [cam], fixed, [0., 0.], read), [])
        result, = crowd.recover(f, [cam, dict(cam, camera_id="side")], [left], [0., 0.], read)
        self.assertEqual(result["detail_returns"], 4)
        self.assertEqual(result["partner_evidence"]["lidar_returns"], 4)
        self.assertNotEqual(result["partner_evidence"]["bounds"], result["camera_evidence"][0]["bounds"])
        self.assertAlmostEqual(result["pair_separation_m"], .60, delta=.02)
        self.assertAlmostEqual(result["center"][1], -.3, delta=.01)
        self.assertEqual(cam, original)

    def test_single_cluster_or_repeated_box_cannot_spawn_a_neighbor(self):
        frame, cam, scan = close_people()
        left = candidate(.3, .85)
        read = Mock(return_value=scan[scan[:, 1] >= 0])
        self.assertEqual(crowd.recover(frame, [cam], [left], [0., 0.], read), [])
        read.reset_mock()
        cam["detections"][1] = pixel((768, 439, 804, 530))
        for views in ([], [cam]):
            self.assertEqual(crowd.recover(frame, views, [left], [0., 0.], read), [])
        read.assert_not_called()

    def test_existing_people_in_same_projection_veto_an_extra_candidate(self):
        _, cam, _ = close_people()
        proposal = dict(candidate(-.30), camera_evidence=[dict(bounds=[797, 440, 833, 530])])
        self.assertTrue(crowd.surplus(cam, proposal, [candidate(.3)]))
        self.assertFalse(crowd.surplus(cam, proposal, [candidate(.3), candidate(-1.3)]))

    def test_neighbor_can_measure_a_unique_coast_but_never_assign_an_ambiguous_id(self):
        f, cam, scan = close_people()
        review = fusion_detail.DetailReview(Mock())
        track = dict(candidate(-.26), id="track-8", coasting=True, gap_support="occluded",
                     velocity=[.5, .1], interpolated=True)
        groups = [[track], [dict(track), dict(track, id="track-9")], []]
        saved = deepcopy(groups[1:])
        for _ in groups:
            review.observe([candidate(.3, .8)], [], [], [cam], [0., 0.], scan)
        extra, summary = review.finish([f]*3, groups, [[], [], []], read_points=lambda _: scan)
        self.assertEqual(summary["neighbors"], dict(detections=3, matched=1, measured=1))
        self.assertEqual(extra[0][0]["detail_track"], "track-8")
        self.assertNotIn("detail_track", extra[1][0])
        self.assertNotIn("detail_track", extra[2][0])
        self.assertEqual(groups[1:], saved)
        self.assertFalse(track["coasting"])
        self.assertNotIn("gap_support", track)
        self.assertNotIn("interpolated", track)
        self.assertEqual(track["detail_returns"], 4)
        review.predict.assert_not_called()
