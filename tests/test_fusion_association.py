import math
import unittest

import numpy as np

from tools.fusion_association import bev_iou, match_view, proposal_groups
from tools.fusion_scores import FEATURES, rescore
from tools.fusion_tracker import CuboidTrack, FusionTracker, TrackerPolicy
from test_fusion_replay import car, camera


class AssociationTests(unittest.TestCase):
    def test_first_update_prefers_longitudinal_travel_over_a_nearer_car_in_another_lane(self):
        tracker = FusionTracker(TrackerPolicy(axial_velocity_prior=True))
        first = tracker.lidar(0, [car()], [])[0]["id"]
        adjacent = dict(car(10.), center=[10., 2.8, .7])
        current = tracker.lidar(500_000_000, [adjacent, car(15.)], [])
        original = next(t for t in current if t["id"] == first)
        self.assertGreater(original["center"][0], 14.5)
        self.assertGreater(original["velocity"][0], 8.)
        self.assertEqual(len(current), 2)

    def test_velocity_prior_rotates_with_vehicle_and_leaves_pedestrians_alone(self):
        policy = TrackerPolicy(axial_velocity_prior=True)
        def velocity_cov(box):
            return CuboidTrack("a", box, 0, policy).cov[3:, 3:]
        horizontal = velocity_cov(car())
        vertical = velocity_cov(dict(car(), orientation_xyzw=[0., 0., math.sqrt(.5), math.sqrt(.5)]))
        np.testing.assert_allclose(vertical, horizontal[::-1, ::-1], atol=1.e-10)
        np.testing.assert_allclose(velocity_cov(dict(car(), orientation_xyzw=[0., 0., 1., 0.])), horizontal)
        np.testing.assert_allclose(velocity_cov(dict(car(), class_name="pedestrian")), 4.*np.eye(2))

    def test_rotated_grouping_is_pairwise_and_preserves_adjacent_vehicles(self):
        a, b, c = car(10., .8), car(10.8), car(11.6, .7)
        self.assertAlmostEqual(bev_iou(a, b), 2./3., places=5)
        self.assertEqual(proposal_groups([a, b, c]), [[1, 0], [2]])
        crossing = dict(a, orientation_xyzw=[0., 0., math.sqrt(.5), math.sqrt(.5)])
        self.assertAlmostEqual(bev_iou(a, crossing), 1./3., places=5)
        above = dict(a, center=[10., 0., 4.])
        other = dict(a, class_name="bus")
        self.assertEqual(proposal_groups([a, crossing, above, other]), [[0], [1], [2], [3]])
        self.assertEqual(proposal_groups([]), [])

    def test_global_assignment_prevents_one_track_consuming_the_only_match_of_another(self):
        # A greedy choice 0 -> 0 leaves row 1 without a valid alternative.
        projected = [np.array([0., 0., 10., 10.]), np.array([4., 0., 14., 10.])]
        view = dict(camera_id="front", detections=[
            dict(class_name="car", bbox_xyxy=[1., 0., 11., 10.], confidence=.8),
            dict(class_name="car", bbox_xyxy=[-3., 0., 7., 10.], confidence=.9)])
        result = match_view([car(), car()], view, projected, [[0], [1]])
        self.assertEqual([result[i]["score"] for i in (0, 1)], [.9, .8])
        view["detections"][1]["class_name"] = "person"
        self.assertEqual(set(match_view([car(), car()], view, projected, [[0], [1]])), {0})
        view["detections"] = []
        self.assertFalse(match_view([car()], view, projected[:1], [[0]]))

    def test_recovery_candidate_does_not_take_only_hit_from_reliable_box(self):
        view = dict(camera_id="front", detections=[
            dict(class_name="car", bbox_xyxy=[0., 0., 10., 10.], confidence=.9)])
        candidates = [car(10., .2), car(20., .75)]
        projected = [np.array([0., 0., 10., 10.]), np.array([2., 0., 12., 10.])]
        result = match_view(candidates, view, projected, [[0], [1]], prefer_above=.35)
        self.assertEqual(set(result), {1})
        self.assertAlmostEqual(result[1]["iou"], 2./3.)

    def test_group_uses_best_projection_but_keeps_one_high_confidence_proposal(self):
        view = dict(camera_id="front", detections=[
            dict(class_name="car", bbox_xyxy=[0., 0., 10., 10.], confidence=.9)])
        boxes = [car(10., .85), car(10.2, .7)]
        projected = [np.array([5., 0., 15., 10.]), np.array([0., 0., 10., 10.])]
        self.assertEqual(match_view(boxes, view, projected, [[0, 1]])[0]["iou"], 1.)
        weights = np.zeros(len(FEATURES))
        fused, confirmed = rescore(boxes, [camera(0)], weights, global_assignment=True)
        self.assertEqual(len(fused), 1)
        self.assertEqual(confirmed, boxes[:1])
        hidden = [car(-10., .85), car(-10.2, .7)]
        fused, confirmed = rescore(hidden, [camera(0)], weights, global_assignment=True)
        self.assertEqual(fused, hidden)
        self.assertFalse(confirmed)
