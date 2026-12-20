from copy import deepcopy
import unittest

import numpy as np

from tools.fusion_static import StaticPedestrianGuard, image_support
from tools.fusion_tracker import mini_policy
from test_fusion_replay import camera, car
from test_fusion_sweeps import person


class RecurringPedestrianTests(unittest.TestCase):
    def setUp(self):
        self.guard = StaticPedestrianGuard(mini_policy().weak_score)
        self.views = [camera(0)]
        self.candidate = person(12., .58)

    def apply(self, index, boxes=None, views=None, pose=None):
        if pose is None:
            pose = np.eye(4)
        return self.guard.filter(index * 500_000_000, [self.candidate] if boxes is None else boxes,
                                 self.views if views is None else views, pose, (0., 0.))

    def test_votes_are_world_aligned_and_count_distinct_lidar_timestamps(self):
        for i in range(4):
            world = np.eye(4)
            world[0, 3] = i
            boxes = [person(12. - i, .58), person(12. - i, .33), car()]
            original = deepcopy(boxes)
            result = self.apply(i, boxes, self.views * 3, pose=world)
            self.assertEqual(result, boxes if i < 3 else [boxes[-1]])
            self.assertEqual(original, boxes)
        self.assertEqual(self.guard.discarded, 2)
        self.assertEqual(self.apply(10), [self.candidate])

    def test_same_pixel_location_on_moving_ego_is_not_static(self):
        for i in range(12):
            pose = np.eye(4)
            pose[0, 3] = i * .6
            self.assertEqual(self.apply(i, pose=pose), [self.candidate])
        self.assertLessEqual(len(self.guard.history), 7)

    def test_missing_clipped_small_and_strong_observations(self):
        for i in range(3):
            self.apply(i)
        edge = dict(self.candidate, center=[12., 7.55, .7])
        self.assertIsNone(image_support(edge, self.views))
        self.assertIsNone(image_support(person(60.), self.views))
        self.assertEqual(self.apply(3, views=[]), [self.candidate])
        self.assertEqual(self.apply(4, views=[dict(camera(0), K=[[18,0,320],[0,18,200],[0,0,1]])]),
                         [self.candidate])
        self.assertEqual(self.apply(5, [person()]), [person()])
        self.assertEqual(self.apply(6), [self.candidate])

    def test_weak_evidence_in_another_camera_protects_a_pedestrian_who_pauses(self):
        detection = dict(class_name="person", bbox_xyxy=[295., 192., 335., 271.], confidence=.12)
        views = self.views + [dict(camera(0), detections=[detection])]
        self.assertGreater(image_support(self.candidate, views), .03)
        self.assertEqual(self.apply(0, views=views), [self.candidate])
        for i in range(1, 7):
            self.assertEqual(self.apply(i), [self.candidate])
        self.assertEqual(self.apply(7), [])

    def test_bursts_and_non_lidar_proposals_cannot_reach_quorum(self):
        for i in range(8):
            self.assertTrue(self.guard.filter(i * 50_000_000, [self.candidate], self.views, np.eye(4), (0., 0.)))
        for i in range(1, 5):
            self.assertTrue(self.apply(i, [dict(self.candidate, frustum=True)]))
        self.assertEqual(self.guard.discarded, 0)
