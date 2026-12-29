import unittest

import numpy as np
from scipy.spatial import cKDTree

from tools.driving_evaluation import false_positive_sources, observation_source
from tools.driving_perception import pedestrian_label_gaps
from tools.driving_pedestrian_sweeps import Observation, Sweep
from tools.driving_verification import (PedestrianEvidence, RiderPairs, consistent_depths,
                                        stationary_column, verify_prediction)
from tools.fusion_visibility import RaySupport


def view():
    return dict(camera_id="front", image_size=[800, 600], T_camera_source=np.eye(4),
                K=np.array([[800., 0., 400.], [0., 800., 300.], [0., 0., 1.]]))


def observation(depth, y, count, channel="front"):
    points = np.column_stack((np.zeros(count), np.full(count, y), np.linspace(depth, depth + .6, count)))
    return Observation(channel, (380., 250., 420., 350.), .9, np.array([0., y, depth]), points, 1.7, 0.)


def track(bike=False, **values):
    bounds = [80, 150, 160, 200] if bike else [95, 80, 145, 180]
    obj = dict(id="1" if bike else "2", class_name="bicycle" if bike else "pedestrian",
               center=[0., 0., 5.], size=[1.6 if bike else .6, .65, 1.7], coasting=False,
               orientation_xyzw=[0., 0., 0., 1.], confidence=.40, velocity_ego=[3., 0.],
               camera_evidence=[dict(camera="front", bounds=bounds, score=.8)])
    return {**obj, **values}


class VerificationTests(unittest.TestCase):
    def test_background_requires_stronger_nearer_mode_in_same_camera(self):
        near, far = observation(10., 0., 9), observation(20., -1., 3)
        other, centered = observation(20., -1., 1, "side"), observation(20., 0., 1)
        found = consistent_depths((far, other, near, centered), np.eye(4), [view()])
        self.assertEqual(found, (other, near, centered))
        sparse = observation(10., 0., 1)
        self.assertEqual(consistent_depths((far, sparse), np.eye(4), [view()]), (far, sparse))

    def test_rider_requires_image_position_motion_and_unique_pair(self):
        bike, rider = track(True), track()
        pairs = RiderPairs()
        combined, = pairs.resolve([rider, bike], 10)
        self.assertEqual(combined["id"], bike["id"])
        self.assertEqual(combined["rider_track"], rider["id"])
        self.assertNotIn("rider_track", bike)
        detections = [dict(class_name="pedestrian", bbox_xyxy=[95, 80, 145, 180], confidence=.8),
                      dict(class_name="pedestrian", bbox_xyxy=[12, 80, 58, 170], confidence=.9)]
        gap, = pedestrian_label_gaps([dict(view(), timestamp_ns=10)], [detections], [combined])
        self.assertEqual(gap["bounds"], detections[1]["bbox_xyxy"])
        for obj in (track(center=[1., 0., 5.]), track(velocity_ego=[0., 0.]),
                    track(camera_evidence=[dict(camera="rear", bounds=[95, 80, 145, 180], score=.8)]),
                    track(camera_evidence=[dict(camera="front", bounds=[190, 80, 245, 180], score=.8)])):
            self.assertEqual(pairs.resolve([obj, bike], 20), [obj, bike])
        self.assertEqual(len(pairs.resolve([bike, rider, track(id="3")], 30)), 3)
        self.assertEqual(len(pairs.resolve([rider, track(True, velocity_ego=None)], 40)), 2)

    def test_rider_prediction_does_not_self_renew_or_hide_the_only_road_user(self):
        pairs = RiderPairs()
        bike, rider = track(True), track()
        prediction = track(coasting=True, camera_evidence=[])
        pairs.resolve([bike, rider], 10)
        self.assertEqual(len(pairs.resolve([bike, prediction], 300_000_010)), 1)
        self.assertEqual(len(pairs.resolve([bike, prediction], 400_000_010)), 2)
        pairs.resolve([bike, rider], 500_000_010)
        self.assertEqual(pairs.resolve([prediction], 600_000_010), [prediction])
        self.assertEqual(len(pairs.resolve([bike, prediction], 700_000_010)), 2)
        pairs.resolve([bike, rider], 800_000_010)
        self.assertEqual(len(pairs.resolve([bike, prediction], 5)), 2)

    def test_noisy_or_only_uses_direct_hits_and_decays_in_elapsed_time(self):
        evidence = PedestrianEvidence()
        evidence.update(track(), 0)
        self.assertAlmostEqual(evidence.score, .6)
        evidence.update(track(camera_evidence=[]), 350_000_000)
        self.assertAlmostEqual(evidence.score, 1 - .7 * (1 - .7 * .4))
        score = evidence.score
        evidence.update(track(coasting=True), 700_000_000)
        evidence.update(track(temporal_track="2"), 1_050_000_000)
        self.assertAlmostEqual(evidence.score, score / 4)

    def test_camera_silence_needs_consistent_location_time_and_visibility(self):
        evidence = PedestrianEvidence()
        obj = track(velocity_ego=None, camera_evidence=[])
        center = np.array(obj["center"])
        rays = RaySupport(surface=8)
        def check(item=obj, beams=rays, views=None, people=None, position=center):
            return evidence.contradicted(item, position, beams, [view()] if views is None else views,
                                         [[]] if people is None else people)

        for i in range(6):
            evidence.update(obj, 1 + i * 200_000_000)
            self.assertEqual(check(), i == 5)
        self.assertFalse(check(views=[], people=[]))
        self.assertFalse(check(beams=RaySupport(surface=3)))
        self.assertFalse(check(beams=RaySupport(surface=9, blocked=10)))
        self.assertFalse(check(people=[[dict(bbox_xyxy=[350., 240., 445., 360.])]]))
        self.assertFalse(check(position=center + [1., 0., 0.]))
        self.assertFalse(check(item=track(velocity_ego=[1., 0.])))
        self.assertFalse(check())
        evidence.update(track(), 1_200_000_000)
        self.assertFalse(check())

    def test_predicted_boxes_cannot_supply_their_own_confirmation(self):
        obj = track(coasting=True, camera_evidence=[], velocity_ego=None)
        evidence = PedestrianEvidence()
        for i in range(9):
            evidence.update(obj, 1 + i * 200_000_000)
            self.assertFalse(evidence.contradicted(obj, np.zeros(3), RaySupport(surface=10), [view()], [[]]))
        self.assertIsNone(verify_prediction(obj, RaySupport(through=3), True))
        self.assertIs(verify_prediction(obj, RaySupport(blocked=6, through=2), True), obj)
        self.assertLess(verify_prediction(obj, RaySupport(through=3), False)["confidence"], obj["confidence"])

    def test_false_positive_counts_separate_track_ids_from_unmatched_frames(self):
        boxes = [track(), track(coasting=True, frustum=True), track(id="4", camera_evidence=[]),
                 track(id="4", temporal_track="4"), track(id="4", frustum=True)]
        report = false_positive_sources([dict(id=b["id"], observation_source=observation_source(b)) for b in boxes])
        self.assertEqual(report["tracks"], 2)
        self.assertEqual(report["counts"], dict(paired=1, prediction=1, lidar=1, weak_update=1, frustum=1))

    def test_column_must_extend_above_head_in_both_world_aligned_scans(self):
        def sweep(x, top):
            xyz = np.column_stack((np.full(30, x), np.zeros(30), np.linspace(-.6, top, 30)))
            return Sweep(1, 1, (), xyz, cKDTree(xyz[:, :2]))
        pole = sweep(0., 1.6)
        self.assertTrue(stationary_column([pole, sweep(.02, 1.6)], np.zeros(3), 1.7))
        self.assertFalse(stationary_column([pole, sweep(.2, 1.6)], np.zeros(3), 1.7))
        self.assertFalse(stationary_column([pole, sweep(0., .85)], np.zeros(3), 1.7))
