from types import SimpleNamespace
import unittest

import numpy as np

from tools.camera_cuboid_projection import image_box
from tools.fusion_vehicle_review import VehicleReview, view_votes
from test_fusion_replay import camera, car


def vehicle():
    return dict(car(17.), size=[5.6, 2.2, 2.5], camera_recovered=True, camera_evidence=[{"stale": True}])


def image(label="truck", score=.92, channel="CAM_FRONT"):
    view = camera(0, channel)
    view["detections"] = [dict(class_name=label, bbox_xyxy=image_box(vehicle(), view).tolist(), confidence=score)]
    return view


def scene(labels, size=None, score=.92, repeat=False):
    review = VehicleReview()
    published, tentative, detections = [], [], []
    for i, label in enumerate(labels):
        stamp = i * 500_000_000
        frame = dict(timestamp_ns=stamp, world_from_ego=np.eye(4), world_from_lidar=np.eye(4))
        box = vehicle()
        if size is not None:
            box["size"] = size
        views = [] if not label else [image(label, score)]
        if repeat and views:
            views += [image(label, score, "CAM_FRONT_RIGHT")]
        review.observe(frame, [SimpleNamespace(last_lidar=stamp, identity="track-4", box=box)], views)
        track = dict(box, id="track-4", coasting=False)
        published.append([track] if i else [])
        tentative.append([] if i else [track])
        detections.append([box.copy()])
    decisions = review.review(published, tentative, detections)
    return decisions, published, tentative, detections


class VehicleReviewTests(unittest.TestCase):
    def test_replay_output_corrections_do_not_change_measured_endpoints(self):
        review = VehicleReview()
        frame = dict(timestamp_ns=123, world_from_ego=np.eye(4), world_from_lidar=np.eye(4))
        detection = vehicle()
        review.observe(frame, [SimpleNamespace(last_lidar=123, identity="track-4", box=detection)], [])
        detection.update(center=[18., 1., .8], class_name="truck")
        raw = review.scans[0][0]["track-4"]
        self.assertEqual(raw["center"][0], 17.)
        self.assertEqual(raw["class_name"], "car")

    def test_consensus_corrects_first_observation_and_strong_detections_before_joining(self):
        report, current, early, detections = scene(["truck", "bus", "truck", "truck", "truck"], repeat=True)
        self.assertEqual(report["track-4"]["support"], 4)
        self.assertAlmostEqual(report["track-4"]["share"], .8)
        self.assertEqual(early[0][0]["class_name"], "truck")
        for rows in (current[1:], detections):
            for row in rows:
                self.assertEqual(row[0]["class_name"], "truck")
                self.assertEqual(row[0]["vehicle_review"]["original"], "car")
                self.assertFalse(row[0]["camera_recovered"])
        self.assertEqual(current[1][0]["camera_evidence"], [])
        self.assertEqual(current[2][0]["camera_evidence"][0]["camera"], "CAM_FRONT")
        self.assertEqual(current[2][0]["id"], "track-4")
        self.assertEqual(detections[2][0]["id"], "car")

    def test_ambiguous_or_sparse_observations_do_not_override_the_original_class(self):
        for labels, options in [
                (["truck"]*3, dict(repeat=True)), (["truck"]*4, dict(score=.25)),
                (["truck"]*4 + ["car"]*3, {}), (["truck"]*4 + [None]*5, {}),
                (["truck"]*6, dict(size=[4.8, 2.2, 2.2]))]:
            with self.subTest(labels=labels, options=options):
                decisions, current, _, detections = scene(labels, **options)
                self.assertFalse(decisions)
                self.assertEqual(current[1][0]["class_name"], "car")
                self.assertEqual(detections[1][0]["camera_evidence"], [{"stale": True}])

    def test_a_truck_image_cannot_vote_for_two_nearby_vehicles(self):
        competing = dict(vehicle(), center=[17., .4, .7])
        votes = view_votes([competing, dict(vehicle(), class_name="truck")], [image()], np.eye(4))
        self.assertIsNone(votes[0])
        self.assertEqual(votes[1][0], "truck")
