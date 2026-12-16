import unittest

import numpy as np

from tools.surround_observations import merge_observations
from tools.surround_overlap import associate_view, conflict_cases, outcome, pair_merge, project_reference


def detection(camera, x, *, box=(0, 0, 20, 20), support=(), kind="car"):
    return {
        "kind": kind,
        "xy": np.array([x, 0.0]),
        "views": [{"camera": camera, "score": .9, "box": box, "support": frozenset(support)}],
    }


class OverlappingCameras(unittest.TestCase):
    def test_assignment_uses_each_detection_once_without_merging_baseline_inputs(self):
        raw = [detection(0, 0.), detection(0, 1.), detection(1, .2)]
        merge_observations(raw)
        self.assertEqual([len(row["views"]) for row in raw], [1, 1, 1])
        merged = pair_merge(raw, [(0, 1)])
        self.assertEqual([(r["xy"][0], len(r["views"])) for r in merged], [(0., 2), (1., 1)])

    def test_pair_unions_require_all_cross_group_views_to_agree(self):
        raw = [detection(0, 0.), detection(1, .1), detection(2, .2)]
        self.assertEqual(len(pair_merge(raw, [(0, 1), (1, 2)])), 2)
        self.assertEqual(len(pair_merge(raw, [(0, 1), (1, 2), (0, 2)])), 1)

    def test_bidirectional_reprojection_and_shared_returns(self):
        front = np.array([[1, 0, 0, 10], [0, 1, 0, 10], [0, 0, 0, 1]])
        offscreen = front.copy()
        offscreen[0, 3] = 100
        raw = [detection(0, 0.), detection(1, .1)]
        self.assertEqual(len(pair_merge(raw, [(0, 1)], [front, front])), 1)
        self.assertEqual(len(pair_merge(raw, [(0, 1)], [front, offscreen])), 2)
        raw = [detection(0, 0., support={2, 3, 4}), detection(1, .1, support={1, 2, 3, 4})]
        self.assertEqual(len(pair_merge(raw, [(0, 1)], [front, offscreen])), 1)

    def test_reference_box_requires_positive_depth_and_sufficient_image_coverage(self):
        camera = {"K": [[100, 0, 50], [0, 100, 50], [0, 0, 1]], "image_size": [100, 100]}
        annotation = {"size": [2, 2, 2], "rotation": [1, 0, 0, 0], "translation": [0, 0, 5]}
        np.testing.assert_allclose(project_reference(annotation, camera, np.eye(4)), [25, 25, 75, 75])
        for position in ([0, 0, -5], [2.7, 0, 5]):
            self.assertIsNone(project_reference(dict(annotation, translation=position), camera, np.eye(4)))

    def test_reference_matching_is_one_to_one_and_class_specific(self):
        references = [
            dict(ref="best", kind="car", box=[0, 0, 20, 20]),
            dict(ref="close", kind="car", box=[1, 0, 21, 20]),
            dict(ref="person", kind="person", box=[0, 0, 20, 20]),
        ]
        hits = associate_view(references, [dict(kind="car", box=[0, 0, 20, 20], id=4)])
        self.assertEqual(list(hits), ["best"])
        self.assertEqual(outcome(hits["best"], {"id": 4}), "joined")
        self.assertEqual(outcome(hits["best"], {"id": 5}), "split")
        self.assertEqual(outcome(hits["best"], None), "one_view")
        self.assertEqual(outcome(None, None), "missing")

    def test_conflict_uses_same_two_references_when_switching_methods(self):
        camera_left = {"car_a": {"id": 6}}
        assigned = {
            "fusion": [camera_left, {"car_b": {"id": 6}}],
            "paired": [camera_left, {"car_b": {"id": 7}}],
            "third": [camera_left, {"car_b": {"id": 6}}],
        }
        (references, modes), = conflict_cases(assigned, 0, 1)
        self.assertEqual(references, ("car_a", "car_b"))
        self.assertEqual(modes["fusion"]["outcome"], "merged_different")
        self.assertEqual(modes["paired"]["outcome"], "separate")
        self.assertEqual(modes["third"]["outcome"], "merged_different")
