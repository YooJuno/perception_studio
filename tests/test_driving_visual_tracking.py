import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from tools.driving_models import PIPELINES, STANDARD_FUSION
from tools.driving_visual_tracking import VisualAssociation, predict_image_box


def sample(image, timestamp, camera="front"):
    return SimpleNamespace(camera={"camera_id": camera, "timestamp_ns": timestamp, "image_size": image.shape[1::-1]}, image=image)


def box(bounds, camera="front"):
    return dict(camera_evidence=[dict(camera=camera, bounds=bounds, score=.95, iou=.85)])


class VisualTrackingTests(unittest.TestCase):
    def test_profiles_preserve_both_detector_choices(self):
        for model in STANDARD_FUSION:
            base = PIPELINES[model]
            for mode in ("flow", "fusion_sort"):
                variant = PIPELINES[f"{model}_{mode}"]
                self.assertEqual((variant.camera, variant.lidar, variant.temporal),
                                 (base.camera, base.lidar, base.temporal))
                self.assertEqual(variant.vision, mode)

    def test_sparse_flow_recovers_image_displacement(self):
        old = np.zeros((160, 240), dtype=np.uint8)
        rng = np.random.default_rng(32)
        old[50:100, 70:112] = rng.integers(0, 256, (50, 42), dtype=np.uint8)
        new = cv2.warpAffine(old, np.float32([[1, 0, 14], [0, 1, -5]]), (240, 160))
        np.testing.assert_allclose(predict_image_box(old, new, (70, 50, 112, 100)),
                                   (84, 45, 126, 95), atol=.5)
        self.assertIsNone(predict_image_box(np.zeros_like(old), np.zeros_like(new), (70, 50, 112, 100)))

    def test_flow_breaks_a_3d_tie_without_overriding_gates(self):
        older = np.zeros((160, 240, 3), dtype=np.uint8)
        rng = np.random.default_rng(42)
        older[50:105, 70:105] = rng.integers(0, 256, (55, 35, 3), dtype=np.uint8)
        newer = cv2.warpAffine(older, np.float32([[1, 0, 18], [0, 1, 0]]), (240, 160))
        for mode in ("flow", "fusion_sort"):
            association = VisualAssociation(mode, lambda _: self.fail("Expected supplied image"))
            past = association.observations([box((70, 50, 105, 105))], [sample(older, 0)])
            current = association.observations([box((65, 50, 100, 105)), box((88, 50, 123, 105))],
                                               [sample(newer, 100_000_000)])
            measurements = [dict(visual=current[0]), dict(visual=current[1]),
                            dict(visual=current[1]), dict(visual=current[1], update_only=3)]
            costs = np.array([[.10, .17, 1.e6, .07]])
            association.adjust(costs, [SimpleNamespace(visual=past[0])], measurements)
            self.assertLess(costs[0, 1], costs[0, 0])
            self.assertEqual(costs[0, 2:].tolist(), [1.e6, .07])
            self.assertEqual(association.stats.scored_pairs, 2)
            self.assertEqual(association.stats.flow_pairs, 2)

    def test_no_flow_across_cameras_long_gaps_or_unchanged_exposures(self):
        image = np.random.default_rng(12).integers(0, 256, (160, 240, 3), dtype=np.uint8)
        bounds = (70, 50, 105, 105)
        for time, camera in ((0, "front"), (900_000_000, "front"), (100_000_000, "rear")):
            association = VisualAssociation("fusion_sort", lambda _: self.fail("Expected supplied image"))
            past = association.observations([box(bounds)], [sample(image, 0)])
            current = association.observations([box(bounds, camera)] * 2, [sample(image, time, camera)])
            costs = np.array([[.10, .17]])
            association.adjust(costs, [SimpleNamespace(visual=past[0])], [dict(visual=hit) for hit in current])
            np.testing.assert_array_equal(costs, [[.10, .17]])
            self.assertEqual(association.stats.scored_pairs, 0)

    def test_cached_frames_are_decoded_only_for_a_valid_tie(self):
        image = np.random.default_rng(13).integers(0, 256, (160, 240, 3), dtype=np.uint8)
        reads = []
        def read(camera):
            reads.append(camera["timestamp_ns"])
            return image
        association = VisualAssociation("fusion_sort", read)
        bounds = (70, 50, 105, 105)
        def cached(time):
            return SimpleNamespace(camera=sample(image, time).camera, image=None)
        past = association.observations([box(bounds)], [cached(0)])
        current = association.observations([box(bounds)] * 2, [cached(100_000_000)])
        track = SimpleNamespace(visual=past[0])
        measurements = [dict(visual=hit) for hit in current]
        association.adjust(np.array([[.10, 1.e6]]), [track], measurements)
        self.assertEqual(reads, [])
        association.adjust(np.array([[.10, .17]]), [track], measurements)
        self.assertEqual(reads, [0, 100_000_000])

    def test_one_sided_camera_cue_cannot_steal_a_detection(self):
        image = np.random.default_rng(19).integers(0, 256, (160, 240, 3), dtype=np.uint8)
        bounds = (70, 44, 108, 105)
        association = VisualAssociation("fusion_sort", lambda _: self.fail("Expected supplied image"))
        before = association.observations([box(bounds)], [sample(image, 100_000_000)])[0]
        after = association.observations([box(bounds)], [sample(image, 570_000_000)])[0]
        # Reproduces the competing-track shape seen in the nuScenes replay.
        # Only the slightly worse 3D candidate has any image cue.
        costs = np.array([[1.2141], [1.2490]])
        association.adjust(costs, [SimpleNamespace(visual={}), SimpleNamespace(visual=before)],
                           [dict(visual=after)])
        np.testing.assert_array_equal(costs, [[1.2141], [1.2490]])
        self.assertEqual(association.stats.candidate_groups, 1)
        self.assertEqual(association.stats.adjusted_groups, 0)

    def test_multiple_tracks_must_use_the_same_prior_exposure(self):
        image = np.random.default_rng(20).integers(0, 256, (160, 240, 3), dtype=np.uint8)
        bounds = (60, 44, 104, 103)
        association = VisualAssociation("fusion_sort", lambda _: self.fail("Expected supplied image"))
        a = association.observations([box(bounds)], [sample(image, 100_000_000)])[0]
        b = association.observations([box(bounds)], [sample(image, 200_000_000)])[0]
        after = association.observations([box(bounds)], [sample(image, 300_000_000)])[0]
        costs = np.array([[.42], [.4]])
        association.adjust(costs, [SimpleNamespace(visual=a), SimpleNamespace(visual=b)], [dict(visual=after)])
        np.testing.assert_array_equal(costs, [[.42], [.4]])
        self.assertEqual(association.stats.compared_groups, 0)

    def test_equal_image_support_keeps_the_motion_estimate(self):
        image = np.random.default_rng(21).integers(0, 256, (160, 240, 3), dtype=np.uint8)
        bounds = (70, 50, 105, 105)
        association = VisualAssociation("fusion_sort", lambda _: self.fail("Expected supplied image"))
        past = association.observations([box(bounds)], [sample(image, 0)])[0]
        after = association.observations([box(bounds)] * 2, [sample(image, 100_000_000)])
        costs = np.array([[.15, .21]])
        association.adjust(costs, [SimpleNamespace(visual=past)], [dict(visual=hit) for hit in after])
        np.testing.assert_array_equal(costs, [[.15, .21]])
        self.assertEqual(association.stats.compared_groups, 1)
        self.assertEqual(association.stats.adjusted_groups, 0)
