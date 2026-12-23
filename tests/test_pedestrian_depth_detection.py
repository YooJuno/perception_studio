from argparse import Namespace
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from tools.benchmark_pedestrian_detection import depth_operating_point, sparse_operating_point
from tools.nuscenes_pedestrian_diagnostics import DetectionSlices
from tools.pedestrian_depth_detection import aligned_depth_support, depth_modes, foreground_occludes, select_hypothesis
from tools.pedestrian_label_recovery import ObstacleSweep
from tools.pedestrian_sparse_depth import recent_surface
from tools.surround_depth import project


class PedestrianDepthTests(TestCase):
    def test_foreground_can_have_two_separate_depths(self):
        rows = np.array([[11., 14., depth, i] for i, depth in enumerate((12.04, 12.2, 12.36, 14.2, 14.34, 17.))])
        modes = depth_modes(rows)
        self.assertEqual([len(mode) for mode in modes], [3, 2])
        self.assertLess(modes[0][:, 2].max(), modes[1][:, 2].min())

    def test_a_tall_nearer_surface_blocks_the_background_hypothesis(self):
        bounds = [20., 0., 60., 100.]
        points = np.array([[40., y, 7.5 + .04 * i, i] for i, y in enumerate([25., 30., 41., 55., 64.])])
        self.assertTrue(foreground_occludes(points, bounds, 9.))
        self.assertFalse(foreground_occludes(points, bounds, 8.))
        self.assertFalse(foreground_occludes(points[:4], bounds, 9.))
        self.assertFalse(foreground_occludes(points + [17., 0., 0., 0.], bounds, 9.))

    def test_one_current_point_needs_two_distinct_sweeps_with_body_support(self):
        current = np.array([[10., .1, .8]])
        recent = np.array([[10.1, .1, .55], [10.08, .1, 1.01]])
        older = np.array([[10., .13, 1.2], [11.2, .1, .8]])
        history = [(55_000_000, recent), (110_000_000, older)]
        counts, span = recent_surface(current, history, 0., 1.6)
        self.assertEqual(counts, [1, 2, 1])
        self.assertAlmostEqual(span, .65)
        self.assertIsNone(recent_surface(current, history[:1], 0., 1.6))
        ground = [(age, points * [1., 1., 0.]) for age, points in history]
        self.assertIsNone(recent_surface(current, ground, 0., 1.6))

    def test_competing_depths_leave_uncertain_detection_unpublished(self):
        best = (dict(center=[10., 0., 0.], confidence=.78), {1, 2}, None)
        alternative = (dict(center=[11., 0., 0.], confidence=.73), {3, 4}, None)
        self.assertIsNone(select_hypothesis([alternative, best]))
        self.assertEqual(select_hypothesis([best]), best)
        nearby = (dict(center=[10.2, 0., 0.], confidence=.77), {1, 2, 5}, None)
        self.assertEqual(select_hypothesis([nearby, best]), best)

    def test_recent_scans_align_to_a_current_return(self):
        camera = dict(K=[[100., 0., 100.], [0., 100., 100.], [0., 0., 1.]],
                      T_camera_source=np.eye(4), image_size=[200, 200])
        detection = dict(bbox_xyxy=[90., 85., 110., 115.],
                         mask=base64.b64encode(np.ones((78, 78), dtype="<f2").tobytes()))
        current = np.array([[0., 0., 10.]])
        previous = np.array([[0., -.1, 10.], [0., .1, 10.]])
        sweeps = [ObstacleSweep(0, current, current, np.zeros(1))]
        for age in (55_000_000, 110_000_000):
            points = previous - [1.8e-9 * age, 0., 0.]
            sweeps.append(ObstacleSweep(age, points, points, np.zeros(len(points))))
        pixels = [project(sweep.points, camera, with_indices=True) for sweep in sweeps]
        frame = dict(detector_from_lidar=np.eye(4))
        mask, scan, _, _, ends = aligned_depth_support(frame, camera, detection, pixels[0], sweeps, pixels[1:])
        np.testing.assert_array_equal(ends, [1, 3, 5])
        np.testing.assert_array_equal(mask[:, 3], np.arange(5))
        np.testing.assert_allclose(scan[:, 0], 0., atol=1.e-9)
        self.assertIsNone(aligned_depth_support(frame, camera, detection, pixels[0], sweeps[:2], pixels[1:2]))

    def test_development_operating_point_caps_false_positives_and_rejects_leakage(self):
        report = dict(type="PedestrianDetectionBenchmark", source_sha256={"source.py": "digest"}, rfdetr_crop_limit=2,
                      frame_limit=None, depth_sweeps=3, scenes={"development": {}},
                      metrics={"rfdetr_mask_lidar": {"1.0": {"fp": 4}}},
                      depth_threshold_curve={"0.6": {"1.0": {"fp": 5, "tp": 44}},
                                             "0.7": {"1.0": {"fp": 4, "tp": 42}},
                                             "0.8": {"1.0": {"fp": 4, "tp": 39}}})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "benchmark.json"
            path.write_text(json.dumps(report))
            options = Namespace(depth_calibration=path, crop_limit=2, depth_sweeps=3, scene=["validation"])
            selected = depth_operating_point(options, report["source_sha256"])
            self.assertEqual(selected["minimum_score"], .7)
            self.assertEqual(selected["baseline_fp_budget"], 4)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                depth_operating_point(Namespace(depth_calibration=path, crop_limit=2, depth_sweeps=3,
                                                scene=["development"]),
                                      report["source_sha256"])
            with self.assertRaisesRegex(ValueError, "disjoint"):
                depth_operating_point(Namespace(depth_calibration=path, crop_limit=2, depth_sweeps=0,
                                                scene=["validation"]),
                                      report["source_sha256"])

    def test_stratification_uses_the_same_matched_targets(self):
        metrics = DetectionSlices()
        metrics.add({"first": {"range_m": "15–30", "lidar_returns": "1–3"},
                     "second": {"range_m": "15–30", "lidar_returns": "4–9"}}, {"second": (0, .2)})
        report = metrics.summary()
        self.assertEqual(report["range_m"]["15–30"], dict(targets=2, matched=1, missed=1))
        self.assertEqual(report["lidar_returns"]["1–3"]["missed"], 1)

    def test_sparse_calibration_prefers_rare_recall_within_the_foreground_fp_budget(self):
        sources = {"source.py": "digest"}
        lidar = {"model": "centerpoint-tiny", "weights_sha256": "lidar", "python": "/local/python"}
        camera = {"weights_sha256": "camera"}
        report = dict(type="PedestrianDetectionBenchmark", source_sha256=sources, rfdetr_crop_limit=2,
                      frame_limit=None, depth_sweeps=3, scenes={"development": {}}, lidar=lidar,
                      camera_candidate=camera, metrics={"rfdetr_foreground_lidar": {"1.0": {"fp": 4}}},
                      sparse_threshold_curve={"0.54": dict(tp=43, fp=5, tp_1_to_3_returns=9),
                                              "0.56": dict(tp=39, fp=4, tp_1_to_3_returns=8),
                                              "0.60": dict(tp=41, fp=4, tp_1_to_3_returns=7)})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "benchmark.json"
            path.write_text(json.dumps(report))
            args = Namespace(sparse_calibration=path, crop_limit=2, depth_sweeps=3, scene=["validation"])
            selected = sparse_operating_point(args, sources, lidar, camera)
            self.assertEqual(selected["minimum_score"], .56)
            self.assertEqual(selected["foreground_fp_budget"], 4)
            with self.assertRaisesRegex(ValueError, "same models"):
                sparse_operating_point(args, sources, lidar, {"weights_sha256": "different"})
