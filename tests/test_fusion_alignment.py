import json
import unittest

from tools.fusion_alignment import AlignmentMonitor, correspondences, vehicle_correspondences
from tools.fusion_replay import alignment_traces
from tools.sensor_fault_ab import fault_frame
from test_fusion_replay import camera, car


class AlignmentTests(unittest.TestCase):
    def test_vehicle_anchors_use_raw_camera_boxes_and_skip_weak_detections(self):
        view = camera(0)
        raw = [dict(detection, bbox_xyxy=list(detection["bbox_xyxy"])) for detection in view["detections"]]
        self.assertAlmostEqual(vehicle_correspondences([car()], [view], [raw])["CAM_FRONT"][0][0], 0.)
        self.assertEqual(vehicle_correspondences([car(score=.49)], [view], [raw]), {"CAM_FRONT": []})
        self.assertEqual(vehicle_correspondences([car()], [view], [[dict(raw[0], confidence=.49)]]), {"CAM_FRONT": []})

    def test_uses_only_detections_and_reports_both_directions(self):
        f = dict(cameras=[camera(0)])
        inputs = [car(), car()]
        values = []
        for angle in (-.8, 0., .8):
            views = fault_frame(f, "yaw", "all", angle)["cameras"]
            hit, = correspondences(inputs, views)["CAM_FRONT"]
            values.append(hit[0])
        self.assertAlmostEqual(values[1], 0.)
        self.assertAlmostEqual(values[2], .8, delta=.05)
        self.assertAlmostEqual(values[0], -.8, delta=.05)

    def test_outside_and_clipped_projections_are_not_observations(self):
        objects = [car(-5.), dict(car(), center=[10., 5., 0.]), car(score=.2)]
        self.assertEqual(correspondences(objects, [camera(0)]), {"CAM_FRONT": []})
        self.assertFalse(correspondences([car()], []))

    def test_requires_persistent_agreement_and_resets_after_a_gap(self):
        monitor = AlignmentMonitor()
        shifted = {channel: [(.82, .1, .65)] for channel in ("front", "left", "right")}
        for i in range(7):
            observation = monitor.update(i * 500_000_000, shifted)
            self.assertEqual(observation["review"], i == 6)
            self.assertEqual(observation["views"]["left"]["scans"], min(i+1, 5))
            json.dumps(observation, allow_nan=False)
        gap = monitor.update(5_000_000_000, shifted)
        self.assertFalse(gap["review"])
        self.assertIsNone(gap["horizontal_deg"])

    def test_multiple_boxes_in_one_camera_cannot_outvote_other_cameras(self):
        monitor = AlignmentMonitor()
        for i in range(10):
            report = monitor.update(i*500_000_000, dict(front=[(1., .1, .8)] * 25, back=[(0., 0., .9)],
                                                        left=[(-.1, 0., .9)], right=[]))
        self.assertFalse(report["review"])
        self.assertEqual(report["horizontal_deg"], 0.)
        self.assertEqual(report["channels"], 3)
        self.assertEqual(report["views"]["right"], {"scans": 0, "pairs": 0})

    def test_single_camera_warning_needs_recent_horizontal_agreement(self):
        monitor = AlignmentMonitor(single_camera=True)
        shifted = [(1.8, .2, .6), (2., .3, .7)]
        mixed = [(1.8, 1.7, .6), (2., 1.8, .7)]
        for i in range(3):
            report = monitor.update(i * 500_000_000, dict(front=shifted, rear=mixed))
            self.assertFalse(report["review"])
            self.assertEqual("camera_shift_deg" in report["views"]["front"], i == 2)
            self.assertNotIn("camera_shift_deg", report["views"]["rear"])
        self.assertAlmostEqual(report["views"]["front"]["camera_shift_deg"], 1.9)
        missing = monitor.update(1_500_000_000, dict(front=[]))
        self.assertNotIn("camera_shift_deg", missing["views"]["front"])
        restored = monitor.update(2_000_000_000, dict(front=[(.1, .2, .8)]))
        self.assertNotIn("camera_shift_deg", restored["views"]["front"])
        reset = monitor.update(4_000_000_000, dict(front=shifted))
        self.assertNotIn("camera_shift_deg", reset["views"]["front"])

    def test_rejected_camera_never_contributes_drift_evidence(self):
        channels = ("front", "left", "right")
        frames = [dict(timestamp_ns=i * 500_000_000, cameras=[camera(i*500_000_000, c) for c in channels])
                  for i in range(10)]
        detections = [[car()] for _ in frames]
        traces = alignment_traces(frames, detections, ("all", 1, 10, .8, 100))
        rejected = alignment_traces(frames, detections, ("all", 1, 10, 2., 100))["yaw"]
        self.assertFalse(traces["normal"][-1]["review"])
        self.assertTrue(traces["yaw"][-1]["review"])
        self.assertFalse(rejected[-1]["review"])
        self.assertEqual(rejected[-1]["views"], {})
        self.assertEqual(rejected[-1]["paired_views"]["front"], dict(status="calibration", normal=1, yaw=0, common=0))

    def test_paired_alignment_measures_the_selected_camera_on_common_matches(self):
        frames = [dict(timestamp_ns=stamp, cameras=[camera(stamp, c) for c in ("front", "left")])
                  for stamp in (0, 500_000_000)]
        result = alignment_traces(frames, [[car()], [car()]], ("front", 1, 1, .8, 180))["yaw"]
        front = result[0]["paired_views"]["front"]
        left = result[0]["paired_views"]["left"]
        self.assertEqual((front["normal"], front["yaw"], front["common"]), (1, 1, 1))
        self.assertAlmostEqual(front["horizontal_deg"], .8, delta=.05)
        self.assertLess(front["yaw_iou"], front["normal_iou"])
        self.assertEqual(left["horizontal_deg"], 0.)
        self.assertEqual(result[1]["paired_views"]["front"]["horizontal_deg"], 0.)
