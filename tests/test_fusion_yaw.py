from copy import deepcopy
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools import fusion_yaw
from tools.fusion_replay import recovery_changes, timeline, yaw_plan
from test_fusion_replay import camera, car


def recording(n=21):
    frames = []
    for i in range(n):
        stamp = 1_000_000_000 + i * 500_000_000
        frames.append(dict(timestamp_ns=stamp, world_from_lidar=np.eye(4), world_from_ego=np.eye(4),
                           cameras=[camera(stamp, name) for name in ("front", "right", "left")]))
        for view in frames[-1]["cameras"]:
            # Pixel extent of the synthetic 3D car at 10 m, in this camera.
            view["detections"] = [dict(class_name="car", bbox_xyxy=[257.5, 202., 382.5, 297.], confidence=.9)]
    return frames, [[car()] for _ in frames]


class YawReviewTests(unittest.TestCase):
    def test_recovers_both_signs_and_only_changed_channels(self):
        frames, detections = recording()
        for channel in ("front", "all"):
            for angle in (-.8, .6):
                _, inputs = timeline(frames, "yaw", (channel, 5, 12, angle, 180), False)
                raw = [c for c, _ in inputs]
                saved = deepcopy(raw)
                plan = yaw_plan(frames, detections, inputs)
                json.dumps(plan, allow_nan=False)
                self.assertTrue(plan["applied"])
                self.assertEqual(plan["first_frame"], 5)
                self.assertEqual(plan["frame_count"], 12)
                self.assertAlmostEqual(plan["shift_deg"], angle)
                self.assertEqual(plan["channels"], ["front"] if channel == "front" else ["front", "left", "right"])
                corrected = fusion_yaw.correct(raw, plan)
                for i, row in enumerate(raw):
                    for j, obs in enumerate(row):
                        np.testing.assert_allclose(corrected[i][j]["T_camera_source"],
                                                   frames[i]["cameras"][j]["T_camera_source"], atol=1.e-12)
                        np.testing.assert_array_equal(obs["T_camera_source"], saved[i][j]["T_camera_source"])

    def test_abstains_without_clean_anchors_contiguous_observations_and_visual_support(self):
        frames, detections = recording()
        for first, count, angle in ((1, 10, .8), (5, 17, .8), (5, 2, .8), (5, 12, .2), (5, 12, 2.)):
            _, inputs = timeline(frames, "yaw", ("all", first, count, angle, 180), False)
            plan = yaw_plan(frames, detections, inputs)
            self.assertFalse(plan["applied"])
            raw = [c for c, _ in inputs]
            self.assertIs(raw, fusion_yaw.correct(raw, plan))
        _, inputs = timeline(frames, "yaw", ("all", 5, 12, .8, 180), False)
        result = yaw_plan(frames, [[] for _ in frames], inputs)
        self.assertFalse(result["applied"])
        self.assertEqual(result["reason"], "weak_evidence")
        for views, _ in inputs:
            for view in views:
                view["detections"][0]["bbox_xyxy"] = [257.5, 165., 382.5, 260.]
        self.assertEqual(yaw_plan(frames, detections, inputs)["reason"], "weak_evidence")
        inputs[9] = ([], [])
        self.assertFalse(yaw_plan(frames, detections, inputs)["applied"])

    def test_ego_motion_between_exposures_is_not_a_mount_jump(self):
        frames, detections = recording()
        for i, frame in enumerate(frames):
            angle = 4. * i
            for name in ("world_from_ego", "world_from_lidar"):
                frame[name][:3, :3] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
            if 4 <= i < 16:
                for obs in frame["cameras"]:
                    obs["timestamp_ns"] += 70_000_000
                    extrinsic = np.array(obs["T_camera_source"], dtype=float)
                    extrinsic[:3, :3] = extrinsic[:3, :3] @ Rotation.from_euler("z", -.56, degrees=True).as_matrix()
                    obs["T_camera_source"] = extrinsic
        _, inputs = timeline(frames, "normal", ("all", 5, 12, .8, 180), False)
        self.assertEqual(yaw_plan(frames, detections, inputs)["reason"], "no_stable_step")

    def test_equal_switch_counts_reveal_different_people_and_previous_frames(self):
        def track(obj, first, last, token):
            return dict(events=dict(missed={}, false_positive={}, id_switch={obj: token}, track_gap={}),
                        transitions={obj: dict(previous_id=first, current_id=last, category="person")})

        frames = [dict(frame=token) for token in ("a", "b", "c")]
        same = track("one", "track-1", "track-2", "a")
        prior = track("two", "track-3", "track-4", "a")
        later = track("three", "track-5", "track-6", "b")
        change, = recovery_changes(frames, [same, same, prior], [same, same, later])
        self.assertEqual(change["frame"], 3)
        self.assertEqual(change["delta"], {})
        self.assertEqual([(r["source"], r["previous_frame"], r["current_id"])
                          for r in change["examples"]["id_switch"]], [("B", 2, "track-6"), ("A", 1, "track-4")])

    def test_disagreement_and_clock_gaps_do_not_produce_a_correction(self):
        frames, detections = recording()
        _, a = timeline(frames, "yaw", ("all", 5, 12, .8, 180), False)
        _, b = timeline(frames, "yaw", ("all", 5, 12, -.8, 180), False)
        for row, other in zip(a, b):
            row[0][0] = other[0][0]
        self.assertEqual(yaw_plan(frames, detections, a)["reason"], "conflicting_steps")
        frames[8]["timestamp_ns"] += 500_000_000
        self.assertEqual(yaw_plan(frames, detections, b)["reason"], "no_stable_step")
