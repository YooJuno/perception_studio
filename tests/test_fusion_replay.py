import argparse
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools import fusion_replay as replay
from tools.fusion_evaluation import collect
from tools.fusion_inputs import paired_boxes, scan_progress
from tools.fusion_scores import rescore, FEATURES
from tools.fusion_stationary import ParkedVehicle, PartialVehicle, StationaryVehicleMemory
from tools.fusion_tracker import CuboidTrack, FusionTracker
from tools.fusion_vehicle_links import Crop, ProjectedVehicleCrops, vehicle_crops
from tools.fusion_visibility import SweepVisibility
from test_sensor_fault_ab import recording, CAMERA_TRANSFORM, DETECTION


def car(x=10., score=.9):
    return dict(id="car", class_name="car", center=[x, 0., .7], size=[4., 2., 1.5],
                orientation_xyzw=[0., 0., 0., 1.], confidence=score)


def camera(stamp, channel="CAM_FRONT"):
    return dict(camera_id=channel, timestamp_ns=stamp, T_camera_source=CAMERA_TRANSFORM,
                K=[[500, 0, 320], [0, 500, 200], [0, 0, 1]], image_size=[640, 400],
                detections=[DETECTION])


class FusionReplayTests(unittest.TestCase):
    def test_visible_single_hit_vehicle_keeps_its_id_when_a_parallel_neighbor_returns(self):
        pose = np.eye(4)
        surface = np.column_stack((np.full(8, 8.2), np.linspace(-.20, .20, 8), np.full(8, .7)))
        blocked = np.column_stack((np.full(8, 5.), np.linspace(-.12, .12, 8), np.full(8, .4)))
        through = np.column_stack((np.full(8, 16.), np.linspace(-.30, .30, 8), np.full(8, 1.3)))
        partial = np.vstack((surface, blocked))
        neighbor = dict(car(), id="neighbor", center=[10.2, 2.25, .7])
        original = car(10.18)
        for mode, points, stamp in (("partial", partial, 2_000_000_000), ("missing", None, 2_000_000_000),
                                    ("foreground", blocked, 2_000_000_000),
                                    ("through", np.vstack((partial, through)), 2_000_000_000),
                                    ("expiry", partial, 2_250_000_001), ("disabled", partial, 2_000_000_000)):
            with self.subTest(mode=mode):
                tracker = FusionTracker(replay.TrackerPolicy(single_hit_vehicle_hold=mode != "disabled"))
                (initial,), _ = tracker.scan(0, [car()], pose)
                (adjacent,), _ = tracker.scan(1_500_000_000, [neighbor], pose, points=points)
                held = mode in ("partial", "expiry")
                self.assertEqual(adjacent["id"] != initial["id"], held)
                if held:
                    self.assertEqual(tracker.live[0].last_lidar, 0)
                restored, _ = tracker.scan(stamp, [original, neighbor], pose)
                car_id = next(row["id"] for row in restored if row["center"][1] < 1.)
                self.assertEqual(car_id == initial["id"], mode == "partial")
                self.assertEqual(tracker.single_hit_vehicle_links, int(mode == "partial"))

    def test_id_switch_links_previous_id_only_when_measured_on_another_reference(self):
        targets = [dict(id="subject", kind="car", xy=[10., 0.]),
                   dict(id="nearby", kind="car", xy=[14., 0.])]
        first = dict(frame="first", world_from_ego=np.eye(4))
        current = dict(first, frame="current")
        for x, coasting, expected in ((14., False, "nearby"), (14., True, None), (20., False, None)):
            with self.subTest(x=x, coasting=coasting):
                metric = replay.SceneMetrics()
                metric.score(first, targets, [], [dict(car(), id="old"), dict(car(14.), id="neighbor")])
                scores = metric.score(current, targets, [],
                                      [dict(car(), id="new"), dict(car(x), id="old", coasting=coasting)])
                self.assertEqual(scores["id_switch"]["subject"], "first")
                transition = metric.transitions["subject"]
                self.assertTrue(transition["previous_still_visible"])
                self.assertEqual(transition.get("previous_other_target"), expected)

    def test_object_regression_survives_equal_or_lower_frame_totals(self):
        frame = dict(frame="frame-3", timestamp_ns=300)
        before = dict(missed={"old": None, "also-old": None}, false_positive={"lidar-7": None},
                      id_switch={"old": "frame-1"}, track_gap={"same": "frame-1"})
        after = dict(missed={"new": None}, false_positive={"lidar-99": None},
                     id_switch={"new": "frame-2"}, track_gap={"same": "frame-2"})
        transitions = {"new": dict(category="person", previous_id="track-1", current_id="track-4",
                                   previous_still_visible=True)}
        cases = {case["kind"]: case for case in replay.compare_events(frame, "delay", before, after, transitions)}
        self.assertEqual(set(cases), {"missed", "id_switch"})
        self.assertEqual((cases["missed"]["normal"], cases["missed"]["fault"]), (2, 1))
        self.assertEqual((cases["missed"]["introduced"], cases["missed"]["resolved"]), (1, 2))
        self.assertEqual(cases["missed"]["new_ids"], ["new"])
        self.assertEqual(cases["id_switch"]["introduced"], 1)
        self.assertEqual(cases["id_switch"]["resolved"], 1)
        self.assertEqual(cases["id_switch"]["previous_frames"], {"new": "frame-2"})
        self.assertEqual(cases["id_switch"]["track_transitions"], transitions)
        after["false_positive"]["lidar-100"] = None
        net = next(case for case in replay.compare_events(frame, "delay", before, after, transitions)
                   if case["kind"] == "false_positive")
        self.assertEqual((net["normal"], net["fault"]), (1, 2))
        self.assertNotIn("new_ids", net)
        self.assertEqual(net["false_detection_ids"], ["lidar-100", "lidar-99"])
        after["false_positive"]["ground-4"] = None
        detections = [dict(id="ground-3", ground_recovered=True), dict(id="ground-4", ground_recovered=True)]
        ground = next(case for case in replay.compare_events(frame, "ground_recovery", before, after, transitions,
                                                             detections) if case["kind"] == "false_positive")
        self.assertEqual(ground["added_false_detections"], ["ground-4"])

    def test_scan_progress_uses_only_complete_rows_from_known_frames(self):
        frames = [dict(scene="a", frame=str(i)) for i in range(40)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            update = scan_progress(path, frames)
            self.assertEqual(update(""), "")
            first = "Processed 1/40 scans"
            self.assertEqual(update(first), "CenterPoint · scan 1/40")
            rows = path / "detections.tsv"
            rows.write_bytes(b"scene\tframe\tclass\na\t2\tcar\na\t10\tperson")
            self.assertEqual(update(first), "CenterPoint · scan 3/40")
            with rows.open("ab") as output:
                output.write(b"\nb\t35\tcar\n")
            self.assertEqual(update(first), "CenterPoint · scan 11/40")
            (path / "timings.tsv").write_bytes(b"a\t14\t0.25\n")
            self.assertEqual(update(first), "CenterPoint · scan 15/40")
            self.assertEqual(update("backend warning"), "backend warning")
            self.assertEqual(update("Processed 40/40 scans"), "CenterPoint · scan 40/40")
            self.assertEqual(update(first), "CenterPoint · scan 40/40")

    def test_replay_preset_and_explicit_policy_are_reproducible(self):
        args = argparse.Namespace(lidar_json=None, fusion_json=None)
        name, policy = replay.tracker_settings(args)
        self.assertEqual(name, "motion")
        self.assertTrue(policy.global_assignment and policy.temporal_evidence and policy.axial_velocity_prior)
        args.tracker_preset = "mini"
        name, tuned = replay.tracker_settings(args)
        self.assertEqual(name, "mini")
        self.assertTrue(tuned.axial_velocity_prior and tuned.temporal_evidence and tuned.global_assignment)
        self.assertTrue(tuned.young_vehicle_recovery)
        self.assertTrue(tuned.clip_pedestrian_bearings)
        self.assertTrue(tuned.vehicle_elevation)
        self.assertTrue(tuned.stationary_vehicle_recovery)
        self.assertTrue(tuned.stationary_vehicle_consensus)
        self.assertTrue(tuned.stationary_vehicle_time_history)
        self.assertTrue(tuned.stationary_vehicle_ownership_guard)
        self.assertTrue(tuned.stationary_vehicle_partial_support)
        self.assertTrue(tuned.stationary_vehicle_weak_return)
        self.assertTrue(tuned.stationary_vehicle_occlusion_confidence)
        self.assertTrue(tuned.vehicle_surface_motion)
        self.assertTrue(tuned.single_hit_vehicle_hold)
        self.assertFalse(tuned.vehicle_projected_appearance)
        self.assertFalse(tuned.vehicle_shape_recovery)
        self.assertFalse(tuned.vehicle_shape_velocity)
        args.tracker_preset = "mini-vehicle"
        self.assertTrue(replay.tracker_settings(args)[1].vehicle_projected_appearance)
        self.assertTrue(replay.tracker_settings(args)[1].vehicle_shape_recovery)
        self.assertTrue(replay.tracker_settings(args)[1].vehicle_shape_velocity)
        args.tracker_preset = "mini-offline"
        self.assertFalse(replay.tracker_settings(args)[1].clip_pedestrian_bearings)
        self.assertFalse(replay.tracker_settings(args)[1].vehicle_elevation)
        self.assertFalse(replay.tracker_settings(args)[1].stationary_vehicle_recovery)
        self.assertFalse(replay.tracker_settings(args)[1].stationary_vehicle_consensus)
        self.assertFalse(replay.tracker_settings(args)[1].stationary_vehicle_time_history)
        self.assertFalse(replay.tracker_settings(args)[1].stationary_vehicle_ownership_guard)
        self.assertFalse(replay.tracker_settings(args)[1].stationary_vehicle_partial_support)
        args.tracker_preset, args.lidar_json = "mini", Path("lidar.json")
        self.assertFalse(replay.tracker_settings(args)[1].clip_pedestrian_bearings)
        self.assertFalse(replay.tracker_settings(args)[1].vehicle_elevation)
        self.assertFalse(replay.tracker_settings(args)[1].stationary_vehicle_recovery)
        args.lidar_json = None
        self.assertGreater(tuned.heading_cost, 0.)
        args.tracker_preset = "baseline"
        self.assertEqual(replay.tracker_settings(args), ("baseline", replay.TrackerPolicy()))
        with tempfile.TemporaryDirectory() as directory:
            args.tracker_config = Path(directory) / "policy.json"
            args.tracker_config.write_text('{"birth_score": 0.8}')
            with self.assertRaises(ValueError):
                replay.tracker_settings(args)
            args.tracker_preset = None
            self.assertEqual(replay.tracker_settings(args), ("custom", replay.TrackerPolicy(birth_score=.8)))

    def test_independent_clocks_and_calibration_gate(self):
        front, back = camera(965_000_000), camera(1_025_000_000, "CAM_BACK")
        frame = dict(timestamp_ns=1_000_000_000, cameras=[back, front])
        events, inputs = replay.timeline([frame], "delay", ("CAM_FRONT", 1, 1, 2., 135), False)
        self.assertEqual([event[0] for event in events], [965_000_000, 1_000_000_000, 1_025_000_000])
        self.assertEqual(inputs[0][1][1]["arrival_ns"], 1_100_000_000)
        self.assertEqual(inputs[0][1][1]["capture_ns"], front["timestamp_ns"])
        for mode, status in [("delay", "late"), ("yaw", "calibration"), ("dropout", "missing")]:
            active, events = replay.camera_events(frame, mode, "CAM_FRONT", 2., 136)
            self.assertEqual(active, [back])
            self.assertEqual(events[1]["status"], status)
        active, _ = replay.camera_events(frame, "yaw", "CAM_FRONT", .8, 0)
        self.assertFalse(np.allclose(active[1]["T_camera_source"], CAMERA_TRANSFORM))
        self.assertEqual(front["T_camera_source"], CAMERA_TRANSFORM)
        _, paired = replay.timeline([frame], "yaw", ("CAM_FRONT", 1, 1, .8, 0), True)
        self.assertFalse(paired[0][0])

    def test_weak_detections_only_continue_established_tracks(self):
        tracker = FusionTracker()
        self.assertFalse(tracker.lidar(0, [], [car(score=.2)]))
        identity = tracker.lidar(500_000_000, [car()], [])[0]["id"]
        tracker.camera(camera(600_000_000), np.eye(4))
        self.assertEqual(tracker.camera_updates, 1)
        tracker.lidar(1_000_000_000, [car(10.5)], [])
        state = tracker.lidar(1_500_000_000, [], [car(11., .25)])[0]
        self.assertEqual(state["id"], identity)
        self.assertFalse(state["coasting"])
        self.assertGreater(state["velocity"][0], 0.)
        self.assertTrue(tracker.lidar(2_000_000_000, [], [])[0]["coasting"])
        self.assertFalse(tracker.lidar(2_500_000_000, [], []))
        self.assertNotEqual(tracker.lidar(3_500_000_000, [car()], [])[0]["id"], identity)

    def test_clipped_pedestrian_measurement_keeps_only_visible_bearing(self):
        projection = np.array([[500., 0., 0., 0.], [0., 500., 0., 0.], [0., 0., 0., 10.]])
        footprint = np.array([0., 20., 60., 80.])
        hit = dict(bounds=[0., 26., 44., 86.], score=.95, iou=.6)
        pedestrian = dict(car(), class_name="pedestrian")
        policy = replay.TrackerPolicy(clip_pedestrian_bearings=True)
        track = CuboidTrack("pedestrian", pedestrian, 0, policy)
        initial = track.state.copy()
        self.assertTrue(track.observe_camera(projection, footprint, hit, (200, 150)))
        self.assertEqual(track.state[0], initial[0])
        self.assertGreater(track.state[1], initial[1])
        both_clipped = dict(hit, bounds=[0., 26., 44., 150.])
        self.assertFalse(track.observe_camera(projection, footprint, both_clipped, (200, 150)))

        vehicle = CuboidTrack("car", car(), 0, policy)
        self.assertTrue(vehicle.observe_camera(projection, footprint, hit, (200, 150)))
        self.assertLess(vehicle.state[0], initial[0])

    def test_vehicle_elevation_preserves_id_after_a_gap_on_a_slope(self):
        restored = []

        def on_slope(time):
            return dict(car(), center=[10. + 15. * time, 0., .7 - 4. * time])

        for enabled in (False, True):
            tracker = FusionTracker(replay.mini_policy(vehicle_elevation=enabled))
            for i in range(9):
                tracks, _ = tracker.scan(i * 100_000_000, [on_slope(i / 10)], np.eye(4))
            before, = (track for track in tracks if not track["coasting"])
            tracks, _ = tracker.scan(1_700_000_000, [on_slope(1.7)], np.eye(4))
            after, = (track for track in tracks if not track["coasting"])
            restored.append(after["id"] == before["id"])
            self.assertEqual(len(after["velocity"]), 2)
        self.assertEqual(restored, [False, True])

    def test_stationary_vehicle_recovery_requires_unique_geometry_and_no_confirmed_free_space(self):
        pose = np.eye(4)
        clear_rays = np.column_stack((np.full(8, 20.), np.linspace(-.5, .5, 8), np.full(8, 1.4)))
        returning = car()
        for enabled, clears, ambiguous, expected in (
                (False, 0, False, False), (True, 0, False, True), (True, 1, False, True),
                (True, 2, False, False), (True, 0, True, False)):
            with self.subTest(enabled=enabled, clears=clears, ambiguous=ambiguous):
                tracker = FusionTracker(replay.mini_policy(stationary_vehicle_recovery=enabled))
                for i in range(4):
                    tracks, _ = tracker.scan(i * 500_000_000, [car()], pose)
                first, = tracks
                for offset in range(clears):
                    tracker.scan((4 + offset) * 500_000_000, [], pose, points=clear_rays)
                coasts, _ = tracker.scan(5_500_000_000, [], pose)
                self.assertFalse(coasts)
                observations = [returning, dict(car(10.2), id="second")] if ambiguous else [returning]
                tracks, strong = tracker.scan(6_000_000_000, observations, pose)
                self.assertEqual(len(strong), len(observations))
                kept = [track for track in tracks if track["id"] == first["id"]]
                self.assertEqual(bool(kept), expected)
                if kept:
                    self.assertEqual(kept[0]["stationary_relink"], dict(gap_s=4.5, residual_m=0.))
                    self.assertFalse(kept[0]["coasting"])

    def test_stationary_consensus_tolerates_one_outlier_but_rejects_sustained_movement(self):
        for centers, consensus, expected in (
                ([10.85, 10., 10.02, 10.03, 10.02], False, False),
                ([10.85, 10., 10.02, 10.03, 10.02], True, True),
                ([10., 10.24, 10.48, 10.72, 10.96], True, False)):
            with self.subTest(centers=centers, consensus=consensus):
                policy = replay.mini_policy(stationary_vehicle_recovery=True, stationary_vehicle_consensus=consensus)
                tracker = FusionTracker(policy)
                for i, x in enumerate(centers):
                    tracks, _ = tracker.scan(i * 500_000_000, [car(x)], np.eye(4))
                before, = (box for box in tracks if not box["coasting"])
                tracks, _ = tracker.scan(6_500_000_000, [car(centers[-1])], np.eye(4))
                after, = tracks
                self.assertEqual(after["id"] == before["id"], expected)

    def test_shifted_stationary_return_needs_occlusion_and_an_unambiguous_direct_hit(self):
        older = car()
        last = dict(car(), center=[10., .77, .7])
        returning = dict(car(score=.85), center=[10., .85, .7])
        blocked = np.column_stack((np.full(8, 5.), np.linspace(-.15, .15, 8), np.full(8, .38)))
        hit = np.array([[8.05, 1.02, .70]])
        clear = blocked * 4.
        for enabled, points, ambiguous, recovered in (
                (True, np.vstack((blocked, hit)), False, True),
                (False, np.vstack((blocked, hit)), False, False),
                (True, hit, False, False),
                (True, blocked, False, False),
                (True, np.vstack((clear, hit)), False, False),
                (True, np.vstack((blocked, hit)), True, False)):
            with self.subTest(enabled=enabled, rays=len(points), ambiguous=ambiguous):
                memory = StationaryVehicleMemory(occluded_return=enabled)
                track = CuboidTrack("previous", last, 0, replay.mini_policy())
                memory.parked[track.identity] = ParkedVehicle(track, older)
                live = []
                births = [returning]
                if ambiguous:
                    births.append(dict(returning, id="second", center=[10., .82, .7]))
                remaining = memory.reconnect(live, 2_000_000_000, births, lambda: SweepVisibility(points, np.eye(4)))
                self.assertEqual(remaining, [] if recovered else births)
                if recovered:
                    self.assertEqual(live, [track])
                    self.assertEqual(track.output()["stationary_relink"],
                                     dict(gap_s=2., residual_m=.85, occlusion_supported=True))

    def test_stationary_history_uses_elapsed_sensor_time_at_higher_scan_rates(self):
        pose = np.eye(4)
        for interval, moving, timed, keeps_id in (
                (100_000_000, False, False, False),
                (100_000_000, False, True, True),
                (100_000_000, True, True, False),
                (500_000_000, False, True, True),
                (500_000_000, True, True, False)):
            with self.subTest(interval=interval, moving=moving, timed=timed):
                tracker = FusionTracker(replay.mini_policy(stationary_vehicle_recovery=True,
                                                           stationary_vehicle_consensus=True,
                                                           stationary_vehicle_time_history=timed))
                for stamp in range(0, 2_000_000_001, interval):
                    observed = car(10. + stamp * 1.e-9 if moving else 10.)
                    previous, = tracker.scan(stamp, [observed], pose)[0]
                self.assertFalse(tracker.scan(6_000_000_000, [], pose)[0])
                current, = tracker.scan(6_100_000_000, [observed], pose)[0]
                self.assertEqual(current["id"] == previous["id"], keeps_id)

    def test_stationary_ownership_guard_requires_a_measured_occluder_after_a_weak_hit(self):
        pose = np.eye(4)
        occluder = np.column_stack((np.full(8, 5.), np.linspace(-.12, .12, 8), np.full(8, .38)))
        for name, enabled, points, guarded in (("off", False, occluder, False),
                                                ("missing", True, None, False),
                                                ("clear", True, occluder * 4., False),
                                                ("blocked", True, occluder, True)):
            with self.subTest(name=name):
                policy = replay.mini_policy(stationary_vehicle_recovery=True, stationary_vehicle_consensus=True,
                                            stationary_vehicle_ownership_guard=enabled)
                tracker = FusionTracker(policy)
                for i in range(4):
                    parked, = tracker.scan(i * 500_000_000, [car()], pose)[0]
                tracker.scan(2_000_000_000, [car(10.8, score=.22)], pose, points=occluder)
                distant, = tracker.scan(3_000_000_000, [car(16.)], pose, points=points)[0]
                self.assertEqual(distant["id"] != parked["id"], guarded)
                tracks, _ = tracker.scan(3_500_000_000, [car(10.05)], pose, points=occluder)
                returning, = (box for box in tracks if not box["coasting"])
                self.assertEqual(returning["id"] == parked["id"], guarded)

    def test_parked_height_alignment_needs_repeated_partial_hits_and_one_returning_candidate(self):
        def rays(x, z):
            return np.column_stack((np.full(8, x), np.linspace(-.20, .20, 8), np.full(8, z)))

        for mode in ("baseline", "one_partial", "unknown", "cleared", "ambiguous", "aligned"):
            with self.subTest(mode=mode):
                policy = replay.mini_policy(stationary_vehicle_recovery=True, stationary_vehicle_consensus=True,
                                             stationary_vehicle_partial_support=mode != "baseline")
                tracker = FusionTracker(policy)
                pose = np.eye(4)
                for stamp in (0, 500_000_000, 1_000_000_000, 1_500_000_000):
                    previous, = tracker.scan(stamp, [car()], pose)[0]
                weak = car(10.04, .32)
                tracker.scan(2_000_000_000, [weak], pose, points=rays(8.2, .65))
                if mode != "one_partial":
                    tracker.scan(2_500_000_000, [weak], pose, points=rays(8.2, .65))
                tracker.scan(3_000_000_000, [], pose, points=None if mode == "unknown" else rays(5., .37))
                if mode == "cleared":
                    for stamp in (3_500_000_000, 4_000_000_000):
                        tracker.scan(stamp, [], pose, points=rays(20., 1.4))
                lower = dict(car(), center=[10., 0., .18])
                detections = [lower]
                if mode == "ambiguous":
                    detections.append(dict(lower, id="second", center=[10., .02, .18]))
                observations, _ = tracker.scan(6_100_000_000, detections, pose, points=rays(8.2, .18))
                matched = [track for track in observations if track["id"] == previous["id"]]
                self.assertEqual(bool(matched), mode == "aligned")
                if matched:
                    self.assertEqual(matched[0]["stationary_relink"]["height_support"], dict(shift_m=.52, shared_returns=8))
                    self.assertEqual(matched[0]["center"], lower["center"])

    def test_parked_height_alignment_leaves_existing_recovery_candidates_to_the_regular_pass(self):
        old = car()
        lower = dict(old, center=[10., 0., .18])
        points = np.column_stack((np.full(8, 8.2), np.linspace(-.20, .20, 8), np.full(8, .18)))
        sweep = SweepVisibility(points, np.eye(4))
        for ambiguous in (False, True):
            with self.subTest(ambiguous=ambiguous):
                policy = replay.mini_policy()
                normal = CuboidTrack("normal", lower, 0, policy)
                alternative = CuboidTrack("alternative", lower, 0, policy)
                approximate = CuboidTrack("approximate", old, 0, policy)
                memory = StationaryVehicleMemory(partial_support=True)
                memory.parked[normal.identity] = ParkedVehicle(normal, lower)
                if ambiguous:
                    memory.parked[alternative.identity] = ParkedVehicle(alternative, lower)
                memory.partial_parked[approximate.identity] = PartialVehicle(
                    ParkedVehicle(approximate, old), 0, 0, repeated=True, blocked=True)
                live = []
                births = [lower]
                remaining = memory.reconnect(live, 4_000_000_000, births, lambda: sweep)
                self.assertEqual(live, [] if ambiguous else [normal])
                self.assertEqual(remaining, births if ambiguous else [])

    def test_parked_weak_return_needs_recent_occlusion_and_current_shared_returns(self):
        def rays(x):
            return np.column_stack((np.full(8, x), np.linspace(-.12, .12, 8), np.full(8, .7 * x / 8.2)))

        pose = np.eye(4)
        for scenario in ("match", "disabled", "unseen", "stale", "blocked", "clear", "ambiguous", "strong"):
            with self.subTest(scenario=scenario):
                policy = replay.mini_policy(stationary_vehicle_recovery=True, stationary_vehicle_weak_return=scenario != "disabled")
                tracker = FusionTracker(policy)
                for i in range(4):
                    previous, = tracker.scan(i * 500_000_000, [car()], pose)[0]
                if scenario != "unseen":
                    when = 4_000_000_000 if scenario == "stale" else 5_000_000_000
                    tracker.scan(when, [], pose, points=rays(5.))
                if scenario == "clear":
                    tracker.scan(5_500_000_000, [], pose, points=rays(18.))
                returning = [car(10.04, score=.28)]
                if scenario == "ambiguous":
                    returning.append(dict(car(10.02, score=.27), id="second"))
                if scenario == "strong":
                    returning.append(dict(car(10.02, score=.8), id="direct"))
                weak_hits, strong = tracker.scan(6_000_000_000, returning, pose,
                                                 points=rays(5.) if scenario == "blocked" else rays(8.2))
                if scenario == "match":
                    restored, = weak_hits
                    self.assertEqual(restored["id"], previous["id"])
                    self.assertFalse(restored["coasting"])
                    evidence = restored["stationary_relink"]
                    self.assertEqual(evidence["gap_s"], 4.5)
                    self.assertEqual(evidence["weak_support"], dict(score=.28, shared_returns=8))
                    foreground, = [row for row in tracker.scan(6_900_000_000, [car(14.)], pose)[0]
                                   if not row["coasting"]]
                    self.assertNotEqual(foreground["id"], previous["id"])
                    direct, = [row for row in tracker.scan(8_000_000_000, [car(10.1)], pose)[0] if not row["coasting"]]
                    self.assertEqual(direct["id"], previous["id"])
                    self.assertNotIn("stationary_relink", direct)
                elif scenario == "strong":
                    restored, = weak_hits
                    self.assertEqual(restored["id"], previous["id"])
                    self.assertNotIn("weak_support", restored["stationary_relink"])
                else:
                    self.assertFalse(weak_hits)
                self.assertEqual(len(strong), int(scenario == "strong"))

    def test_weak_return_preserves_full_footprint_lifetime_without_repeated_revival(self):
        pose = np.eye(4)
        blocked = np.column_stack((np.full(8, 5.), np.linspace(-.12, .12, 8), np.full(8, .4)))
        surface = np.column_stack((np.full(8, 8.2), np.linspace(-.20, .20, 8), np.full(8, .7)))
        policy = replay.mini_policy(stationary_vehicle_recovery=True, stationary_vehicle_weak_return=True)
        for stamp, expected in ((7_000_000_000, True), (7_500_000_001, False)):
            with self.subTest(stamp=stamp):
                tracker = FusionTracker(policy)
                for i in range(4):
                    previous, = tracker.scan(i * 500_000_000, [car()], pose)[0]
                tracker.scan(2_000_000_000, [], pose, points=blocked)
                weak = car(10.04, score=.28)
                restored, = tracker.scan(3_200_000_000, [weak], pose, points=surface)[0]
                self.assertIn("weak_support", restored["stationary_relink"])
                tracker.scan(4_400_000_000, [], pose, points=blocked)
                self.assertFalse(tracker.scan(5_000_000_000, [weak], pose, points=surface)[0])
                direct, = tracker.scan(stamp, [car()], pose, points=surface)[0]
                self.assertEqual(direct["id"] == previous["id"], expected)

    def test_stationary_confidence_counts_only_consecutive_measured_occlusion(self):
        pose = np.eye(4)
        blocked = np.column_stack((np.full(8, 5.), np.linspace(-.12, .12, 8), np.full(8, .4)))
        surface = np.column_stack((np.full(8, 8.2), np.linspace(-.20, .20, 8), np.full(8, .7)))
        for mode in ("disabled", "blocked", "missing", "visible", "through"):
            with self.subTest(mode=mode):
                policy = replay.mini_policy(stationary_vehicle_recovery=True,
                                             stationary_vehicle_occlusion_confidence=mode != "disabled")
                tracker = FusionTracker(policy)
                for stamp in (0, 500_000_000, 1_000_000_000, 1_500_000_000):
                    measured, = tracker.scan(stamp, [car()], pose)[0]
                tracker.scan(1_700_000_000, [], pose, points=blocked)
                middle = {"missing": None, "visible": surface, "through": blocked * 4.}.get(mode, blocked)
                tracker.scan(1_900_000_000, [], pose, points=middle)
                (predicted,), detected = tracker.scan(2_100_000_000, [], pose, points=blocked)
                self.assertFalse(detected)
                self.assertTrue(predicted["coasting"])
                self.assertEqual(predicted["id"], measured["id"])
                self.assertEqual(predicted["center"], measured["center"])
                uncorrected = measured["confidence"] * math.exp(-.6)
                if mode == "blocked":
                    evidence = predicted["occlusion_confidence"]
                    self.assertAlmostEqual(evidence["coverage_s"], .4)
                    self.assertGreater(evidence["prior"], uncorrected)
                    self.assertEqual(predicted["confidence"], evidence["prior"])
                    (later,), _ = tracker.scan(2_300_000_000, [], pose)
                    self.assertNotIn("occlusion_confidence", later)
                    self.assertAlmostEqual(later["confidence"], predicted["confidence"] * math.exp(-.2))
                else:
                    self.assertNotIn("occlusion_confidence", predicted)
                    self.assertAlmostEqual(predicted["confidence"], uncorrected)

    def test_stationary_confidence_carries_verified_occlusion_into_weak_return(self):
        pose = np.eye(4)
        blocked = np.column_stack((np.full(8, 5.), np.linspace(-.12, .12, 8), np.full(8, .4)))
        surface = np.column_stack((np.full(8, 8.2), np.linspace(-.20, .20, 8), np.full(8, .7)))
        recovered = []
        for enabled in (False, True):
            tracker = FusionTracker(replay.mini_policy(stationary_vehicle_recovery=True,
                                                        stationary_vehicle_weak_return=True,
                                                        stationary_vehicle_occlusion_confidence=enabled))
            for stamp in (0, 500_000_000, 1_000_000_000, 1_500_000_000):
                measured, = tracker.scan(stamp, [car()], pose)[0]
            for stamp in range(2_000_000_000, 5_000_000_001, 500_000_000):
                tracker.scan(stamp, [], pose, points=blocked)
            (restored,), detected = tracker.scan(5_500_000_000, [car(10.05, .28)], pose, points=surface)
            self.assertFalse(detected)
            self.assertEqual(restored["id"], measured["id"])
            self.assertIn("weak_support", restored["stationary_relink"])
            recovered.append(restored)
        earlier, later = recovered
        self.assertEqual(earlier["center"], later["center"])
        self.assertEqual(earlier["velocity"], later["velocity"])
        self.assertNotIn("occlusion_confidence", earlier)
        self.assertAlmostEqual(later["occlusion_confidence"]["coverage_s"], 3.)
        self.assertGreater(later["confidence"], earlier["confidence"])

    def test_lidar_only_replay_reads_returns_for_the_partial_footprint(self):
        def cloud(x, z):
            return np.column_stack((np.full(8, x), np.linspace(-.20, .20, 8), np.full(8, z)))

        pose = np.eye(4)
        times = (0., .5, 1., 1.5, 2., 2.5, 3., 6.1)
        frames = [dict(timestamp_ns=round(t * 1.e9), frame=f"scan-{i}", world_from_lidar=pose,
                       world_from_ego=pose, cameras=[]) for i, t in enumerate(times)]
        lower = dict(car(), center=[10., 0., .18])
        detections = [[car()] for _ in range(4)] + [[car(10.04, .32)], [car(10.04, .32)], [], [lower]]
        returns = {"scan-3": cloud(8.2, .65), "scan-4": cloud(8.2, .65), "scan-5": cloud(8.2, .65),
                   "scan-6": cloud(5., .37), "scan-7": cloud(8.2, .18)}
        policy = replay.mini_policy(stationary_vehicle_recovery=True, stationary_vehicle_partial_support=True)
        with patch.object(replay, "scan_points", side_effect=lambda frame: returns[frame["frame"]]):
            rows, _ = replay.replay(frames, [[] for _ in times], {"lidar": detections}, None,
                                    ("all", 1, 1, .8, 180), "lidar", policy)
        returning, = rows[-1]["tracks"]
        self.assertEqual(returning["id"], rows[0]["tracks"][0]["id"])
        self.assertEqual(returning["stationary_relink"]["height_support"]["shared_returns"], 8)

    def test_lidar_dropout_keeps_cameras_but_withholds_scans_and_point_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            scene, manifest = recording(Path(folder))
            frames, truth = replay.read_scene(manifest, manifest.read_bytes(), scene)
            for frame in frames:
                frame["cameras"][0]["detections"] = [DETECTION]
            streams = {"lidar": [[car()] for _ in frames]}
            weights = np.zeros(len(FEATURES))
            settings = ("all", 3, 3, .8, 180)
            with patch.object(replay, "scan_points", wraps=replay.scan_points) as points:
                rows, totals = replay.replay(frames, truth, streams, weights, settings, "lidar_dropout", recovery=True)
            self.assertEqual([row["lidar_status"] for row in rows],
                             ["accepted", "accepted", "missing", "missing", "missing", "accepted", "accepted"])
            self.assertEqual([call.args[0]["frame"] for call in points.call_args_list],
                             ["scan-1", "scan-2", "scan-6", "scan-7"])
            self.assertEqual(totals["lidar_dropped_frames"], 3)
            for row in rows[2:5]:
                self.assertEqual(row["source"], "camera_bearing")
                self.assertEqual(row["cameras"][0]["status"], "accepted")
                self.assertFalse(row["detected"])
                self.assertTrue(all(track["coasting"] for track in row["tracks"]))
            self.assertTrue(rows[5]["detected"])
            with self.assertRaisesRegex(ValueError, "single-scan"):
                replay.replay(frames, truth, streams, weights, settings, "lidar_dropout", offline=True)

    def test_reacquisition_uses_shared_measured_tracks_and_elapsed_capture_time(self):
        seconds = (0., .5, 1., 1.7, 2.4, 3., 3.1, 3.5)
        frames = [dict(timestamp_ns=round(t * 1.e9), world_from_ego=np.eye(4)) for t in seconds]
        coords = dict(same=3., changed=7., missing=11., left=15., coast_only=19.)
        truth = [[dict(id=name, kind="car", xy=[x, 0.]) for name, x in coords.items()
                  if name != "left" or i < 2] for i in range(len(frames))]

        def scan(*tracks):
            return dict(tracks=[dict(car(coords[target]), id=identity, coasting=coast)
                                for target, identity, coast in tracks])

        normal = [scan()] * len(frames)
        fault = normal.copy()
        normal[0] = scan(*[(target, target, False) for target in coords])
        normal[2] = scan(("same", "same", False), ("changed", "changed", False), ("missing", "missing", False))
        fault[0] = scan(*[(target, "b-" + target, target == "coast_only") for target in coords])
        fault[2] = scan(("same", "b-same", False), ("changed", "b-changed", True))
        fault[3] = scan(("changed", "new", False))
        fault[6] = scan(("missing", "b-missing", False))  # Past the two-second cutoff
        result = replay.track_reacquisition(frames, truth, normal, fault, first=2, count=1)
        self.assertEqual((result["anchor_frame"], result["first_restored_frame"], result["last_frame"]), (1, 3, 6))
        self.assertTrue(result["complete_window"])
        self.assertEqual(result["excluded_not_visible"], 1)
        self.assertEqual(result["counts"]["normal"], dict(same_id=3, new_id=0, missing=0))
        self.assertEqual(result["counts"]["lidar_dropout"], dict(same_id=1, new_id=1, missing=1))
        changed = next(row for row in result["objects"] if row["target"] == "changed")
        self.assertEqual(changed["lidar_dropout"],
                         dict(previous_id="b-changed", outcome="new_id", id="new", frame=4, latency_ms=700.))
        self.assertEqual(replay.track_reacquisition(frames, truth, normal, fault, 1, 1)["status"], "no_anchor")
        self.assertEqual(replay.track_reacquisition(frames, truth, normal, fault, 8, 1)["status"], "no_return")
        self.assertFalse(replay.track_reacquisition(frames[:4], truth[:4], normal[:4], fault[:4], 2, 1)
                         ["complete_window"])

    def test_recent_lidar_box_recovers_id_after_an_inaccurate_initial_velocity(self):
        policy = replay.TrackerPolicy(axial_velocity_prior=True, young_vehicle_recovery=True)
        tracker = FusionTracker(policy)
        identity = tracker.lidar(0, [car(10.)], [])[0]["id"]
        second = tracker.lidar(500_000_000, [car(16.)], [])[0]
        self.assertEqual(second["id"], identity)
        self.assertGreater(second["velocity"][0], 10.)

        recovered, = tracker.lidar(1_000_000_000, [car(16.02)], [])
        self.assertEqual(recovered["id"], identity)
        self.assertTrue(recovered["reanchored"])
        self.assertFalse(recovered["coasting"])
        np.testing.assert_allclose(recovered["velocity"], [0., 0.])
        self.assertEqual(tracker.live[0].motion_hits, 1)
        self.assertEqual(tracker.young_vehicle_reconnections, 1)

        following, = tracker.lidar(1_500_000_000, [car(16.04)], [])
        self.assertEqual(following["id"], identity)
        self.assertNotIn("reanchored", following)
        self.assertEqual(tracker.live[0].motion_hits, 2)

    def test_recovery_leaves_ambiguous_or_camera_only_candidates_unlinked(self):
        policy = replay.TrackerPolicy(axial_velocity_prior=True, young_vehicle_recovery=True)
        close = car(16.10)
        other = dict(car(15.70), id="other")
        frustum = dict(close, frustum=True)
        low = car(16.10, .25)
        rotated = dict(close, orientation_xyzw=[0., 0., .70710678, .70710678])
        cases = (([close, other], []), ([frustum], []), ([], [low]), ([rotated], []))
        for strong, weak in cases:
            with self.subTest(strong=strong, weak=weak):
                tracker = FusionTracker(policy)
                tracker.lidar(0, [car(10.)], [])
                tracker.lidar(500_000_000, [car(16.)], [])
                result = tracker.lidar(1_000_000_000, strong, weak)
                self.assertFalse(any(row.get("reanchored") for row in result))
                self.assertEqual(tracker.young_vehicle_reconnections, 0)

    def test_delayed_confirmation_and_recovery_do_not_steal_a_live_track(self):
        tracker = FusionTracker()
        self.assertFalse(tracker.lidar(0, [car(score=.5)], []))
        initial = tracker.lidar(500_000_000, [car(score=.5)], [])[0]["id"]
        tracker.lidar(1_000_000_000, [car()], [])
        self.assertFalse(tracker.lidar(3_000_000_000, [], []))
        self.assertEqual(tracker.lidar(3_500_000_000, [car()], [])[0]["id"], initial)
        other = tracker.lidar(5_500_000_000, [car(20.)], [])[0]
        self.assertNotEqual(other["id"], initial)
        self.assertEqual(tracker.lidar(6_000_000_000, [car(20.)], [])[0]["id"], other["id"])

    def test_vehicle_memory_needs_a_unique_match_with_image_and_lidar_evidence(self):
        def view(path, channel="CAM_FRONT"):
            return {channel: Crop(path, (20., 20., 80., 60.), (100, 80))}

        with tempfile.TemporaryDirectory() as folder:
            red = Path(folder) / "red.png"
            blue = Path(folder) / "blue.png"
            for file, color in ((red, (10, 18, 210)), (blue, (215, 20, 10))):
                image = np.full((80, 100, 3), color, dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(file), image))
            policy = replay.mini_policy(vehicle_appearance=True)
            cases = [
                ([car(10.2)], {"car": view(red)}, True),
                ([car(10.2)], {"car": view(blue)}, False),
                ([car(10.2)], {"car": view(red, "CAM_BACK")}, False),
                ([car(10.2)], {}, False),
                ([car(19.)], {"car": view(red)}, False),
                ([car(10.2), dict(car(10.6), id="other")], {"car": view(red), "other": view(red)}, False),
            ]
            for candidates, views, expected in cases:
                with self.subTest(candidates=candidates, views=views):
                    tracker = FusionTracker(policy)
                    identity = tracker.lidar(0, [car()], [], vehicle_views={"car": view(red)})[0]["id"]
                    for stamp in (500_000_000, 1_000_000_000):
                        tracker.lidar(stamp, [car()], [], vehicle_views={"car": view(red)})
                    self.assertEqual(tracker.lidar(3_000_000_000, [], []), [])
                    result = tracker.lidar(5_200_000_000, candidates, [], vehicle_views=views)
                    restored = [row for row in result if row["id"] == identity]
                    self.assertEqual(bool(restored), expected)
                    if restored:
                        self.assertEqual(restored[0]["vehicle_relink"]["camera"], "CAM_FRONT")
                        self.assertAlmostEqual(restored[0]["vehicle_relink"]["gap_s"], 4.2)
                        follow = tracker.lidar(5_700_000_000, [car(10.25)], [], vehicle_views={"car": view(red)})
                        self.assertEqual(follow[0]["id"], identity)
                        self.assertNotIn("vehicle_relink", follow[0])
                    self.assertEqual(tracker.vehicle_memory.recovered, int(expected))

    def test_vehicle_gallery_excludes_missing_cameras_and_obscured_crops(self):
        hit = dict(camera="CAM_FRONT", bounds=[35., 30., 87., 68.], score=.8, iou=.7)
        box = dict(car(), camera_evidence=[hit])
        view = dict(camera_id="CAM_FRONT", image="capture.png", image_size=[160, 120],
                    detections=[dict(class_name="car", confidence=.8, bbox_xyxy=hit["bounds"])])
        self.assertEqual(set(vehicle_crops([box], [view])["car"]), {"CAM_FRONT"})
        self.assertEqual(vehicle_crops([box], []), {})
        overlapping = dict(class_name="car", confidence=.8, bbox_xyxy=[55., 37., 86., 68.])
        self.assertEqual(vehicle_crops([box], [dict(view, detections=[*view["detections"], overlapping])]), {})
        self.assertEqual(vehicle_crops([dict(box, frustum=True)], [view]), {})

    def test_vehicle_reidentification_uses_lidar_projected_crop_when_the_image_detector_misses(self):
        stamp = 5_200_000_000
        side, height = np.meshgrid(np.linspace(-.60, .60, 4), [.38, .76, 1.14])
        surface = np.column_stack((np.full(side.size, 8.4), side.ravel(), height.ravel()))
        obstruction = np.column_stack((np.full(side.size, 4.5), side.ravel() * .5, height.ravel() * .5))
        policy = replay.mini_policy(vehicle_appearance=True, vehicle_projected_appearance=True)
        with tempfile.TemporaryDirectory() as folder:
            red = Path(folder) / "red.png"
            blue = Path(folder) / "blue.png"
            for file, color in ((red, (10, 18, 210)), (blue, (215, 20, 10))):
                self.assertTrue(cv2.imwrite(str(file), np.full((120, 160, 3), color, dtype=np.uint8)))
            camera = dict(camera_id="CAM_FRONT", image=str(red), image_size=(160, 120), timestamp_ns=stamp,
                          T_camera_source=[[0., -1., 0., 0.], [0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]],
                          K=[[210., 0., 80.], [0., 210., 60.], [0., 0., 1.]])
            candidate = car(10.15)
            for case in ("visible", "blocked", "too few returns", "stale camera", "different side", "different color"):
                with self.subTest(case=case):
                    points = {"blocked": np.vstack((surface, obstruction)), "too few returns": surface[:7]}.get(case, surface)
                    view = {"stale camera": dict(camera, timestamp_ns=stamp - 56_000_000),
                            "different color": dict(camera, image=str(blue))}.get(case, camera)
                    bearing = (1., 0.) if case == "different side" else (-1., 0.)
                    old = {"CAM_FRONT": Crop(red, (50., 22., 108., 65.), (160, 120), bearing)}
                    tracker = FusionTracker(policy)
                    for when in (0, 500_000_000, 1_000_000_000):
                        previous, = tracker.lidar(when, [car()], [], vehicle_views={"car": old})
                    projection = ProjectedVehicleCrops([candidate], [view], points, stamp)
                    current, = tracker.lidar(stamp, [candidate], [], vehicle_projection=projection)
                    self.assertEqual(current["id"] == previous["id"], case == "visible")
                    if case == "visible":
                        link = current["vehicle_relink"]
                        self.assertEqual(link["camera"], "CAM_FRONT")
                        self.assertEqual(link["projected_crop"]["returns"], 12)
                        self.assertFalse(current.get("camera_evidence"))
                    self.assertEqual(tracker.vehicle_memory.projected_recovered, int(case == "visible"))

    def test_lidar_body_reidentification_checks_shape_age_and_competing_cars(self):
        length, height = np.meshgrid(np.linspace(-1.85, 1.85, 22), [.12, .27, .43])
        body = np.column_stack((length.ravel(), np.full(length.size, .76), height.ravel()))
        old = car(12.)
        rotated = dict(car(12.16), orientation_xyzw=[0., 0., 1., 0.])
        opposite = body * [1., -1., 1.]
        policy = replay.mini_policy(vehicle_appearance=True, vehicle_shape_recovery=True, vehicle_shape_velocity=True)
        for case in ("opposite side", "lower roof", "ambiguous", "long gap without camera", "long gap with camera"):
            with self.subTest(case=case):
                tracker = FusionTracker(policy)
                prior = {"car": {"CAM_FRONT": Crop(Path("reference.png"), (20., 20., 80., 60.), (100, 80))}}
                for stamp in (0, 500_000_000):
                    previous, = tracker.scan(stamp, [old], np.eye(4), points=body + old["center"],
                                              vehicle_views=prior if case == "long gap with camera" else None)[0]
                points = opposite + rotated["center"]
                boxes = [rotated]
                if case == "lower roof":
                    points = points - [0., 0., .36]
                if case == "ambiguous":
                    boxes = [dict(rotated, id="left", center=[12.16, -1.65, .7]),
                             dict(rotated, id="right", center=[12.16, 1.65, .7])]
                    points = np.vstack([opposite + box["center"] for box in boxes])
                stamp = 4_600_000_000 if case.startswith("long gap") else 2_650_000_000
                restored, _ = tracker.scan(stamp, boxes, np.eye(4), points=points)
                kept = case in ("opposite side", "long gap with camera")
                self.assertEqual(any(row["id"] == previous["id"] for row in restored), kept)
                self.assertEqual(tracker.vehicle_shapes.recovered, int(kept))
                if kept:
                    link = restored[0]["vehicle_shape_relink"]
                    self.assertEqual(link["camera_history"], case == "long gap with camera")
                    self.assertGreaterEqual(link["pairs"], 14)
                    self.assertLess(link["roof_error_m"], .01)
                    if case == "opposite side":
                        velocity = link["velocity_update"]
                        self.assertLess(velocity["after_mps"], velocity["before_mps"])
                        self.assertAlmostEqual(velocity["displacement_m"], .16)
                    else:
                        self.assertNotIn("velocity_update", link)

    def test_shape_velocity_preserves_filter_update_with_motion_or_stale_history(self):
        for name, center, motion in (("moving return", 13., (0, .25)),
                                     ("moving before gap", 12.2, (0, 2.5)),
                                     ("stale speed", 12.2, (-1, .10))):
            with self.subTest(name=name):
                original = car(12.)
                observed = car(center)
                direct = CuboidTrack("track-1", original, 0)
                shape = CuboidTrack("track-1", original, 0)
                for track in (direct, shape):
                    track.state[3] = 1.
                    track.predict(2_000_000_000)
                direct.observe_lidar(observed)
                self.assertIsNone(shape.observe_shape_return(observed, motion))
                np.testing.assert_array_equal(shape.state, direct.state)
                np.testing.assert_array_equal(shape.cov, direct.cov)

    def test_camera_score_requires_visibility(self):
        weights = np.zeros(len(FEATURES))
        weights[FEATURES.index("camera_agreement")] = 10.
        boxes = [car(), car(-10., .2)]
        fused, confirmed = rescore(boxes, [camera(0)], weights)
        self.assertEqual(confirmed, boxes[:1])
        self.assertGreater(fused[0]["confidence"], .5)
        self.assertEqual(fused[1]["confidence"], .2)

    def test_paired_replay_fallback_and_post_gap_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene, manifest = recording(root)
            frames = [json.loads(line) for line in manifest.read_text().splitlines()]
            for i, frame in enumerate(frames):
                frame["sample_token"] = f"{i:032x}"
            manifest.write_text("".join(json.dumps(frame) + "\n" for frame in frames))
            lidar, fusion = root / "lidar.json", root / "fusion.json"
            for path in [lidar, fusion]:
                results = {}
                for frame in frames:
                    sample = frame["sample_token"]
                    box = dict(sample_token=sample, translation=[10., 0., .7], size=[2., 4., 1.5],
                               rotation=[1., 0., 0., 0.], velocity=[0., 0.], detection_name="car",
                               detection_score=.92, attribute_name="vehicle.parked")
                    results[sample] = [box] if path == fusion else []
                    if path == fusion and frame is frames[-1]:
                        results[sample].append(dict(box, translation=[19., 0., .7]))
                meta = dict(use_lidar=True, use_camera=path == fusion, use_radar=False, use_map=False, use_external=False)
                path.write_text(json.dumps(dict(meta=meta, results=results)))

            def detect(_cache, frames):
                for frame in frames:
                    frame["cameras"][0]["detections"] = [DETECTION]
                return "fixture"

            result = root / "run" / "result"
            args = argparse.Namespace(manifest=manifest, scene=scene, camera="CAM_FRONT", first_frame=3,
                                      frame_count=3, yaw_deg=2., delay_ms=180, lidar_json=lidar, fusion_json=fusion,
                                      output=result / "summary.json", cache=root / "cache")
            with patch.object(replay, "detect_frames", side_effect=detect):
                summary = replay.run(args)
            self.assertEqual(summary["tracker_preset"], "baseline")
            self.assertEqual(summary["totals"]["normal"]["missed"], 0)
            for mode in replay.FAULTS:
                row = summary["totals"][mode]
                self.assertEqual([row[key] for key in ("missed", "id_switch", "track_gap", "lidar_frames")],
                                 [3, 1, 1, 3])
                case = next(c for c in summary["cases"] if c["kind"] == "id_switch" and c["mode"] == mode)
                self.assertEqual(case["frame"], "scan-6")
                self.assertEqual(case["previous_frames"], {"car-1": "scan-3"})
                self.assertEqual(case["track_transitions"]["car-1"], dict(
                    category="car", previous_id="track-1", current_id="track-2", previous_still_visible=False))
            labels = json.loads((result / "normal" / scene / "scan-6" / "scene.json").read_text())
            self.assertEqual(labels["boxes"][0]["id"], "track-1")
            false_detection = next(row for row in summary["cases"] if row["kind"] == "false_positive")
            self.assertEqual((false_detection["mode"], false_detection["frame"]), ("normal", "scan-7"))
            folder = result / "normal-detections" / scene / "scan-7"
            detections = json.loads((folder / "scene.json").read_text())["boxes"]
            box_id, = false_detection["false_detection_ids"]
            self.assertEqual(next(box["center"] for box in detections if box["id"] == box_id), [19., 0., .7])
            self.assertTrue((result / "lidar-detections" / scene / "scan-7" / "scene.json").is_file())
            detections, tracks = collect(manifest, [result], "dropout")
            self.assertFalse(detections["results"][frames[2]["sample_token"]])
            self.assertEqual(tracks["results"][frames[5]["sample_token"]][0]["tracking_id"], scene + "/track-2")
            with self.assertRaises(ValueError):
                paired_boxes(frames, fusion, lidar)
            results.pop(sample)
            fusion.write_text(json.dumps(dict(meta=meta, results=results)))
            with self.assertRaises(ValueError):
                paired_boxes(frames, lidar, fusion)
            self.assertIn("tracker_sha256", summary["provenance"])
            with self.assertRaisesRegex(ValueError, "recorded decision"):
                collect(manifest, [result], "recovered")
            # A skipped recovery still scores the full scene with its yaw results.
            prior = collect(manifest, [result], "yaw")
            provenance = dict(summary["provenance"], alignment_sha256="geometry", yaw_review_sha256="review",
                              sweep_sha256="sweeps", refinement_sha256="offline")
            report = dict(summary, provenance=provenance, previous_sweep=True, offline_refinement=True,
                          totals=dict(summary["totals"], yaw=dict(yaw_review=dict(applied=False))))
            (result / "summary.json").write_text(json.dumps(report))
            self.assertEqual(collect(manifest, [result], "recovered"), prior)
            report["totals"]["yaw"]["yaw_review"]["applied"] = True
            (result / "summary.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "recorded decision"):
                collect(manifest, [result], "recovered")
            incorrect = dict(summary, provenance=dict(summary["provenance"], surface_review_sha256="unexpected"))
            (result / "summary.json").write_text(json.dumps(incorrect))
            with self.assertRaisesRegex(ValueError, "two-scan offline"):
                collect(manifest, [result], "normal")
            (result / "summary.json").write_text(json.dumps(summary))
            (result / "replay.json").write_text("[]")
            with self.assertRaises(ValueError):
                collect(manifest, [result], "normal")


if __name__ == "__main__":
    unittest.main()
