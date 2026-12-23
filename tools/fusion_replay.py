"""Replay timestamped cameras and 3D proposals under a bounded input delay."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import signal
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

if __package__:
    from . import fusion_gaps, fusion_identity, fusion_routing, fusion_static, fusion_surface, fusion_temporal
    from . import fusion_detail, fusion_pedestrian_motion, fusion_standing, fusion_stationary, fusion_vehicle_review, fusion_yaw
    from .fusion_alignment import AlignmentMonitor, compare_matches, matched_observations
    from .fusion_offline import refine
    from .fusion_velocity import VelocityReview, reference_velocities
    from .fusion_inputs import native_boxes, paired_boxes
    from .fusion_recovery import recover, recover_with_ground, scan_points
    from .fusion_scores import WEIGHTS, load_weights, rescore
    from .nuscenes_download import install_lock
    from .sensor_fault_ab import fault_frame, read_scene, regression_case, validate_fault
    from .surround_observations import detect_frames
    from .fusion_tracker import FusionTracker, TrackerPolicy, mini_policy, transform_box
    from . import fusion_vehicle_links, fusion_vehicle_signature, fusion_vehicle_surface
    from .perception_data import validate_scene
    from .processing_queue import write_json
    from .research_results import scene_payload
    from .surround_metrics import match_centers
else:
    import fusion_detail
    import fusion_pedestrian_motion
    import fusion_standing
    import fusion_stationary
    import fusion_gaps
    import fusion_identity
    import fusion_routing
    import fusion_static
    import fusion_surface
    import fusion_temporal
    import fusion_vehicle_review
    import fusion_yaw
    from fusion_alignment import AlignmentMonitor, compare_matches, matched_observations
    from fusion_offline import refine
    from fusion_velocity import VelocityReview, reference_velocities
    from fusion_inputs import native_boxes, paired_boxes
    from fusion_recovery import recover, recover_with_ground, scan_points
    from fusion_scores import WEIGHTS, load_weights, rescore
    from nuscenes_download import install_lock
    from sensor_fault_ab import fault_frame, read_scene, regression_case, validate_fault
    from surround_observations import detect_frames
    from fusion_tracker import FusionTracker, TrackerPolicy, mini_policy, transform_box
    import fusion_vehicle_links
    import fusion_vehicle_signature
    import fusion_vehicle_surface
    from perception_data import validate_scene
    from processing_queue import write_json
    from research_results import scene_payload
    from surround_metrics import match_centers

WAIT_NS = 100_000_000
ANGLE_LIMIT_DEG = 1.
METRICS = ("missed", "false_positive", "id_switch", "track_gap")
FAULTS = ("dropout", "yaw", "delay")
REACQUISITION_NS = 2_000_000_000


def camera_events(frame, mode, channel, angle, delay_ms):
    """Keep capture time immutable. Sort eligible observations inside a 100 ms reorder buffer."""
    altered = fault_frame(frame, mode, channel, angle) if mode == "yaw" else frame
    logs, cameras = [], []
    for expected, camera in zip(frame["cameras"], altered["cameras"], strict=True):
        affected = channel in ("all", camera["camera_id"])
        stamp = camera["timestamp_ns"]
        arrival = stamp + (delay_ms * 1_000_000 if affected and mode == "delay" else 0)
        relative = np.asarray(camera["T_camera_source"])[:3, :3] @ np.asarray(expected["T_camera_source"])[:3, :3].T
        error = np.rad2deg(np.arccos(np.clip((relative.trace() - 1) * .5, -1, 1)))
        status = "accepted"
        if mode == "dropout" and affected:
            status, arrival = "missing", None
        elif arrival > frame["timestamp_ns"] + WAIT_NS:
            status = "late"
        elif error > ANGLE_LIMIT_DEG + 1.e-6:
            status = "calibration"
        else:
            cameras.append(camera)
        logs.append(dict(channel=camera["camera_id"], capture_ns=stamp, arrival_ns=arrival, status=status))
    return cameras, logs


def local_objects(boxes, frame):
    ego = np.asarray(frame["world_from_ego"])[:2, 3]
    rows = []
    for box in boxes:
        kind = box["class_name"]
        xy = np.asarray(box["center"][:2])
        if kind in ("car", "pedestrian") and np.linalg.norm(xy - ego) <= 30.:
            rows.append(dict(kind="person" if kind == "pedestrian" else kind, xy=xy, id=box["id"]))
    return rows


class SceneMetrics:
    def __init__(self):
        self.last = {}
        self.previous = {}
        self.gaps = set()
        self.transitions = {}
        self.totals = Counter(dict.fromkeys(METRICS, 0))

    def score(self, frame, targets, detected, tracks):
        detections = local_objects(detected, frame)
        _, _, pairs = match_centers(targets, detections)
        seen = {targets[i]["id"] for i, _ in pairs}
        used = {j for _, j in pairs}
        missed = {target["id"]: None for target in targets if target["id"] not in seen}
        false = {box["id"]: None for j, box in enumerate(detections) if j not in used}
        estimates = local_objects(tracks, frame)
        _, _, pairs = match_centers(targets, estimates, self.previous)
        current = {targets[i]["id"]: estimates[j]["id"] for i, j in pairs}
        switches, recovered = {}, {}
        self.transitions = {}
        visible_ids = {box["id"] for box in estimates}
        measured_ids = {box["id"] for box in tracks if not box.get("coasting", False)}
        measured_owners = {identity: target for target, identity in current.items() if identity in measured_ids}
        categories = {target["id"]: target["kind"] for target in targets}
        for gt, identity in current.items():
            if gt in self.last:
                previous, token = self.last[gt]
                if identity != previous:
                    switches[gt] = token
                if gt in self.gaps:
                    recovered[gt] = token
                if gt in switches or gt in recovered:
                    transition = dict(category=categories[gt], previous_id=previous, current_id=identity,
                                      previous_still_visible=previous in visible_ids)
                    if identity != previous and previous in measured_owners:
                        transition["previous_other_target"] = measured_owners[previous]
                    self.transitions[gt] = transition
            self.last[gt] = identity, frame["frame"]
        present = {t["id"] for t in targets}
        self.gaps = (self.last.keys() & present) - current.keys()
        self.last = {key: value for key, value in self.last.items() if key in present}
        self.previous = current
        scores = dict(missed=missed, false_positive=false, id_switch=switches, track_gap=recovered)
        self.totals.update({name: len(events) for name, events in scores.items()})
        return scores


def track_reacquisition(frames, truth, normal, fault, first, count):
    """Compare first measured track IDs on the same labeled objects after LiDAR returns."""
    anchor = first - 2
    restored = first + count - 1
    if anchor < 0 or restored >= len(frames):
        return dict(status="no_anchor" if anchor < 0 else "no_return")

    def measured(index, rows):
        tracks = local_objects([box for box in rows[index]["tracks"] if not box["coasting"]], frames[index])
        targets = truth[index]
        _, _, pairs = match_centers(targets, tracks)
        return {targets[i]["id"]: tracks[j]["id"] for i, j in pairs}

    modes = {"normal": normal, "lidar_dropout": fault}
    before = {mode: measured(anchor, rows) for mode, rows in modes.items()}
    common = before["normal"].keys() & before["lidar_dropout"].keys()
    categories = {target["id"]: target["kind"] for target in truth[anchor]}
    start = frames[restored]["timestamp_ns"]
    end = start + REACQUISITION_NS
    counts = {mode: dict(same_id=0, new_id=0, missing=0) for mode in modes}
    references, found = {}, {mode: {} for mode in modes}
    last = restored
    for i in range(restored, len(frames)):
        stamp = frames[i]["timestamp_ns"]
        if stamp > end:
            break
        last = i
        for target in truth[i]:
            if target["id"] in common:
                references.setdefault(target["id"], i + 1)
        for mode, rows in modes.items():
            for target, identity in measured(i, rows).items():
                if target in common and target not in found[mode]:
                    outcome = "same_id" if identity == before[mode][target] else "new_id"
                    found[mode][target] = dict(outcome=outcome, id=identity, frame=i + 1,
                                               latency_ms=(stamp - start) / 1_000_000)
    objects = []
    for target, frame in sorted(references.items()):
        item = dict(target=target, category=categories[target], first_reference_frame=frame)
        for mode in modes:
            result = found[mode].get(target, {"outcome": "missing"})
            item[mode] = dict(previous_id=before[mode][target], **result)
            counts[mode][result["outcome"]] += 1
        objects.append(item)
    order = {"new_id": 0, "missing": 1, "same_id": 2}
    objects.sort(key=lambda row: order[row["lidar_dropout"]["outcome"]])
    return dict(status="scored", anchor_frame=anchor + 1, first_restored_frame=restored + 1,
                last_frame=last + 1, window_ms=REACQUISITION_NS // 1_000_000,
                complete_window=frames[-1]["timestamp_ns"] >= end,
                excluded_not_visible=len(common) - len(references), counts=counts, objects=objects)


def compare_events(frame, mode, baseline, actual, transitions, detections=()):
    for key, events in actual.items():
        row = regression_case(frame, mode, key, baseline[key], events)
        if row is None:
            continue
        if key in ("id_switch", "track_gap"):
            row["track_transitions"] = {obj: transitions[obj] for obj in row["new_ids"]}
        if key == "false_positive":
            added = (sorted(box["id"] for box in detections if box.get("ground_recovered") and box["id"] in events)
                     if mode == "ground_recovery" else [])
            if added:
                row["added_false_detections"] = added
            else:
                row["false_detection_ids"] = sorted(events)
        yield row


def save_boxes(folder, frame, boxes, model):
    payload = scene_payload(frame, model, "lidar_flu")
    local = np.linalg.inv(frame["world_from_lidar"])
    fields = ("id", "center", "size", "orientation_xyzw", "confidence", "class_name")
    payload["boxes"] = [transform_box({k: box[k] for k in fields}, local)
                        for box in boxes]
    write_json(folder / frame["scene"] / frame["frame"] / "scene.json", validate_scene(payload), compact=True)


def timeline(frames, mode, settings, paired):
    events, inputs = [], []
    channel, first, count, angle, delay_ms = settings
    for i, frame in enumerate(frames):
        fault = mode if mode in FAULTS and first <= i + 1 < first + count else "normal"
        cameras, log = camera_events(frame, fault, channel, angle, delay_ms)
        # Precomputed results are bound to the exact inputs used at inference.
        if mode == "lidar" or (paired and fault in FAULTS and (fault == "yaw" or len(cameras) != len(log))):
            cameras = []
        inputs.append((cameras, log))
        if mode not in ("lidar", "confirmed"):
            for j, camera in enumerate(cameras):
                events.append((camera["timestamp_ns"], 0, i, j))
        events.append((frame["timestamp_ns"], 1, i, None))
    return sorted(events), inputs


def proposals(mode, boxes, cameras, weights, paired, degraded, ego_xy, *, global_assignment=False, include_evidence=False):
    if mode == "lidar" or not cameras or (paired is not None and degraded):
        return boxes, "lidar"
    if paired is not None:
        return paired, "paired"
    rescored, confirmed = rescore(boxes, cameras, weights, ego_xy, global_assignment=global_assignment,
                                  include_evidence=include_evidence)
    if mode == "confirmed":
        return confirmed, "confirmed"
    return rescored, "adaptive"


def replay(frames, truth, streams, weights, settings, mode, policy=TrackerPolicy(),
           *, recovery=False, routing=None, progress=None, offline=False, velocity_review=None, vehicle_geometry=True,
           detail=None, correction=None, ground_masks=None):
    if mode == "lidar_dropout" and (offline or "sweeps" in streams or "fusion" in streams):
        raise ValueError("LiDAR dropout needs causal replay with native, single-scan detections.")
    if mode == "ground_recovery" and (ground_masks is None or routing is None or not recovery or
                                      offline or "fusion" in streams or "sweeps" in streams):
        raise ValueError("Ground recovery needs classified single scans and native sparse recovery.")
    if "sweeps" in streams:
        if __package__:
            from .fusion_sweeps import supplement
        else:
            from fusion_sweeps import supplement
    tracker = FusionTracker(policy)
    guard = (fusion_static.StaticPedestrianGuard(policy.weak_score)
             if offline and "sweeps" in streams and mode not in ("lidar", "confirmed") else None)
    surface = fusion_surface.SurfaceReview() if guard is not None else None
    vehicles = fusion_vehicle_review.VehicleReview() if guard is not None else None
    temporal = fusion_temporal.TemporalReview() if guard is not None else None
    zoom = fusion_detail.DetailReview(detail) if detail is not None and guard is not None else None
    router = fusion_routing.SparseRouter(routing) if routing is not None else None
    ground_router = fusion_routing.SparseRouter(routing) if mode == "ground_recovery" else None
    metrics = SceneMetrics()
    events, inputs = timeline(frames, mode, settings, "fusion" in streams)
    if correction is not None:
        adjusted = fusion_yaw.correct([views for views, _ in inputs], correction)
        inputs = [(views, log) for views, (_, log) in zip(adjusted, inputs, strict=True)]
    times = np.zeros(len(frames))
    output, tentative = [], []
    _, first, count, _, _ = settings
    for stamp, is_lidar, i, j in events:
        frame = frames[i]
        cameras, log = inputs[i]
        dropped = mode == "lidar_dropout" and first <= i + 1 < first + count
        points = None
        point_offsets = None
        memory = tracker.stationary_memory
        needs_visibility = memory is not None and bool(memory.parked or memory.partial_parked)
        projects = policy.vehicle_projected_appearance and cameras and mode not in ("lidar", "confirmed")
        if is_lidar and not dropped and "fusion" not in streams:
            needs_surface = policy.vehicle_surface_update and any(t.surface_candidate(stamp) for t in tracker.live)
            needs_hold = policy.single_hit_vehicle_hold and any(t.can_hold_vehicle_id(stamp) for t in tracker.live)
            # The replay p95 measures fusion and tracking, excluding scan decoding.
            if policy.vehicle_surface_motion and mode != "lidar":
                points, point_offsets = scan_points(frame, with_timing=True)
            elif (needs_visibility or needs_surface or needs_hold or policy.vehicle_shape_recovery or
                  (projects and tracker.vehicle_memory.tracks) or
                  (recovery and cameras and mode != "confirmed")):
                points = scan_points(frame)
        start = perf_counter_ns()
        world = np.asarray(frame["world_from_lidar"])
        degraded = len(cameras) != len(frame["cameras"])
        if not is_lidar:
            tracker.camera(cameras[j], world)
        else:
            paired = streams["fusion"][i] if "fusion" in streams else None
            ego_xy = np.linalg.solve(world, frame["world_from_ego"])[:2, 3]
            if dropped:
                # Preserve the clock and camera bearing updates. The missing scan
                # supplies neither a detection nor points for frustum recovery.
                boxes, source = [], "camera_bearing" if cameras else "prediction"
            else:
                boxes, source = proposals(mode, streams["lidar"][i], cameras, weights, paired, degraded, ego_xy,
                                          global_assignment=policy.global_assignment,
                                          include_evidence=zoom is not None or policy.vehicle_appearance)
            if recovery and source == "adaptive":
                boxes = recover(frame, boxes, cameras, ego_xy, points=points, router=router)
                if ground_router is not None:
                    boxes = recover_with_ground(frame, boxes, cameras, ego_xy, points,
                                                ground_masks[frame["frame"]], ground_router)
            if "sweeps" in streams and mode != "confirmed":
                boxes = supplement(boxes, streams["sweeps"][i], cameras, weights, ego_xy)
                if zoom is not None:
                    zoom.observe(boxes, streams["lidar"][i], streams["sweeps"][i], cameras, ego_xy, points)
            if guard is not None:
                boxes = guard.filter(stamp, boxes, cameras, world, ego_xy)
            features = fusion_identity.person_features(boxes, cameras) if policy.appearance_recovery else None
            crops = fusion_vehicle_links.vehicle_crops(boxes, cameras) if policy.vehicle_appearance else None
            projection = fusion_vehicle_links.ProjectedVehicleCrops(boxes, cameras, points, stamp) if (
                projects and points is not None and boxes) else None
            tracks, strong = tracker.scan(stamp, boxes, world, allow_weak=mode != "confirmed", features=features,
                                          vehicle_views=crops, vehicle_projection=projection,
                                          points=points, point_offsets=point_offsets)
            if surface is not None:
                surface.observe(stamp, tracks, world, ego_xy, cameras, points)
                temporal.observe(stamp, tracker.live)
                vehicles.observe(frame, tracker.live, cameras)
            output.append(dict(source=source, cameras=log, tracks=tracks, detected=strong,
                               lidar_status="missing" if dropped else "accepted"))
            if offline:
                tentative.append([t.output() for t in tracker.live if not t.confirmed and t.last_lidar == stamp])
        times[i] += (perf_counter_ns() - start) / 1.e6
        if is_lidar and progress is not None:
            progress(len(output), len(frames))
    refinement = {}
    if offline:
        start = perf_counter_ns()
        published = [row["tracks"] for row in output]
        if vehicles is not None:
            decisions = vehicles.review(published, tentative, [row["detected"] for row in output])
        scans = vehicles.scans if vehicles is not None and vehicle_geometry else None
        tracks, refinement = refine([f["timestamp_ns"] for f in frames], published, tentative, vehicle_scans=scans)
        if surface is not None:
            refinement["vehicle_review"] = decisions
            surface.finish(tracks, refinement)
            additions = temporal.finish(frames, tracks)
            refinement["temporal_detections"] = sum(map(len, additions))
            for row, added in zip(output, additions, strict=True):
                row["detected"].extend(added)
            if recovery:
                refinement["pedestrian_gaps"] = fusion_gaps.bridge(frames, tracks, [c for c, _ in inputs], scan_points)
                if zoom is not None:
                    extra, refinement["detail"] = zoom.finish(frames, tracks, additions, read_points=scan_points,
                                                              gaps=refinement["pedestrian_gaps"])
                    for row, added in zip(output, extra, strict=True):
                        row["detected"].extend(added)
                if vehicle_geometry:
                    detected = [row["detected"] for row in output]
                    refinement.update(vehicles.refine(frames, tracks, scan_points, detected))
                    refinement["pedestrian_motion"] = fusion_pedestrian_motion.refine(frames, tracks)
                    refinement["standing"] = fusion_standing.refine(frames, tracks)
        for row, updated in zip(output, tracks, strict=True):
            row["tracks"] = updated
        refinement["refinement_ms"] = (perf_counter_ns() - start) / 1.e6
    if guard is not None:
        refinement["static_candidates_rejected"] = guard.discarded
    for index, (frame, targets, row) in enumerate(zip(frames, truth, output, strict=True)):
        row["events"] = metrics.score(frame, targets, row["detected"], row["tracks"])
        row["transitions"] = metrics.transitions
        if velocity_review is not None:
            velocity_review.record(index, metrics.previous, row["tracks"])
    restored = sum(bool(box.get("frustum")) for row in output for box in row["detected"])
    from_sweeps = sum(bool(b.get("previous_sweep")) and not b["coasting"] for row in output for b in row["tracks"])
    if policy.vehicle_surface_update:
        refinement["vehicle_surface_updates"] = sum("vehicle_surface" in box for row in output for box in row["tracks"])
    if policy.vehicle_surface_motion:
        refinement["moving_surface_updates"] = sum("point_age_ms" in box.get("vehicle_surface", {})
                                                    for row in output for box in row["tracks"])
    if policy.single_hit_vehicle_hold:
        refinement["single_hit_vehicle_links"] = tracker.single_hit_vehicle_links
    if policy.vehicle_projected_appearance:
        refinement["vehicle_projected_links"] = tracker.vehicle_memory.projected_recovered
    if policy.vehicle_shape_recovery:
        refinement["vehicle_shape_links"] = tracker.vehicle_shapes.recovered
    if policy.vehicle_shape_velocity:
        refinement["vehicle_shape_velocity_updates"] = sum(
            "velocity_update" in box.get("vehicle_shape_relink", {}) for row in output for box in row["tracks"])
    if policy.stationary_vehicle_weak_return:
        refinement["weak_stationary_links"] = sum("weak_support" in box.get("stationary_relink", {})
                                                   for row in output for box in row["tracks"])
    if policy.stationary_vehicle_occlusion_confidence:
        refinement["occlusion_confidence_updates"] = sum("occlusion_confidence" in box
                                                          for row in output for box in row["tracks"])
    return output, dict(metrics.totals, **refinement, pair_updates=from_sweeps,
                        camera_updates=tracker.camera_updates, recovered_boxes=restored,
                        young_vehicle_reconnections=tracker.young_vehicle_reconnections,
                        sparse_candidates=router.considered if router is not None else 0,
                        sparse_accepted=router.accepted if router is not None else 0,
                        appearance_links=tracker.memory.recovered if tracker.memory is not None else 0,
                        vehicle_appearance_links=tracker.vehicle_memory.recovered if tracker.vehicle_memory is not None else 0,
                        stationary_vehicle_links=tracker.stationary_memory.recovered if tracker.stationary_memory else 0,
                        lidar_dropped_frames=sum(row["lidar_status"] == "missing" for row in output),
                        lidar_frames=sum(row["source"] == "lidar" for row in output),
                        replay_p95_ms=float(np.percentile(times, 95)))


def yaw_plan(frames, detections, inputs):
    return fusion_yaw.estimate([f["timestamp_ns"] for f in frames],
                               [f["world_from_ego"] for f in frames],
                               [f["world_from_lidar"] for f in frames],
                               [cameras for cameras, _ in inputs], detections)


def recovery_changes(frames, original, recovered):
    """Keep per-object ID events even when an improvement cancels out a regression."""
    numbers = {f["frame"]: i for i, f in enumerate(frames, 1)}
    changes = []
    for i, (a, b) in enumerate(zip(original, recovered, strict=True), 1):
        before, after = a["events"], b["events"]
        delta = {k: len(after[k]) - len(before[k]) for k in METRICS if len(before[k]) != len(after[k])}
        examples = {}
        for field in ("id_switch", "track_gap"):
            rows = []
            for source, own, other in (("B", b, a), ("A", a, b)):
                events = own["events"][field]
                for target in sorted(events.keys() - other["events"][field].keys()):
                    rows.append(dict(source=source, previous_frame=numbers[events[target]],
                                     **own["transitions"][target]))
            if rows:
                examples[field] = rows
        if delta or examples:
            changes.append(dict(frame=i, delta=delta, examples=examples))
    return changes


def alignment_traces(frames, detections, settings):
    """Compare accepted inputs outside the timed tracking loop. No access to labels."""
    channel, first, count, angle, delay = settings
    monitors = {mode: AlignmentMonitor() for mode in ("normal", "yaw")}
    traces = {mode: [] for mode in monitors}
    for i, (frame, boxes) in enumerate(zip(frames, detections, strict=True), 1):
        cameras, log = camera_events(frame, "normal", channel, angle, delay)
        original = matched_observations(boxes, cameras)
        if first <= i < first + count:
            cameras, log = camera_events(frame, "yaw", channel, angle, delay)
            altered = matched_observations(boxes, cameras)
        else:
            altered = original
        for mode, matches in (("normal", original), ("yaw", altered)):
            rows = {name: list(pairs.values()) for name, pairs in matches.items()}
            traces[mode].append(monitors[mode].update(frame["timestamp_ns"], rows))
        traces["yaw"][-1]["paired_views"] = compare_matches(original, altered, log)
    return traces


def evaluate(frames, truth, streams, weights, settings, folder, model, policy=TrackerPolicy(),
             *, recovery=False, routing=None, offline=False, detail=None, lidar_dropout=False, ground_masks=None):
    modes = ["lidar", "normal", *FAULTS]
    if lidar_dropout:
        modes.append("lidar_dropout")
    if ground_masks is not None:
        modes.append("ground_recovery")
    if "fusion" not in streams:
        modes.insert(1, "confirmed")
    totals, runs, cases = {}, {}, []
    reference_motion = reference_velocities(frames, truth)
    motion = {}
    for mode in modes:
        label = {"lidar": "LiDAR only", "confirmed": "Camera check", "normal": "Fusion",
                 "lidar_dropout": "LiDAR dropout", "ground_recovery": "Pedestrian ground recovery"}.get(mode, mode.title())
        def progress(done, total):
            if done % max(1, total // 20) == 0 or done == total:
                print(f"Tracking · {label} · {done}/{total}", flush=True)
        progress(0, len(frames))
        if mode != "confirmed":
            motion[mode] = VelocityReview(reference_motion)
        rows, totals[mode] = replay(frames, truth, streams, weights, settings, mode, policy,
                                    recovery=recovery, routing=routing, progress=progress, offline=offline,
                                    velocity_review=motion.get(mode), detail=detail,
                                    ground_masks=ground_masks if mode == "ground_recovery" else None)
        compare = mode not in ("confirmed", "lidar")
        if compare:
            baseline = "lidar" if mode == "normal" else "normal"
            totals[mode]["velocity_error_mps"] = motion[mode].compare(motion[baseline])
        runs[mode] = rows
        recorded_model = model + " + Patchwork++" if mode == "ground_recovery" else model
        for i, (frame, row) in enumerate(zip(frames, rows, strict=True)):
            if compare:
                reference = "lidar" if mode == "normal" else "normal"
                cases.extend(compare_events(frame, mode, runs[reference][i]["events"], row["events"],
                                            row["transitions"], row["detected"]))
            if mode != "confirmed":
                save_boxes(folder / mode, frame, row["tracks"], recorded_model)
    false_modes = {row["mode"] for row in cases if row["kind"] == "false_positive"}
    detection_modes = false_modes | {"lidar" if mode == "normal" else "normal" for mode in false_modes}
    if ground_masks is not None:
        detection_modes.update(("normal", "ground_recovery"))
    for mode in sorted(detection_modes):
        recorded_model = model + " + Patchwork++" if mode == "ground_recovery" else model
        for frame, row in zip(frames, runs[mode], strict=True):
            save_boxes(folder / (mode + "-detections"), frame, row["detected"], recorded_model)
    if "fusion" not in streams:
        for mode, trace in alignment_traces(frames, streams["lidar"], settings).items():
            totals[mode]["alignment"] = trace
    if offline and "sweeps" in streams and "fusion" not in streams:
        for mode in ("normal", "yaw"):
            _, inputs = timeline(frames, mode, settings, False)
            totals[mode]["yaw_review"] = yaw_plan(frames, streams["lidar"], inputs)
        plan = totals["yaw"]["yaw_review"]
        if plan["applied"]:
            label = "Yaw recovery"
            progress(0, len(frames))
            review = VelocityReview(reference_motion)
            rows, recovered = replay(frames, truth, streams, weights, settings, "yaw", policy,
                                     recovery=recovery, routing=routing, progress=progress, offline=True,
                                     velocity_review=review, detail=detail, correction=plan)
            recovered["velocity_error_mps"] = review.compare(motion["yaw"])
            recovered["changes"] = recovery_changes(frames, runs["yaw"], rows)
            for frame, row in zip(frames, rows, strict=True):
                save_boxes(folder / "recovered", frame, row["tracks"], model + " + yaw recovery")
            runs["recovered"], totals["recovered"] = rows, recovered
    if lidar_dropout:
        _, first, count, _, _ = settings
        totals["lidar_dropout"]["track_reacquisition"] = track_reacquisition(
            frames, truth, runs["normal"], runs["lidar_dropout"], first, count)
    if ground_masks is not None:
        resolved = []
        for i, (targets, normal, candidate) in enumerate(zip(truth, runs["normal"], runs["ground_recovery"], strict=True), 1):
            restored = normal["events"]["missed"].keys() - candidate["events"]["missed"].keys()
            pedestrians = sorted(t["id"] for t in targets if t["kind"] == "person" and t["id"] in restored)
            if pedestrians:
                resolved.append(dict(frame=i, objects=pedestrians))
        totals["ground_recovery"]["recovered_pedestrians"] = resolved
    records = []
    for i, frame in enumerate(frames):
        records.append(dict(frame=frame["frame"], timestamp_ns=frame["timestamp_ns"],
                            sample_token=frame["sample_token"], variants={k: v[i] for k, v in runs.items()}))
    write_json(folder / "replay.json", records, compact=True)
    return totals, cases


def tracker_settings(args):
    path = getattr(args, "tracker_config", None)
    preset = getattr(args, "tracker_preset", None)
    if path is not None:
        if preset is not None:
            raise ValueError("Choose a tracker preset or a frozen configuration")
        return "custom", TrackerPolicy(**json.loads(path.read_text()))
    if preset is None:
        preset = "baseline" if args.lidar_json or args.fusion_json else "motion"
    if preset in ("mini", "mini-offline", "mini-vehicle"):
        motion = preset == "mini-offline" and getattr(args, "previous_sweep", False)
        paired = getattr(args, "lidar_json", None) or getattr(args, "fusion_json", None)
        native_causal = preset != "mini-offline" and not paired
        stationary_recovery = native_causal and not getattr(args, "previous_sweep", False)
        return preset, mini_policy(pedestrian_motion=motion, vehicle_appearance=preset == "mini-vehicle",
                                   vehicle_projected_appearance=preset == "mini-vehicle" and stationary_recovery,
                                   vehicle_shape_recovery=preset == "mini-vehicle" and stationary_recovery,
                                   vehicle_shape_velocity=preset == "mini-vehicle" and stationary_recovery,
                                   clip_pedestrian_bearings=native_causal, vehicle_elevation=native_causal,
                                   stationary_vehicle_recovery=stationary_recovery,
                                   stationary_vehicle_consensus=stationary_recovery,
                                   stationary_vehicle_occluded_return=stationary_recovery,
                                   stationary_vehicle_time_history=stationary_recovery,
                                   stationary_vehicle_ownership_guard=stationary_recovery,
                                   stationary_vehicle_partial_support=stationary_recovery,
                                   stationary_vehicle_weak_return=stationary_recovery,
                                   stationary_vehicle_occlusion_confidence=stationary_recovery,
                                   vehicle_surface_update=stationary_recovery, vehicle_surface_motion=stationary_recovery,
                                   single_hit_vehicle_hold=stationary_recovery)
    if preset in ("motion", "appearance"):
        return preset, TrackerPolicy(temporal_evidence=True, global_assignment=True, axial_velocity_prior=True,
                                     appearance_recovery=preset == "appearance")
    if preset != "baseline":
        raise ValueError("Unknown tracker preset")
    return preset, TrackerPolicy()


def prepare_ground_masks(frames, runner, workspace):
    if __package__:
        from .object_cloud_ground import classify_ground, read_ground_mask
    else:
        from object_cloud_ground import classify_ground, read_ground_mask
    method = "patchworkpp"
    binary = sha256(runner.read_bytes()).hexdigest()
    start = perf_counter_ns()
    folder = classify_ground({frame["frame"]: frame for frame in frames}, runner, workspace, method=method)
    if sha256(runner.read_bytes()).hexdigest() != binary:
        raise ValueError("Native ground executable changed during mask preparation.")
    masks, checksum = {}, sha256()
    for frame in frames:
        token = frame["frame"]
        _, mask = read_ground_mask(folder, token, Path(frame["lidar"]).stat().st_size // 20)
        checksum.update(token.encode() + b"\0" + mask.tobytes())
        masks[token] = mask
    sources = (Path(__file__).with_name(name) for name in ("driving_frustum.py", "fusion_recovery.py"))
    code = sha256(b"\0".join(path.read_bytes() for path in sources)).hexdigest()
    return masks, dict(method=method, mask_sha256=checksum.hexdigest(), runner_sha256=binary, source_sha256=code,
                       preparation_ms=(perf_counter_ns() - start) / 1.e6)


def run(args):
    manifest = args.manifest.resolve(strict=True)
    content = manifest.read_bytes()
    frames, truth = read_scene(manifest, content, args.scene)
    validate_fault(frames, args.camera, args.first_frame, args.frame_count, args.yaw_deg)
    if not 1 <= args.delay_ms <= 2000:
        raise ValueError("Camera delay must be 1 to 2000 ms")
    settings = args.camera, args.first_frame, args.frame_count, args.yaw_deg, args.delay_ms
    folder = args.output.resolve().parent
    if args.output.name != "summary.json" or folder.exists():
        raise ValueError("Choose a new result directory ending in /summary.json")
    folder.parent.mkdir(parents=True, exist_ok=True)
    preset, policy = tracker_settings(args)
    sparse = getattr(args, "sparse_recovery", False)
    recovery = getattr(args, "recover_frustums", False) or sparse
    offline = preset == "mini-offline"
    two_sweeps = getattr(args, "previous_sweep", False)
    use_detail = getattr(args, "pedestrian_detail", False)
    lidar_dropout = getattr(args, "lidar_dropout", False)
    ground_recovery = getattr(args, "compare_ground", False)
    if use_detail and not (two_sweeps and offline):
        raise ValueError("Pedestrian detail requires previous-scan recovery and the Mini offline tracker")
    if two_sweeps and (not sparse or preset not in ("mini", "mini-offline")):
        raise ValueError("Previous-scan recovery requires Mini tracking and sparse recovery.")
    routing = None
    if recovery and (args.lidar_json or args.fusion_json):
        raise ValueError("Camera-guided recovery requires native detections")
    if policy.vehicle_appearance and (args.lidar_json or args.fusion_json):
        raise ValueError("Vehicle re-ID needs native detections with matched camera crops")
    if policy.stationary_vehicle_recovery and (offline or two_sweeps or args.lidar_json or args.fusion_json):
        raise ValueError("Stationary vehicle recovery needs native, single-scan causal tracking")
    if lidar_dropout and (offline or two_sweeps or args.lidar_json or args.fusion_json):
        raise ValueError("LiDAR dropout needs causal replay with native, single-scan detections.")
    if ground_recovery and (offline or two_sweeps or not sparse or args.lidar_json or args.fusion_json):
        raise ValueError("Ground recovery needs native, single-scan sparse recovery.")
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if args.lidar_json or args.fusion_json:
        if not args.lidar_json or not args.fusion_json:
            raise ValueError("Select both LiDAR-only and camera-LiDAR predictions")
        streams, provenance = paired_boxes(frames, args.lidar_json, args.fusion_json)
        model = "Paired 3D detections + asynchronous EKF"
        weights = None
    else:
        if not (args.runner and args.python_root and args.detector_config):
            raise ValueError("Select a Studio runner and installed CenterPoint tiny runtime")
        weights = load_weights()
        if two_sweeps:
            if __package__:
                from .fusion_sweeps import replay_scans
            else:
                from fusion_sweeps import replay_scans
            native, sweeps, scan_pairs = replay_scans(
                manifest, args.scene, args.detector_config, args.python_root, args.runner.parent,
                args.sweep_cache or cache / "sweep-inference", keyframes=frames)
        else:
            native = native_boxes(cache, frames, args.runner, args.python_root, args.detector_config)
        streams = {"lidar": native["boxes"]}
        model = "CenterPoint tiny + YOLOX-s + learned fusion + asynchronous EKF"
        provenance = dict(native_sha256=native["version"], providers=native["providers"],
                          detector_p95_ms=float(np.percentile(native["detector_ms"], 95)),
                          score_model_sha256=sha256(WEIGHTS.read_bytes()).hexdigest())
    provenance["tracker_sha256"] = sha256(Path(__file__).with_name("fusion_tracker.py").read_bytes()).hexdigest()
    if policy.vehicle_appearance:
        provenance.update(fusion_vehicle_links.provenance())
    if policy.vehicle_projected_appearance:
        provenance["vehicle_projected_appearance"] = True
    if policy.vehicle_shape_recovery:
        provenance.update(fusion_vehicle_signature.provenance())
    if policy.stationary_vehicle_recovery:
        provenance["stationary_vehicle_sha256"] = fusion_stationary.fingerprint()
    if policy.vehicle_surface_update:
        provenance.update(fusion_vehicle_surface.provenance())
    if policy.vehicle_surface_motion:
        provenance["vehicle_surface_motion"] = True
    if policy.single_hit_vehicle_hold:
        provenance["single_hit_vehicle_hold"] = True
    if two_sweeps:
        streams["sweeps"] = sweeps
        provenance["scan_pairs"] = scan_pairs
        provenance["scan_decoder_sha256"] = sha256(Path(__file__).with_name("driving_perception.py").read_bytes()).hexdigest()
        model += " + previous scan"
        provenance["sweep_sha256"] = sha256(Path(__file__).with_name("fusion_sweeps.py").read_bytes()).hexdigest()
        if offline:
            provenance.update(fusion_vehicle_review.provenance())
            provenance["pedestrian_motion_sha256"] = sha256(Path(fusion_pedestrian_motion.__file__).read_bytes()).hexdigest()
            provenance["standing_sha256"] = sha256(Path(fusion_standing.__file__).read_bytes()).hexdigest()
            provenance["yaw_review_sha256"] = sha256(Path(fusion_yaw.__file__).read_bytes()).hexdigest()
            provenance["alignment_sha256"] = sha256(Path(__file__).with_name("fusion_alignment.py").read_bytes()).hexdigest()
            provenance["temporal_model_sha256"] = sha256(Path(fusion_temporal.__file__).read_bytes()).hexdigest()
            provenance["gap_model_sha256"] = sha256(Path(fusion_gaps.__file__).read_bytes()).hexdigest()
            provenance["surface_review_sha256"] = sha256(Path(fusion_surface.__file__).read_bytes()).hexdigest()
            provenance["static_guard_sha256"] = sha256(Path(fusion_static.__file__).read_bytes()).hexdigest()
    if offline:
        model += " (Mini offline)"
        provenance["refinement_sha256"] = sha256(Path(__file__).with_name("fusion_offline.py").read_bytes()).hexdigest()
    elif preset == "mini":
        model += " (Mini tuned)"
    elif preset == "mini-vehicle":
        model += " (Mini + vehicle re-ID)"
    cv2.setNumThreads(4)
    with install_lock(cache / ".lock", wait=True):
        provenance["yolox_sha256"] = detect_frames(cache, frames)
        if policy.appearance_recovery:
            print("Preparing pedestrian appearance model", flush=True)
            net = fusion_identity.load_model(cache)
    if sparse:
        routing = fusion_routing.load_router(provenance=provenance)
        model += " + sparse recovery"
        provenance["routing_sha256"] = sha256(fusion_routing.WEIGHTS.read_bytes()).hexdigest()
    if policy.appearance_recovery:
        start = perf_counter_ns()
        count = fusion_identity.prepare_appearance(frames, net)
        provenance.update(appearance_sha256=fusion_identity.SHA256, appearance_crops=count,
                          appearance_preparation_ms=(perf_counter_ns() - start) / 1.e6)
        model += " + OSNet"
        print(f"Pedestrian features · {count} crops", flush=True)
    detail = None
    if use_detail:
        detail = fusion_detail.CropPredictor(args.sweep_cache or cache / "sweep-inference",
                                             provenance["yolox_sha256"],
                                             progress=lambda n: print(f"Pedestrian crops · {n}", flush=True))
        provenance.update(fusion_detail.provenance())
        model += " + pedestrian detail"
    with TemporaryDirectory(dir=folder.parent, prefix=".fusion-") as temp:
        stage = Path(temp) / "result"
        ground_masks = None
        if ground_recovery:
            ground_masks, provenance["ground_recovery"] = prepare_ground_masks(frames, args.runner, Path(temp))
        totals, cases = evaluate(frames, truth, streams, weights, settings, stage, model, policy,
                                 recovery=recovery, routing=routing, offline=offline, detail=detail,
                                 lidar_dropout=lidar_dropout, ground_masks=ground_masks)
        if detail:
            provenance["detail_inference"] = detail.stats()
        if manifest.read_bytes() != content:
            raise ValueError("Recording changed during replay")
        reported_policy = asdict(policy)
        for feature in ("vehicle_appearance", "vehicle_projected_appearance", "vehicle_shape_recovery", "vehicle_shape_velocity",
                        "clip_pedestrian_bearings", "vehicle_elevation",
                        "stationary_vehicle_recovery", "stationary_vehicle_consensus", "stationary_vehicle_occluded_return",
                        "stationary_vehicle_time_history", "stationary_vehicle_ownership_guard",
                        "stationary_vehicle_partial_support", "stationary_vehicle_weak_return",
                        "stationary_vehicle_occlusion_confidence", "vehicle_surface_update", "vehicle_surface_motion",
                        "single_hit_vehicle_hold"):
            if not reported_policy[feature]:
                del reported_policy[feature]
        summary = dict(type="NuScenesSensorFaultAB", version=1, manifest=str(manifest),
                       prepared_sha256=sha256(content).hexdigest(), scene=args.scene, frames=len(frames),
                       camera=args.camera, first_frame=args.first_frame, frame_count=args.frame_count,
                       yaw_deg=args.yaw_deg, delay_ms=args.delay_ms, wait_ms=WAIT_NS // 1_000_000,
                       angle_limit_deg=ANGLE_LIMIT_DEG, range_m=30., match_distance_m=2.,
                       pipeline="paired" if weights is None else "adaptive", model=model,
                       replay_sha256=sha256((stage / "replay.json").read_bytes()).hexdigest(),
                       frustum_recovery=recovery, sparse_recovery=sparse, tracker_preset=preset, tracker_policy=reported_policy,
                       offline_refinement=offline, previous_sweep=two_sweeps, pedestrian_detail=use_detail,
                       lidar_dropout=lidar_dropout, ground_recovery=ground_recovery,
                       provenance=provenance, totals=totals, cases=cases)
        write_json(stage / "summary.json", summary)
        stage.rename(folder)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--camera", default="CAM_FRONT")
    parser.add_argument("--first-frame", type=int, required=True)
    parser.add_argument("--frame-count", type=int, required=True)
    parser.add_argument("--yaw-deg", type=float, default=2.)
    parser.add_argument("--delay-ms", type=int, default=180)
    parser.add_argument("--lidar-dropout", action="store_true",
                        help="Also compare a missing LiDAR window with the camera stream intact")
    parser.add_argument("--compare-ground", action="store_true",
                        help="Compare an additional Patchwork++ pass for missed pedestrians")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pedestrian-detail", action="store_true",
                        help="Recheck unresolved pedestrians at native resolution after two-scan tracking")
    parser.add_argument("--previous-sweep", action="store_true",
                        help="Supplement the current scan with a second, ego-aligned CenterPoint pass")
    parser.add_argument("--sweep-cache", type=Path, help="Share current scans, scan pairs and pedestrian crops with Driving")
    parser.add_argument("--sparse-recovery", action="store_true",
                        help="Add scene-aware sparse proposals after camera-guided recovery")
    parser.add_argument("--recover-frustums", action="store_true",
                        help="Recover missed objects from accepted camera boxes and current LiDAR points")
    tracking = parser.add_mutually_exclusive_group()
    tracking.add_argument("--tracker-preset", choices=["baseline", "motion", "appearance", "mini", "mini-offline", "mini-vehicle"],
                          help="Default: motion for native detections, baseline for paired submissions")
    tracking.add_argument("--tracker-config", type=Path, help="Frozen 3D tracker policy JSON")
    for name in ("runner", "python-root", "detector-config", "lidar-json", "fusion-json"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()

    def cancel(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        run(args)
    except KeyboardInterrupt:
        parser.exit(130, "Comparison cancelled.\n")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"3D replay: {error}\n")


if __name__ == "__main__":
    main()
