"""Import research outputs into Studio and compare offline driving trajectories."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .perception_data import _rotation_quaternion, nusc, rigid_transform, save_scene, validate_scene
else:
    from perception_data import _rotation_quaternion, nusc, rigid_transform, save_scene, validate_scene

OCC_SHAPE = (200, 200, 16)
OCC_CLASSES = ("others", "barrier", "bicycle", "bus", "car", "construction_vehicle",
               "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
               "other_flat", "sidewalk", "terrain", "manmade", "vegetation", "free")
MOTION_LOOKBACK_NS = 500_000_000
MAX_POSE_GAP_NS = 750_000_000
STOPPED_MPS = .5
MOVING_MPS = 1.
TURN_YAW_DEGREES = 15.
TURN_MIN_TRAVEL_M = 2.


def records(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def frame_by_sample(recording, token):
    for frame in records(recording / "frames.jsonl"):
        if frame.get("sample_token") == token:
            return frame
    raise ValueError(f"Sample {token} does not belong to the prepared nuScenes recording")


def scene_payload(frame, model, coordinates):
    return {
        "schema_version": 1, "type": "SceneSnapshot", "scene_id": frame["frame"],
        "timestamp_ns": frame["timestamp_ns"], "timestamp_domain": frame["timestamp_domain"],
        "frame_id": coordinates, "units": "meters", "source": "prediction",
        "provenance": {"producer": "perception_studio.research_import", "model_id": model,
                       "dataset_id": frame["dataset"]},
    }


def detection_scene(frame, submission, model):
    scene = scene_payload(frame, model, "lidar_flu")
    world_from_lidar = rigid_transform(frame["world_from_lidar"])
    lidar_from_world = np.linalg.inv(world_from_lidar)
    sample = frame["sample_token"]
    boxes = []
    for index, box in enumerate(submission["results"][sample]):
        if box["sample_token"] != sample:
            raise ValueError("Detection box token differs from its sample group")
        center = lidar_from_world[:3, :3] @ box["translation"] + lidar_from_world[:3, 3]
        rotation = np.asarray(nusc._rotation_matrix(nusc._quaternion(box["rotation"], "detection rotation"))).reshape(3, 3)
        width, length, height = box["size"]
        boxes.append({"id": f"box-{index}", "class_name": box["detection_name"],
            "center": center.tolist(), "size": [length, width, height],
            "orientation_xyzw": _rotation_quaternion(lidar_from_world[:3, :3] @ rotation),
            "confidence": box["detection_score"]})
    scene.update(boxes=boxes, T_world_frame=world_from_lidar.tolist())
    return validate_scene(scene)


def map_scene(frame, submission, model, min_score=.5):
    if not np.isfinite(min_score) or not 0 <= min_score <= 1:
        raise ValueError("Use a map display score between 0 and 1")
    scene = scene_payload(frame, model, "lidar_flu")
    entry = next((row for row in submission["results"] if row["sample_token"] == frame["sample_token"]), None)
    if entry is None:
        raise ValueError("MapTR results are missing the selected sample")
    polylines = []
    for index, vector in enumerate(entry["vectors"]):
        original = vector["pts"]
        if (vector["pts_num"] != len(original) or len(original) < 2 or any(len(point) != 2 for point in original)
                or not np.isfinite(np.asarray(original, dtype=float)).all()):
            raise ValueError("Expected MapTR XY polylines with matching point counts")
        score = vector["confidence_level"]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Expected a finite MapTR score between 0 and 1")
        if score < min_score:
            continue
        polylines.append({"id": f"map-{index}", "class_name": vector["cls_name"],
                          "points": [[*point, 0] for point in original],
                          "confidence": score})
    scene.update(vector_map=polylines, T_world_frame=frame["world_from_lidar"])
    scene["provenance"]["notes"] = (f"Display: {len(polylines)} of {len(entry['vectors'])} original vectors with score >= {min_score:g}. "
                                    "Original model results and evaluation remain unfiltered.")
    return validate_scene(scene)


def occupancy_labels(array):
    if array.shape != OCC_SHAPE or array.dtype.kind not in "iu" or np.any((array < 0) | (array > 17)):
        raise ValueError("Expected Occ3D-nuScenes integer XYZ labels, [200, 200, 16], classes 0–17")
    return array


def occupancy_scene(frame, array, model):
    scene = scene_payload(frame, model, "ego_flu")
    cells = occupancy_labels(array)
    occupied = np.argwhere(cells != 17)
    # The sparse SceneSnapshot is for display. Metrics below use the full grid.
    stride = max(1, (len(occupied) + 39999) // 40000)
    legend = [{"id": i, "name": name, "color_rgb": [(71 * i + 55) % 200 + 45,
               (31 * i + 15) % 180 + 55, (101 * i + 82) % 180 + 65]}
              for i, name in enumerate(OCC_CLASSES)]
    scene.update(classes=legend, T_world_frame=frame["world_from_ego"],
        occupancy={"origin": [-40, -40, -1], "voxel_size": [.4, .4, .4], "shape": list(OCC_SHAPE),
            "cells": [{"index": [int(v) for v in index], "class_id": int(cells[tuple(index)]),
                       "state": "occupied", "probability": 1.0} for index in occupied[::stride]]})
    scene["provenance"]["notes"] = "Sparse display of hard classes. 1.0 encodes a discrete class assignment."
    return validate_scene(scene)


def occupancy_metrics(prediction, ground_truth, mask):
    prediction = occupancy_labels(prediction)
    if (ground_truth.shape != OCC_SHAPE or ground_truth.dtype.kind not in "iu" or
            mask.shape != OCC_SHAPE or np.any((mask != 0) & (mask != 1))):
        raise ValueError("Incompatible Occ3D ground-truth grid or camera mask")
    visible = mask.astype(bool)
    labels = ground_truth[visible]
    if not len(labels) or np.any((labels < 0) | (labels > 17)):
        raise ValueError("Camera-visible ground-truth classes must be in 0–17")
    pairs = labels.astype(np.int32) * 18 + prediction[visible]
    counts = np.bincount(pairs, minlength=18 * 18).reshape(18, 18)
    intersection = counts.diagonal()
    union = counts.sum(0) + counts.sum(1) - intersection
    per_class = {name: float(intersection[i] / union[i]) for i, name in enumerate(OCC_CLASSES[:-1]) if union[i]}
    return {"visible_voxels": int(len(labels)), "semantic_iou": per_class,
            "miou": float(np.mean(list(per_class.values()))) if per_class else None}


def motion_labels(xy, yaw_change, offsets_ns, past_speed):
    interval_starts = np.r_[0, offsets_ns[:-1]]
    distances = np.linalg.norm(np.diff(np.vstack((np.zeros(2), xy)), axis=0), axis=1)
    speed = distances * 1e9 / (offsets_ns - interval_starts)
    ending_speed = speed[offsets_ns > offsets_ns[-1] - MOTION_LOOKBACK_NS]
    events = []
    if np.all(speed <= STOPPED_MPS):
        events.append("stationary")
    if past_speed is not None:
        if past_speed >= MOVING_MPS and np.all(ending_speed <= STOPPED_MPS):
            events.append("stop")
        if past_speed <= STOPPED_MPS and np.all(ending_speed >= MOVING_MPS):
            events.append("restart")
    if distances.sum() >= TURN_MIN_TRAVEL_M:
        threshold = np.deg2rad(TURN_YAW_DEGREES)
        if np.max(yaw_change) >= threshold:
            events.append("left_turn")
        if np.min(yaw_change) <= -threshold:
            events.append("right_turn")
    return events


def future_trajectory_targets(frames, steps, interval_ns, max_gap_ns=MAX_POSE_GAP_NS, history_offsets_ns=()):
    history_offsets = np.asarray(history_offsets_ns, dtype=np.int64)
    if np.any(history_offsets >= 0) or np.any(np.diff(history_offsets) <= 0):
        raise ValueError("Pose history offsets must be strictly increasing and precede the prediction origin")
    groups = defaultdict(list)
    for frame in frames:
        if "world_from_ego" not in frame:
            continue
        if abs(frame["ego_timestamp_ns"] - frame["timestamp_ns"]) <= 50_000_000:
            groups[(frame["dataset"], frame["scene"], frame["timestamp_domain"])].append(frame)
    offsets = np.arange(1, steps + 1, dtype=np.int64) * interval_ns
    for (dataset, scene, domain), group in groups.items():
        group.sort(key=lambda frame: frame["ego_timestamp_ns"])
        times = np.array([frame["ego_timestamp_ns"] for frame in group], dtype=np.int64)
        if np.any(np.diff(times) <= 0):
            raise ValueError("Repeated or invalid ego-pose timestamps")
        poses = np.stack([rigid_transform(frame["world_from_ego"]) for frame in group])
        positions = poses[:, :3, 3]
        yaw = np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0]))
        gaps_before = np.r_[0, np.cumsum(np.diff(times) > max_gap_ns)]
        for i, frame in enumerate(group):
            query = times[i] + offsets
            right = np.searchsorted(times, query)
            if right[-1] >= len(group):
                break
            left = right - 1
            gaps = times[right] - times[left]
            if gaps_before[right[-1]] != gaps_before[i]:
                continue
            fraction = ((query - times[left]) / gaps)[:, None]
            future = positions[left] + fraction * (positions[right] - positions[left])
            rotation = poses[i, :3, :3]
            target = ((future - positions[i]) @ rotation)[:, :2]
            yaw_change = yaw[left] + fraction[:, 0] * (yaw[right] - yaw[left]) - yaw[i]
            history = None
            if len(history_offsets):
                history_times = times[i] + history_offsets
                after = np.searchsorted(times, history_times, side="right")
                before = after - 1
                if before[0] < 0 or after[-1] > i or gaps_before[before[0]] != gaps_before[i]:
                    continue
                weights = (history_times - times[before]) / (times[after] - times[before])
                history_world = positions[before] + weights[:, None] * (positions[after] - positions[before])
                history_xy = ((history_world - positions[i]) @ rotation)[:, :2]
                history_yaw = yaw[before] + weights * (yaw[after] - yaw[before]) - yaw[i]
                history = np.column_stack((history_xy, history_yaw)).tolist()
            velocity = np.zeros(2)
            if i and times[i] - times[i - 1] <= max_gap_ns:
                velocity = ((positions[i] - positions[i - 1]) @ rotation)[:2] / ((times[i] - times[i-1]) / 1e9)
            past_time = times[i] - MOTION_LOOKBACK_NS
            past_index = np.searchsorted(times, past_time, side="right") - 1
            past_speed = None
            if past_index >= 0 and gaps_before[past_index] == gaps_before[i]:
                progress = (past_time - times[past_index]) / (times[past_index + 1] - times[past_index])
                past_position = positions[past_index] + progress * (positions[past_index + 1] - positions[past_index])
                past_speed = float(np.linalg.norm(((positions[i] - past_position) @ rotation)[:2])) / (
                    MOTION_LOOKBACK_NS / 1e9)
            row = {
                "dataset": dataset, "scene": scene, "frame": frame["frame"], "timestamp_domain": domain,
                "timestamp_ns": int(times[i]), "frame_id": "ego_flu", "units": "meters",
                "future_offset_ns": offsets.tolist(), "recorded_xy": target.tolist(),
                "constant_velocity_xy": (offsets[:, None] * 1e-9 * velocity).tolist(),
                "past_speed_mps": past_speed, "motion_labels": motion_labels(target, yaw_change, offsets, past_speed),
            }
            if history is not None:
                row["history_xy_yaw"] = history
            yield row


def aligned_trajectories(targets, rows):
    predictions = {}
    for row in rows:
        key = (row["scene"], row["frame"])
        if key in predictions:
            raise ValueError(f"Repeated prediction for {key}")
        predictions[key] = row
    comparing_model = bool(predictions)
    for target in targets:
        key = (target["scene"], target["frame"])
        if comparing_model:
            row = predictions.pop(key, None)
            if row is None:
                raise ValueError(f"Missing prediction for {key}")
            if any(row[field] != target[field] for field in
                   ("timestamp_ns", "timestamp_domain", "frame_id", "units", "future_offset_ns")):
                raise ValueError(f"Timestamp, frame or horizon mismatch for {key}")
            xy = np.asarray(row["predicted_xy"], dtype=float)
        else:
            xy = np.asarray(target["constant_velocity_xy"])
        recorded = np.asarray(target["recorded_xy"], dtype=float)
        if (recorded.shape != (len(target["future_offset_ns"]), 2) or not len(recorded) or
                not np.isfinite(recorded).all() or xy.shape != recorded.shape or not np.isfinite(xy).all()):
            raise ValueError(f"Invalid predicted trajectory for {key}")
        yield target, recorded, xy
    if predictions:
        raise ValueError("Prediction file includes frames outside the evaluation set")


def trajectory_metrics(targets, rows, model):
    errors = [np.linalg.norm(xy - recorded, axis=1) for _, recorded, xy in aligned_trajectories(targets, rows)]
    if not errors:
        raise ValueError("No full-horizon trajectory targets")
    distances = np.stack(errors)
    return {"model": model, "frames": len(errors), "ade_m": float(distances.mean()),
            "fde_m": float(distances[:, -1].mean())}


def vla_trajectory(target, coordinates, step_ns, trajectory_set, sample):
    if target["frame_id"] != "ego_flu" or target["units"] != "meters":
        raise ValueError("Alpamayo evaluation requires ego FLU targets in meters")
    if coordinates.ndim != 5 or coordinates.shape[0] != 1 or coordinates.shape[-1] != 3:
        raise ValueError("Expected Alpamayo pred_xyz with shape [1, sets, samples, steps, 3]")
    if not 0 <= trajectory_set < coordinates.shape[1] or not 0 <= sample < coordinates.shape[2]:
        raise ValueError("Requested trajectory set or sample is absent")
    native = coordinates[0, trajectory_set, sample, :, :2]
    offsets = np.asarray(target["future_offset_ns"], dtype=np.int64)
    if len(native) == 0 or not np.isfinite(native).all() or offsets[-1] > len(native) * step_ns:
        raise ValueError("VLA trajectories must cover the evaluation horizon with finite positions")
    # Alpamayo reports positions in the t0 ego frame, with XYZ in meters.
    times = np.arange(len(native) + 1, dtype=np.int64) * step_ns
    xy = np.column_stack([np.interp(offsets, times, np.r_[0., axis]) for axis in native.T])
    row = {field: target[field] for field in
           ("scene", "frame", "timestamp_ns", "timestamp_domain", "frame_id", "units", "future_offset_ns")}
    row["predicted_xy"] = xy.tolist()
    return row


def import_alpamayo(targets, manifest, step_ns, trajectory_set, sample):
    try:
        from safetensors.numpy import load_file
    except ImportError as error:
        raise ValueError("Install safetensors to import Alpamayo output") from error
    captures = {}
    for row in records(manifest):
        key = (row["scene"], row["frame"])
        if key in captures:
            raise ValueError(f"Repeated VLA output for {key}")
        captures[key] = row
    for target in targets:
        key = (target["scene"], target["frame"])
        row = captures.pop(key, None)
        if row is None:
            raise ValueError(f"Missing Alpamayo output for {key}")
        if row["timestamp_ns"] != target["timestamp_ns"] or row["timestamp_domain"] != target["timestamp_domain"]:
            raise ValueError(f"VLA t0 differs from the trajectory target for {key}")
        path = manifest.parent / row["output"]
        coordinates = load_file(path)["pred_xyz"]
        result = vla_trajectory(target, coordinates, step_ns, trajectory_set, sample)
        summary = manifest.parent / row["summary"] if row.get("summary") else path.with_name("output.json")
        if row.get("summary") or summary.is_file():
            if summary.stat().st_size > 1024 * 1024:
                raise ValueError("Alpamayo's output.json exceeds the review size limit")
            payload = summary.read_bytes()
            details = json.loads(payload)
            if details.get("pred_xyz_shape") != list(coordinates.shape) or details.get("finite") is not True:
                raise ValueError(f"Alpamayo output.json does not describe the trajectory tensor for {key}")
            if "sample_id" in row and details.get("sample_id") != row["sample_id"]:
                raise ValueError(f"Alpamayo sample identity differs from the manifest for {key}")
            provenance = {"trajectory_set": trajectory_set, "sample": sample, "output_json_sha256": sha256(payload).hexdigest()}
            text = details.get("text", {})
            for source, name in (("cot", "causal_explanation"), ("answer", "answer")):
                if source not in text:
                    continue
                candidates = np.asarray(text[source], dtype=object)
                if candidates.shape != coordinates.shape[:3] or not all(isinstance(item, str) for item in candidates.flat):
                    raise ValueError(f"Alpamayo text does not align with trajectory candidates for {key}")
                message = candidates[0, trajectory_set, sample].strip()
                if message:
                    provenance[name] = message
            nav = details.get("input_source", {}).get("nav_text")
            if isinstance(nav, str) and nav.strip():
                provenance["navigation_instruction"] = nav.strip()
            result["vla"] = provenance
        yield result
    if captures:
        raise ValueError("VLA manifest includes frames outside the evaluation set")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    imports = {}
    for name in ("detection", "map", "occupancy"):
        command = commands.add_parser(name)
        command.add_argument("recording", type=Path)
        command.add_argument("result", type=Path)
        command.add_argument("--sample", required=True)
        command.add_argument("--model", required=True)
        command.add_argument("--output", required=True, type=Path)
        imports[name] = command
    imports["occupancy"].add_argument("--ground-truth", type=Path)
    imports["map"].add_argument("--min-score", type=float, default=.5, help="Display threshold only; original results and AP stay unfiltered (default: 0.5)")
    targets = commands.add_parser("trajectories")
    targets.add_argument("recording", type=Path)
    targets.add_argument("--steps", type=int, default=6)
    targets.add_argument("--interval-ms", type=int, default=500)
    targets.add_argument("--output", required=True, type=Path)
    metrics = commands.add_parser("trajectory-metrics")
    metrics.add_argument("targets", type=Path)
    metrics.add_argument("--predictions", type=Path)
    metrics.add_argument("--model", default="constant_velocity")
    vla = commands.add_parser("alpamayo", help="Import Alpamayo 2 Edge output.safetensors")
    vla.add_argument("targets", type=Path)
    vla.add_argument("manifest", type=Path)
    vla.add_argument("--step-ms", type=int, required=True)
    vla.add_argument("--trajectory-set", type=int, default=0)
    vla.add_argument("--sample", type=int, default=0)
    vla.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command in imports:
            frame = frame_by_sample(args.recording, args.sample)
            metrics_report = None
            if args.command == "occupancy":
                labels = np.load(args.result, allow_pickle=False)
                scene = occupancy_scene(frame, labels, args.model)
                if args.ground_truth:
                    with np.load(args.ground_truth, allow_pickle=False) as gt:
                        metrics_report = occupancy_metrics(labels, gt["semantics"], gt["mask_camera"])
            else:
                converter = detection_scene if args.command == "detection" else map_scene
                options = {"min_score": args.min_score} if args.command == "map" else {}
                scene = converter(frame, json.loads(args.result.read_text()), args.model, **options)
            save_scene(args.output, scene)
            print(json.dumps(metrics_report or {"scene": str(args.output)}))
        elif args.command == "trajectories":
            if not 1 <= args.steps <= 100 or not 1 <= args.interval_ms <= 5000:
                raise ValueError("Invalid trajectory horizon or interval")
            rows = list(future_trajectory_targets(records(args.recording / "frames.jsonl"),
                                                  args.steps, args.interval_ms * 10**6))
            if not rows:
                raise ValueError("No complete measured ego trajectories for this horizon")
            with args.output.open("x") as output:
                for row in rows:
                    output.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps({"frames": len(rows), "horizon_ms": args.steps * args.interval_ms}))
        elif args.command == "alpamayo":
            if not 1 <= args.step_ms <= 5000:
                raise ValueError("VLA timestep must be between 1 and 5000 ms")
            rows = list(import_alpamayo(records(args.targets), args.manifest, args.step_ms * 10**6,
                                        args.trajectory_set, args.sample))
            if not rows:
                raise ValueError("No VLA trajectories for the selected targets")
            with args.output.open("x") as output:
                for row in rows:
                    output.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps({"frames": len(rows)}))
        else:
            rows = list(records(args.predictions)) if args.predictions else []
            if args.predictions and not rows:
                raise ValueError("Prediction file is empty")
            print(json.dumps(trajectory_metrics(records(args.targets), rows, args.model), allow_nan=False))
    except (OSError, ValueError, IndexError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Perception Studio: {error}\n")


if __name__ == "__main__":
    main()
