"""Prepare scans with observed moving-object boxes removed."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .perception_data import kitti_pose_tracks, rotation_xyzw, world_lidar_at_scan, write_recording
    from .research_results import records
else:
    from perception_data import kitti_pose_tracks, rotation_xyzw, world_lidar_at_scan, write_recording
    from research_results import records


def motion_for_track(observations, stationary_speed, moving_speed):
    """Estimate local velocity from observed positions across multiple time baselines."""
    observed = [row for row in observations if row["evidence"] == "observed"]
    if not observed:
        return
    stamps = [row["timestamp_ns"] for row in observed]
    if any(not isinstance(stamp, (int, np.integer)) for stamp in stamps):
        raise ValueError("Observed track stamps must be integer nanoseconds")
    stamps = [int(stamp) for stamp in stamps]
    if sorted(set(stamps)) != stamps:
        raise ValueError("Observed track stamps must be unique and chronological")
    positions = np.asarray([row["center_world_m"] for row in observed], dtype=float)
    if positions.shape != (len(stamps), 3) or not np.isfinite(positions).all():
        raise ValueError("Observed track positions must contain finite XYZ coordinates")
    breaks = [index for index in range(1, len(stamps)) if stamps[index] - stamps[index - 1] > 1_000_000_000]
    boundaries = [0, *breaks, len(stamps)]
    for start, stop in zip(boundaries, boundaries[1:]):
        for index in range(start, stop):
            first = bisect_left(stamps, stamps[index] - 1_500_000_000, start, stop)
            last = bisect_right(stamps, stamps[index] + 1_500_000_000, start, stop)
            state, speed = "unknown", None
            if last - first >= 5 and stamps[last - 1] - stamps[first] >= 1_000_000_000:
                time_window = np.asarray([stamp - stamps[first] for stamp in stamps[first:last]], dtype=np.int64)
                a, b = np.triu_indices(len(time_window), 1)
                spans_ns = time_window[b] - time_window[a]
                valid = (spans_ns >= 500_000_000) & (spans_ns <= 1_500_000_000)
                if valid.sum() >= 3:
                    spans_s = spans_ns[valid, None] / 1e9
                    velocities = (positions[first + b[valid]] - positions[first + a[valid]]) / spans_s
                    speed = float(np.linalg.norm(np.median(velocities, axis=0)))
                    median_magnitude = float(np.median(np.linalg.norm(velocities, axis=1)))
                    if median_magnitude <= stationary_speed:
                        state = "stationary"
                    elif speed >= moving_speed and speed >= .65 * median_magnitude:
                        state = "moving"
            yield observed[index], state, speed


def moving_boxes(track_path, frames, poses, annotations, stats, stationary_speed, moving_speed, *,
                 scene=None, profile=None, approved_only=False, sweep_histories=None):
    revision = track_path.suffix.lower() == ".json"
    if revision:
        document = json.loads(track_path.read_text(encoding="utf-8"))
        if (document.get("type") != "ReviewedTracklets" or document.get("schema_version") != 1
                or document.get("frame_id") != "lidar_flu" or document.get("units") != "meters"):
            raise ValueError("Choose a ReviewedTracklets revision in LiDAR coordinates")
        tracks = document["tracks"]
    else:
        tracks = records(track_path)
    if approved_only and not revision:
        raise ValueError("Approved boxes require a saved track revision")
    available, processed = set(), set()
    boxes = defaultdict(list)
    for track in tracks:
        if scene is not None and track["scene"] != scene:
            continue
        available.add(track["profile"])
        if profile is not None and track["profile"] != profile:
            continue
        key = track["scene"], track["profile"], track["track_id"]
        if key in processed:
            raise ValueError("Repeated track within one recording and tracker profile")
        processed.add(key)
        observations = []
        used = set()
        for row in track["observations"]:
            key = track["scene"], row["frame"]
            frame = frames.get(key)
            if (frame is None or key in used or row["timestamp_ns"] != frame["timestamp_ns"] or
                    row["timestamp_domain"] != frame["timestamp_domain"]):
                raise ValueError("A track observation does not match a unique source scan and timestamp")
            used.add(key)
            state = row.get("state", "unreviewed")
            if state not in {"unreviewed", "accepted", "rejected"}:
                raise ValueError("Invalid track review state")
            if state == "rejected":
                stats["rejected_observations"] += 1
                continue
            evidence = row["evidence"]
            if evidence not in {"observed", "predicted_gap", "interpolated", "camera_assisted"}:
                raise ValueError("Invalid track observation evidence")
            if evidence != "observed":
                stats[f"{evidence}_observations"] += 1
                continue
            if not revision and "center_world_m" in row and track.get("pose_alignment") != "scan_time":
                raise ValueError("Export tracklets with tracks --align-scan-time before separating moving objects")
            box = row.get("box_lidar")
            pose = poses.get(key)
            if pose is None or box is None:
                stats["missing_geometry_or_pose"] += 1
                continue
            center = np.asarray(box["center_m"], dtype=float)
            if center.shape != (3,) or not np.isfinite(center).all():
                raise ValueError("Track boxes must have finite LiDAR-frame XYZ centers")
            # An exported world center may use an older scan pose.
            world_center = pose[:3, :3] @ center + pose[:3, 3]
            observations.append({**row, "center_world_m": world_center.tolist()})
        if sweep_histories is None:
            decisions = motion_for_track(observations, stationary_speed, moving_speed)
        else:
            history = sweep_histories[track["track_id"]]
            states = {row["frame"]: (state, speed) for row, state, speed in
                      motion_for_track(history, stationary_speed, moving_speed)}
            decisions = ((row, *states[row["frame"]]) for row in observations)
        for observation, state, speed in decisions:
            key = track["scene"], observation["frame"]
            box = observation.get("box_lidar")
            stats[f"{state}_observations"] += 1
            selected = not approved_only or observation.get("state") == "accepted"
            if selected and state == "moving" and box is not None:
                stats["masking_boxes"] += 1
                boxes[key].append(box)
            annotations.write(json.dumps({"scene": key[0], "frame": key[1], "track_id": track["track_id"],
                                          "profile": track["profile"],
                                          "class_name": observation["class_name"], "state": state,
                                          "speed_m_s": speed, "box_lidar": box}, allow_nan=False) + "\n")
    if not processed:
        suffix = f" Available profiles: {', '.join(sorted(available))}." if available else ""
        raise ValueError(f"No tracks match the selected scene and profile.{suffix}")
    if profile is None and len(available) > 1:
        raise ValueError(f"Choose one tracker profile: {', '.join(sorted(available))}")
    return boxes


def points_inside_boxes(xyz, boxes, padding):
    inside = np.zeros(len(xyz), dtype=bool)
    order = np.argsort(xyz[:, 0]) if len(boxes) > 3 else None
    first_axis = xyz[order, 0] if order is not None else None
    for box in boxes:
        center = np.asarray(box["center_m"], dtype=float)
        size = np.asarray(box["size_m"], dtype=float)
        if center.shape != (3,) or size.shape != (3,) or not np.isfinite([center, size]).all() or (size <= 0).any():
            raise ValueError("Invalid oriented box in LiDAR coordinates")
        rotation = rotation_xyzw(box["orientation_xyzw"])
        half_size = size / 2 + padding
        bounds = np.abs(rotation) @ half_size
        if order is None:
            candidates = np.flatnonzero(~inside & np.all(np.abs(xyz - center) <= bounds, axis=1))
        else:
            left = first_axis.searchsorted(center[0] - bounds[0])
            right = first_axis.searchsorted(center[0] + bounds[0], side="right")
            sample = order[left:right]
            candidates = sample[~inside[sample] & np.all(np.abs(xyz[sample, 1:] - center[1:]) <= bounds[1:], axis=1)]
        local = (xyz[candidates] - center) @ rotation
        inside[candidates] = np.all(np.abs(local) <= half_size, axis=1)
    return inside


def cleaned_frames(frames, boxes, stage, padding, stats, with_detector):
    for ordinal, frame in enumerate(frames.values(), 1):
        candidates = boxes.get((frame["scene"], frame["frame"]), ())
        if not candidates:
            yield frame
            continue
        path = Path(frame["lidar"])
        fields = {"kitti-raw": 4, "boreas-objects-v1": 4, "nuscenes": 5, "argoverse2": 5}.get(frame["dataset"])
        if not fields or path.suffix.lower() != ".bin" or path.stat().st_size % (4 * fields):
            raise ValueError(f"Unsupported raw scan format for removing a moving object: {path}")
        points = np.fromfile(path, dtype="<f4").reshape(-1, fields)
        removed = points_inside_boxes(points[:, :3], candidates, padding)
        count = int(removed.sum())
        if not count:
            yield frame
            continue
        retained = points[~removed]
        if not len(retained):
            raise ValueError(f"Moving boxes would remove the entire scan: {path}")
        name = f"{ordinal:08d}.bin"
        lidar = Path("scans") / name
        cloud = lidar if fields == 5 else Path("detector-input") / name
        retained.tofile(stage / lidar)
        if fields == 4 and with_detector:
            packed = np.zeros((len(retained), 5), dtype="<f4")
            packed[:, :4] = retained
            packed.tofile(stage / cloud)
        stats["changed_scans"] += 1
        stats["removed_points"] += count
        cleaned = {**frame, "lidar": lidar.as_posix()}
        if with_detector:
            cleaned["cloud"] = cloud.as_posix()
        else:
            cleaned.pop("cloud", None)
        yield cleaned


def generate(recording, tracklets, output, stationary_speed, moving_speed, padding, *,
             scene=None, profile=None, approved_only=False, object_voxel=None, object_inset=.05,
             sweep_motion_run=None, object_ground_runner=None):
    if object_ground_runner is not None and (object_voxel is None or approved_only):
        raise ValueError("Ground removal for objects needs an accumulation that includes unreviewed vehicle crops")
    manifest = recording / "frames.jsonl" if recording.is_dir() else recording
    manifest_bytes = manifest.read_bytes()
    sweep_histories = None
    if sweep_motion_run is not None:
        if tracklets.suffix.lower() != ".jsonl" or approved_only or object_voxel is not None:
            raise ValueError("Full-rate motion needs unedited detector tracklets.jsonl without review-only options")
        if __package__:
            from .nuscenes_sweep_motion import load_sweep_motion
        else:
            from nuscenes_sweep_motion import load_sweep_motion
        tracklets_bytes = tracklets.read_bytes()
        sweep_histories, motion_estimation = load_sweep_motion(
            manifest, manifest_bytes, tracklets_bytes, sweep_motion_run, scene, profile)
        scene, profile = motion_estimation["scene"], motion_estimation["profile"]
    frames = {}
    for line in manifest_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        frame = json.loads(line)
        if scene is not None and frame["scene"] != scene:
            continue
        key = frame["scene"], frame["frame"]
        if key in frames:
            raise ValueError("Repeated scene and frame identifier")
        for name in ("lidar", "cloud"):
            if name in frame:
                frame[name] = str((manifest.parent / frame[name]).resolve())
        if not Path(frame["lidar"]).is_file():
            raise ValueError(f"Original LiDAR scan is missing: {frame['lidar']}")
        for camera in frame["cameras"]:
            camera["image"] = str((manifest.parent / camera["image"]).resolve())
        frames[key] = frame
    if not frames:
        raise ValueError("No scans in the selected scene")
    timed = {key: frame for key, frame in frames.items()
             if frame.get("ego_timestamp_domain", frame["timestamp_domain"]) == frame["timestamp_domain"]}
    kitti = kitti_pose_tracks(timed.values())
    poses = {key: pose for key, frame in timed.items()
             if (pose := world_lidar_at_scan(frame, kitti, 250_000_000)) is not None}
    with_detector = all("cloud" in frame and "detector_from_lidar" in frame for frame in frames.values())
    stats = Counter(frames=len(frames), changed_scans=0, removed_points=0)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as directory:
        stage = Path(directory) / "output"
        (stage / "scans").mkdir(parents=True)
        if with_detector:
            (stage / "detector-input").mkdir()
        selected_tracks = tracklets
        if object_voxel is not None:
            selected_tracks = stage / "tracks-input.json"
            selected_tracks.write_bytes(tracklets.read_bytes())
        if sweep_histories is not None:
            selected_tracks = Path(directory) / "tracklets-input.jsonl"
            selected_tracks.write_bytes(tracklets_bytes)
        with (stage / "motion.jsonl").open("w", encoding="utf-8") as annotations:
            boxes = moving_boxes(selected_tracks, frames, poses, annotations, stats, stationary_speed, moving_speed,
                                 scene=scene, profile=profile, approved_only=approved_only, sweep_histories=sweep_histories)
        cleaned = cleaned_frames(frames, boxes, stage, padding, stats, with_detector)
        if with_detector:
            write_recording(stage, cleaned, detector_path_base=output)
        else:
            with (stage / "frames.jsonl").open("w", encoding="utf-8") as capture:
                for frame in cleaned:
                    capture.write(json.dumps(frame, allow_nan=False) + "\n")
        with (stage / "map-poses.jsonl").open("w", encoding="utf-8") as capture:
            for (scene_id, token), pose in poses.items():
                original = frames[scene_id, token]
                capture.write(json.dumps({"scene": scene_id, "frame": token, "timestamp_ns": original["timestamp_ns"],
                                          "timestamp_domain": original["timestamp_domain"],
                                          "world_from_lidar": pose.tolist()}, allow_nan=False) + "\n")
        summary = {"type": "StaticScene", "schema_version": 1, **stats, "posed_frames": len(poses),
                   "source_recording": str(manifest.resolve()), "tracklets": str(tracklets.resolve()),
                   "scene": scene, "profile": profile, "approved_only": approved_only,
                   "stationary_speed_m_s": stationary_speed, "moving_speed_m_s": moving_speed, "padding_m": padding}
        if sweep_histories is not None:
            summary["motion_estimation"] = motion_estimation
        if object_voxel is not None:
            if __package__:
                from .object_clouds import accumulate
            else:
                from object_clouds import accumulate
            summary.update(accumulate(frames, poses, selected_tracks, stage, manifest=manifest,
                                      source_revision=tracklets, scene=scene, profile=profile,
                                      approved_only=approved_only, voxel=object_voxel, inset=object_inset,
                                      ground_runner=object_ground_runner))
            (stage / "objects/source-frames.jsonl").write_bytes(manifest_bytes)
            selected_tracks.unlink()
            if manifest.read_bytes() != manifest_bytes:
                raise ValueError("Recording changed while accumulating objects")
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("tracklets", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stationary-speed", type=float, default=.3)
    parser.add_argument("--moving-speed", type=float, default=1.)
    parser.add_argument("--padding-m", type=float, default=0.)
    parser.add_argument("--scene")
    parser.add_argument("--profile")
    parser.add_argument("--approved-only", action="store_true", help="Remove points only for approved detections")
    parser.add_argument("--object-voxel", type=float, help="Also accumulate reviewed objects at this voxel size in metres")
    parser.add_argument("--object-inset", type=float, default=.05, help="Trim box boundaries before cropping object returns")
    parser.add_argument("--object-ground-runner", type=Path, help="Use LineFit from this Perception Studio executable for object crops")
    parser.add_argument("--nuscenes-sweep-motion", type=Path, help="Use confirmed measured sweeps from this full-rate nuScenes detector result for motion")
    args = parser.parse_args()

    def cancelled(signum, _):
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, cancelled)
    try:
        if (not np.isfinite([args.stationary_speed, args.moving_speed, args.padding_m]).all()
                or not 0 <= args.stationary_speed < args.moving_speed or args.padding_m < 0):
            raise ValueError("Set increasing nonnegative speeds and a nonnegative box padding")
        report = generate(args.recording, args.tracklets, args.output,
                          args.stationary_speed, args.moving_speed, args.padding_m,
                          scene=args.scene, profile=args.profile, approved_only=args.approved_only,
                          object_voxel=args.object_voxel, object_inset=args.object_inset,
                          sweep_motion_run=args.nuscenes_sweep_motion, object_ground_runner=args.object_ground_runner)
        print(json.dumps(report))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Static scene: {error}\n")


if __name__ == "__main__":
    main()
