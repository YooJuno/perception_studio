"""Prepare scans with observed moving-object boxes removed."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .perception_data import rotation_xyzw, write_recording
    from .research_results import records
else:
    from perception_data import rotation_xyzw, write_recording
    from research_results import records


def motion_for_track(observations, stationary_speed, moving_speed):
    """Estimate local velocity from observed positions across multiple time baselines."""
    observed = [row for row in observations if row["evidence"] == "observed"]
    if not observed:
        return
    stamps = [row["timestamp_ns"] for row in observed]
    if sorted(set(stamps)) != stamps:
        raise ValueError("Observed track stamps must be unique and chronological")
    times = np.array([(stamp - stamps[0]) / 1e9 for stamp in stamps])
    positions = np.asarray([row["center_world_m"] for row in observed], dtype=float)
    if positions.shape != (len(times), 3) or not np.isfinite(positions).all():
        raise ValueError("Observed track positions must contain finite XYZ coordinates")
    ends = np.flatnonzero(np.diff(times) > 1.) + 1
    boundaries = np.r_[0, ends, len(times)]
    for start, stop in zip(boundaries, boundaries[1:]):
        for index in range(start, stop):
            left, right = np.searchsorted(times, (times[index] - 1.5, times[index] + 1.5))
            first, last = max(start, left), min(stop, right)
            time_window = times[first:last]
            state, speed = "unknown", None
            if len(time_window) >= 5 and time_window[-1] - time_window[0] >= 1.:
                a, b = np.triu_indices(len(time_window), 1)
                spans = time_window[b] - time_window[a]
                valid = (spans >= .5) & (spans <= 1.5)
                if valid.sum() >= 3:
                    velocities = (positions[first + b[valid]] - positions[first + a[valid]]) / spans[valid, None]
                    speed = float(np.linalg.norm(np.median(velocities, axis=0)))
                    median_magnitude = float(np.median(np.linalg.norm(velocities, axis=1)))
                    if median_magnitude <= stationary_speed:
                        state = "stationary"
                    elif speed >= moving_speed and speed >= .65 * median_magnitude:
                        state = "moving"
            yield observed[index], state, speed


def moving_boxes(track_path, frames, annotations, stats, stationary_speed, moving_speed):
    boxes = defaultdict(list)
    for track in records(track_path):
        if track.get("pose_alignment") != "scan_time":
            raise ValueError("Export tracklets with tracks --align-scan-time before separating moving objects")
        observations = track["observations"]
        stats["predicted_gap_observations"] += sum(row["evidence"] == "predicted_gap" for row in observations)
        for observation, state, speed in motion_for_track(observations, stationary_speed, moving_speed):
            key = track["scene"], observation["frame"]
            frame = frames.get(key)
            if (frame is None or observation["timestamp_ns"] != frame["timestamp_ns"] or
                    observation["timestamp_domain"] != frame["timestamp_domain"]):
                raise ValueError("A track observation does not match its source scan and timestamp")
            box = observation.get("box_lidar")
            stats[f"{state}_observations"] += 1
            if state == "moving" and box is not None:
                boxes[key].append(box)
            annotations.write(json.dumps({"scene": key[0], "frame": key[1], "track_id": track["track_id"],
                                          "class_name": observation["class_name"], "state": state,
                                          "speed_m_s": speed, "box_lidar": box}, allow_nan=False) + "\n")
    return boxes


def points_inside_boxes(xyz, boxes, padding):
    inside = np.zeros(len(xyz), dtype=bool)
    for box in boxes:
        center = np.asarray(box["center_m"], dtype=float)
        size = np.asarray(box["size_m"], dtype=float)
        if center.shape != (3,) or size.shape != (3,) or not np.isfinite([center, size]).all() or (size <= 0).any():
            raise ValueError("Invalid oriented box in LiDAR coordinates")
        rotation = rotation_xyzw(box["orientation_xyzw"])
        half_size = size / 2 + padding
        candidates = np.flatnonzero(~inside & np.all(np.abs(xyz - center) <= np.abs(rotation) @ half_size, axis=1))
        local = (xyz[candidates] - center) @ rotation
        inside[candidates] = np.all(np.abs(local) <= half_size, axis=1)
    return inside


def cleaned_frames(frames, boxes, stage, output, padding, stats):
    for ordinal, frame in enumerate(frames.values(), 1):
        candidates = boxes.get((frame["scene"], frame["frame"]), ())
        if not candidates:
            yield frame
            continue
        path = Path(frame["lidar"])
        fields = {"kitti-raw": 4, "nuscenes": 5}.get(frame["dataset"])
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
        if fields == 4:
            packed = np.zeros((len(retained), 5), dtype="<f4")
            packed[:, :4] = retained
            packed.tofile(stage / cloud)
        stats["changed_scans"] += 1
        stats["removed_points"] += count
        yield {**frame, "lidar": str(output / lidar), "cloud": str(output / cloud)}


def generate(recording, tracklets, output, stationary_speed, moving_speed, padding):
    manifest = recording / "frames.jsonl"
    frames = {}
    for frame in records(manifest):
        key = frame["scene"], frame["frame"]
        if key in frames:
            raise ValueError("Repeated scene and frame identifier")
        for name in ("lidar", "cloud"):
            frame[name] = str((manifest.parent / frame[name]).resolve())
        for camera in frame["cameras"]:
            camera["image"] = str((manifest.parent / camera["image"]).resolve())
        frames[key] = frame
    stats = Counter(frames=len(frames), changed_scans=0, removed_points=0)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as directory:
        stage = Path(directory) / "output"
        (stage / "scans").mkdir(parents=True)
        (stage / "detector-input").mkdir()
        with (stage / "motion.jsonl").open("w", encoding="utf-8") as annotations:
            boxes = moving_boxes(tracklets, frames, annotations, stats, stationary_speed, moving_speed)
        write_recording(stage, cleaned_frames(frames, boxes, stage, output, padding, stats))
        summary = {**stats, "source_recording": str(manifest.resolve()), "tracklets": str(tracklets.resolve()),
                   "stationary_speed_m_s": stationary_speed, "moving_speed_m_s": moving_speed, "padding_m": padding}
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
    args = parser.parse_args()
    try:
        if (not np.isfinite([args.stationary_speed, args.moving_speed, args.padding_m]).all()
                or not 0 <= args.stationary_speed < args.moving_speed or args.padding_m < 0):
            raise ValueError("Set increasing nonnegative speeds and a nonnegative box padding")
        report = generate(args.recording, args.tracklets, args.output,
                          args.stationary_speed, args.moving_speed, args.padding_m)
        print(json.dumps(report))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Static scene: {error}\n")


if __name__ == "__main__":
    main()
