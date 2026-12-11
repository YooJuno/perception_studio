"""Compare LiDAR Studio trajectory exports with recorded poses using evo."""

import argparse
from collections import Counter
import csv
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

if __package__:
    from .perception_data import _rotation_quaternion, kitti_pose_tracks, world_lidar_at_scan
    from .research_results import records
else:
    from perception_data import _rotation_quaternion, kitti_pose_tracks, world_lidar_at_scan
    from research_results import records

ACCEPTED = {"Origin", "Registered", "LIO pose"}
COLUMNS = ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
DIAGNOSTICS = ("overlap", "inlier_rmse_m", "registration_ms")


def reference_poses(frames):
    tracks = kitti_pose_tracks(frames)
    poses = {}
    for frame in frames:
        timestamp = frame["timestamp_ns"]
        pose = world_lidar_at_scan(frame, tracks, 250_000_000)
        if pose is not None:
            poses[timestamp] = [*pose[:3, 3], *_rotation_quaternion(pose[:3, :3])]
    return poses


def read_estimate(path, stamps, by_frame):
    allowed = set(stamps)
    loaded, observations = {}, {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            if by_frame:
                position = int(row["frame"])
                if not 1 <= position <= len(stamps):
                    raise ValueError(f"Mapping frame {position} is outside the prepared recording")
                stamp = stamps[position - 1]
            else:
                if not row["timestamp_ns"]:
                    raise ValueError(f"{path.name} lacks scan timestamps. Use --associate-by-frame for the same source order")
                stamp = int(row["timestamp_ns"])
                if stamp not in allowed:
                    raise ValueError(f"Mapping timestamp {stamp} does not belong to the reference scene")
            if stamp in observations:
                raise ValueError(f"Repeated estimated scan timestamp: {stamp}")
            observation = {"status": row["status"]}
            for key in DIAGNOSTICS:
                if row.get(key):
                    metric = float(row[key])
                    if not np.isfinite(metric) or metric < 0 or (key == "overlap" and metric > 1):
                        raise ValueError(f"Invalid {key} at {stamp}")
                    observation[key] = metric
            observations[stamp] = observation
            if row["status"] not in ACCEPTED:
                continue
            pose = np.array([float(row[key]) for key in COLUMNS])
            if not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1., atol=1e-5):
                raise ValueError(f"Invalid accepted LiDAR pose at {stamp}")
            loaded[stamp] = pose
    return loaded, observations


def write_tum(path, poses, common):
    origin = common[0]
    with path.open("x", encoding="utf-8") as output:
        for stamp in common:
            seconds, nanos = divmod(stamp - origin, 1_000_000_000)
            values = " ".join(f"{value:.12g}" for value in poses[stamp])
            output.write(f"{seconds}.{nanos:09d} {values}\n")


def score_evo(command, reference, estimate, result_path, *options, capture=False):
    subprocess.run([command, "tum", str(reference), str(estimate), "--t_max_diff", "0",
                    "--save_results", str(result_path), *options], check=True, capture_output=capture, text=capture)
    with ZipFile(result_path) as archive:
        return json.loads(archive.read("stats.json"))


def aligned_position_errors(path, common):
    with ZipFile(path) as archive:
        errors = np.load(BytesIO(archive.read("error_array.npy")), allow_pickle=False)
        relative = np.load(BytesIO(archive.read("timestamps.npy")), allow_pickle=False)
    expected = [(stamp - common[0]) / 1e9 for stamp in common]
    if (errors.shape != (len(common),) or relative.shape != (len(common),)
            or not np.allclose(relative, expected, rtol=0, atol=5e-9)
            or not np.isfinite(errors).all() or np.any(errors < 0)):
        raise ValueError("evo did not return one position error for each matched scan in timestamp order")
    return dict(zip(common, errors.tolist()))


def write_diagnostics(path, indexed_frames, reference, observations, errors):
    columns = ("session_frame", "scene_frame", "frame_id", "timestamp_ns",
               "has_reference", "status", *DIAGNOSTICS, "ape_se3_m")
    scored = []
    with path.open("x", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns)
        writer.writeheader()
        for ordinal, (session_frame, frame) in enumerate(indexed_frames, 1):
            stamp = frame["timestamp_ns"]
            observation = observations.get(stamp, {"status": "Not exported"})
            row = {"session_frame": session_frame, "scene_frame": ordinal, "frame_id": frame["frame"],
                   "timestamp_ns": stamp, "has_reference": int(stamp in reference),
                   "ape_se3_m": errors.get(stamp), **observation}
            writer.writerow(row)
            if stamp in errors:
                scored.append(row)
    return sorted(scored, key=lambda row: row["ape_se3_m"], reverse=True)[:5]


def evo_commands(directory):
    search = str(directory) if directory is not None else str(Path(sys.executable).parent)
    names = ("evo_ape", "evo_rpe")
    commands = tuple(shutil.which(name, path=search) for name in names)
    if directory is None and not all(commands):
        commands = tuple(shutil.which(name) for name in names)
    if not all(commands):
        raise ValueError("Install evo==1.38.3 in the Studio Python environment")
    return commands


def scored_rpe_timestamps(path):
    with ZipFile(path) as archive:
        errors = np.load(BytesIO(archive.read("error_array.npy")), allow_pickle=False)
        timestamps = np.load(BytesIO(archive.read("timestamps.npy")), allow_pickle=False)
    if (errors.ndim != 1 or not len(errors) or errors.shape != timestamps.shape
            or not np.isfinite(errors).all() or np.any(errors < 0) or not np.isfinite(timestamps).all()):
        raise ValueError("evo did not return valid relative pose errors")
    return timestamps


def run_evo(*args):
    try:
        return score_evo(*args, capture=True)
    except subprocess.CalledProcessError as error:
        message = (error.stdout or "") + (error.stderr or "")
        if "produced an empty index list" in message:
            return None
        raise ValueError(message.strip() or str(error)) from error


def evaluate(recording, output, trajectories, scene=None, by_frame=False, distance=5., evo_bin=None):
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("RPE distance must be positive and finite")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    manifest = recording / "frames.jsonl" if recording.is_dir() else recording
    indexed_frames = [(index, frame) for index, frame in enumerate(records(manifest), 1)
                      if scene is None or frame["scene"] == scene]
    frames = [frame for _, frame in indexed_frames]
    if len({(frame["scene"], frame["timestamp_domain"]) for frame in frames}) != 1:
        raise ValueError("Select one scene with a single timestamp domain")
    stamps = [frame["timestamp_ns"] for frame in frames]
    if sorted(set(stamps)) != stamps:
        raise ValueError("Reference scan timestamps must be unique and ordered")
    reference = reference_poses(frames)

    estimates = {}
    for item in trajectories:
        name, csv_path = item.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in estimates:
            raise ValueError(f"Invalid or repeated trajectory name: {name}")
        path = Path(csv_path).resolve()
        estimates[name] = (path, *read_estimate(path, stamps, by_frame))
    common = sorted(set(reference).intersection(*(poses.keys() for _, poses, _ in estimates.values())))
    if len(common) < 3:
        raise ValueError("At least three common accepted poses with reference data are required")
    reference_xyz = np.array([reference[stamp][:3] for stamp in common])
    reference_distance = float(np.linalg.norm(np.diff(reference_xyz, axis=0), axis=1).sum())
    ape, rpe = evo_commands(evo_bin)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".odometry-", dir=output.parent) as temporary:
        staging = Path(temporary)
        reference_path = staging / "reference.tum"
        write_tum(reference_path, reference, common)
        summary = {"scene": frames[0]["scene"], "timestamp_domain": frames[0]["timestamp_domain"],
                   "reference_pose_frames": len(reference), "common_frames": len(common),
                   "recording_frames": len(frames), "association": "source_order" if by_frame else "timestamp_ns",
                   "reference_distance_m": reference_distance,
                   "max_common_gap_ms": max(b - a for a, b in zip(common, common[1:])) / 1e6,
                   "rpe_distance_m": distance, "rpe_pairs": 0, "models": {}}
        expected_pair_times = None
        for name, (source, poses, observations) in estimates.items():
            estimate = staging / f"estimate-{name}.tum"
            write_tum(estimate, poses, common)
            result = {"trajectory_csv": str(source), "accepted_frames": len(poses),
                      "statuses": dict(Counter(row["status"] for row in observations.values()))}
            ape_path = staging / f"{name}-ape.zip"
            result["ape_se3_m"] = run_evo(ape, reference_path, estimate, ape_path,
                                         "--align", "--pose_relation", "trans_part")
            if result["ape_se3_m"] is None:
                raise ValueError("evo could not score the common poses")
            delta = ("--delta", str(distance), "--delta_unit", "m", "--all_pairs", "--pairs_from_reference")
            for key, mode, suffix in (("rpe_translation_m", "trans_part", "rpe-m"),
                                      ("rpe_rotation_deg", "angle_deg", "rpe-deg")):
                archive = staging / f"{name}-{suffix}.zip"
                metric = run_evo(rpe, reference_path, estimate, archive, "--pose_relation", mode, *delta)
                pair_times = scored_rpe_timestamps(archive) if metric is not None else np.array([])
                if expected_pair_times is None:
                    expected_pair_times = pair_times
                    summary["rpe_pairs"] = len(pair_times)
                elif not np.array_equal(expected_pair_times, pair_times):
                    raise ValueError("Relative pose metrics were calculated on different scan pairs")
                if metric is not None:
                    result[key] = metric
            diagnostics = f"{name}-frames.csv"
            result["frames_csv"] = diagnostics
            result["worst_frames"] = write_diagnostics(staging / diagnostics, indexed_frames, reference,
                                                       observations, aligned_position_errors(ape_path, common))
            summary["models"][name] = result
        with (staging / "summary.json").open("x", encoding="utf-8") as destination:
            json.dump(summary, destination, allow_nan=False, indent=2)
        staging.rename(output)
    return output / "summary.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Prepared session manifest or its directory")
    parser.add_argument("--scene")
    parser.add_argument("--trajectory", metavar="NAME=TRAJECTORY.CSV", action="append", required=True)
    parser.add_argument("--associate-by-frame", action="store_true", help="Use source order when mapping has no timestamps")
    parser.add_argument("--rpe-distance-m", type=float, default=5)
    parser.add_argument("--evo-bin", type=Path, help="Optional directory containing evo_ape and evo_rpe executables")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(evaluate(args.recording, args.output, args.trajectory, args.scene,
                       args.associate_by_frame, args.rpe_distance_m, args.evo_bin))
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Mapping evaluation: {error}\n")


if __name__ == "__main__":
    main()
