"""Run the original InLiER loop detector on prepared LiDAR recordings."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

if __package__:
    from .inlier_submaps import PROFILES
    from .mapping_evaluation import read_estimate, write_tum
    from .perception_data import rigid_transform
    from .research_results import records
else:
    from inlier_submaps import PROFILES
    from mapping_evaluation import read_estimate, write_tum
    from perception_data import rigid_transform
    from research_results import records


def stage_recording(recording, trajectory, scene, output):
    manifest = (recording / "frames.jsonl").resolve()
    indexed = [(ordinal, frame) for ordinal, frame in enumerate(records(manifest), 1)
               if scene is None or frame["scene"] == scene]
    if len({(frame["scene"], frame["timestamp_domain"]) for _, frame in indexed}) != 1:
        raise ValueError("Select one recorded scene with a single clock domain")
    timestamps = [frame["timestamp_ns"] for _, frame in indexed]
    if sorted(set(timestamps)) != timestamps:
        raise ValueError("Scan timestamps must be unique and ordered")
    poses, _ = read_estimate(trajectory, timestamps, by_frame=False)
    selected = [(ordinal, frame) for ordinal, frame in indexed if frame["timestamp_ns"] in poses]
    if len(selected) < 2:
        raise ValueError("At least two scans with accepted odometry poses are required")
    sources = []
    for _, frame in selected:
        scan = manifest.parent / Path(frame.get("lidar") or frame["cloud"])
        extension = scan.suffix.lower()
        fields = {"kitti-raw": 4, "kitti-odometry": 4, "kitti": 4, "boreas-objects-v1": 4,
                  "nuscenes": 5}.get(frame.get("dataset"))
        if not scan.is_file() or not scan.stat().st_size:
            raise ValueError(f"Missing or empty LiDAR scan: {scan}")
        if extension == ".bin" and (not fields or scan.stat().st_size % (4 * fields)):
            raise ValueError(f"Unsupported binary LiDAR layout: {scan}")
        if extension not in (".bin", ".pcd", ".npy"):
            raise ValueError(f"InLiER requires a raw XYZI bin, NumPy XYZ/XYZI, or PCD scan: {scan}")
        sources.append((scan, extension, fields))
    if len({".bin" if extension == ".npy" else extension for _, extension, _ in sources}) != 1:
        raise ValueError("InLiER needs a consistent scan file format within each recording")
    scans = output / "scans"
    scans.mkdir(parents=True)
    for index, (scan, extension, fields) in enumerate(sources):
        staged_extension = ".bin" if extension == ".npy" else extension
        destination = scans / f"{index:08d}{staged_extension}"
        if extension == ".npy":
            points = np.load(scan, mmap_mode="r", allow_pickle=False)
            if points.ndim != 2 or not len(points) or points.shape[1] not in (3, 4) or points.dtype.kind != "f":
                raise ValueError(f"Expected a nonempty floating-point NumPy XYZ/XYZI scan: {scan}")
            xyzi = np.zeros((len(points), 4), dtype="<f4")
            xyzi[:, :points.shape[1]] = points
            xyzi.tofile(destination)
        elif extension == ".bin" and fields == 5:
            points = np.fromfile(scan, dtype="<f4").reshape(-1, 5)
            points[:, :4].tofile(destination)
        else:
            try:
                destination.hardlink_to(scan)
            except OSError:
                shutil.copyfile(scan, destination)
    stamps = [frame["timestamp_ns"] for _, frame in selected]
    write_tum(output / "poses_tum.txt", poses, stamps)
    return [{"recording": str(manifest), "scene": frame["scene"], "frame_id": frame["frame"],
             "session_frame": ordinal, "timestamp_ns": frame["timestamp_ns"],
             "timestamp_domain": frame["timestamp_domain"]} for ordinal, frame in selected]


def frame_for_match(row, prefix, frames):
    index = int(row[f"{prefix}_scan_idx"])
    if not 0 <= index < len(frames):
        raise ValueError("An InLiER closure refers to a scan outside the staged recording")
    frame = frames[index]
    expected = (frame["timestamp_ns"] - frames[0]["timestamp_ns"]) / 1e9
    stamp = float(row[f"{prefix}_stamp"])
    if not np.isfinite(stamp) or abs(stamp - expected) > 1e-6:
        raise ValueError("An InLiER closure timestamp does not match the original scan")
    return frame


def export_closures(source, destination, query, prior):
    count = 0
    with source.open(newline="", encoding="utf-8") as csv_file, destination.open("x", encoding="utf-8") as output:
        for row in csv.DictReader(csv_file):
            anchor = frame_for_match(row, "db", prior)
            revisit = frame_for_match(row, "q", query)
            identity = ("scene", "frame_id", "timestamp_ns", "timestamp_domain")
            if all(anchor[key] == revisit[key] for key in identity):
                continue
            matrix = np.eye(4)
            matrix[:3, :3] = [[float(row[f"r{i}{j}"]) for j in range(3)] for i in range(3)]
            matrix[:3, 3] = [float(row[key]) for key in ("tx", "ty", "tz")]
            entry = {"source": "InLiER", "query": revisit, "anchor": anchor, "score": float(row["score"]),
                     "rank": int(row["rank"]), "gicp_refined": row["refined"] == "1",
                     "T_anchor_lidar_from_query_lidar": rigid_transform(matrix).tolist()}
            output.write(json.dumps(entry, allow_nan=False) + "\n")
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--trajectory", required=True, type=Path, help="Native Mapping trajectory CSV with scan times")
    parser.add_argument("--scene")
    parser.add_argument("--prior-recording", type=Path, help="Search a separate recording for cross-session closure")
    parser.add_argument("--prior-trajectory", type=Path)
    parser.add_argument("--prior-scene")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inlier", default="inlier", help="Path to the pinned InLiER executable")
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument("--exclusion-seconds", type=float, default=30)
    parser.add_argument("--profile", choices=PROFILES, default="default")
    parser.add_argument("--submap-scans", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    try:
        if not 0 < args.threshold <= 1 or not np.isfinite(args.exclusion_seconds) or args.exclusion_seconds <= 0:
            raise ValueError("Use a threshold in (0, 1] and a positive single-session exclusion time")
        executable = shutil.which(args.inlier)
        if not executable:
            raise ValueError("Install the pinned InLiER submodule and set --inlier to its executable")
        if bool(args.prior_recording) != bool(args.prior_trajectory) or (args.prior_scene and not args.prior_recording):
            raise ValueError("Cross-session mode needs --prior-recording and --prior-trajectory together")
        if args.prior_recording and args.submap_scans != 1:
            raise ValueError("Causal scan windows are for single-session search.")
        output = args.output.resolve()
        output.mkdir(parents=True)
        query = stage_recording(args.recording, args.trajectory, args.scene, output / "query")
        command = [executable, "run", "--dataset-type", "generic", "--threshold", str(args.threshold),
                   "--no-score-matrices", "--output-dir", str(output / "inlier"),
                   "--cache-dir", str(output / "cache")]
        if args.prior_recording:
            prior = stage_recording(args.prior_recording, args.prior_trajectory, args.prior_scene, output / "prior")
            command.extend(("--db-path", str(output / "prior"), "--q-path", str(output / "query"),
                            "--n-db", "1", "--n-q", "1", "--stride-db", "1", "--stride-q", "1"))
        else:
            prior = query
            command.extend(("--dataset", str(output / "query"), "--n-scans", "1", "--stride", "1",
                            "--exclusion", f"seconds={args.exclusion_seconds}"))
        for override in PROFILES[args.profile]:
            command.extend(("--set", override))
        if args.submap_scans > 1:
            python = Path(executable).with_name("python.exe" if Path(executable).suffix == ".exe" else "python")
            if not python.is_file():
                raise ValueError("Choose the InLiER executable in the installed runtime.")
            command = [python, "-IB", Path(__file__).with_name("inlier_submaps.py"), output,
                       "--profile", args.profile, "--threshold", str(args.threshold), "--scans", str(args.submap_scans),
                       "--exclusion-seconds", str(args.exclusion_seconds)]
        subprocess.run(command, check=True)
        reports = list((output / "inlier").rglob("closures_*.csv"))
        if len(reports) != 1:
            raise RuntimeError("The original InLiER run must emit one closures CSV")
        count = export_closures(reports[0], output / "closures.jsonl", query, prior)
        print(json.dumps({"closures": count, "query_scans": len(query), "prior_scans": len(prior),
                          "output": str(output / "closures.jsonl")}))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"InLiER: {error}\n")


if __name__ == "__main__":
    main()
