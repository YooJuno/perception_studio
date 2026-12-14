"""Fingerprint paired recordings and identify the sessions that need reprocessing."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from math import cos, sin
from pathlib import Path

import numpy as np

if __package__:
    from .research_results import records
    from .perception_data import (
        DETECTOR_CLASSES, _rotation_quaternion, kitti_pose_tracks, rigid_transform, world_lidar_at_scan,
    )
else:
    from research_results import records
    from perception_data import (
        DETECTOR_CLASSES, _rotation_quaternion, kitti_pose_tracks, rigid_transform, world_lidar_at_scan,
    )

STAGES = {
    "mapping": {"lidar", "timestamps", "detector_alignment", "ego_pose", "mapping_profile"},
    "detector": {"lidar", "detector_alignment", "detector_model"},
    "tracking": {"lidar", "detector_alignment", "detector_model", "timestamps", "ego_pose", "tracking_profile"},
    "trajectories": {"timestamps", "ego_pose"},
    "camera_labels": {"lidar", "detector_alignment", "detector_model", "camera_images", "timestamps",
                      "camera_calibration", "ego_pose", "teacher_predictions", "label_profile"},
    "training_export": {"lidar", "detector_alignment", "detector_model", "camera_images", "timestamps",
                        "camera_calibration", "ego_pose", "teacher_predictions", "label_profile",
                        "mapping_profile", "tracking_profile", "reviewed_labels", "reference_map"},
}
VERSIONS = ("mapping_profile", "detector_model", "tracking_profile", "label_profile")
ARTIFACTS = ("teacher_predictions", "reviewed_labels", "reference_map")


def stable_hash(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@lru_cache(maxsize=16384)
def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_hash(path):
    if path.is_file():
        return file_hash(path)
    if path.is_dir():
        return stable_hash([(part.relative_to(path).as_posix(), file_hash(part))
                            for part in sorted(path.rglob("*")) if part.is_file()])
    raise ValueError(f"Missing artifact: {path}")


def stats(samples, limit):
    if not samples:
        return {"paired": 0}
    return {"paired": len(samples), "p95_ms": round(float(np.percentile(samples, 95)) / 1e6, 3),
            "max_ms": round(max(samples) / 1e6, 3), "above_limit": sum(s > limit for s in samples)}


def inventory(recording, versions, artifacts, max_skew_ns, *, scenes=None):
    file_hash.cache_clear()
    groups = defaultdict(list)
    for frame in records(recording / "frames.jsonl"):
        if scenes is not None and frame["scene"] not in scenes:
            continue
        groups[frame["scene"]].append(frame)
    if not groups:
        raise ValueError("The recording has no sessions")
    if scenes is not None and groups.keys() != set(scenes):
        raise ValueError("A selected scene is missing from the recording")
    if set(versions) - set(VERSIONS):
        raise ValueError("Unknown stage version")
    if set(artifacts) - groups.keys():
        raise ValueError("An artifact refers to a session missing from the recording")
    sessions = {}
    for scene, group in groups.items():
        inputs = defaultdict(list)
        skew = defaultdict(list)
        ego_skew = []
        incomparable = 0
        timestamps = []
        camera_images = set()
        cameras_per_frame = []
        seen = set()
        for row in group:
            token = row["frame"]
            if token in seen or (timestamps and row["timestamp_ns"] <= timestamps[-1]):
                raise ValueError(f"Frames in {scene} must be unique and chronological")
            seen.add(token)
            timestamps.append(row["timestamp_ns"])
            raw = row["lidar"] if "lidar" in row else row["cloud"]
            inputs["lidar"].append((token, file_hash(raw), file_hash(row["cloud"])))
            inputs["detector_alignment"].append((token, row["detector_from_lidar"]))
            inputs["ego_pose"].append((token, row.get("world_from_ego"), row.get("world_from_lidar")))
            streams = sorted(row["cameras"], key=lambda camera: camera["camera_id"])
            inputs["timestamps"].append((token, row["timestamp_domain"], row["timestamp_ns"],
                row.get("ego_timestamp_ns"), [(cam["camera_id"], cam["timestamp_domain"], cam["timestamp_ns"]) for cam in streams]))
            if "ego_timestamp_ns" in row:
                ego_skew.append(abs(row["ego_timestamp_ns"] - row["timestamp_ns"]))
            cameras_per_frame.append(len(streams))
            for camera in streams:
                name, image = camera["camera_id"], camera["image"]
                camera_images.add(image)
                inputs["camera_images"].append((token, name, file_hash(image)))
                inputs["camera_calibration"].append((token, name, camera["calibration_id"],
                    camera["calibrated"], camera["K"], camera["image_size"], camera["T_camera_source"]))
                if camera["timestamp_domain"] == row["timestamp_domain"]:
                    skew[name].append(abs(camera["timestamp_ns"] - row["timestamp_ns"]))
                else:
                    incomparable += 1
        for name in VERSIONS:
            inputs[name] = versions.get(name)
        for name in ARTIFACTS:
            inputs[name] = artifact_hash(artifacts[scene][name]) if name in artifacts.get(scene, {}) else None
        fingerprints = {name: stable_hash(value) for name, value in inputs.items()}
        gaps = np.diff(timestamps)
        sessions[scene] = {
            "dataset": group[0]["dataset"], "fingerprints": fingerprints,
            "revision": stable_hash(fingerprints), "frames": len(group),
            "duration_seconds": (timestamps[-1] - timestamps[0]) / 1e9,
            "qa": {"camera_images": len(camera_images), "minimum_camera_count": min(cameras_per_frame),
                   "incomparable_camera_times": incomparable,
                   "maximum_lidar_gap_ms": float(np.max(gaps)) / 1e6 if len(gaps) else None,
                   "camera_skew": {name: stats(samples, max_skew_ns) for name, samples in skew.items()},
                   "ego_pose_skew": stats(ego_skew, max_skew_ns)},
        }
    return {"schema_version": 1, "skew_limit_ms": max_skew_ns / 1e6, "sessions": sessions}


def changed(previous, current):
    if previous["schema_version"] != 1 or current["schema_version"] != 1:
        raise ValueError("Unsupported session-inventory schema")
    changes = {}
    for scene, snapshot in current["sessions"].items():
        before = previous["sessions"].get(scene)
        if before:
            baseline, now = before["fingerprints"], snapshot["fingerprints"]
            updates = {key for key in baseline.keys() | now.keys() if baseline.get(key) != now.get(key)}
        else:
            updates = set(snapshot["fingerprints"])
        if updates:
            changes[scene] = {"inputs": sorted(updates),
                "stages": [name for name, deps in STAGES.items() if deps & updates]}
    return {"reprocess": changes, "removed": sorted(previous["sessions"].keys() - current["sessions"].keys())}


def select_recording(recording, destination, scenes):
    # Filter linked frames and the detector manifest by the same scene selection.
    if not scenes:
        return
    destination.mkdir(parents=True)
    with (destination / "frames.jsonl").open("x") as frames:
        for frame in records(recording / "frames.jsonl"):
            if frame["scene"] in scenes:
                frames.write(json.dumps(frame, allow_nan=False) + "\n")
    with (recording / "scans.tsv").open() as source, (destination / "scans.tsv").open("x") as output:
        writer = csv.DictWriter(output, fieldnames=(reader := csv.DictReader(source, delimiter="\t")).fieldnames,
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(row for row in reader if row["scene"] in scenes)


def tracklets(recording, track_file, profile, max_skew_ns, *, alignment_gap_ns=None, counters=None):
    frames = {(row["scene"], row["frame"]): row for row in records(recording / "frames.jsonl")}
    pose_tracks = kitti_pose_tracks(frames.values()) if alignment_gap_ns is not None else {}
    tracks = defaultdict(list)
    with track_file.open() as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["profile"] != profile or row["confirmed"] != "1":
                continue
            capture = frames[row["scene"], row["frame"]]
            if alignment_gap_ns is not None:
                world_from_lidar = world_lidar_at_scan(capture, pose_tracks, alignment_gap_ns)
                if world_from_lidar is None:
                    if counters is not None:
                        counters["missing_pose_observations"] += 1
                    continue
            elif ("world_from_lidar" not in capture or
                    abs(capture["ego_timestamp_ns"] - capture["timestamp_ns"]) > max_skew_ns):
                raise ValueError(f"Missing or unsynchronized LiDAR pose in {capture['frame']}")
            else:
                world_from_lidar = rigid_transform(capture["world_from_lidar"])
            raw_from_detector = np.linalg.inv(rigid_transform(capture["detector_from_lidar"]))
            raw_center = raw_from_detector[:3, :3] @ [float(row[axis]) for axis in "xyz"] + raw_from_detector[:3, 3]
            center = world_from_lidar[:3, :3] @ raw_center + world_from_lidar[:3, 3]
            label = int(row["class_id"])
            if not 0 <= label < len(DETECTOR_CLASSES) or not np.isfinite(center).all():
                raise ValueError("Invalid track geometry or class")
            observation = {
                "frame": row["frame"], "timestamp_ns": capture["timestamp_ns"],
                "timestamp_domain": capture["timestamp_domain"], "class_name": DETECTOR_CLASSES[label],
                "center_world_m": center.tolist(), "confidence": float(row["score"]),
                "evidence": "predicted_gap" if row["predicted"] == "1" else "observed",
            }
            if all(row.get(field) for field in ("length", "width", "height", "yaw")):
                size = [float(row[field]) for field in ("length", "width", "height")]
                yaw = float(row["yaw"])
                if not np.isfinite([*size, yaw]).all() or min(size) <= 0:
                    raise ValueError("Invalid track box dimensions or yaw")
                box_rotation = np.array(((cos(yaw), -sin(yaw), 0), (sin(yaw), cos(yaw), 0), (0, 0, 1)))
                observation["box_lidar"] = {
                    "center_m": raw_center.tolist(), "size_m": size,
                    "orientation_xyzw": _rotation_quaternion(raw_from_detector[:3, :3] @ box_rotation),
                }
            tracks[row["scene"], row["id"]].append(observation)
    for (scene, track), observations in tracks.items():
        yield {"scene": scene, "track_id": track, "profile": profile,
               "pose_alignment": "scan_time" if alignment_gap_ns is not None else "nearest_recorded",
               "observations": sorted(observations, key=lambda row: row["timestamp_ns"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("snapshot", help="Record content hashes and time-alignment QA per scene")
    scan.add_argument("recording", type=Path)
    scan.add_argument("--output", required=True, type=Path)
    scan.add_argument("--versions", type=Path)
    scan.add_argument("--artifact", metavar="SCENE/KIND=PATH", action="append", default=[])
    scan.add_argument("--max-skew-ms", type=int, default=50)
    diff = commands.add_parser("changed", help="List changed sessions and affected stages")
    diff.add_argument("previous", type=Path)
    diff.add_argument("current", type=Path)
    diff.add_argument("--recording", type=Path)
    diff.add_argument("--subset", type=Path, help="Write frames and the scan manifest for affected sessions")
    diff.add_argument("--stage", choices=tuple(STAGES), default="detector")
    tracks = commands.add_parser("tracks", help="Export confirmed LiDAR tracklets in the recording world frame")
    tracks.add_argument("recording", type=Path)
    tracks.add_argument("tracks", type=Path)
    tracks.add_argument("--profile", default="studio")
    tracks.add_argument("--align-scan-time", action="store_true",
                        help="Interpolate KITTI ego poses to scan time and skip observations without pose support")
    tracks.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "snapshot":
            if not 0 <= args.max_skew_ms <= 1000:
                raise ValueError("Expected --max-skew-ms in 0..1000")
            versions = json.loads(args.versions.read_text()) if args.versions else {}
            artifacts = defaultdict(dict)
            for option in args.artifact:
                spec, path = option.split("=", 1)
                scene, name = spec.rsplit("/", 1)
                if name not in ARTIFACTS or name in artifacts[scene] or not path:
                    raise ValueError(f"Invalid or duplicate artifact {spec}")
                artifacts[scene][name] = Path(path)
            report = inventory(args.recording, versions, artifacts, args.max_skew_ms * 10**6)
            with args.output.open("x") as output:
                json.dump(report, output, indent=2, allow_nan=False)
            print(json.dumps({"sessions": len(report["sessions"]), "inventory": str(args.output)}))
        elif args.command == "tracks":
            counters = Counter()
            gap = 250_000_000 if args.align_scan_time else None
            rows = list(tracklets(args.recording, args.tracks, args.profile, 50_000_000,
                                  alignment_gap_ns=gap, counters=counters))
            with args.output.open("x") as output:
                for row in rows:
                    output.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps({"tracklets": len(rows), **counters}))
        else:
            result = changed(json.loads(args.previous.read_text()), json.loads(args.current.read_text()))
            if args.subset:
                if not args.recording:
                    raise ValueError("--subset requires --recording")
                scenes = {name for name, entry in result["reprocess"].items() if args.stage in entry["stages"]}
                select_recording(args.recording, args.subset, scenes)
            print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Perception Studio: {error}\n")


if __name__ == "__main__":
    main()
