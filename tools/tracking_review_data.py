"""Adapt native tracker rows and saved Studio revisions to the same scan-aligned tracklets."""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

CLASSES = {"car": 50., "pedestrian": 40.}
NATIVE_CLASSES = {"0": "car", "1": "bus", "2": "truck", "3": "pedestrian", "4": "bicycle"}


def geometry(center, size, yaw):
    box = (*center, *size, yaw)
    if len(center) != 3 or len(size) != 3 or not all(math.isfinite(value) for value in box) or min(size) <= 0:
        raise ValueError("A tracking box has invalid center, dimensions or heading")
    return box


def native_tracks(native, scene, frames, sensor_height, threshold):
    expected = {frame["frame"]: frame for frame in frames}
    elapsed = defaultdict(set)
    with (native / "tracking-timings.tsv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            token, name = row["frame"], row["profile"]
            if row["scene"] != scene or token not in expected or token in elapsed[name]:
                raise ValueError("Native tracking timings do not describe this capture")
            elapsed[name].add(token)
    if not elapsed or any(tokens != set(expected) for tokens in elapsed.values()):
        raise ValueError("Native tracking must cover the entire capture for every profile")

    profiles = {name: defaultdict(list) for name in elapsed}
    unique = set()
    with (native / "tracks.tsv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            token, name, identity = row["frame"], row["profile"], row["id"]
            key = (token, name, identity)
            if row["scene"] != scene or token not in expected or name not in elapsed or not identity or key in unique:
                raise ValueError(f"Invalid or duplicate tracker identity at {token}")
            unique.add(key)
            category = NATIVE_CLASSES.get(row["class_id"])
            score = float(row["score"])
            if (category is None or not 0. <= score <= 1. or row["confirmed"] not in {"0", "1"}
                    or row["predicted"] not in {"0", "1"}):
                raise ValueError(f"Invalid native track class, confidence or state at {token}")
            if row["confirmed"] != "1" or score < threshold:
                continue
            center = [float(row["x"]), float(row["y"]), float(row["z"]) - sensor_height]
            size = [float(row[axis]) for axis in ("length", "width", "height")]
            yaw = float(row["yaw"])
            geometry(center, size, yaw)
            frame = expected[token]
            profiles[name][identity].append({
                "frame": token, "timestamp_ns": frame["timestamp_ns"], "timestamp_domain": frame["timestamp_domain"],
                "class_name": category, "confidence": score, "box_lidar": {
                    "center_m": center, "size_m": size, "orientation_xyzw": [0., 0., math.sin(yaw/2), math.cos(yaw/2)]},
                "evidence": "predicted_gap" if row["predicted"] == "1" else "observed",
            })
    return {profile: [{"scene": scene, "profile": profile, "track_id": identity,
                       "observations": sorted(rows, key=lambda row: row["timestamp_ns"])}
                      for identity, rows in tracks.items()] for profile, tracks in profiles.items()}


def write_tracklets(path, profiles):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for tracks in profiles.values():
                for track in tracks:
                    stream.write(json.dumps(track, allow_nan=False, separators=(",", ":")) + "\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def review_report(path, scene, frame_count):
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report.get("type") != "BoreasTrackingEvaluation" or report.get("schema_version") != 1
            or report.get("scene") != scene or report.get("timestamp_domain") != "boreas_unix"
            or report.get("replay_scans") != frame_count or "source_revision" in report):
        raise ValueError("Choose an original tracking evaluation for this recording")
    height, score = report["sensor_height_m"], report["score_threshold"]
    if not math.isfinite(height) or height <= 0 or not 0 < score <= 1:
        raise ValueError("Invalid calibration or tracking score in the original evaluation")
    return report


def reviewed_tracks(path, tracklets, frames, original_profiles):
    revision = json.loads(path.read_text(encoding="utf-8"))
    if (revision.get("type") != "ReviewedTracklets" or revision.get("schema_version") != 1
            or revision.get("units") != "meters" or revision.get("frame_id") != "lidar_flu"
            or Path(revision.get("source_tracklets", "")).resolve() != tracklets.resolve()):
        raise ValueError("Choose a track revision saved from this evaluation")
    expected = {frame["frame"]: frame for frame in frames}
    valid_profiles = {entry["name"] for entry in original_profiles}
    result = {profile: [] for profile in sorted(valid_profiles)}
    used = set()
    for track in revision["tracks"]:
        profile = track["profile"]
        identity = track["track_id"]
        key = profile, identity
        if profile not in valid_profiles or not isinstance(identity, str) or not identity or key in used:
            raise ValueError("Invalid or repeated revised track ID")
        used.add(key)
        frame_ids = set()
        for row in track["observations"]:
            frame = expected.get(row["frame"])
            if (not frame or frame["scene"] != track["scene"] or row["frame"] in frame_ids
                    or frame["timestamp_ns"] != row["timestamp_ns"] or frame["timestamp_domain"] != row["timestamp_domain"]):
                raise ValueError("A revised track observation does not match the source frame and timestamp")
            if (row["state"] not in {"unreviewed", "accepted", "rejected"}
                    or row["evidence"] not in {"observed", "predicted_gap", "interpolated", "camera_assisted"}):
                raise ValueError("Invalid revised track evidence or review state")
            frame_ids.add(row["frame"])
        result[profile].append(track)
    return result


def score_inputs(profiles, keys):
    if __package__:
        from .tracking_metrics import Box
    else:
        from tracking_metrics import Box
    outcomes = {name: defaultdict(list) for name in profiles}
    for profile, tracks in profiles.items():
        for track in tracks:
            for row in track["observations"]:
                category = row["class_name"]
                state = row.get("state", "unreviewed")
                if (row["frame"] not in keys or category not in CLASSES or state == "rejected"
                        or (row["evidence"] in {"interpolated", "camera_assisted"} and state != "accepted")):
                    continue
                source = row["box_lidar"]
                x, y, z, w = source["orientation_xyzw"]
                if not math.isclose(math.hypot(x, y, z, w), 1., abs_tol=1e-5):
                    raise ValueError("Invalid track box orientation")
                yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y*y + z*z))
                box = geometry(source["center_m"], source["size_m"], yaw)
                if math.hypot(*box[:2]) <= CLASSES[category]:
                    outcomes[profile][row["frame"], category].append(Box(track["track_id"], box))
    return outcomes
