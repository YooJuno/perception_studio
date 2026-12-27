"""Time-aligned secondary LiDAR proposals for recorded nuScenes scenes."""
from collections import deque
from dataclasses import dataclass
from hashlib import file_digest
import json
from math import dist
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .driving_frustum import SHAPES
    from .driving_inference_cache import source_revision
    from .fusion_association import bev_iou
    from .fusion_scores import category, rescore
    from .nuscenes_detection import read_import_source, read_scene
    from .perception_data import nusc, nusc_transform, rigid_transform
    from .processing_queue import stable_hash
else:
    from driving_frustum import SHAPES
    from driving_inference_cache import source_revision
    from fusion_association import bev_iou
    from fusion_scores import category, rescore
    from nuscenes_detection import read_import_source, read_scene
    from perception_data import nusc, nusc_transform, rigid_transform
    from processing_queue import stable_hash


@dataclass(frozen=True)
class PreviousSweep:
    path: Path
    age_ns: int
    current_from_previous: np.ndarray

    def align(self, points):
        transform = self.current_from_previous
        return points @ transform[:3, :3].T + transform[:3, 3]


SWEEP_TABLES = {"sensor", "calibrated_sensor", "sample_data", "ego_pose"}


def lidar_world_pose(row, poses, mounts):
    pose = poses[row["ego_pose_token"]]
    if pose["timestamp"] != row["timestamp"]:
        raise ValueError("LiDAR and ego pose have different timestamps.")
    return rigid_transform((nusc_transform(pose) @ nusc_transform(mounts[row["calibrated_sensor_token"]])).tolist())


class RecordedPastSweeps:
    """Index LiDAR metadata once and resolve sensor files for the permitted frame on demand."""

    def __init__(self, manifest, scene, *, count, max_age_ns):
        self.root, release = read_import_source(manifest.parent, required_tables=SWEEP_TABLES)
        self.scene = scene
        self.count = count
        self.max_age_ns = max_age_ns
        tables = self.root / release
        with manifest.open(encoding="utf-8") as stream:
            rows = (json.loads(line) for line in stream)
            samples = {row["sample_token"]: row["timestamp_ns"] for row in rows if row["scene"] == scene}
        self.first_stamp = min(samples.values())
        sensors = {row["token"] for row in nusc._records(tables / "sensor.json") if row["channel"] == "LIDAR_TOP"}
        self.mounts = nusc._index((row for row in nusc._records(tables / "calibrated_sensor.json")
                                   if row["sensor_token"] in sensors), "token", "LIDAR_TOP calibration")
        self.rows = nusc._index(
            (row for row in nusc._records(tables / "sample_data.json")
             if row["sample_token"] in samples and row["calibrated_sensor_token"] in self.mounts),
            "token", "recorded LiDAR scans")
        needed = {row["ego_pose_token"] for row in self.rows.values()}
        self.poses = nusc._index((row for row in nusc._records(tables / "ego_pose.json") if row["token"] in needed),
                                 "token", "ego_pose")

    def for_frame(self, frame):
        row = self.rows.get(frame["frame"])
        if (frame["scene"] != self.scene or row is None or not row["is_key_frame"] or
                frame["sample_token"] != row["sample_token"] or frame["timestamp_ns"] != row["timestamp"] * 1000):
            raise ValueError("The recorded keyframe does not match the source LiDAR capture.")
        pose = lidar_world_pose(row, self.poses, self.mounts)
        if (frame["cloud"].resolve() != nusc._blob(self.root, row["filename"]).resolve() or
                not np.allclose(frame["world_from_lidar"], pose, atol=1.e-5, rtol=0.)):
            raise ValueError("The recorded keyframe does not match the source LiDAR pose or file.")
        previous = []
        for _ in range(self.count):
            candidate = self.rows.get(row.get("prev"))
            if candidate is None or candidate["is_key_frame"]:
                break
            stamp = candidate["timestamp"] * 1000
            age = frame["timestamp_ns"] - stamp
            if stamp < self.first_stamp or age > self.max_age_ns:
                break
            if candidate["timestamp"] >= row["timestamp"] or candidate.get("next") != row["token"]:
                raise ValueError("Invalid preceding LiDAR sweep link.")
            previous.append(PreviousSweep(nusc._blob(self.root, candidate["filename"]), age,
                                          np.linalg.solve(pose, lidar_world_pose(candidate, self.poses, self.mounts))))
            row = candidate
        return previous


def preceding_sweeps(manifest, frames, *, count, max_age_ns):
    """Resolve nearby linked non-keyframe scans, newest first, in each keyframe's LiDAR coordinates."""
    if not frames or manifest.name != "frames.jsonl" or frames[0]["dataset"] != "nuscenes":
        raise ValueError("Previous scans need the original imported nuScenes recording.")
    scene = frames[0]["scene"]
    root, release, recording = read_scene(manifest.parent, scene, required_tables=SWEEP_TABLES)
    if [f["frame"] for f in frames] != [f["frame"] for f in recording[:len(frames)]]:
        raise ValueError("The selected frames differ from the imported LiDAR sequence.")
    tables = root / release
    rows, mounts = nusc._lidar_rows(tables, {scene: [f["sample_token"] for f in frames]}, False)
    needed = {row["ego_pose_token"] for _, row in rows}
    poses = nusc._index((p for p in nusc._records(tables / "ego_pose.json") if p["token"] in needed),
                        "token", "ego_pose")

    def world(row):
        return lidar_world_pose(row, poses, mounts)

    history = []
    recent = deque(maxlen=count)
    for _, row in rows:
        if row["is_key_frame"]:
            frame = frames[len(history)]
            pose = world(row)
            if (frame["scene"] != scene or frame["frame"] != row["token"] or
                    frame["timestamp_ns"] != row["timestamp"] * 1000 or
                    Path(frame["cloud"]).resolve() != nusc._blob(root, row["filename"]).resolve() or
                    not np.allclose(frame["world_from_lidar"], pose, atol=1.e-5, rtol=0.)):
                raise ValueError("The recorded keyframe does not match the source LiDAR pose or file.")
            group = []
            successor = row
            for previous in reversed(recent):
                age = frame["timestamp_ns"] - previous["timestamp"] * 1000
                if successor.get("prev") != previous["token"] or not 0 < age <= max_age_ns:
                    break
                group.append(PreviousSweep(nusc._blob(root, previous["filename"]), age,
                                           np.linalg.solve(pose, world(previous))))
                successor = previous
            history.append(group)
            recent.clear()
        else:
            recent.append(row)
    if len(history) != len(frames):
        raise ValueError("Missing nuScenes LiDAR keyframes.")
    return history


def previous_sweeps(manifest, frames):
    """Resolve the preceding scan used by existing two-sweep inference."""
    history = [group[0] if group else None for group in preceding_sweeps(manifest, frames, count=1, max_age_ns=100_000_000)]
    if len(frames) > 1 and not any(history):
        raise ValueError("This recording has no linked LiDAR sweeps within 100 ms. Use single-scan fusion.")
    return history


def scan_sources(history):
    sources = []
    for sweep in history:
        if sweep is None:
            continue
        status = source_revision(sweep.path)
        if not 0 < status[1] <= 80_000_000:
            raise ValueError("Invalid previous LiDAR scan length.")
        with sweep.path.open("rb") as stream:
            checksum = file_digest(stream, "sha256").hexdigest()
        sources.append(dict(path=status[0], size=status[1], sha256=checksum))
    return sources


def infer_pair(frame, sweep, cache, settings, infer):
    """Cache on both scan revisions, their relative pose and the detector configuration."""
    previous = source_revision(sweep.path)
    key = dict(settings, previous=previous, current_from_previous=sweep.current_from_previous.tolist(),
               detector_from_lidar=frame["detector_from_lidar"].tolist(), alignment_version=1)

    def predict():
        result = infer()
        if source_revision(sweep.path) != previous:
            raise ValueError("The previous LiDAR sweep changed during inference.")
        return result

    return cache.get("lidar-pair", frame["cloud"], key, predict)


def replay_pairs(manifest, scene, config, python_root, native_dir, cache):
    """Training uses benchmark keyframes and needs only the extra paired scans."""
    _, boxes, stats = replay_scans(manifest, scene, config, python_root, native_dir, cache)
    return boxes, stats


def replay_scans(manifest, scene, config, python_root, native_dir, cache, *, keyframes=None):
    """Decode current and accumulated proposals with the same worker as Driving."""
    if __package__:
        from . import driving_perception as drive
    else:
        import driving_perception as drive
    frames = drive.load_recording(manifest, scene)
    if keyframes is not None:
        for frame, other in zip(frames, keyframes, strict=True):
            if (frame["frame"] != other["frame"] or frame["timestamp_ns"] != other["timestamp_ns"] or
                    frame["scene"] != other["scene"] or frame["cloud"].resolve() != Path(other["lidar"]).resolve() or
                    any(not np.array_equal(frame[k], other[k]) for k in
                        ("world_from_lidar", "world_from_ego", "detector_from_lidar"))):
                raise ValueError("The replay is not using the same calibrated keyframes as Driving.")
    history = previous_sweeps(manifest, frames)
    sources = scan_sources(history)
    revisions = [source_revision(f["cloud"]) for f in frames]
    sys.path.insert(0, str(python_root))
    detector = drive.RecordingLidar(config, python_root, native_dir, 1, "tiny", drive.ADAPTIVE_SCORE,
                                    drive.InferenceCache(cache))
    boxes, times, current, elapsed = [], [], [], []
    hits = reused = 0
    providers = set()
    try:
        for revision, (frame, sweep) in enumerate(zip(frames, history, strict=True), 1):
            if keyframes is not None:
                raw, cached = detector.infer(frame, revision)
                reused += int(cached)
                providers.add(raw["provider"])
                elapsed.append(raw["model_ms"])
                decoded = drive.decode_boxes(frame, np.asarray(raw["raw"], dtype=float).reshape(-1, 9))
                current.append([dict(b, id=f"lidar-{i}") for i, b in enumerate(decoded)])
            if sweep is None:
                boxes.append([])
            else:
                raw, cached = detector.infer(frame, revision + len(frames), sweep)
                hits += int(cached)
                times.append(raw["model_ms"])
                boxes.append(drive.decode_boxes(frame, np.asarray(raw["raw"], dtype=float).reshape(-1, 9)))
            print(f"CenterPoint · scan pairs {revision}/{len(frames)}", flush=True)
    finally:
        detector.close()
    if scan_sources(history) != sources or revisions != [source_revision(f["cloud"]) for f in frames]:
        raise ValueError("A LiDAR scan changed during analysis.")
    stats = dict(pairs=len(times), sources=sources, cache_hits=hits, weights_sha256=detector.key["weights_sha256"],
                 detector_p95_ms=float(np.percentile(times, 95)) if times else None)
    native = None
    if keyframes is not None:
        stats.update(keyframes=len(current), keyframe_cache_hits=reused)
        version = stable_hash(dict(detector=detector.key, revisions=revisions, boxes=current))
        native = dict(boxes=current, detector_ms=elapsed, providers=sorted(providers), version=version)
    return native, boxes, stats


def same_object(a, b):
    kind = category(b)
    if category(a) != kind:
        return False
    distance = dist(a["center"][:2], b["center"][:2])
    return distance < SHAPES[kind].separate_m or (distance < 5. and bev_iou(a, b) > .1)


def supplement(boxes, paired, cameras, weights, ego_xy):
    """Keep single-scan decisions. Additional pedestrians can only update established IDs."""
    if not paired:
        return boxes
    if cameras:
        paired, _ = rescore(paired, cameras, weights, ego_xy, global_assignment=True, include_evidence=True)
    fixed = [box for box in boxes if box["confidence"] >= .35]
    added = []
    for box in sorted(paired, key=lambda b: -b["confidence"]):
        kind = category(box)
        if kind not in ("car", "pedestrian") or dist(box["center"][:2], ego_xy) > 30.:
            continue
        floor, cap = (.50, .55) if kind == "car" else (.35, .33)
        if box["confidence"] < floor or any(same_object(other, box) for other in fixed + added):
            continue
        # Current and accumulated clouds share returns. Never sum their scores.
        added.append(dict(box, id=f"sweep-{len(added)}", confidence=min(cap, box["confidence"]),
                          class_name=kind, previous_sweep=True,
                          camera_recovered=box.get("camera_recovered", False),
                          camera_evidence=box.get("camera_evidence", [])))
    if not added:
        return boxes
    return [b for b in boxes if b["confidence"] >= .35 or
            not any(same_object(b, other) for other in added)] + added
