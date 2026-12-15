"""Compare the same six-camera + LiDAR KF under three ego motion sources."""

import argparse
from collections import defaultdict
from pathlib import Path
import platform
import time

import cv2
import numpy as np

if __package__:
    from . import surround_motion as motion, surround_tracking as fusion
else:
    import surround_motion as motion
    import surround_tracking as fusion


def planar(x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def stamp(sensor):
    return sensor["timestamp_ns"] // 1000


def common_interval(frames, samples, params):
    measures = motion.measurements(samples)
    times = measures[0]
    accepted, stamps = [], set()
    for frame in frames:
        group = [stamp(frame), *map(stamp, frame["cameras"])]
        if min(group) >= times[0] and max(group) <= times[-1]:
            accepted.append(frame)
            stamps.update(group)
    if len(accepted) < 2:
        raise ValueError("Insufficient CAN coverage for all seven sensors")
    stamps = np.array(sorted(stamps))
    estimates = motion.estimate(measures, stamps, params)
    return accepted, {
        key: dict(zip(stamps, map(lambda p: planar(*p), poses))) for key, poses in estimates.items()
    }


def compensate(frame, poses):
    """Use only fixed mounts and the independent wheel trajectory for projection."""
    mount = np.asarray(frame["ego_from_lidar"])
    ego = poses[stamp(frame)]
    lidar = ego @ mount
    cameras = []
    for camera in frame["cameras"]:
        camera_mount = mount @ np.linalg.inv(camera["T_camera_lidar_same_time"])
        transform = np.linalg.solve(poses[stamp(camera)] @ camera_mount, lidar)
        cameras.append(dict(camera, T_camera_source=transform))
    return dict(frame, world_from_ego=ego, world_from_lidar=lidar, cameras=cameras)


def align_for_scoring(tracks, alignment):
    # Transform copies of the emitted states only. Never correct the live filter.
    r, offset = alignment[:2, :2], alignment[:2, 3]
    for track in tracks:
        track["xy"] = (r @ track["xy"] + offset).tolist()
        track["trail"] = (np.asarray(track["trail"]) @ r.T + offset).tolist()
        track["velocity"] = (r @ track["velocity"]).tolist()


def track_scene(frames, estimates, root):
    trackers = {k: fusion.Tracker(False) for k in ("depth_kf", *estimates)}
    rows, anchors = [], {}
    for frame in frames:
        row = fusion.frame_metadata(frame, root)
        elapsed = (frame["timestamp_ns"] - frames[0]["timestamp_ns"]) * 1.0e-9
        variants = {k: compensate(frame, v) for k, v in estimates.items()}
        scan = fusion.load_scan(variants["four"])
        for key, current in {"depth_kf": frame, **variants}.items():
            start = time.perf_counter()
            row[key] = trackers[key].step(elapsed, fusion.observations(current, scan))
            row[key + "_ms"] = (time.perf_counter() - start) * 1000
        # Score relative to the current vehicle, while measuring accumulated vehicle
        # drift separately in a map aligned only once at the first LiDAR timestamp.
        reference = planar(*row["ego"])
        row["drift_m"] = {"depth_kf": 0.0}
        for key, current in variants.items():
            pose = current["world_from_ego"]
            alignment = reference @ np.linalg.inv(pose)
            anchor = anchors.setdefault(key, alignment)
            row["drift_m"][key] = float(np.linalg.norm((anchor @ pose - reference)[:2, 3]))
            align_for_scoring(row[key], alignment)
        rows.append(row)
    return rows


def run(home, output, params):
    motion.validate_parameters(params)
    root = home / "datasets/nuscenes-mini/raw"
    cache = home / "surround-tracking"
    vehicle = home / "vehicle-motion"
    if not (root / "v1.0-mini/scene.json").is_file():
        raise ValueError("Download nuScenes Mini before comparing CAN motion")
    for folder in (cache, vehicle):
        folder.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(5)
    with fusion.install_lock(cache / ".lock"):
        frames, weights = fusion.detect_all(cache, root, include_mount=True)
    groups = defaultdict(list)
    for frame in frames:
        groups[frame["scene"]].append(frame)
    rows, skipped = [], []
    with fusion.install_lock(vehicle / ".lock"), motion.archive(vehicle) as source:
        for name, group in groups.items():
            try:
                accepted, estimates = common_interval(group, motion.read_samples(source, name), params)
            except (KeyError, ValueError) as err:
                skipped.append(dict(scene=name, reason=str(err)))
                continue
            rows.extend(track_scene(accepted, estimates, root))
            print(f"{name}: {len(accepted)} common frames", flush=True)
    if not rows:
        raise ValueError("No common CAN, camera and LiDAR frames")
    fusion.attach_labels(rows, root)
    timing = dict(system=platform.system(), machine=platform.machine(), opencv=cv2.__version__)
    for key in ("depth_kf_ms", "bicycle_ms", "four_ms"):
        timing[key] = dict(zip(("p50", "p95"), np.percentile([r[key] for r in rows], [50, 95])))
    data = dict(
        type="PoseTracking",
        schema_version=2,
        dataset="nuScenes Mini",
        frames=rows,
        weights=weights,
        detector="YOLOX-s",
        trackeval=fusion.TRACK_EVAL,
        gate_m=2.0,
        timing=timing,
        parameters=params,
        archive_sha256=motion.DIGEST,
        skipped=skipped,
        excluded_frames=len(frames) - len(rows),
        max_skew_ms=max(abs(c["offset_ms"]) for r in rows for c in r["cameras"]),
    )
    fusion.score_report(data, home / "tracking-evaluations" / ("trackeval-" + fusion.TRACK_EVAL), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geometry", type=float, nargs=4, default=[2.59, 1.51, 0.30, 15.0])
    args = parser.parse_args()
    run(args.home, args.output, dict(zip(("wheelbase", "track", "radius", "ratio"), args.geometry)))
