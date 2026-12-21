"""Replay a recorded nuScenes scene under independent camera dropout and yaw faults."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import signal

import cv2
import numpy as np

if __package__:
    from .fusion_comparison import CATEGORY
    from .nuscenes_download import install_lock
    from .perception_data import rigid_transform
    from .processing_queue import write_json
    from .surround_depth import load_scan
    from .surround_filter import Tracker
    from .surround_metrics import match_centers
    from .surround_observations import detect_frames, observations
else:
    from fusion_comparison import CATEGORY
    from nuscenes_download import install_lock
    from perception_data import rigid_transform
    from processing_queue import write_json
    from surround_depth import load_scan
    from surround_filter import Tracker
    from surround_metrics import match_centers
    from surround_observations import detect_frames, observations


RANGE_M = 30.
MODES = ("dropout", "yaw")


def read_scene(manifest, content, scene):
    if not re.fullmatch(r"scene-[0-9]{4}", scene):
        raise ValueError("Choose a nuScenes scene.")
    frames, truth = [], []
    seen = set()
    for line in content.decode("utf-8").splitlines():
        if not line.strip():
            continue
        frame = json.loads(line)
        if frame["scene"] != scene:
            continue
        token, stamp = frame["frame"], frame["timestamp_ns"]
        if (frame["dataset"] != "nuscenes" or frame["timestamp_domain"] != "nuscenes_unix"
                or not re.fullmatch(r"[A-Za-z0-9_-]+", token) or token in seen
                or type(stamp) is not int or (frames and stamp <= frames[-1]["timestamp_ns"])):
            raise ValueError(f"Invalid nuScenes replay frame: {token}")
        seen.add(token)
        frame["lidar"] = str((manifest.parent / frame["lidar"]).resolve(strict=True))
        world = rigid_transform(frame["world_from_lidar"])
        ego = rigid_transform(frame["world_from_ego"])[:2, 3]
        cameras = frame["cameras"]
        if (not cameras or len({row["camera_id"] for row in cameras}) != len(cameras)
                or any(row["timestamp_domain"] != frame["timestamp_domain"] or
                       abs(row["timestamp_ns"] - stamp) > 100_000_000 or not row.get("calibrated", False)
                       for row in cameras)):
            raise ValueError(f"Expected distinct calibrated cameras within 100 ms for {token}.")
        for camera in cameras:
            camera["image"] = str((manifest.parent / camera["image"]).resolve(strict=True))
            rigid_transform(camera["T_camera_source"])
        label_file = manifest.parent / "labels" / scene / token / "scene.json"
        label = json.loads(label_file.read_text(encoding="utf-8"))
        if (label.get("type") != "SceneSnapshot" or label.get("source") != "ground_truth"
                or label.get("frame_id") != "lidar_flu" or label.get("units") != "meters"
                or label.get("scene_id") != token or label.get("timestamp_ns") != stamp
                or label.get("timestamp_domain") != frame["timestamp_domain"]):
            raise ValueError(f"Ground-truth capture does not match frame {token}.")
        targets, identities = [], set()
        for box in label["boxes"]:
            kind = CATEGORY.get(box["class_name"])
            if kind not in ("car", "pedestrian"):
                continue
            xy = (world[:3, :3] @ box["center"] + world[:3, 3])[:2]
            if not np.isfinite(xy).all() or not box["id"] or box["id"] in identities:
                raise ValueError(f"Invalid ground-truth object in {token}.")
            identities.add(box["id"])
            if np.linalg.norm(xy - ego) <= RANGE_M:
                targets.append(dict(id=box["id"], kind="person" if kind == "pedestrian" else kind, xy=xy))
        frames.append(frame)
        truth.append(targets)
    if not frames or not any(truth):
        raise ValueError("The scene needs ground-truth car or pedestrian observations within 30 m.")
    return frames, truth


def fault_frame(frame, mode, channel, angle_deg):
    """Copy only the selected camera entries. The nominal capture remains intact."""
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    yaw = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    cameras = []
    for camera in frame["cameras"]:
        if channel != "all" and camera["camera_id"] != channel:
            cameras.append(camera)
        elif mode == "dropout":
            cameras.append({**camera, "detections": []})
        elif mode == "yaw":
            transform = np.array(camera["T_camera_source"], dtype=float)
            # Rotate the optical frame about the camera center (camera Y points down).
            transform[:3] = yaw @ transform[:3]
            cameras.append({**camera, "T_camera_source": transform})
        else:
            raise ValueError(f"Unknown sensor fault: {mode}")
    return {**frame, "cameras": cameras}


class Replay:
    def __init__(self):
        self.tracker = Tracker(False)
        self.previous = {}
        self.last = {}

    def step(self, seconds, frame_token, measurements, targets):
        # Count detector misses before Kalman coasting can fill observations.
        _, _, detections = match_centers(targets, measurements)
        missing = {row["id"] for row in targets} - {targets[i]["id"] for i, _ in detections}
        tracks = self.tracker.step(seconds, measurements)
        _, _, matches = match_centers(targets, tracks, self.previous)
        self.previous = {}
        switches = {}
        for i, j in matches:
            target, track = targets[i]["id"], tracks[j]["id"]
            if target in self.last and self.last[target][0] != track:
                switches[target] = self.last[target][1]
            self.previous[target] = track
            self.last[target] = (track, frame_token)
        return missing, switches


def validate_fault(frames, channel, first, count, angle):
    if first < 1 or count < 1 or first + count - 1 > len(frames):
        raise ValueError("The fault window must stay within the selected scene.")
    if not math.isfinite(angle) or not 0 < abs(angle) <= 15.:
        raise ValueError("Choose a nonzero yaw offset between −15 and +15 degrees.")
    if channel != "all" and any(channel not in {row["camera_id"] for row in frame["cameras"]}
                                for frame in frames[first - 1:first - 1 + count]):
        raise ValueError("The selected camera must be present in every keyframe of the fault window.")


def regression_case(frame, mode, kind, baseline, actual):
    row = dict(frame=frame["frame"], timestamp_ns=frame["timestamp_ns"], mode=mode, kind=kind,
               normal=len(baseline), fault=len(actual))
    if kind == "false_positive":
        # Detection IDs are assigned independently in A and B.
        return row if len(actual) > len(baseline) else None
    introduced = sorted(set(actual) - set(baseline))
    if not introduced:
        return None
    row.update(introduced=len(introduced), resolved=len(set(baseline) - set(actual)), new_ids=introduced)
    if kind in ("id_switch", "track_gap"):
        row["previous_frames"] = {target: actual[target] for target in introduced}
    return row


def compare(frames, truth, channel, first, count, angle):
    validate_fault(frames, channel, first, count, angle)
    modes = ("normal", *MODES)
    replays = {mode: Replay() for mode in modes}
    totals = {mode: dict(missed=0, id_switch=0) for mode in modes}
    cases = []
    for index, (frame, targets) in enumerate(zip(frames, truth, strict=True), 1):
        seconds = (frame["timestamp_ns"] - frames[0]["timestamp_ns"]) * 1e-9
        scan = load_scan(frame)
        nominal = observations(frame, scan)
        scores = {}
        for mode in modes:
            measurements = nominal
            if mode != "normal" and first <= index < first + count:
                measurements = observations(fault_frame(frame, mode, channel, angle), scan)
            scores[mode] = replays[mode].step(seconds, frame["frame"], measurements, targets)
            for key, events in zip(("missed", "id_switch"), scores[mode], strict=True):
                totals[mode][key] += len(events)
        for mode in MODES:
            for key, normal, faulty in zip(("missed", "id_switch"), scores["normal"], scores[mode], strict=True):
                if (row := regression_case(frame, mode, key, normal, faulty)) is not None:
                    cases.append(row)
        print(f"Replaying normal, dropout and yaw · {index}/{len(frames)}", flush=True)
    return totals, cases


def run(manifest, scene, channel, first, count, angle, output, cache):
    manifest = manifest.resolve(strict=True)
    content = manifest.read_bytes()
    frames, truth = read_scene(manifest, content, scene)
    validate_fault(frames, channel, first, count, angle)
    cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    with install_lock(cache / ".lock"):
        weights = detect_frames(cache, frames)
    totals, cases = compare(frames, truth, channel, first, count, angle)
    if manifest.read_bytes() != content:
        raise ValueError("The recording changed during replay. Run the comparison again.")
    write_json(output, dict(type="NuScenesSensorFaultAB", version=1, manifest=str(manifest),
                           prepared_sha256=sha256(content).hexdigest(), scene=scene, frames=len(frames),
                           camera=channel, first_frame=first, frame_count=count, yaw_deg=angle,
                           model="YOLOX-s + LiDAR depth + KF", weights=weights, range_m=RANGE_M,
                           match_distance_m=2., totals=totals, cases=cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--camera", default="CAM_FRONT", help="Camera channel or all")
    parser.add_argument("--first-frame", type=int, required=True, help="One-based keyframe within the selected scene")
    parser.add_argument("--frame-count", type=int, required=True)
    parser.add_argument("--yaw-deg", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()

    def cancel(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        run(args.manifest, args.scene, args.camera, args.first_frame, args.frame_count,
            args.yaw_deg, args.output, args.cache)
    except KeyboardInterrupt:
        parser.exit(130, "Sensor fault comparison cancelled.\n")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Sensor fault comparison: {error}\n")
