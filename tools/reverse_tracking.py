"""Front-camera ID continuity during recorded low-speed reversals in nuScenes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from . import reverse_data, surround_motion
    from .fusion_comparison import CATEGORY
    from .nuscenes_download import install_lock
    from .perception_data import nusc_transform
    from .surround_filter import Tracker
    from .surround_observations import observations
else:
    import reverse_data
    import surround_motion
    from fusion_comparison import CATEGORY
    from nuscenes_download import install_lock
    from perception_data import nusc_transform
    from surround_filter import Tracker
    from surround_observations import observations


METHODS = ("kf", "ekf", "sensitive")


def signals(stamp, monitor, poses):
    def nearest(rows, limit):
        best = min(rows, key=lambda r: abs(r["utime"] - stamp), default=None)
        if best and abs(best["utime"] - stamp) <= limit:
            return best
        return None

    gear = nearest(monitor, 260000)
    pose = nearest(poses, 30000)
    speed = pose["vel"][0] if pose else None
    code = gear["gear_position"] if gear else None
    direction = "unknown"
    if speed is not None:
        if abs(speed) < 0.15:
            direction = "slow"
        elif speed < 0 and code == 1:
            direction = "reverse"
        elif speed > 0 and code == 7:
            direction = "forward"
    return dict(
        speed=speed,
        gear=code,
        direction=direction,
        gear_ms=(gear["utime"] - stamp) / 1000 if gear else None,
        pose_ms=(pose["utime"] - stamp) / 1000 if pose else None,
    )


def visible_labels(data, ego, mount, intrinsic):
    # Use centers only, as a repeatable field-of-view proxy. Occlusions are not removed.
    camera = np.linalg.inv(ego @ mount)
    labels = []
    for annotation in data["annotations"]:
        kind = CATEGORY.get(annotation["category"])
        if kind not in ("car", "pedestrian"):
            continue
        xyz = np.array(annotation["translation"])
        uvw = intrinsic @ (camera[:3, :3] @ xyz + camera[:3, 3])
        if uvw[2] <= 0 or np.linalg.norm(xyz[:2] - ego[:2, 3]) > 30:
            continue
        x, y = uvw[:2] / uvw[2]
        if 0 <= x < 1600 and 0 <= y < 900:
            labels.append(
                dict(
                    token=annotation["instance_token"],
                    kind="person" if kind == "pedestrian" else "car",
                    xy=xyz[:2],
                    pixel=[x, y],
                )
            )
    return labels


def evaluate(tracks, labels, previous):
    live = [r for r in tracks if r["views"]]
    costs = np.full((len(live), len(labels)), 1e6)
    for i, t in enumerate(live):
        for j, label in enumerate(labels):
            if label["kind"] == t["kind"]:
                d = np.linalg.norm(label["xy"] - t["xy"])
                if d <= 2:
                    costs[i, j] = d
    pairs = {i: j for i, j in zip(*linear_sum_assignment(costs)) if costs[i, j] <= 2}
    current = {}
    boxes = []
    for i, t in enumerate(live):
        status = "extra"
        if i in pairs:
            token = labels[pairs[i]]["token"]
            current[token] = t["id"]
            status = (
                "matched" if token not in previous else "kept" if previous[token] == t["id"] else "switch"
            )
        boxes.append(dict(kind=t["kind"], id=t["id"], box=t["views"][0]["box"], status=status))
    missed = [label["pixel"] for j, label in enumerate(labels) if j not in pairs.values()]
    return dict(
        boxes=boxes,
        missed=missed,
        matched=len(current),
        kept=sum(b["status"] == "kept" for b in boxes),
        switches=sum(b["status"] == "switch" for b in boxes),
    ), current


def summarize(rows):
    out = {}
    for method in METHODS:
        values = [r[method] for r in rows]
        out[method] = dict(
            matched=sum(v["matched"] for v in values),
            missed=sum(len(v["missed"]) for v in values),
            extras=sum(len(v["boxes"]) - v["matched"] for v in values),
            kept=sum(v["kept"] for v in values),
            switches=sum(v["switches"] for v in values),
        )
    return dict(count=len(rows), **out)


def replay(scene, frames, root, source, detector):
    monitor, poses = [
        json.loads(source.read(f"can_bus/scene-{scene}_{key}.json")) for key in ("vehicle_monitor", "pose")
    ]
    models = {key: Tracker(key == "ekf") for key in METHODS}
    history = {k: {} for k in models}
    rows = []
    for frame in frames:
        stamp = frame["timestamp"]
        image = cv2.imdecode(
            np.frombuffer((root / "images" / f"{stamp}.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR
        )
        if image is None or image.shape != (900, 1600, 3):
            raise ValueError("Expected an original nuScenes front camera keyframe")
        elapsed = (stamp - frames[0]["timestamp"]) * 1e-6
        ego = nusc_transform(frame["pose"])
        mount = nusc_transform(frame["calibration"])
        intrinsic = np.asarray(frame["calibration"]["camera_intrinsic"])
        sensor = dict(
            K=intrinsic,
            T_camera_source=np.linalg.inv(mount),
            image_size=[1600, 900],
            detections=detector.predict(image)[0],
        )
        # The source coordinates here are the ego axes. No point cloud is provided.
        camera_frame = dict(world_from_ego=ego, world_from_lidar=ego, cameras=[sensor])
        sensitive = observations(camera_frame)
        sensor["detections"] = [d for d in sensor["detections"] if d["confidence"] >= 0.35]
        inputs = observations(camera_frame)
        tracks = {k: m.step(elapsed, sensitive if k == "sensitive" else inputs) for k, m in models.items()}
        labels = visible_labels(frame, ego, mount, intrinsic)
        row = dict(scene=scene, timestamp=stamp, seconds=elapsed, **signals(stamp, monitor, poses))
        for key in models:
            row[key], history[key] = evaluate(tracks[key], labels, history[key])
        rows.append(row)
        print(f"Linking {len(rows)}/{len(frames)}", flush=True)
    return rows


def run(home, output):
    import studio_models

    root = home / "reverse-tracking"
    can = home / "vehicle-motion"
    for path in (root, can):
        path.mkdir(parents=True, exist_ok=True)
    with install_lock(root / ".lock"):
        drives = reverse_data.prepare(root)
        studio_models.install_model("yolox_s")
        detector = studio_models.YoloXDetector()
        detector.threshold = 0.15
        rows = []
        with install_lock(can / ".lock"), surround_motion.archive(can) as source:
            for scene in reverse_data.SCENES:
                rows.extend(replay(scene, drives[scene], root, source, detector))
    groups = {
        name: summarize([r for r in rows if r["direction"] == name])
        for name in ("reverse", "slow", "forward", "unknown")
    }
    report = dict(
        type="ReverseTracking",
        schema_version=1,
        frames=rows,
        metrics=groups,
        detector="YOLOX-s",
        thresholds=dict(kf=0.35, ekf=0.35, sensitive=0.15),
        revision=reverse_data.REVISION,
        weights=studio_models.MODEL_REGISTRY["yolox_s"]["artifacts"][0]["sha256"],
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        (stage / "report.json").write_text(json.dumps(report, allow_nan=False))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.home, args.output)
