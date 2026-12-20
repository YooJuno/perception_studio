"""Calibrated surround camera observations for offline ground-plane tracking."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

if __package__:
    from .surround_depth import project, refine
    from .perception_data import nusc_frames
else:
    from surround_depth import project, refine
    from perception_data import nusc_frames


def detect_all(cache, root, *, include_mount=False):
    frames = list(nusc_frames(root, "v1.0-mini", None, None, include_mount=include_mount))
    return frames, detect_frames(cache, frames)


def detect_frames(cache, frames):
    """Populate image detections once so replay variants can reuse them."""
    vision = Path(__file__).resolve().parents[1] / "modules/vision/python"
    sys.path.insert(0, str(vision))
    import studio_models
    studio_models.install_model("yolox_s")
    detector = studio_models.YoloXDetector()
    weights = studio_models.MODEL_REGISTRY["yolox_s"]["artifacts"][0]["sha256"]
    version = hashlib.sha256((vision / "studio_models.py").read_bytes() + (weights + cv2.__version__).encode()).hexdigest()
    directory = cache / "detections" / version
    directory.mkdir(parents=True, exist_ok=True)
    # Original calibrated keyframes. No point clouds or instance labels enter the detector.
    for i, frame in enumerate(frames, 1):
        for camera in frame["cameras"]:
            content = Path(camera["image"]).read_bytes()
            key = hashlib.sha256(content).hexdigest()
            file = directory / (key + ".json")
            if not file.exists():
                image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                if image is None or list(image.shape[1::-1]) != list(camera["image_size"]):
                    raise ValueError("Missing or resized camera image")
                boxes = detector.predict(image)[0]
                temp = file.with_suffix(".tmp")
                temp.write_text(json.dumps(boxes, allow_nan=False))
                temp.replace(file)
            camera["detections"] = json.loads(file.read_text())
        print(f"YOLOX-s · {i}/{len(frames)}", flush=True)
    return weights


def ground_point(camera, world_from_camera, ground_z, detection):
    # The lower edge is only a ground-contact proxy. Reject truncated feet and sky rays.
    left, top, right, bottom = detection["bbox_xyxy"]
    width, height = camera["image_size"]
    if not (0 <= left < right <= width and 0 <= top < bottom < height - 1):
        return None
    ray = np.linalg.solve(camera["K"], [(left + right) * .5, bottom, 1.])
    direction = world_from_camera[:3, :3] @ ray
    origin = world_from_camera[:3, 3]
    if direction[2] >= -1.e-5 or origin[2] <= ground_z:
        return None
    point = origin + direction * ((ground_z - origin[2]) / direction[2])
    return point[:2] if np.isfinite(point).all() else None


def observations(frame, scan=None, *, raw_only=False):
    world = np.asarray(frame["world_from_lidar"])
    ego = np.asarray(frame["world_from_ego"])[:3, 3]
    raw = []
    for i, camera in enumerate(frame["cameras"]):
        pose = world @ np.linalg.inv(camera["T_camera_source"])
        projected = project(scan, camera, with_indices=raw_only) if scan is not None else None
        for obj in camera["detections"]:
            category = obj["class_name"]
            if category not in ("person", "car"):
                continue
            point = ground_point(camera, pose, ego[2], obj)
            refined = refine(camera, pose, obj, projected) if projected is not None else None
            if refined is not None:
                point = refined[0]
            if point is None:
                continue
            distance = float(np.linalg.norm(point - ego[:2]))
            if not 0 < distance <= 30.:
                continue
            view = dict(camera=i, box=obj["bbox_xyxy"], score=obj["confidence"])
            sigma = .3 + .0025 * distance**2
            if refined is not None:
                view.update(refined[1])
                sigma = .22 if category == "person" else .5
            raw.append(dict(kind=category, xy=point, views=[view], sigma=sigma))
    return raw if raw_only else merge_observations(raw)


def merge_observations(raw):
    merged = []
    for raw_object in sorted(raw, key=lambda r: -r["views"][0]["score"]):
        obj = dict(raw_object, views=list(raw_object["views"]))
        view = obj["views"][0]
        choices = [(float(np.linalg.norm(other["xy"] - obj["xy"])), j) for j, other in enumerate(merged)
                   if other["kind"] == obj["kind"] and all(v["camera"] != view["camera"] for v in other["views"])]
        gap, index = min(choices, default=(float("inf"), -1))
        if gap < (.8 if obj["kind"] == "person" else 2.2):
            target = merged[index]
            if "returns" in view and not any("returns" in v for v in target["views"]):
                target.update(xy=obj["xy"], sigma=obj["sigma"])
            target["views"].append(view)
        else:
            merged.append(obj)
    return merged
