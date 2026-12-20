"""Estimate which end of a tracked car is visible using a rectified camera crop."""
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .perception_data import nusc, rotation_xyzw
else:
    from perception_data import nusc, rotation_xyzw


WEIGHTS = Path(__file__).with_name("fusion_vehicle_face.json")
WIDTH, HEIGHT = 48, 32
TARGET = np.array([[0, 0], [WIDTH-1, 0], [WIDTH-1, HEIGHT-1], [0, HEIGHT-1]], np.float32)
FEATURE_COUNT = 7 + 6 * 12


def visible_end(box, world, cameras, stamp):
    """Project the facing end of the cuboid. Skip side views and clipped faces."""
    pose = np.eye(4)
    pose[:3, :3] = rotation_xyzw(box["orientation_xyzw"])
    pose[:3, 3] = box["center"]
    local = np.linalg.inv(world)
    length, width, height = box["size"]
    best, largest = None, 0.
    for j, view in enumerate(cameras):
        dt = (view["timestamp_ns"] - stamp) * 1.e-9
        if abs(dt) > .10:
            continue
        moved = pose.copy()
        moved[:2, 3] += dt * np.asarray(box["velocity"])
        cam = np.asarray(view["T_camera_source"]) @ local @ moved
        eye = -cam[:3, :3].T @ cam[:3, 3]
        if abs(eye[0]) < length * .5 + 1. or abs(eye[0]) < .5 * np.linalg.norm(eye[:2]):
            continue
        sign = 1 if eye[0] > 0 else -1
        corners = np.array([[.49 * length * sign, y * width * sign, z * height]
                            for y, z in ((-.56, .38), (.56, .38), (.56, -.36), (-.56, -.36))])
        xyz = corners @ cam[:3, :3].T + cam[:3, 3]
        if np.min(xyz[:, 2]) < .2:
            continue
        uv = xyz @ np.asarray(view["K"]).T
        pixels = uv[:, :2] / uv[:, 2:]
        if pixels.min() < 0 or np.any(pixels.max(axis=0) >= view["image_size"]):
            continue
        pixels = pixels.astype(np.float32)
        area = abs(cv2.contourArea(pixels))
        if area >= 1000. and area > largest:
            largest = area
            best = j, pixels, sign
    return best


def crop(view, pixels, cache):
    key = view["camera_id"]
    if key not in cache:
        image = cv2.imread(str(view["image"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None or tuple(image.shape[1::-1]) != tuple(view["image_size"]):
            raise ValueError("Invalid vehicle heading camera image")
        cache[key] = image
    transform = cv2.getPerspectiveTransform(pixels, TARGET)
    return cv2.warpPerspective(cache[key], transform, (WIDTH, HEIGHT))


def lights(signal):
    blurred = cv2.blur(signal, (3, 3))
    left = blurred[5:24, 1:17].max(axis=1)
    right = blurred[5:24, -17:-1].max(axis=1)
    return [np.minimum(left, right).max(), (left.max() + right.max()) * .5, max(left.max(), right.max())]


def features(image):
    """BGR lamp contrasts and coarse left/right-averaged texture measurements."""
    b, g, r = image.astype(float).transpose(2, 0, 1)
    red = r - np.maximum(g, b)
    white = np.minimum(np.minimum(r, g), b)
    base = np.median(white[6:25, 2:46])
    values = lights(red - np.median(red[6:25, 2:46])) + lights(white - base) + [base]

    b, g, r = image.astype(np.float32).transpose(2, 0, 1)
    red = r - np.maximum(g, b)
    intensity = (r + g + b) / 3.
    blurred = cv2.GaussianBlur(intensity, (3, 3), 0)
    dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    norm = np.hypot(dx, dy)
    for signal in ((intensity - intensity.mean()) / (15. + intensity.std()), red - red.mean(),
                   np.abs(dx) / (20 + norm.mean()), np.abs(dy) / (20 + norm.mean()), dx * dy / (10 + norm), norm):
        grid = cv2.resize(signal, (6, 4), interpolation=cv2.INTER_AREA)
        values.extend(((grid[:, :3] + grid[:, :2:-1]) * .5).ravel())
    return np.asarray(values, float)


def load_model(path=WEIGHTS):
    model = json.loads(path.read_text())
    mean, scale, coef = [np.asarray(model[k], dtype=float) for k in ("mean", "scale", "coefficients")]
    if (model["version"] != 1 or model["scenes"] != sorted(nusc.MINI_TRAIN)
            or mean.shape != (FEATURE_COUNT,) or scale.shape != mean.shape or coef.shape != (FEATURE_COUNT + 1,)
            or not all(np.isfinite(a).all() for a in (mean, scale, coef)) or np.min(scale) <= 0):
        raise ValueError("Invalid vehicle heading model")
    return mean, scale, coef


def logit(model, x):
    mean, scale, coef = model
    return float(coef[0] + np.clip((x - mean) / scale, -3., 3.) @ coef[1:])
