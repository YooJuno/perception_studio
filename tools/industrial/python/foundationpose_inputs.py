"""Shared, unresized RGB-D input and provenance for both FoundationPose backends."""

import hashlib
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_inputs(config, mask_png=b""):
    import cv2
    import numpy as np

    def read(key, flags):
        value = cv2.imdecode(np.fromfile(config[key], dtype=np.uint8), flags)
        if value is None:
            raise ValueError(f"Cannot read the {key} image")
        return value

    rgb = cv2.cvtColor(read("color", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    raw_depth = read("depth", cv2.IMREAD_UNCHANGED)
    depth = raw_depth.astype(np.float32) * float(config["depth_scale_m"])
    depth[~np.isfinite(depth) | (depth <= 0)] = 0
    candidate = (cv2.imdecode(np.frombuffer(mask_png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                 if mask_png else read("mask", cv2.IMREAD_GRAYSCALE))
    if candidate is None:
        raise ValueError("Cannot decode the selected FoundationPose mask")
    mask = candidate > 0
    camera = np.asarray(config["camera_matrix"], dtype=np.float32)
    scale = float(config["model_scale_m"])
    if (rgb.shape[:2] != depth.shape or mask.shape != depth.shape or depth.ndim != 2 or
            camera.shape != (3, 3) or not np.isfinite(camera).all() or
            camera[0, 0] <= 0 or camera[1, 1] <= 0 or not np.isfinite(scale) or scale <= 0 or
            not np.isfinite(float(config["depth_scale_m"])) or float(config["depth_scale_m"]) <= 0):
        raise ValueError("FoundationPose needs valid intrinsics, scales and registered RGB-D/mask grids")
    if np.count_nonzero(mask & (depth > 0)) < 4:
        raise ValueError("Too few valid masked depth pixels for FoundationPose")
    provenance = {"files": {key: {"path": str(Path(config[key]).resolve()), "sha256": digest(config[key])}
                             for key in ("color", "depth", "model")},
                  "mask_source": config.get("mask_source", "supplied_mask"),
                  "mask_sha256": hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
                  "mask_shape": list(mask.shape), "mask_pixels": int(mask.sum()),
                  "camera_matrix": camera.tolist(), "depth_scale_m": float(config["depth_scale_m"]),
                  "model_scale_m": scale, "preprocessing": "RGB, metric depth, binary mask; original pixel grid"}
    return rgb, depth, mask, camera, provenance
