"""Metric rays and training-only bounds for small CPU neural rendering studies."""

from pathlib import Path

import cv2
import numpy as np

from foundationpose_inputs import digest
from study_data import image, read_json, read_seed, rigid, validate_neural_sensor_holdout


def evaluation_region(mask):
    y, x = np.nonzero(mask)
    if not len(x): raise ValueError("The evaluation region is empty")
    margin = max(8, round(max(np.ptp(x) + 1, np.ptp(y) + 1) * .08))
    left, right = max(0, int(x.min()) - margin), min(mask.shape[1], int(x.max()) + 1 + margin)
    top, bottom = max(0, int(y.min()) - margin), min(mask.shape[0], int(y.max()) + 1 + margin)
    if (right - left) * (bottom - top) > 300_000:
        raise ValueError("Select one part for CPU NeRF: at most 300,000 evaluation rays per view")
    return left, top, right, bottom


def open_export(path):
    path = Path(path).resolve(strict=True)
    root, manifest = path.parent, read_json(path)
    if manifest.get("type") != "DatasetNeuralExport" or manifest.get("units") != "meters":
        raise ValueError("Choose a metric neural-manifest.json from Dataset lab")
    for file, key in (("transforms.json", "transforms_sha256"), ("sparse/0/points3D.ply", "seed_pointcloud_sha256")):
        if not manifest.get(key) or digest(root / file) != manifest[key]:
            raise ValueError("Prepare a fresh neural export with unchanged camera and training-point provenance")
    frames = manifest["frames"]
    if not 2 <= len(frames) <= 16 or len({row["file_path"] for row in frames}) != len(frames):
        raise ValueError("CPU NeRF supports two to sixteen unique exported views")
    captures = [{row["capture_id"] for row in frames if row["split"] == split} for split in ("train", "test")]
    if not all(captures) or captures[0] & captures[1] or any(row["split"] not in ("train", "test") for row in frames):
        raise ValueError("NeRF needs capture-disjoint training and held-out views")
    transforms = read_json(root / "transforms.json")
    validate_neural_sensor_holdout(root, manifest, transforms)
    cameras = {row["file_path"]: row for row in transforms["frames"]}
    for row in frames:
        for key in ("file_path", "depth_file_path", "mask_path"):
            source = (root / row[key]).resolve(strict=True)
            if not source.is_relative_to(root) or digest(source) != row["sha256"][key]:
                raise ValueError("NeRF export input changed: " + row["source"])
        camera = cameras[row["file_path"]]
        world_camera = rigid(np.asarray(camera["transform_matrix"], float) @ np.diag([1, -1, -1, 1]))
        K = np.array([[camera["fl_x"], 0, camera["cx"] - .5],
                      [0, camera["fl_y"], camera["cy"] - .5], [0, 0, 1.]])
        mask = image(root / row["mask_path"], cv2.IMREAD_GRAYSCALE) > 0
        if mask.shape != (camera["h"], camera["w"]) or mask.size > 8_500_000 or not mask.any():
            raise ValueError("NeRF needs bounded masks on the original calibrated image grid")
        if row["split"] == "test": row["render_roi"] = evaluation_region(mask)
        row.update(world_camera=world_camera, K=K, mask=mask, width=camera["w"], height=camera["h"])
    points, _ = read_seed(root / "sparse/0/points3D.ply")
    lower, upper = points.min(axis=0), points.max(axis=0)
    padding = np.maximum((upper - lower) * .15, .02)
    lower, upper = lower - padding, upper + padding
    center, scale = (lower + upper) / 2, float(np.max(upper - lower) / 2)
    bounds = {"center_m": center.tolist(), "scale_m": scale,
              "lower": ((lower - center) / scale).tolist(), "upper": ((upper - center) / scale).tolist(),
              "policy": "training-only measured depth points; 15 percent or 20 mm padding; no held-out depth fitting"}
    return root, manifest, bounds


def rays(frame, pixels, bounds):
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    camera = frame["world_camera"]
    directions = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(frame["K"]).T @ camera[:3, :3].T
    origin = (camera[:3, 3] - bounds["center_m"]) / bounds["scale_m"]
    near, far = np.full(len(pixels), -np.inf), np.full(len(pixels), np.inf)
    for axis in range(3):
        parallel = np.abs(directions[:, axis]) < 1e-12
        low = np.divide(bounds["lower"][axis] - origin[axis], directions[:, axis], out=np.zeros(len(pixels)), where=~parallel)
        high = np.divide(bounds["upper"][axis] - origin[axis], directions[:, axis], out=np.zeros(len(pixels)), where=~parallel)
        outside = parallel & ((origin[axis] < bounds["lower"][axis]) | (origin[axis] > bounds["upper"][axis]))
        axis_near, axis_far = np.minimum(low, high), np.maximum(low, high)
        axis_near[parallel], axis_far[parallel] = -np.inf, np.inf
        axis_near[outside], axis_far[outside] = np.inf, -np.inf
        near, far = np.maximum(near, axis_near), np.minimum(far, axis_far)
    near = np.maximum(near, 1e-4)
    hit = np.isfinite(near) & np.isfinite(far) & (far > near + 1e-5)
    selected = directions[hit]
    view_directions = selected / np.linalg.norm(selected, axis=1, keepdims=True)
    batch = np.column_stack((np.broadcast_to(origin, (hit.sum(), 3)), selected, near[hit], far[hit], view_directions))
    return batch.astype(np.float32), hit


def visible_training_rays(batch, hit, foreground, depth_m, scale_m, margin_m=.003):
    """Carve only observed free space before an occluder on background rays."""
    batch, hit = batch.copy(), hit.copy()
    ids = np.flatnonzero(hit)
    background = ~foreground[ids] & (depth_m[ids] > 0)
    previous = batch[:, 7].copy()
    batch[background, 7] = np.minimum(batch[background, 7], (depth_m[ids[background]] - margin_m) / scale_m)
    keep = batch[:, 7] > batch[:, 6] + 1e-5
    hit[ids[~keep]] = False
    return batch[keep], hit, int(np.sum(batch[:, 7] < previous)), int((~keep).sum())
