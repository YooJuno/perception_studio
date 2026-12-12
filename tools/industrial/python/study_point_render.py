"""Render held-out RGB-D views from training-only measured points on the CPU."""

from pathlib import Path

import cv2
import numpy as np

from study_data import bounded, read_json, transform, read_seed
from study_neural import digest, evaluate_render
from study_progress import checkpoint


def splat(points, colors, camera_world, K, width, height, radius):
    if width * height > 8_500_000:
        raise ValueError("CPU baseline render is limited to 8.5 million pixels per view")
    camera = transform(points, camera_world)
    front = camera[:, 2] > 0
    camera, selected_colors = camera[front], colors[front]
    projected = camera @ K.T
    pixels = projected[:, :2] / projected[:, 2, None]
    inside = ((pixels[:, 0] >= -radius) & (pixels[:, 1] >= -radius) &
              (pixels[:, 0] < width + radius) & (pixels[:, 1] < height + radius))
    camera, selected_colors, pixels = camera[inside], selected_colors[inside], pixels[inside]
    maximum = 2_500_000 // (radius * 2 + 1) ** 2
    stride = max(1, (len(camera) + maximum - 1) // maximum)
    camera, selected_colors, pixels = camera[::stride], selected_colors[::stride], pixels[::stride]
    nearest = np.rint(pixels).astype(np.int64)
    indices, depths, weights, palette = [], [], [], []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            xy = nearest + [dx, dy]
            valid = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
            distance = np.sum((xy[valid] - pixels[valid]) ** 2, axis=1)
            indices.append(xy[valid, 1] * width + xy[valid, 0])
            depths.append(camera[valid, 2])
            weights.append(np.exp(-distance / (2 * max(.5, radius / 2) ** 2)))
            palette.append(selected_colors[valid])
    indices, depths, weights, palette = [np.concatenate(rows) for rows in (indices, depths, weights, palette)]
    zbuffer = np.full(width * height, np.inf)
    np.minimum.at(zbuffer, indices, depths)
    visible = depths <= zbuffer[indices] + .005
    indices, weights, palette = indices[visible], weights[visible], palette[visible]
    total = np.bincount(indices, weights=weights, minlength=width * height)
    rgb = np.zeros((width * height, 3))
    for channel in range(3):
        rgb[:, channel] = np.bincount(indices, weights=weights * palette[:, channel], minlength=width * height) / np.maximum(total, 1e-12)
    depth = np.where(np.isfinite(zbuffer), zbuffer, 0).astype(np.float32).reshape(height, width)
    return np.rint(np.clip(rgb, 0, 255)).astype(np.uint8).reshape(height, width, 3), depth


def render_baseline(options, output):
    manifest_path = Path(options["export_manifest"]).resolve(strict=True)
    root = manifest_path.parent
    manifest = read_json(manifest_path)
    if manifest.get("type") != "DatasetNeuralExport":
        raise ValueError("Choose an exported neural-manifest.json")
    seed = root / "sparse/0/points3D.ply"
    if manifest.get("seed_pointcloud_sha256") != digest(seed):
        raise ValueError("Export seed provenance is missing or changed; prepare a fresh neural export")
    points, colors = read_seed(seed)
    transforms = {frame["file_path"]: frame for frame in read_json(root / "transforms.json")["frames"]}
    convention = options.get("render_grid", "dataset")
    radius = int(bounded(options, "splat_radius_px", 2, 1, 5))
    for frame in manifest["frames"]:
        if frame["split"] != "test": continue
        checkpoint(f"Rendering held-out depth baseline: {frame['source']}")
        camera = transforms[frame["file_path"]]
        world_camera = np.asarray(camera["transform_matrix"]) @ np.diag([1, -1, -1, 1])
        K = np.asarray(frame["colmap_camera_matrix"]) if convention == "centered_colmap" else np.array([
            [camera["fl_x"], 0, camera["cx"] - .5], [0, camera["fl_y"], camera["cy"] - .5], [0, 0, 1.]])
        rgb, depth = splat(points, colors, np.linalg.inv(world_camera), K, camera["w"], camera["h"], radius)
        filename = Path(frame["file_path"]).name
        if not cv2.imwrite(str(output / filename), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise ValueError("Cannot write the baseline render")
        np.save(output / (Path(filename).stem + "-depth.npy"), depth)
    evaluation, *_ = evaluate_render({"export_manifest": str(manifest_path), "render_directory": str(output),
                                      "render_grid": convention}, output)
    return {"status": evaluation["status"], "method": "CPU measured-depth point-splat rendering baseline",
        "model_type": "classical geometry baseline; no learned NeRF or 3D Gaussian model",
        "seed_pointcloud_sha256": digest(seed), "seed_points": len(points), "splat_radius_px": radius,
        "max_splat_contributions_per_view": 2_500_000,
        "evaluation": evaluation}, points, np.empty((0, 3))
