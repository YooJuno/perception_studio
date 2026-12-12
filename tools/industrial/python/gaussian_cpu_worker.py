"""Fit or render a small anisotropic Gaussian scene on CPU."""

import argparse
import json
import math
from pathlib import Path
import shutil
import time
import zipfile

import cv2
import numpy as np
import torch

from runtime_environment import watch_parent
from study_data import bounded, image, read_json, read_seed
from study_nerf_data import open_export
from foundationpose_inputs import digest
from study_progress import checkpoint, configure


MIN_CAMERA_DEPTH_M = .01
FILTER_VARIANCE_PX = .35
MIN_RENDER_OPACITY = .5
MAX_GAUSSIAN_PIXEL_PAIRS = 200_000_000
RENDER_CHUNK = 512
WEIGHTS_FILE = "gaussian-weights.npz"


def project_gaussians(centers, scales, camera, K):
    """Project diagonal metric world covariance using the pinhole Jacobian."""
    rotation, translation = camera[:3, :3], camera[:3, 3]
    points = (centers - translation) @ rotation
    z = points[:, 2]
    image_indices = torch.where(z > MIN_CAMERA_DEPTH_M)[0]
    indices = image_indices[torch.argsort(z[image_indices], stable=True)]
    x, y, z = points[indices].unbind(dim=1)
    fx, fy = K[0, 0], K[1, 1]
    image_centers = torch.stack((fx * (x / z) + K[0, 2], fy * (y / z) + K[1, 2]), dim=1)
    zeros = torch.zeros_like(z)
    jacobian = torch.stack((fx / z, zeros, -fx * x / z.square(),
                            zeros, fy / z, -fy * y / z.square()), dim=1).reshape(-1, 2, 3)
    projected_axes = (jacobian @ rotation.T) * scales[indices, None, :]
    covariance = projected_axes @ projected_axes.transpose(1, 2)
    covariance = covariance + torch.eye(2, dtype=centers.dtype) * FILTER_VARIANCE_PX
    if not torch.isfinite(image_centers).all() or not torch.isfinite(covariance).all():
        raise ValueError("Gaussian projection exceeds the renderer's numeric range")
    return image_centers, covariance, z, indices


def render_pixels(pixels, projection, opacity, rgb):
    """Return front-to-back RGB, conditional camera-z and accumulated opacity."""
    means, covariance, z, indices = projection
    if not len(indices):
        empty = means.sum() * 0 + pixels[:, 0] * 0
        return empty[:, None].expand(-1, 3), empty, empty
    aa, bb, cc = covariance[:, 0, 0], covariance[:, 0, 1], covariance[:, 1, 1]
    determinant = aa * cc - bb.square()
    if not torch.isfinite(determinant).all() or (determinant <= 0).any():
        raise ValueError("Gaussian projection produced a degenerate image covariance")
    inverse_det = determinant.clamp_min(1e-12).reciprocal()
    delta = pixels[:, None, :] - means[None, :, :]
    dx, dy = delta.unbind(dim=2)
    radius_squared = (cc * dx.square() - 2 * bb * dx * dy + aa * dy.square()) * inverse_det
    alpha = (opacity[indices] * torch.exp(-.5 * radius_squared.clamp_min(0))).clamp_max(.99)
    transmission = torch.cumprod(1 - alpha, dim=1)
    weights = alpha * torch.cat((torch.ones_like(alpha[:, :1]), transmission[:, :-1]), dim=1)
    coverage = weights.sum(dim=1)
    color = weights @ rgb[indices]
    depth = torch.where(coverage >= MIN_RENDER_OPACITY, (weights @ z) / coverage.clamp_min(1e-8), 0.)
    return color, depth, coverage


def integer_option(request, name, default, minimum, maximum):
    value = bounded(request, name, default, minimum, maximum)
    if not value.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(value)


def sampled_pixels(frame, random, count, *, foreground_only=False):
    foreground, background = frame["foreground"], frame["background"]
    n_background = count // 4 if len(background) and not foreground_only else 0
    indices = random.choice(foreground, count - n_background)
    if n_background:
        indices = np.concatenate((indices, random.choice(background, n_background)))
    y, x = np.divmod(indices, frame["width"])
    pixels = torch.from_numpy(np.column_stack((x, y)).astype(np.float32))
    target = torch.from_numpy(frame["target"][y, x].astype(np.float32) / 255.)
    target[count - n_background:] = 0.
    return pixels, target


def fitting_view(root, frame):
    rgb = image(root / frame["file_path"], cv2.IMREAD_COLOR)
    if rgb.shape != (frame["height"], frame["width"], 3):
        raise ValueError("Training RGB and mask grids differ: " + frame["source"])
    result = dict(frame, target=cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
    mask = frame["mask"]
    result["foreground"] = np.flatnonzero(mask)
    left, top, width, height = cv2.boundingRect(mask.astype(np.uint8))
    right, bottom = min(mask.shape[1], left + width + 16), min(mask.shape[0], top + height + 16)
    left, top = max(0, left - 16), max(0, top - 16)
    y, x = np.nonzero(~mask[top:bottom, left:right])
    result["background"] = (y + top) * frame["width"] + x + left
    return result


def save_view(frame, state, output):
    centers, scales, opacities, colors = state
    projection = project_gaussians(centers, scales, frame["world_camera"], frame["K"])
    left, top, right, bottom = frame["render_roi"]
    width, height = right - left, bottom - top
    pixels = width * height
    roi_color = np.zeros((pixels, 3), dtype=np.uint8)
    roi_depth = np.zeros(pixels, dtype=np.float32)
    roi_opacity = np.zeros(pixels, dtype=np.float32)
    started = time.perf_counter()
    for offset in range(0, pixels, RENDER_CHUNK):
        checkpoint()
        end = min(offset + RENDER_CHUNK, pixels)
        y, x = np.divmod(np.arange(offset, end), width)
        sample = torch.from_numpy(np.column_stack((x + left, y + top)).astype(np.float32))
        rgb, depth, opacity = render_pixels(sample, projection, opacities, colors)
        if not all(torch.isfinite(data).all() for data in (rgb, depth, opacity)):
            raise ValueError("Gaussian rendering produced non-finite output: " + frame["source"])
        roi_color[offset:end] = np.rint(rgb.numpy().clip(0., 1.) * 255).astype(np.uint8)
        roi_depth[offset:end] = depth.numpy()
        roi_opacity[offset:end] = opacity.numpy()
    shape = (frame["height"], frame["width"])
    image_roi = np.s_[top:bottom, left:right]
    rgb_image = np.zeros((*shape, 3), dtype=np.uint8)
    depth_image = np.zeros(shape, dtype=np.float32)
    opacity_image = np.zeros(shape, dtype=np.uint8)
    rgb_image[image_roi] = roi_color.reshape(height, width, 3)[:, :, ::-1]
    depth_image[image_roi] = roi_depth.reshape(height, width)
    opacity_image[image_roi] = np.rint(roi_opacity.reshape(height, width).clip(0., 1.) * 255).astype(np.uint8)
    name = Path(frame["file_path"]).name
    stem = Path(name).stem
    if not cv2.imwrite(str(output / name), rgb_image) or not cv2.imwrite(str(output / f"{stem}-opacity.png"), opacity_image):
        raise ValueError("Cannot write held-out Gaussian image")
    np.save(output / f"{stem}-depth.npy", depth_image, allow_pickle=False)
    target = frame["mask"][image_roi]
    predicted = roi_opacity.reshape(height, width) >= MIN_RENDER_OPACITY
    return {"source": frame["source"], "capture_id": frame["capture_id"], "roi": list(frame["render_roi"]),
            "render_ms": (time.perf_counter() - started) * 1000,
            "roi_opacity_mask_iou": float(np.count_nonzero(target & predicted) / np.count_nonzero(target | predicted))}


def open_scene(request):
    torch.set_num_threads(2)
    manifest_path = Path(request["export_manifest"]).resolve(strict=True)
    manifest_hash = digest(manifest_path)
    if request.get("export_manifest_sha256", manifest_hash) != manifest_hash:
        raise ValueError("Choose the original Gaussian input export with the matching manifest hash")
    root, manifest, _ = open_export(manifest_path)
    if digest(manifest_path) != manifest_hash:
        raise ValueError("The neural export changed while loading the Gaussian experiment")
    frames = manifest["frames"]
    fitting = [frame for frame in frames if frame["split"] == "train"]
    targets = [frame for frame in frames if frame["split"] == "test"]
    if sum(frame["mask"].size for frame in frames) > 48_000_000:
        raise ValueError("Choose fewer views for CPU Gaussian Splatting")
    if len({Path(frame["file_path"]).name for frame in frames}) != len(frames):
        raise ValueError("The neural export contains duplicate image filenames")
    for frame in frames:
        if not np.isfinite(frame["K"]).all() or min(frame["K"][0, 0], frame["K"][1, 1]) <= 0:
            raise ValueError("Invalid exported pinhole camera")
        frame["K"] = torch.tensor(frame["K"], dtype=torch.float32)
        frame["world_camera"] = torch.tensor(frame["world_camera"], dtype=torch.float32)
        if (not torch.isfinite(frame["K"]).all() or not torch.isfinite(frame["world_camera"]).all() or
                min(frame["K"][0, 0], frame["K"][1, 1]) <= 0):
            raise ValueError("Exported camera is outside the CPU Gaussian numeric range")
    test_pixels = sum((right - left) * (bottom - top) for left, top, right, bottom in (frame["render_roi"] for frame in targets))
    return root, manifest, manifest_hash, fitting, targets, test_pixels


def capture_provenance(manifest, manifest_hash, fitting, targets):
    return {
        "export_manifest_sha256": manifest_hash, "checkpoint_transforms_sha256": manifest["transforms_sha256"],
        "seed_pointcloud_sha256": manifest["seed_pointcloud_sha256"],
        "fit_capture_ids": sorted({frame["capture_id"] for frame in fitting}),
        "heldout_capture_ids": sorted({frame["capture_id"] for frame in targets}),
        "training_inputs": [{key: frame[key] for key in ("source", "capture_id", "sha256")} for frame in fitting],
    }


def render_targets(targets, learned, output, start=.65):
    rendered = []
    with torch.no_grad():
        for index, frame in enumerate(targets):
            checkpoint("Rendering held-out Gaussians: " + frame["source"], start + (.99 - start) * index / len(targets))
            rendered.append(save_view(frame, learned, output))
    return rendered


def artifact_metadata(weights_path, count):
    return {
        "checkpoint_file": weights_path.name, "checkpoint_sha256": digest(weights_path), "actual_gaussians": count,
        "depth_policy": "Conditional camera-z at accumulated opacity >= 0.5.",
        "scope": "Fixed training-depth seeds, learned bounded centers, per-axis scales, opacity and RGB, no densification.",
        "runtime": {"torch": torch.__version__, "device": "cpu"},
    }


def train_gaussians(request, output):
    steps = integer_option(request, "training_steps", 200, 1, 1000)
    count = integer_option(request, "gaussians", 192, 16, 512)
    batch = integer_option(request, "train_batch_rays", 256, 16, 512)
    seed = integer_option(request, "seed", 2026, 0, 2**32 - 1)
    rate = bounded(request, "learning_rate", .015, .0001, .1)
    root, manifest, manifest_hash, fitting, targets, test_pixels = open_scene(request)
    xyz, rgb = read_seed(root / "sparse/0/points3D.ply")
    if len(xyz) < 16:
        raise ValueError("Need at least 16 measured training depth seeds")
    count_actual = min(count, len(xyz))
    if (steps * batch + test_pixels) * count_actual > MAX_GAUSSIAN_PIXEL_PAIRS:
        raise ValueError("Gaussian experiment exceeds the CPU work budget. Select fewer views, steps or Gaussians.")
    random = np.random.default_rng(seed)
    chosen = random.choice(len(xyz), count_actual, replace=False)
    initial_centers = torch.tensor(xyz[chosen], dtype=torch.float32)
    rgb_logit = torch.nn.Parameter(torch.logit(torch.tensor(rgb[chosen] / 255., dtype=torch.float32).clamp(.02, .98)))
    neighbor_distances = torch.cdist(initial_centers, initial_centers, compute_mode="donot_use_mm_for_euclid_dist")
    neighbor_distances.fill_diagonal_(float("inf"))
    initial_scales = (neighbor_distances.min(dim=1).values * .8).clamp(.001, .035)[:, None].expand(-1, 3)
    offset_limit = (initial_scales * 1.5).clamp(.002, .03)
    offsets = torch.nn.Parameter(torch.zeros_like(initial_centers))
    log_scale = torch.nn.Parameter(torch.zeros_like(initial_scales))
    opacity_logit = torch.nn.Parameter(torch.full((count_actual,), math.log(.6 / .4)))
    optimizer = torch.optim.Adam((offsets, log_scale, opacity_logit, rgb_logit), lr=rate)

    def state():
        return (initial_centers + offset_limit * offsets.tanh(),
                initial_scales * (math.log(3.) * log_scale.tanh()).exp(), opacity_logit.sigmoid(), rgb_logit.sigmoid())

    def view_loss(frame, pixels, target):
        centers, scales, opacity, color = state()
        projection = project_gaussians(centers, scales, frame["world_camera"], frame["K"])
        predicted, _, _ = render_pixels(pixels, projection, opacity, color)
        return (predicted - target).square().mean()

    train = [fitting_view(root, frame) for frame in fitting]
    probe_random = np.random.default_rng(seed)
    probes = [sampled_pixels(frame, probe_random, 256, foreground_only=True) for frame in train]

    def fixed_training_loss():
        with torch.no_grad():
            return float(torch.stack([view_loss(frame, *probe) for frame, probe in zip(train, probes)]).mean())

    before = fixed_training_loss()
    started = time.perf_counter()
    history = []
    updates_by_view = [0] * len(train)
    for step in range(steps):
        if step % 10 == 0:
            checkpoint(f"Optimizing CPU Gaussian splats: {step + 1}/{steps}", .05 + .60 * step / steps)
        view_index = step % len(train)
        frame = train[view_index]
        pixels, target = sampled_pixels(frame, random, batch)
        optimizer.zero_grad(set_to_none=True)
        rgb_loss = view_loss(frame, pixels, target)
        loss = rgb_loss + .0001 * (offsets.tanh().square().mean() + log_scale.tanh().square().mean())
        if not torch.isfinite(loss):
            raise ValueError("Gaussian training produced a non-finite loss")
        loss.backward()
        optimizer.step()
        updates_by_view[view_index] += 1
        if step % 10 == 0 or step == steps - 1:
            history.append({"step": step + 1, "rgb_mse": float(rgb_loss.detach())})
    training_ms = (time.perf_counter() - started) * 1000
    after = fixed_training_loss()

    with torch.no_grad():
        learned = state()
        if not all(torch.isfinite(value).all() for value in learned):
            raise ValueError("Gaussian training produced non-finite weights")
        weights_path = output / WEIGHTS_FILE
        np.savez_compressed(weights_path, schema_version=1, initial_centers_m=initial_centers.numpy(),
                            centers_m=learned[0].numpy(), scales_m=learned[1].numpy(),
                            opacity=learned[2].numpy(), rgb=learned[3].numpy())
    rendered = render_targets(targets, learned, output)
    return {
        "status": "trained", "method": "Studio CPU Gaussian splatting baseline",
        "optimizer_updates": steps, "training_ms": training_ms, "training_loss": history,
        "fixed_foreground_train_probe": {"rays": len(probes) * 256, "before_mse": before, "after_mse": after,
                                         "policy": "Same training foreground pixels before and after fitting."},
        "settings": {"training_steps": steps, "gaussians": count, "train_batch_rays": batch, "seed": seed,
                     "learning_rate": rate, "depth_loss_weight": 0., "scale_multiplier_limit": 3.,
                     "filter_variance_px": FILTER_VARIANCE_PX, "minimum_render_opacity": MIN_RENDER_OPACITY,
                     "center_offset_limit_m": .03, "color_model": "learned view-independent RGB",
                     "rgb_fit_updates_by_view": [{"source": frame["source"], "capture_id": frame["capture_id"], "updates": updates}
                                                 for frame, updates in zip(train, updates_by_view)]},
        **capture_provenance(manifest, manifest_hash, fitting, targets),
        **artifact_metadata(weights_path, count_actual),
        "rendered_views": rendered,
    }


def load_saved_gaussians(path, count):
    with zipfile.ZipFile(path) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > 2_000_000:
            raise ValueError("Saved Gaussian array data exceeds the small model limit")
    with np.load(path, allow_pickle=False) as model:
        if model["schema_version"].shape != () or model["schema_version"].dtype.kind not in "iu" or model["schema_version"] != 1:
            raise ValueError("Unsupported saved Gaussian weights schema")
        names = ("centers_m", "scales_m", "opacity", "rgb", "initial_centers_m")
        dimensions = ((count, 3), (count, 3), (count,), (count, 3), (count, 3))
        arrays = [model[name] for name in names]
        for array, dimension in zip(arrays, dimensions):
            if array.shape != dimension or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError("Saved Gaussian weights have invalid dimensions or values")
    centers, scales, opacity, colors, initial = arrays
    if (np.any(scales <= 0) or np.any(scales > .106) or np.any(np.abs(centers - initial) > .031) or
            np.any(opacity < 0) or np.any(opacity > 1) or np.any(colors < 0) or np.any(colors > 1)):
        raise ValueError("Saved Gaussian weight values are outside their trained bounds")
    return tuple(torch.from_numpy(array) for array in (centers, scales, opacity, colors))


def rerender_gaussians(request, output):
    count = integer_option(request, "actual_gaussians", 0, 16, 512)
    settings = request["source_settings"]
    if (settings.get("filter_variance_px") != FILTER_VARIANCE_PX or
            settings.get("minimum_render_opacity") != MIN_RENDER_OPACITY):
        raise ValueError("Saved Gaussian raster settings are incompatible with this renderer")
    _, manifest, manifest_hash, fitting, targets, test_pixels = open_scene(request)
    provenance = capture_provenance(manifest, manifest_hash, fitting, targets)
    if any(request.get(key) != value for key, value in provenance.items()):
        raise ValueError("Saved Gaussian cameras or training captures differ from the selected export")
    if test_pixels * count > MAX_GAUSSIAN_PIXEL_PAIRS:
        raise ValueError("Saved Gaussian experiment exceeds the CPU render budget")
    checkpoint("Verifying saved Gaussian weights", .05)
    source = Path(request["render_checkpoint"]).resolve(strict=True)
    expected = request["checkpoint_sha256"]
    if source.stat().st_size > 2_000_000 or digest(source) != expected:
        raise ValueError("The saved Gaussian weights changed after training")
    destination = output / WEIGHTS_FILE
    if destination.exists():
        raise ValueError("Choose a new Gaussian output folder")
    shutil.copyfile(source, destination)
    if digest(destination) != expected:
        raise ValueError("The saved Gaussian weights changed while copying")
    learned = load_saved_gaussians(destination, count)
    rendered = render_targets(targets, learned, output, start=.10)
    return {
        "status": "rendered_saved_model", "method": "Studio CPU Gaussian saved model rendering",
        "optimizer_updates": 0, "training_ms": 0., "training_loss": [], "settings": settings,
        **provenance, **artifact_metadata(destination, count), "rendered_views": rendered,
    }


def main():
    watch_parent()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    configure(args.output)
    try:
        request = read_json(args.request)
        operation = rerender_gaussians if request.get("render_checkpoint") else train_gaussians
        result = operation(request, args.output)
    except Exception as error:
        result = {"error": str(error)}
    finally:
        configure(None)
    temporary = args.output / "gaussian-result.pending"
    temporary.write_text(json.dumps(result, allow_nan=False) + "\n")
    temporary.replace(args.output / "gaussian-result.json")
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
