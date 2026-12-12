"""Prepare measured BOP views for NeRF/3DGS and score explicitly held-out renders."""

import json
import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from study_data import (SENSOR_SPLIT_POLICY, image, neural_sensor_options, read_json, validate_neural_sensor_holdout,
                        voxel, write_ply)
from study_progress import checkpoint


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def capture_holdout(captures):
    if len(captures) < 2:
        raise ValueError("Neural export needs at least two capture IDs for disjoint training/evaluation sets")
    evaluation = set(captures[::max(2, len(captures) // 5)])
    if len(evaluation) == len(captures):
        evaluation = {captures[-1]}
    return evaluation


def neural_split(views, options):
    evaluation_sensor, requested_fit = neural_sensor_options(options)
    if evaluation_sensor is None:
        evaluation = capture_holdout(sorted({view.number for view in views}))
        return [(view, "test" if view.number in evaluation else "train") for view in views], None

    fitting = [view for view in views if view.sensor != evaluation_sensor and
               (requested_fit is None or view.sensor in requested_fit)]
    targets = [view for view in views if view.sensor == evaluation_sensor]
    if not fitting or not targets:
        raise ValueError("Need usable views from the evaluation sensor and at least one fitting sensor")
    fit_captures = {view.number for view in fitting}
    target_captures = {view.number for view in targets}
    eligible = target_captures.copy()
    anchor = None
    if options.get("instance") is not None:
        anchor = options.get("sensor", "default"), int(options["image"])
        if not any((view.sensor, view.number) == anchor for view in fitting):
            raise ValueError("The annotation anchor must be an available fitting view")
        eligible.discard(anchor[1])
    if len(fit_captures) == 1:
        eligible -= fit_captures
    evaluation = capture_holdout(sorted(fit_captures | target_captures)) & eligible
    if fit_captures <= evaluation:
        evaluation.discard(min(fit_captures))
    if not evaluation:
        if not eligible:
            raise ValueError("Need a different capture from the evaluation sensor")
        evaluation.add(min(eligible))

    fit_sensors = {view.sensor for view in fitting}
    selected = [(view, "test" if view.sensor == evaluation_sensor else "train") for view in views
                if (view.sensor == evaluation_sensor and view.number in evaluation) or
                   (view.sensor in fit_sensors and view.number not in evaluation)]
    fit_views = [view for view, split in selected if split == "train"]
    actual_fit = sorted({view.sensor for view in fit_views})
    if requested_fit is not None and set(actual_fit) != set(requested_fit):
        raise ValueError("Each requested fitting sensor needs a usable view outside the evaluation captures")
    metadata = {"evaluation_sensor": evaluation_sensor, "fit_sensors": actual_fit,
                "fit_capture_ids": sorted({view.number for view in fit_views}), "heldout_capture_ids": sorted(evaluation),
                "seed_source_views": [view.label for view in fit_views]}
    if anchor is not None:
        metadata["annotation_anchor"] = {"sensor": anchor[0], "capture_id": anchor[1]}
    return selected, metadata


def export_neural(views, options, output):
    selected, sensor_holdout = neural_split(views, options)
    for folder in ("images", "depths", "masks", "gs_images", "sparse/0"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    transforms = {"camera_model": "OPENCV", "depth_unit_scale_factor": .001, "frames": [],
                  "train_filenames": [], "val_filenames": [], "test_filenames": []}
    camera_lines, heldout_cameras, image_lines, heldout_lines, manifest = [], [], [], [], []
    for index, (view, split) in enumerate(selected):
        checkpoint(f"Exporting neural rendering input: {view.label}", index / len(selected))
        filename = f"{index:06}.png"
        rgb = view.rgb.copy()
        rgb[~view.mask] = 0
        depth_mm = np.rint(view.depth * 1000)
        if depth_mm.max() > 65535:
            raise ValueError("Depth exceeds the uint16 millimetre export range")
        for name, value in (("images", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)),
                            ("depths", depth_mm.astype(np.uint16)), ("masks", view.mask.astype(np.uint8) * 255)):
            if not cv2.imwrite(str(output / name / filename), value):
                raise ValueError(f"Could not export {name}/{filename}")
        opengl = view.world_camera @ np.diag([1., -1., -1., 1.])
        height, width = view.depth.shape
        raster_camera = view.K.copy()
        # Original 3DGS maps NDC zero to (size - 1) / 2 at integer pixel centers.
        raster_camera[0, 2], raster_camera[1, 2] = (width - 1) / 2, (height - 1) / 2
        homography = raster_camera @ np.linalg.inv(view.K)
        gs_rgb = cv2.warpPerspective(rgb, homography, (width, height), flags=cv2.INTER_LINEAR)
        if not cv2.imwrite(str(output / "gs_images" / filename), cv2.cvtColor(gs_rgb, cv2.COLOR_RGB2BGR)):
            raise ValueError("Could not save centered COLMAP/3DGS image")
        frame = {"file_path": f"images/{filename}", "depth_file_path": f"depths/{filename}",
                 "mask_path": f"masks/{filename}", "transform_matrix": opengl.tolist(), "w": width, "h": height,
                 "fl_x": float(view.K[0, 0]), "fl_y": float(view.K[1, 1]),
                 "cx": float(view.K[0, 2]) + .5, "cy": float(view.K[1, 2]) + .5,
                 "k1": 0., "k2": 0., "p1": 0., "p2": 0.}
        if view.K[0, 1] != 0:
            raise ValueError("Neural export requires zero-skew rectified input")
        transforms["frames"].append(frame)
        transforms[f"{split}_filenames"].append(frame["file_path"])
        if split == "test":
            transforms["val_filenames"].append(frame["file_path"])
        # COLMAP text uses the image corner as its origin and .5 at the first pixel center.
        (camera_lines if split == "train" else heldout_cameras).append(
            f"{index + 1} PINHOLE {width} {height} {raster_camera[0, 0]} {raster_camera[1, 1]} {width / 2} {height / 2}")
        camera_world = np.linalg.inv(view.world_camera)
        xyzw = Rotation.from_matrix(camera_world[:3, :3]).as_quat()
        qwxyz = [xyzw[3], *xyzw[:3]]
        values = " ".join(map(str, [*qwxyz, *camera_world[:3, 3]]))
        (image_lines if split == "train" else heldout_lines).extend((f"{index + 1} {values} {index + 1} {filename}", ""))
        manifest.append({"file_path": frame["file_path"], "depth_file_path": frame["depth_file_path"],
                         "mask_path": frame["mask_path"], "split": split, "capture_id": view.number,
                         "source": view.label, "sensor": view.sensor,
                         "source_to_colmap_homography": homography.tolist(), "colmap_camera_matrix": raster_camera.tolist(),
                         "colmap_file_path": f"gs_images/{filename}", "colmap_sha256": digest(output / "gs_images" / filename),
                         "sha256": {key: digest(output / frame[key]) for key in ("file_path", "depth_file_path", "mask_path")}})
    clouds, colors = zip(*(view.points(4) for view, split in selected if split == "train"))
    points, color = voxel(np.concatenate(clouds), float(options.get("voxel_m", .002)), np.concatenate(colors))
    write_ply(output / "sparse/0/points3D.ply", points, color, normals=np.zeros_like(points))
    (output / "sparse/0/cameras.txt").write_text("\n".join(camera_lines) + "\n")
    (output / "sparse/0/images.txt").write_text("\n".join(image_lines) + "\n")
    (output / "heldout-images.txt").write_text("\n".join(heldout_lines) + "\n")
    (output / "heldout-cameras.txt").write_text("\n".join(heldout_cameras) + "\n")
    (output / "sparse/0/points3D.txt").write_text("# Initialization is stored in points3D.ply, sampled from measured depth.\n")
    transforms["ply_file_path"] = "sparse/0/points3D.ply"
    transforms["orientation_override"] = "none"
    (output / "transforms.json").write_text(json.dumps(transforms, indent=2) + "\n")
    meta = {"schema_version": 1, "type": "DatasetNeuralExport", "units": "meters", "frames": manifest,
        "split_policy": "capture ID disjoint across all sensors; evaluation views are never training views",
        "pixel_convention": "Nerfstudio and COLMAP camera parameters use .5 at the first pixel center. The original 3DGS raster and source_to_colmap_homography use integer pixel centers.",
        "colmap_raster_pixel_convention": "integer_pixel_centers",
        "coordinate_convention": "metric dataset world; OpenGL cameras for Nerfstudio, OpenCV world-to-camera for COLMAP",
        "training_status": "inputs prepared; no NeRF or Gaussian model has been trained by this export"}
    if sensor_holdout is not None:
        meta.update(split_policy=SENSOR_SPLIT_POLICY, sensor_holdout=sensor_holdout)
        validate_neural_sensor_holdout(output, meta, transforms)
    meta["colmap_policy"] = "gs_images and colmap_camera_matrix use the original 3DGS raster center (size - 1) / 2. COLMAP PINHOLE text uses size / 2 in its own coordinates. sparse/0 and seed points use training views only."
    meta["seed_pointcloud_sha256"] = digest(output / "sparse/0/points3D.ply")
    meta["transforms_sha256"] = digest(output / "transforms.json")
    meta["format_references"] = {
        "gaussian_splatting": {"repository": "https://github.com/graphdeco-inria/gaussian-splatting",
                               "reader_revision": "54c035f7834b564019656c3e3fcc3646292f727d",
                               "rasterizer_revision": "9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0"},
        "nerfstudio": {"repository": "https://github.com/nerfstudio-project/nerfstudio",
                       "reader_revision": "50e0e3c70c775e89333256213363badbf074f29d"}}
    meta["metric_dataparser_settings"] = {"auto_scale_poses": False, "orientation_method": "none",
                                          "center_method": "none", "depth_unit_scale_factor": .001}
    commands = {method: ["ns-train", method, "--data", str(output), "nerfstudio-data",
                         "--auto-scale-poses", "False", "--orientation-method", "none", "--center-method", "none"]
                for method in ("nerfacto", "splatfacto")}
    commands["gaussian_splatting"] = ["python", "train.py", "-s", str(output), "-i", "gs_images",
                                      "-m", str(output / "trained-model"), "--resolution", "1"]
    commands["note"] = "Command arguments for a separately installed model environment; not executed by export. COLMAP contains training views only."
    (output / "training-commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    (output / "neural-manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    metrics = {"status": "prepared", "method": "Nerfstudio and COLMAP/3DGS dataset export",
        "train_views": len(transforms["train_filenames"]), "evaluation_views": len(transforms["test_filenames"]),
        "transforms": "transforms.json", "manifest": "neural-manifest.json", "points": len(points),
        "training_status": meta["training_status"], "split_policy": meta["split_policy"]}
    if sensor_holdout is not None:
        metrics.update({key: sensor_holdout[key] for key in ("evaluation_sensor", "fit_sensors", "fit_capture_ids", "heldout_capture_ids")})
    return metrics, points, np.empty((0, 3))


def ssim(reference, rendered):
    # Standard local SSIM: 11x11 Gaussian window, sigma 1.5, RGB [0,1].
    a = cv2.GaussianBlur(reference, (11, 11), 1.5)
    b = cv2.GaussianBlur(rendered, (11, 11), 1.5)
    aa = cv2.GaussianBlur(reference * reference, (11, 11), 1.5) - a * a
    bb = cv2.GaussianBlur(rendered * rendered, (11, 11), 1.5) - b * b
    ab = cv2.GaussianBlur(reference * rendered, (11, 11), 1.5) - a * b
    return ((2 * a * b + .01 ** 2) * (2 * ab + .03 ** 2) /
            ((a * a + b * b + .01 ** 2) * (aa + bb + .03 ** 2)))


def preview_image(reference, rendered, mask, filename, output, *, labels=None, captions=None, difference_image=None, mask_difference=True):
    folder = output / "previews"
    folder.mkdir(exist_ok=True)
    difference = np.abs(reference - rendered) * 4 if difference_image is None else difference_image.copy()
    if mask_difference: difference[~mask] = 0
    y, x = np.nonzero(mask)
    left, right, top, bottom = int(x.min()), int(x.max()) + 1, int(y.min()), int(y.max()) + 1
    margin = max(8, round(max(right - left, bottom - top) * .08))
    left, right = max(0, left - margin), min(mask.shape[1], right + margin)
    top, bottom = max(0, top - margin), min(mask.shape[0], bottom + margin)
    crop = [left, top, right - left, bottom - top]
    reference, rendered, difference = [value[top:bottom, left:right] for value in (reference, rendered, difference)]
    width = min(320, reference.shape[1])
    height = max(1, round(reference.shape[0] * width / reference.shape[1]))
    tiles = []
    names = labels or ("Reference", "Rendered", "Abs. error x4")
    for index, (label, value) in enumerate(zip(names, (reference, rendered, difference))):
        tile = cv2.resize(np.rint(np.clip(value, 0, 1) * 255).astype(np.uint8), (width, height), interpolation=cv2.INTER_AREA)
        tile = cv2.copyMakeBorder(tile, 44 if captions else 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(tile, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1, cv2.LINE_AA)
        if captions: cv2.putText(tile, captions[index], (8, 34), cv2.FONT_HERSHEY_SIMPLEX, .38, (210, 210, 210), 1, cv2.LINE_AA)
        tiles.append(tile)
    path = folder / filename
    if not cv2.imwrite(str(path), np.concatenate(tiles, axis=1)):
        raise ValueError("Cannot save the render comparison preview")
    return {"file": str(path.resolve()), "crop_px": crop}


def depth_range(reference, mask):
    observed = mask & np.isfinite(reference) & (reference > 0)
    if not observed.any(): raise ValueError("No measured depth in the evaluation mask")
    low, high = np.quantile(reference[observed], [.01, .99])
    center, half = (low + high) / 2, max(float(high - low) * .6, .01)
    low, high = max(0., float(center - half)), float(center + half)
    return low, high


def depth_color(depth, low, high):
    valid = np.isfinite(depth) & (depth > 0)
    values = np.where(valid, depth, low)
    scaled = np.rint(np.clip((values - low) / max(1e-8, high - low), 0, 1) * 255).astype(np.uint8)
    result = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO).astype(float) / 255
    result[~valid] = .08
    return result


def preview_depth(reference, rendered, mask, filename, output):
    observed = mask & np.isfinite(reference) & (reference > 0)
    low, high = depth_range(reference, mask)
    first, second = depth_color(reference, low, high), depth_color(rendered, low, high)
    valid = observed & np.isfinite(rendered) & (rendered > 0)
    error = np.zeros(reference.shape)
    error[valid] = np.abs(rendered[valid] - reference[valid])
    palette = cv2.applyColorMap(np.rint(np.clip(error / .05, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO).astype(float) / 255
    palette[~observed] = 0
    palette[observed & ~valid] = [1, 0, 1]
    second[observed & ~valid] = [1, 0, 1]
    shared = f"{low:.3f} to {high:.3f} m shared"
    result = preview_image(first, second, mask, filename, output,
        labels=("Reference depth", "Rendered depth", "Depth error 0-50 mm"),
        captions=(shared, shared, "Magenta: missing prediction"), difference_image=palette)
    return {"depth_file": result["file"], "depth_range_m": [low, high], "depth_error_limit_m": .05}


def depth_metrics(reference, prediction, mask):
    if (not isinstance(prediction, np.ndarray) or prediction.ndim != 2 or prediction.shape != reference.shape or
        prediction.shape != mask.shape or not (np.issubdtype(prediction.dtype, np.floating) or np.issubdtype(prediction.dtype, np.integer))):
        raise ValueError("Rendered depth must be an HxW metric NumPy array")
    observed = mask & np.isfinite(reference) & (reference > 0)
    selected = observed & np.isfinite(prediction) & (prediction > 0)
    total, count = int(observed.sum()), int(selected.sum())
    result = {"depth_status": "measured" if count else "no_valid_overlap" if total else "no_reference_depth",
        "reference_depth_pixels": total, "depth_pixels": count, "depth_coverage": count / total if total else None,
        "depth_mae_m": None, "depth_rmse_m": None}
    if count:
        difference = prediction[selected].astype(np.float64) - reference[selected]
        result.update(depth_mae_m=float(np.abs(difference).mean()), depth_rmse_m=float(np.sqrt(np.mean(difference ** 2))))
    else:
        result["depth_reason"] = "No valid predicted depth on measured reference pixels" if total else "No measured reference depth inside the evaluation mask"
    return result


def evaluate_render(options, output):
    manifest_path = Path(options["export_manifest"]).resolve(strict=True)
    root = manifest_path.parent
    manifest = read_json(manifest_path)
    if manifest.get("type") != "DatasetNeuralExport":
        raise ValueError("Choose a neural-manifest.json exported by the dataset lab")
    frames = manifest["frames"]
    train = {frame["capture_id"] for frame in frames if frame["split"] == "train"}
    test = {frame["capture_id"] for frame in frames if frame["split"] == "test"}
    if not train or not test or train & test or len({frame["file_path"] for frame in frames}) != len(frames):
        raise ValueError("Neural evaluation needs unique views and capture-disjoint training/evaluation sets")
    renders = Path(options["render_directory"]).resolve(strict=True)
    render_grid = options.get("render_grid", "dataset")
    if render_grid not in ("dataset", "centered_colmap"):
        raise ValueError("Choose dataset or centered_colmap for the render pixel grid")
    if renders == root or any(renders.is_relative_to(root / name) for name in ("images", "gs_images")):
        raise ValueError("Choose a separate render output directory, not the reference images")

    def asset(relative):
        file = (root / relative).resolve(strict=True)
        if not file.is_relative_to(root):
            raise ValueError("Manifest asset escapes its export directory")
        return file

    if "sensor_holdout" in manifest or manifest.get("split_policy") == SENSOR_SPLIT_POLICY:
        transforms = asset("transforms.json")
        if digest(transforms) != manifest["transforms_sha256"]:
            raise ValueError("The held-out camera calibration changed after export")
        validate_neural_sensor_holdout(root, manifest, read_json(transforms))

    rows, previews = [], []
    for frame in manifest["frames"]:
        if frame["split"] != "test":
            continue
        checkpoint(f"Scoring held-out render: {frame['source']}")
        row = {"view": frame["source"], "file": Path(frame["file_path"]).name, "status": "missing", "depth_status": "not_evaluated"}
        try:
            path = renders / row["file"]
            if not path.is_file():
                raise ValueError("Held-out RGB render is missing")
            for key in ("file_path", "depth_file_path", "mask_path"):
                if frame.get("sha256", {}).get(key) != digest(asset(frame[key])):
                    raise ValueError("Exported evaluation input changed; prepare a new neural export")
            reference = image(asset(frame["file_path"]), cv2.IMREAD_COLOR).astype(np.float64) / 255
            rendered = image(path, cv2.IMREAD_COLOR).astype(np.float64) / 255
            mask = image(asset(frame["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0
            if rendered.shape != reference.shape or not mask.any():
                raise ValueError("Render dimensions must match the held-out source grid and nonempty mask")
            evaluation_grid = None
            if render_grid == "centered_colmap":
                evaluation_grid = np.asarray(frame["source_to_colmap_homography"], dtype=float)
                height, width = reference.shape[:2]
                centered_reference = asset(frame["colmap_file_path"])
                if digest(centered_reference) != frame["colmap_sha256"]:
                    raise ValueError("Centered COLMAP reference changed; prepare a new export")
                reference = image(centered_reference, cv2.IMREAD_COLOR).astype(np.float64) / 255
                mask = cv2.warpPerspective(mask.astype(np.uint8), evaluation_grid, (width, height), flags=cv2.INTER_NEAREST) > 0
                if not mask.any(): raise ValueError("No observed mask in centered COLMAP evaluation grid")
            mse = float(np.mean((reference[mask] - rendered[mask]) ** 2))
            interior = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
            score_mask = interior if interior.any() else mask
            score = float(ssim(reference, rendered)[score_mask].mean())
            row.update(status="measured", mse=mse, psnr_db=float(-10 * np.log10(mse)) if mse > 0 else None,
                       exact_rgb_match=mse == 0, ssim=score, ssim_pixels=int(score_mask.sum()),
                       ssim_window_fully_masked=bool(interior.any()), pixels=int(mask.sum()), render_sha256=digest(path), depth_status="not_provided")
            previews.append({"label": frame["source"], **preview_image(reference, rendered, mask, row["file"], output)})
            depth_file = renders / (path.stem + "-depth.npy")
            if depth_file.is_file():
                try:
                    row["depth_sha256"] = digest(depth_file)
                    with depth_file.open("rb") as stream:
                        depth = np.load(stream, allow_pickle=False)
                        if not isinstance(depth, np.ndarray):
                            depth.close()
                            raise ValueError("Rendered depth must be an HxW metric NumPy array")
                    measured = image(asset(frame["depth_file_path"]), cv2.IMREAD_UNCHANGED).astype(np.float64) * .001
                    if evaluation_grid is not None:
                        measured = cv2.warpPerspective(measured, evaluation_grid, (measured.shape[1], measured.shape[0]), flags=cv2.INTER_NEAREST)
                    row.update(depth_metrics(measured, depth, mask))
                    if row["reference_depth_pixels"]:
                        previews[-1].update(preview_depth(measured, depth, mask, path.stem + "-depth-preview.png", output))
                except (OSError, ValueError, KeyError, EOFError) as error:
                    row.update(depth_status="invalid", depth_reason=str(error))
        except (OSError, ValueError, KeyError) as error:
            row.update(status="failed", reason=str(error))
        rows.append(row)
    measured = [row for row in rows if row["status"] == "measured"]
    provided_depth = [row for row in rows if row["depth_status"] not in ("not_provided", "not_evaluated")]
    measured_depth = [row for row in provided_depth if row["depth_status"] == "measured"]
    if not rows:
        raise ValueError("The manifest has no held-out views")
    return {"status": "ready" if len(measured) == len(rows) and len(measured_depth) == len(provided_depth) else "incomplete",
        "method": "held-out neural render evaluation", "total": len(rows), "measured": len(measured),
        "failed": len(rows) - len(measured), "views": rows,
        "depth_provided": len(provided_depth), "depth_measured": len(measured_depth), "depth_unavailable": len(provided_depth) - len(measured_depth),
        "preview_frames": previews,
        "mean_ssim": float(np.mean([row["ssim"] for row in measured])) if measured else None,
        "render_directory": str(renders), "render_grid": render_grid,
        "export_manifest": str(manifest_path), "export_manifest_sha256": digest(manifest_path)}, np.empty((0, 3)), np.empty((0, 3))
