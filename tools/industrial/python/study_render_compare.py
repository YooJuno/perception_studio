"""Pair saved renders on identical references and common measured-depth pixels."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from study_data import read_json, image, rigid, validate_neural_sensor_holdout
from study_neural import digest, evaluate_render, preview_image, depth_range, depth_color
from study_progress import checkpoint


def recorded_export_hash(study, evaluation):
    return evaluation.get("export_manifest_sha256", study["metrics"].get("export_manifest_sha256"))


def saved_run(path):
    path = Path(path).resolve(strict=True)
    report = read_json(path)
    study = report["dataset_study"]
    if report.get("units") != "meters" or not study.get("dataset_only"):
        raise ValueError("Choose a saved dataset-only render report")
    if study.get("result_bundle"):
        previous, current = study["output"], str(path.parent)
        def relocate(value):
            if isinstance(value, dict): return {key: relocate(item) for key, item in value.items()}
            if isinstance(value, list): return [relocate(item) for item in value]
            if isinstance(value, str) and (value == previous or value.startswith(previous + "/") or value.startswith(previous + "\\")):
                return current + value[len(previous):]
            return value
        study = relocate(study)
    metrics = study["metrics"]
    evaluation = metrics.get("evaluation", metrics)
    if not all(key in evaluation for key in ("render_directory", "export_manifest", "render_grid", "views")):
        raise ValueError("Choose a saved RGB/depth render evaluation, baseline or NeRF report")
    manifest = Path(evaluation["export_manifest"]).resolve()
    expected = recorded_export_hash(study, evaluation)
    try:
        manifest_hash = digest(manifest)
    except FileNotFoundError:
        if not expected:
            raise ValueError("The missing reference export has no recorded manifest hash")
        manifest, manifest_hash = None, expected
    else:
        if expected and manifest_hash != expected:
            raise ValueError("The reference export changed after this run")
    folder = Path(evaluation["render_directory"]).resolve(strict=True)
    verified_depth, verified_rgb = True, True
    for row in evaluation["views"]:
        rgb = (folder / row["file"]).resolve()
        if not rgb.is_relative_to(folder): raise ValueError("Saved render escapes its result folder")
        if row.get("render_sha256") and digest(rgb) != row["render_sha256"]:
            raise ValueError("A saved RGB render changed after evaluation")
        if not row.get("render_sha256"):
            if row.get("status") == "measured": raise ValueError("The saved RGB evaluation has no provenance hash")
            if rgb.is_file(): verified_rgb = False
        depth = folder / (rgb.stem + "-depth.npy")
        if row.get("depth_sha256"):
            if digest(depth) != row["depth_sha256"]: raise ValueError("A saved depth render changed after evaluation")
        elif depth.is_file(): verified_depth = False
    return path, study, evaluation, manifest, manifest_hash, folder, verified_depth, verified_rgb


def fit_provenance(manifest):
    fitting = [frame for frame in manifest["frames"] if frame["split"] == "train"]
    info = {"sensors": sorted({frame["sensor"] for frame in fitting if "sensor" in frame}),
            "capture_ids": sorted({frame["capture_id"] for frame in fitting}), "views": len(fitting)}
    if manifest.get("seed_pointcloud_sha256"):
        info["seed_pointcloud_sha256"] = manifest["seed_pointcloud_sha256"]
    return info


def heldout_reference_digest(grid, views):
    signature = json.dumps({"grid": grid, "views": views}, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(signature).hexdigest()


def verified_heldout_reference(path, manifest, evaluation, *, depth_only=False):
    root = path.parent

    def asset(name, expected):
        file = (root / name).resolve(strict=True)
        if not file.is_relative_to(root) or not expected or digest(file) != expected:
            raise ValueError(f"Held-out reference file escapes the export or changed: {name}")
        return file

    transforms = read_json(asset("transforms.json", manifest["transforms_sha256"]))
    if (manifest.get("type") != "DatasetNeuralExport" or manifest.get("units") != "meters" or
            transforms.get("camera_model") != "OPENCV" or transforms.get("depth_unit_scale_factor") != .001 or
            transforms.get("orientation_override") != "none"):
        raise ValueError("Cross-export comparison requires metric dataset cameras and millimetre depth")
    frames = manifest["frames"]
    fitting = [frame for frame in frames if frame["split"] == "train"]
    heldout = [frame for frame in frames if frame["split"] == "test"]
    names = {frame["file_path"] for frame in frames}
    ids = [{frame["capture_id"] for frame in group} for group in (fitting, heldout)]
    cameras = {camera["file_path"]: camera for camera in transforms["frames"]}
    if (not all(ids) or ids[0] & ids[1] or len(fitting) + len(heldout) != len(frames) or
            len(names) != len(frames) or len(cameras) != len(transforms["frames"]) or set(cameras) != names or
            any(type(frame["capture_id"]) is not int for frame in frames)):
        raise ValueError("Cross-export comparison requires unique calibrated views and capture-disjoint splits")
    for key, group in (("train_filenames", fitting), ("val_filenames", heldout), ("test_filenames", heldout)):
        paths = transforms[key]
        if len(paths) != len(group) or set(paths) != {frame["file_path"] for frame in group}:
            raise ValueError("Held-out camera lists and the export split disagree")
    validate_neural_sensor_holdout(root, manifest, transforms)

    if depth_only:
        expected = {frame["source"]: (frame["sensor"], frame["capture_id"]) for frame in heldout}
        saved = {row["view"]: (row["sensor"], row["capture_id"]) for row in evaluation["views"]}
    else:
        expected = {frame["source"]: Path(frame["file_path"]).name for frame in heldout}
        saved = {row["view"]: row["file"] for row in evaluation["views"]}
    if (len(expected) != len(heldout) or len({row["file"] for row in evaluation["views"]}) != len(evaluation["views"]) or
            len(saved) != len(evaluation["views"]) or saved != expected):
        raise ValueError("Saved render rows do not match their complete held-out view list")
    assets = [("depth_file_path", "depth", cv2.IMREAD_UNCHANGED), ("mask_path", "mask", cv2.IMREAD_GRAYSCALE)]
    if not depth_only:
        assets.append(("file_path", "rgb", cv2.IMREAD_COLOR))
    references = []
    for frame in sorted(heldout, key=lambda row: row["source"]):
        checkpoint("Checking held-out reference: " + frame["source"])
        camera = cameras[frame["file_path"]]
        if any(camera[key] != frame[key] for key in ("depth_file_path", "mask_path")):
            raise ValueError("Held-out camera and reference assets disagree: " + frame["source"])
        intrinsics = [float(camera[key]) for key in ("fl_x", "fl_y", "cx", "cy")]
        distortion = [float(camera.get(key, 0.)) for key in ("k1", "k2", "k3", "k4", "p1", "p2")]
        size = [camera["h"], camera["w"]]
        if (not np.isfinite(intrinsics + distortion).all() or min(intrinsics[:2]) <= 0 or
                any(type(dimension) is not int or not 0 < dimension <= 8192 for dimension in size)):
            raise ValueError("Invalid held-out camera pixel grid: " + frame["source"])
        reference = {"view": frame["source"], "sensor": frame["sensor"], "capture_id": frame["capture_id"],
                     "size": size, "intrinsics": intrinsics, "distortion": distortion,
                     "pose": rigid(camera["transform_matrix"]).tolist()}
        for key, label, flags in assets:
            sha = frame["sha256"][key]
            pixels = image(asset(frame[key], sha), flags)
            if (list(pixels.shape[:2]) != size or
                    (label == "depth" and (pixels.ndim != 2 or pixels.dtype != np.uint16))):
                raise ValueError("Held-out assets do not match their camera pixel grid: " + frame["source"])
            reference[f"{label}_sha256"] = sha
        if not depth_only and evaluation["render_grid"] == "centered_colmap":
            centered = image(asset(frame["colmap_file_path"], frame["colmap_sha256"]), cv2.IMREAD_COLOR)
            if list(centered.shape[:2]) != size:
                raise ValueError("Centered reference does not match its camera pixel grid: " + frame["source"])
            for key in ("source_to_colmap_homography", "colmap_camera_matrix"):
                matrix = np.asarray(frame[key], dtype=float)
                if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                    raise ValueError("Invalid centered calibration: " + frame["source"])
                reference[key] = matrix.tolist()
            reference.update(colmap_sha256=frame["colmap_sha256"],
                             colmap_raster_pixel_convention=manifest["colmap_raster_pixel_convention"])
        references.append(reference)
    return references


def common_depth(reference, baseline, candidate, mask):
    if baseline.shape != reference.shape or candidate.shape != reference.shape or mask.shape != reference.shape:
        raise ValueError("Paired depth must share the same reference pixel grid")
    valid = mask & np.isfinite(reference) & (reference > 0)
    left = valid & np.isfinite(baseline) & (baseline > 0)
    right = valid & np.isfinite(candidate) & (candidate > 0)
    common = left & right
    count = int(common.sum()); total = int(valid.sum())
    result = {"reference_depth_pixels": total, "common_depth_pixels": count,
        "baseline_depth_coverage": float(left.sum() / total) if total else None, "candidate_depth_coverage": float(right.sum() / total) if total else None,
        "common_depth_coverage": count / total if total else None, "baseline_common_rmse_m": None, "candidate_common_rmse_m": None}
    if count:
        result.update(baseline_common_rmse_m=float(np.sqrt(np.mean((baseline[common] - reference[common]) ** 2))),
                      candidate_common_rmse_m=float(np.sqrt(np.mean((candidate[common] - reference[common]) ** 2))))
    return result


def preview_paired_depth(reference, baseline, candidate, mask, filename, output):
    low, high = depth_range(reference, mask)
    colors = [depth_color(depth, low, high) for depth in (reference, baseline, candidate)]
    observed = mask & np.isfinite(reference) & (reference > 0)
    for color, depth in zip(colors[1:], (baseline, candidate)):
        color[observed & (~np.isfinite(depth) | (depth <= 0))] = [1, 0, 1]
    shared = f"{low:.3f} to {high:.3f} m shared"
    depth_preview = preview_image(colors[0], colors[1], mask, filename, output,
        labels=("Reference depth", "A depth", "B depth"), captions=(shared, shared, shared),
        difference_image=colors[2], mask_difference=False)
    return {"depth_file": depth_preview["file"], "depth_range_m": [low, high]}


def compare_renders(options, output):
    left_path, left, a, left_manifest, left_manifest_hash, left_folder, left_verified, left_rgb_verified = saved_run(options["baseline_report"])
    right_path, right, b, right_manifest, right_manifest_hash, right_folder, right_verified, right_rgb_verified = saved_run(options["candidate_report"])
    grid = a["render_grid"]
    if grid not in ("dataset", "centered_colmap") or grid != b["render_grid"]:
        raise ValueError("Compare renders on the same pixel grid")
    reference_proof = {"reference_match": "same_export"}
    if left_manifest_hash == right_manifest_hash:
        manifest_path = left_manifest or right_manifest
        if manifest_path is None:
            raise ValueError("Neither report has an available reference export")
        manifests = (manifest_path, manifest_path)
        manifest = read_json(manifest_path)
        candidate_manifest = manifest
    else:
        if (left_manifest is None or right_manifest is None or
                not recorded_export_hash(left, a) or not recorded_export_hash(right, b)):
            raise ValueError("Cross-export comparison needs both original exports and recorded manifest hashes")
        manifests = (left_manifest, right_manifest)
        manifest_path = left_manifest
        manifest, candidate_manifest = (read_json(path) for path in manifests)
        try:
            ref_a = verified_heldout_reference(left_manifest, manifest, a)
            ref_b = verified_heldout_reference(right_manifest, candidate_manifest, b)
        except (OSError, KeyError, TypeError) as error:
            raise ValueError(f"Cross-export comparison requires verifiable held-out reference files: {error}") from error
        if ref_a != ref_b:
            raise ValueError("Cross-export comparison requires identical held-out views, reference bytes and camera calibration")
        reference_proof.update(reference_match="identical_heldout_views",
                               heldout_reference_sha256=heldout_reference_digest(grid, ref_a))
    root = manifest_path.parent
    scored = []
    for name, folder, export in zip(("baseline", "candidate"), (left_folder, right_folder), manifests):
        destination = output / name; destination.mkdir()
        evaluation, *_ = evaluate_render({"export_manifest": str(export), "render_directory": str(folder), "render_grid": grid}, destination)
        scored.append({row["view"]: row for row in evaluation["views"]})
    rows, previews = [], []
    for frame in manifest["frames"]:
        if frame["split"] != "test": continue
        checkpoint("Comparing saved renders: " + frame["source"])
        first, second = scored[0][frame["source"]], scored[1][frame["source"]]
        row = {"view": frame["source"], "status": "unavailable", "baseline_status": first["status"], "candidate_status": second["status"],
            "baseline_depth_status": first["depth_status"], "candidate_depth_status": second["depth_status"],
            "depth_requested": any(item["depth_status"] not in ("not_provided", "not_evaluated") for item in (first, second))}
        if first["status"] != "measured" or second["status"] != "measured":
            row["reason"] = first.get("reason", second.get("reason", "Render unavailable")); rows.append(row); continue
        row.update(status="measured", baseline_psnr_db=first["psnr_db"], candidate_psnr_db=second["psnr_db"],
                   baseline_ssim=first["ssim"], candidate_ssim=second["ssim"], ssim_change=second["ssim"] - first["ssim"],
                   baseline_rgb_sha256=first["render_sha256"], candidate_rgb_sha256=second["render_sha256"])
        filename = Path(frame["file_path"]).name
        mask = image(root / frame["mask_path"], cv2.IMREAD_GRAYSCALE) > 0
        reference_file = frame["file_path"]
        if grid == "centered_colmap":
            H = np.asarray(frame["source_to_colmap_homography"])
            mask = cv2.warpPerspective(mask.astype(np.uint8), H, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST) > 0
            reference_file = frame["colmap_file_path"]
        reference = image(root / reference_file, cv2.IMREAD_COLOR).astype(float) / 255
        first_rgb = image(left_folder / first["file"], cv2.IMREAD_COLOR).astype(float) / 255
        second_rgb = image(right_folder / second["file"], cv2.IMREAD_COLOR).astype(float) / 255
        preview = {"label": frame["source"], **preview_image(reference, first_rgb, mask, filename, output,
            labels=("Reference", "Baseline", "Candidate"), difference_image=second_rgb, mask_difference=False)}
        valid_depth_states = ("measured", "no_valid_overlap", "no_reference_depth")
        row["depth_pair_status"] = "not_provided" if not row["depth_requested"] else "unavailable"
        if first["depth_status"] in valid_depth_states and second["depth_status"] in valid_depth_states:
            measured = image(root / frame["depth_file_path"], cv2.IMREAD_UNCHANGED).astype(float) * .001
            if grid == "centered_colmap":
                measured = cv2.warpPerspective(measured, H, (measured.shape[1], measured.shape[0]), flags=cv2.INTER_NEAREST)
            first_depth = np.load(left_folder / (Path(first["file"]).stem + "-depth.npy"), allow_pickle=False)
            second_depth = np.load(right_folder / (Path(second["file"]).stem + "-depth.npy"), allow_pickle=False)
            row.update(common_depth(measured, first_depth, second_depth, mask))
            row.update(baseline_depth_sha256=first["depth_sha256"], candidate_depth_sha256=second["depth_sha256"])
            row["depth_pair_status"] = "measured" if row["common_depth_pixels"] else "no_common_depth" if row["reference_depth_pixels"] else "no_reference_depth"
            if row["reference_depth_pixels"]:
                preview.update(preview_paired_depth(measured, first_depth, second_depth, mask,
                    Path(filename).stem + "-depth-compare.png", output))
        if row["depth_requested"] and row["depth_pair_status"] != "measured":
            row["reason"] = "RGB compared; depth: " + first.get("depth_reason", second.get("depth_reason", row["depth_pair_status"]))
        previews.append(preview); rows.append(row)
    def label(study, folder):
        settings = study["metrics"].get("settings")
        if study["operation"] in ("train_gaussian_cpu", "render_gaussian_cpu"):
            return f"Gaussian Splatting CPU / {settings['training_steps']} steps"
        if study["operation"] == "evaluate_3dgs_holdout":
            return "Imported 3DGS-format RGB"
        if settings:
            mode = "RGB-D" if settings.get("depth_loss_weight", 0) > 0 else "RGB"
            return f"NeRF {mode} / {settings['training_steps']} steps"
        return folder.name
    depth_requested = sum(row["depth_requested"] for row in rows)
    depth_compared = sum(row.get("depth_pair_status") == "measured" for row in rows)
    return {"status": "ready" if all(row["status"] == "measured" for row in rows) and depth_requested == depth_compared else "incomplete",
        "method": "paired render comparison on identical references and common depth pixels", "views": rows,
        "total": len(rows), "measured": sum(row["status"] == "measured" for row in rows), "preview_frames": previews,
        "depth_requested": depth_requested, "depth_compared": depth_compared,
        "preferred_display": "depth" if any("depth_file" in row for row in previews) else "rgb",
        "baseline_report": str(left_path), "candidate_report": str(right_path),
        "baseline_report_sha256": digest(left_path), "candidate_report_sha256": digest(right_path),
        "baseline_depth_original_hashes": left_verified, "candidate_depth_original_hashes": right_verified,
        "baseline_rgb_original_hashes": left_rgb_verified, "candidate_rgb_original_hashes": right_rgb_verified,
        "same_report_code": bool(left.get("code_sha256")) and left.get("code_sha256") == right.get("code_sha256"),
        "baseline_method": left["metrics"]["method"], "candidate_method": right["metrics"]["method"],
        "baseline_label": label(left, left_folder), "candidate_label": label(right, right_folder),
        "export_manifest": str(manifest_path), "export_manifest_sha256": left_manifest_hash, "render_grid": grid,
        "baseline_export_manifest": str(manifests[0]), "candidate_export_manifest": str(manifests[1]),
        "baseline_export_manifest_sha256": left_manifest_hash, "candidate_export_manifest_sha256": right_manifest_hash,
        "baseline_fit": fit_provenance(manifest), "candidate_fit": fit_provenance(candidate_manifest), **reference_proof,
        "depth_policy": "depth RMSE uses the same valid reference pixels for both outputs; coverage remains separate"}, np.empty((0, 3)), np.empty((0, 3))
