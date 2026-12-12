"""Bridge calibrated public RGB-D observations to the original MapAnything model."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from mapanything_assets import MODEL_ID, provenance, runtime_python
from study_data import read_json, rigid, transform, write_ply
from study_progress import checkpoint
from study_runtime import run_isolated


def pinhole(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.allclose(matrix[2], [0, 0, 1])
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or matrix[0, 1] != 0 or matrix[1, 0] != 0):
        raise ValueError("MapAnything scoring requires a calibrated pinhole image grid")
    return matrix


def align_reference_depth(reference, original_intrinsics, input_intrinsics, shape):
    """Sample the measured depth on the model's supplied, preprocessed pixel grid."""
    grid_to_original = pinhole(original_intrinsics) @ np.linalg.inv(pinhole(input_intrinsics))
    y, x = np.indices(shape, dtype=np.float32)
    sample_x = (grid_to_original[0, 0] * x + grid_to_original[0, 2]).astype(np.float32)
    sample_y = (grid_to_original[1, 1] * y + grid_to_original[1, 2]).astype(np.float32)
    return cv2.remap(reference, sample_x, sample_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def depth_errors(reference, predicted, valid):
    reference_valid = np.isfinite(reference) & (reference > 0)
    scored = reference_valid & valid & np.isfinite(predicted) & (predicted > 0)
    difference = (predicted[scored].astype(np.float64) - reference[scored]) * 1000.
    return int(np.count_nonzero(reference_valid)), len(difference), float(np.abs(difference).sum()), float(difference @ difference)


def errors_report(reference, valid, absolute, squared):
    return {"reference_pixels": reference, "valid_pixels": valid, "coverage": valid / reference if reference else None,
            "depth_mae_mm": absolute / valid if valid else None,
            "depth_rmse_mm": float(np.sqrt(squared / valid)) if valid else None}


def save_inference_inputs(views, folder):
    rows = []
    for index, view in enumerate(views):
        name = f"rgb-{index:02}.npy"
        np.save(folder / name, view.rgb, allow_pickle=False)
        rows.append({"image": name, "intrinsics": pinhole(view.K).tolist(),
                     "camera_to_world": rigid(view.world_camera).tolist()})
    request = folder / "input.json"
    request.write_text(json.dumps({"views": rows}, allow_nan=False) + "\n", encoding="utf-8")
    return request


def load_prediction(path):
    with np.load(path, allow_pickle=False) as archive:
        depth = archive["depth_z_m"]
        mask = archive["mask"]
        points = archive["points_m"]
        colors = archive["colors"]
        input_K = pinhole(archive["input_intrinsics"])
        predicted_K = pinhole(archive["predicted_intrinsics"])
        pose = rigid(archive["predicted_camera_to_world"])
    if (depth.ndim != 2 or not 0 < min(depth.shape) <= max(depth.shape) <= 1024 or
            mask.shape != depth.shape or mask.dtype != np.bool_ or points.shape != (*depth.shape, 3) or
            colors.shape != points.shape or not np.isfinite(colors).all()):
        raise ValueError("MapAnything prediction and mask do not share the original output grid")
    return depth, mask, points, colors, input_K, predicted_K, pose


def reconstruct_mapanything(views, options, output):
    if not 2 <= len(views) <= 8:
        raise ValueError("Choose two to eight calibrated dataset views for MapAnything")
    if any(view.instance is not None for view in views):
        raise ValueError("MapAnything reconstructs the whole observed scene")
    root = Path(options.get("model_cache", Path.home() / ".local/share/perception-studio/datasets/industrial"))
    assets = root / MODEL_ID
    python = runtime_python(assets)
    if not python.is_file():
        raise ValueError("Download MapAnything Apache in the app to install the isolated CPU runtime")

    output = Path(output)
    log = output / "mapanything-worker.log"
    checkpoint("Preparing MapAnything RGB and camera inputs", .08)
    with TemporaryDirectory(prefix="mapanything-input-", dir=output) as work:
        request = save_inference_inputs(views, Path(work))
        checkpoint("Running official MapAnything inference on CPU", .15)
        command = [python, "-I", "-c",
                   "import sys; sys.path.insert(0, sys.argv.pop(1)); from mapanything_worker import main; main()",
                   Path(__file__).parent.resolve(), request, assets, output]
        if run_isolated(command, log, 600):
            with log.open("rb") as failed:
                failed.seek(max(0, log.stat().st_size - 3072))
                detail = failed.read().decode(errors="replace").strip()
            raise ValueError(f"MapAnything inference failed. {detail or log.name}")

    rows, cloud, colors, measured_cloud = [], [], [], []
    total = np.zeros(4, dtype=np.float64)
    anchor = None
    for index, view in enumerate(views):
        checkpoint(f"Scoring withheld measured depth for {view.label}", .72 + .24 * index / len(views))
        path = output / f"prediction-{index:02}.npz"
        depth, mask, points, rgb, input_K, predicted_K, predicted_pose = load_prediction(path)
        aligned_reference = align_reference_depth(view.depth, view.K, input_K, depth.shape)
        counts = depth_errors(aligned_reference, depth, mask)
        total += counts
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        rows.append({"view": view.label, "sensor": view.sensor, "capture_id": view.number, "width": depth.shape[1],
                     "height": depth.shape[0], **errors_report(*counts), "prediction": path.name,
                     "prediction_sha256": digest, "input_intrinsics": input_K.tolist(),
                     "predicted_intrinsics": predicted_K.tolist(),
                     "input_camera_to_world": view.world_camera.tolist(),
                     "predicted_camera_to_world_in_first_view_frame": predicted_pose.tolist()})
        if anchor is None:
            anchor = rigid(view.world_camera @ np.linalg.inv(predicted_pose))
        valid = mask & np.isfinite(depth) & (depth > 0) & np.isfinite(points).all(axis=-1)
        saved = valid[::2, ::2]
        cloud.append(transform(points[::2, ::2][saved], anchor))
        colors.append(np.rint(np.clip(rgb[::2, ::2][saved], 0., 1.) * 255).astype(np.uint8))
        measured_cloud.append(view.points(8)[0])

    cloud = np.concatenate(cloud)
    measured = np.concatenate(measured_cloud)
    if not len(cloud):
        raise ValueError("MapAnything did not produce finite points in its validity mask")
    write_ply(output / "mapanything.ply", cloud, np.concatenate(colors))
    reference, valid, absolute, squared = total
    metrics = {"method": "MapAnything v1.1.3 (official Apache checkpoint)",
               "status": "ready" if valid else "no_reference_overlap",
               "measured": sum(row["valid_pixels"] > 0 for row in rows), "total": len(rows),
               **errors_report(int(reference), int(valid), absolute, squared),
               "views": rows, "official_model": provenance(),
               "runtime_settings": read_json(output / "mapanything-runtime.json"),
               "reconstruction": "mapanything.ply", "reconstruction_points": len(cloud),
               "dataset_world_from_reconstruction": anchor.tolist(),
               "inputs": ["registered RGB or monochrome", "camera intrinsics", "metric camera-to-world poses"],
               "score_scope": "Metric depth on observed images. Reference depth is withheld from model inference.",
               "pixel_alignment": "Nearest measured depth through the supplied intrinsics on the original and model preprocessing grids.",
               "cloud_alignment": "One rigid first-view anchor to the supplied dataset pose. No scale fitting. Saved PLY samples every two pixels."}
    return metrics, cloud, measured
