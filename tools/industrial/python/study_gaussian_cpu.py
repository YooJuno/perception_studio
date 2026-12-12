"""Bridge Studio CPU Gaussian training and saved-model render scoring."""

import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np

from nerf_assets import MODEL_ID
from study_data import read_json
from study_neural import digest, evaluate_render
from study_progress import checkpoint
from study_runtime import run_isolated
from study_tsdf_holdout import open_depth_export


WEIGHTS_FILE = "gaussian-weights.npz"


def checkpoint_centers(output, metrics):
    weights = output / WEIGHTS_FILE
    if (metrics.get("checkpoint_file") != WEIGHTS_FILE or not weights.is_file() or weights.is_symlink() or
            digest(weights) != metrics.get("checkpoint_sha256")):
        raise ValueError("The CPU Gaussian weights are missing or differ from the saved hash")
    with zipfile.ZipFile(weights) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > 2_000_000:
            raise ValueError("The small CPU Gaussian weights exceed the size limit")
    with np.load(weights, allow_pickle=False) as arrays:
        count = metrics["actual_gaussians"]
        learned = arrays["centers_m"]
        initial = arrays["initial_centers_m"]
        if (type(count) is not int or not 1 <= count <= 512 or
                any(points.shape != (count, 3) or points.dtype.kind != "f" or not np.isfinite(points).all()
                    for points in (learned, initial))):
            raise ValueError("Expected matching finite learned and initialization Gaussian centers in meters")
        return learned, initial


def saved_gaussian_report(path):
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    report = json.loads(raw)
    study = report["dataset_study"]
    if (report.get("schema_version") != 1 or report.get("units") != "meters" or not study.get("dataset_only") or
            study.get("operation") not in ("train_gaussian_cpu", "render_gaussian_cpu")):
        raise ValueError("Choose a saved dataset-only CPU Gaussian report")
    folder = path.parent if study.get("result_bundle") else Path(study["output"]).resolve(strict=True)
    metrics = study["metrics"]
    checkpoint_centers(folder, metrics)
    return study, folder / WEIGHTS_FILE, hashlib.sha256(raw).hexdigest()


def run_gaussian_cpu(options, output):
    replay = options.get("operation") == "render_gaussian_cpu"
    source_metrics = None
    if replay:
        study, source_weights, source_sha = saved_gaussian_report(options["source_report"])
        source_metrics = study["metrics"]
        expected_manifest = source_metrics["export_manifest_sha256"]
        manifest_path = options.get("export_manifest") or study["inputs"]["export_manifest"]
        steps = 0
    else:
        steps = options.get("training_steps", 200)
        if type(steps) is not int or not 1 <= steps <= 1000:
            raise ValueError("training_steps must be an integer between 1 and 1000")
        expected_manifest = options.get("export_manifest_sha256")
        manifest_path = options["export_manifest"]
    model_cache = options.get("model_cache", Path.home() / ".local/share/perception-studio/datasets/industrial")
    directory = Path(options.get("nerf_directory", Path(model_cache) / MODEL_ID))
    python = directory / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        raise ValueError("Download the NeRF-pytorch CPU training runtime first to install isolated CPU PyTorch")

    manifest, _, _, fit_ids, test_ids, transforms_hash, manifest_hash = open_depth_export(manifest_path, expected_manifest)
    if replay and (source_metrics["checkpoint_transforms_sha256"] != transforms_hash or
                   source_metrics["fit_capture_ids"] != fit_ids or source_metrics["heldout_capture_ids"] != test_ids):
        raise ValueError("Saved Gaussian calibration or capture split differs from the selected export")
    output = Path(output)
    request_path = output / "gaussian-request.json"
    result_path = output / "gaussian-result.json"
    worker = Path(__file__).with_name("gaussian_cpu_worker.py")
    worker_hash = digest(worker)
    if any(path.exists() for path in (request_path, result_path, output / WEIGHTS_FILE)):
        raise ValueError("Choose a new study output folder for CPU Gaussian Splatting")
    if replay:
        request = {key: source_metrics[key] for key in ("actual_gaussians", "checkpoint_sha256", "checkpoint_transforms_sha256",
                   "seed_pointcloud_sha256", "training_inputs", "fit_capture_ids", "heldout_capture_ids")}
        request.update(render_checkpoint=str(source_weights), source_settings=source_metrics["settings"])
    else:
        request = {key: options[key] for key in ("gaussians", "train_batch_rays", "seed", "learning_rate") if key in options}
        request["training_steps"] = steps
    request.update(export_manifest=str(manifest), export_manifest_sha256=manifest_hash)
    with request_path.open("x", encoding="utf-8") as stream:
        json.dump(request, stream, allow_nan=False)
        stream.write("\n")

    log = output / "gaussian-worker.log"
    checkpoint("Preparing saved Gaussian rendering" if replay else "Preparing isolated CPU Gaussian Splatting", .02)
    code = run_isolated([python, "-B", "-E", "-s", worker, request_path, output], log, 540)
    if not result_path.is_file():
        raise ValueError("The CPU Gaussian worker did not produce a result. See gaussian-worker.log")
    metrics = read_json(result_path)
    if "error" in metrics:
        raise ValueError(f"CPU Gaussian Splatting: {metrics['error']}")
    if code or metrics.get("status") != ("rendered_saved_model" if replay else "trained"):
        raise ValueError("The CPU Gaussian worker did not finish successfully")
    if (metrics.get("export_manifest_sha256") != manifest_hash or digest(manifest) != manifest_hash or
            metrics.get("checkpoint_transforms_sha256") != transforms_hash or
            metrics.get("fit_capture_ids") != fit_ids or metrics.get("heldout_capture_ids") != test_ids):
        raise ValueError("The CPU Gaussian worker used a different export, calibration, or capture split")
    if metrics.get("optimizer_updates") != steps or digest(worker) != worker_hash:
        raise ValueError("CPU Gaussian Splatting ended with different settings or worker code")
    if replay and metrics.get("checkpoint_sha256") != source_metrics["checkpoint_sha256"]:
        raise ValueError("Saved Gaussian rendering did not reuse the original weights")
    learned, initial = checkpoint_centers(output, metrics)

    evaluation, _, _ = evaluate_render({"export_manifest": str(manifest), "render_directory": str(output),
                                         "render_grid": "dataset"}, output)
    by_view = {row["source"]: row for row in metrics["rendered_views"]}
    for row in evaluation["views"]:
        rendered = by_view.get(row["view"])
        if rendered is not None and "roi_opacity_mask_iou" in rendered:
            row["roi_opacity_mask_iou"] = rendered["roi_opacity_mask_iou"]
    evaluation["preferred_display"] = "rgb"
    training_worker = source_metrics.get("training_worker_sha256", source_metrics.get("worker_sha256")) if replay else worker_hash
    if replay:
        metrics["source_report_sha256"] = source_sha
    metrics.update(
        method="Saved CPU Gaussian Splatting held-out rendering" if replay else "Small CPU Gaussian Splatting training and held-out rendering",
        model_type="Perception Studio CPU Gaussian baseline",
        evaluation=evaluation,
        worker_sha256=worker_hash,
        training_worker_sha256=training_worker,
        runtime_package=MODEL_ID,
        preview_policy="Learned and corresponding initialized Gaussian centers in the original dataset-world metric frame",
    )
    return metrics, learned, initial
