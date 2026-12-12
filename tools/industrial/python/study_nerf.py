"""Bridge the isolated CPU NeRF trainer into dataset reports and render scoring."""

import json
import os
from pathlib import Path

import numpy as np

from nerf_assets import MODEL_ID, verify_assets
from study_data import read_json, read_seed
from study_neural import digest, evaluate_render
from study_progress import checkpoint
from study_runtime import run_isolated


def train_nerf(options, output):
    if (options.get("operation") == "render_nerf") != bool(options.get("render_checkpoint")):
        raise ValueError("Use render_nerf with a saved checkpoint, or train_nerf for a new model")
    directory = Path(options.get("nerf_directory", Path(options.get("model_cache", Path.home() / ".local/share/perception-studio/datasets/industrial")) / MODEL_ID))
    verify_assets(directory)
    python = directory / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file(): raise ValueError("Download the NeRF CPU training runtime first")
    request = output / "nerf-request.json"
    request.write_text(json.dumps(options, allow_nan=False) + "\n")
    checkpoint("Preparing isolated NeRF CPU training")
    code = run_isolated([python, Path(__file__).with_name("nerf_worker.py"), directory, request, output], output / "nerf-worker.log", 540)
    result = output / "nerf-result.json"
    if not result.is_file(): raise ValueError("NeRF training failed; inspect nerf-worker.log")
    metrics = read_json(result)
    if "error" in metrics: raise ValueError("NeRF CPU training: " + metrics["error"])
    if code: raise ValueError("NeRF worker did not finish successfully")
    manifest = Path(options["export_manifest"]).resolve(strict=True)
    evaluation, *_ = evaluate_render({"export_manifest": str(manifest), "render_directory": str(output), "render_grid": "dataset"}, output)
    metrics["evaluation"] = evaluation
    evaluation["preferred_display"] = "depth" if metrics["settings"].get("depth_loss_weight", 0) > 0 else "rgb"
    by_view = {row["source"]: row for row in metrics["rendered_views"]}
    for row in evaluation["views"]:
        if row["view"] in by_view: row["roi_opacity_mask_iou"] = by_view[row["view"]]["roi_opacity_mask_iou"]
    metrics["export_manifest_sha256"] = digest(manifest)
    points, _ = read_seed(manifest.parent / "sparse/0/points3D.ply")
    return metrics, points, np.empty((0, 3))
