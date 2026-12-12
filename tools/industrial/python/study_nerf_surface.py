"""Inspect a learned NeRF density field in its original metric coordinate frame."""

import json
import os
from pathlib import Path
import shutil
import zipfile

import numpy as np

from foundationpose_inputs import digest
from nerf_assets import MODEL_ID, verify_assets
from study_data import bounded, read_json
from study_mesh import observed_mesh, write_mesh
from study_progress import checkpoint
from study_runtime import run_isolated


def saved_model_report(path):
    path = Path(path).resolve(strict=True)
    report = read_json(path)
    study = report["dataset_study"]
    if (report.get("units") != "meters" or not study.get("dataset_only") or
        study.get("operation") not in ("train_nerf", "render_nerf", "nerf_surface")):
        raise ValueError("Choose a saved dataset-only NeRF model report")
    folder = path.parent if study.get("result_bundle") else Path(study["output"]).resolve(strict=True)
    metrics = study["metrics"]
    model = (folder / metrics["checkpoint_file"]).resolve(strict=True)
    if not model.is_relative_to(folder) or digest(model) != metrics["checkpoint_sha256"]:
        raise ValueError("The saved NeRF checkpoint changed after this report")
    return model, study


def saved_checkpoint(path):
    model, study = saved_model_report(path)
    return model, study["metrics"]


def validation_binding(study):
    metrics = study["metrics"]
    if study["operation"] == "nerf_surface":
        return metrics.get("mesh_validation")
    fields = {
        "export_manifest": study.get("inputs", {}).get("export_manifest"),
        "export_manifest_sha256": metrics.get("export_manifest_sha256"),
        "checkpoint_transforms_sha256": metrics.get("checkpoint_transforms_sha256"),
        "training_inputs": metrics.get("training_inputs"),
    }
    return fields if all(fields.values()) else None


def density_surface(density, origin_m, spacing_m, threshold, output):
    density = np.asarray(density, np.float32)
    spacing = np.asarray(spacing_m, float)
    origin = np.asarray(origin_m, float)
    if (density.ndim != 3 or min(density.shape) < 2 or density.size > 96**3 or
        not np.isfinite(density).all() or np.any(density < 0) or spacing.shape != (3,) or
        not np.isfinite(spacing).all() or np.any(spacing <= 0) or origin.shape != (3,) or
        not np.isfinite(origin).all() or not np.isfinite(threshold) or threshold <= 0):
        raise ValueError("Expected a bounded nonnegative density field with metric spacing")
    np.savez_compressed(output / "density-grid.npz", density_m_inv=density, origin_m=origin, spacing_m=spacing)
    # All corners are network queries, not measured/observed TSDF samples.
    vertices, faces, status = observed_mesh(threshold - density, np.ones(density.shape, bool), [0, 0, 0], 1.,
                                         message="Meshing learned density contour")
    metrics = {"status": status, "density_threshold_m_inv": float(threshold), "grid_shape": list(density.shape),
        "spacing_m": spacing.tolist(), "origin_m": origin.tolist(), "density_range_m_inv": [float(density.min()), float(density.max())],
        "vertices": 0, "faces": 0, "boundary_vertices": 0, "grid_file": "density-grid.npz",
        "grid_sha256": digest(output / "density-grid.npz"),
        "scope": "learned density isosurface; unobserved regions may be invented; not a signed distance or measured TSDF surface"}
    if status == "no_fully_observed_surface_cells":
        metrics["status"] = "no_surface_at_threshold"
    if status != "ready": return metrics, np.empty((0, 3))
    boundary = np.any(np.isclose(vertices, 0, atol=1e-6) | np.isclose(vertices, np.asarray(density.shape) - 1, atol=1e-6), axis=1)
    vertices = origin + vertices * spacing
    mesh = output / "nerf-isosurface.ply"
    write_mesh(mesh, vertices, faces)
    metrics.update(mesh_file=mesh.name, mesh_sha256=digest(mesh), vertices=len(vertices), faces=len(faces), boundary_vertices=int(boundary.sum()),
                   boundary_policy="sampling-box boundaries are left open; no closing walls")
    return metrics, vertices


def extract_nerf_surface(options, output):
    model, source = saved_model_report(options["source_report"])
    previous = source["metrics"]
    binding = validation_binding(source)
    expected = previous["checkpoint_sha256"]
    resolution = int(bounded(options, "surface_resolution", 64, 16, 96))
    threshold = bounded(options, "density_threshold_m_inv", 100., .01, 100_000.)
    if previous.get("surface_resolution") == resolution and previous.get("grid_sha256"):
        grid = (model.parent / previous["grid_file"]).resolve(strict=True)
        if not grid.is_relative_to(model.parent) or digest(grid) != previous["grid_sha256"]:
            raise ValueError("The saved density grid changed after extraction")
        with zipfile.ZipFile(grid) as archive:
            if sum(row.file_size for row in archive.infolist()) > 8_000_000:
                raise ValueError("The saved density grid exceeds the small-model limit")
        checkpoint("Reusing saved density samples")
        with np.load(grid, allow_pickle=False) as saved:
            metrics, cloud = density_surface(saved["density_m_inv"], saved["origin_m"], saved["spacing_m"], threshold, output)
        for key in ("bounds", "settings", "source_provenance", "density_policy"):
            metrics[key] = previous[key]
        metrics.update(method="saved NeRF metric density isosurface", optimizer_updates=0, surface_resolution=resolution,
                       grid_reused=True, network_queries=0, source_checkpoint_sha256=expected)
        if binding:
            metrics["mesh_validation"] = binding
        shutil.copyfile(model, output / "nerf-checkpoint.pt")
        if digest(output / "nerf-checkpoint.pt") != expected: raise ValueError("The saved checkpoint changed during extraction")
        metrics.update(checkpoint_file="nerf-checkpoint.pt", checkpoint_sha256=expected)
        return metrics, cloud, np.empty((0, 3))
    directory = Path(options.get("nerf_directory", Path(options.get("model_cache", Path.home() / ".local/share/perception-studio/datasets/industrial")) / MODEL_ID))
    verify_assets(directory)
    python = directory / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file(): raise ValueError("Download the NeRF CPU runtime first")
    request = {"render_checkpoint": str(model), "checkpoint_sha256": expected,
        "surface_resolution": resolution, "density_threshold_m_inv": threshold}
    (output / "surface-request.json").write_text(json.dumps(request) + "\n")
    checkpoint("Sampling saved NeRF density")
    code = run_isolated([python, Path(__file__).with_name("nerf_surface_worker.py"), directory, output / "surface-request.json", output],
                        output / "surface-worker.log", 180)
    result = output / "surface-result.json"
    if not result.is_file(): raise ValueError("Density extraction failed; inspect surface-worker.log")
    metrics = read_json(result)
    if "error" in metrics: raise ValueError("NeRF density: " + metrics["error"])
    if code: raise ValueError("Density worker did not finish successfully")
    checkpoint_records = metrics.pop("checkpoint_validation")
    if binding:
        if (binding["checkpoint_transforms_sha256"] != checkpoint_records["transforms_sha256"] or
                binding["training_inputs"] != checkpoint_records["training_inputs"]):
            raise ValueError("Saved NeRF report and checkpoint have different training provenance")
        metrics["mesh_validation"] = binding
    shutil.copyfile(model, output / "nerf-checkpoint.pt")
    if digest(output / "nerf-checkpoint.pt") != expected: raise ValueError("The saved checkpoint changed during extraction")
    metrics.update(checkpoint_file="nerf-checkpoint.pt", checkpoint_sha256=expected)
    cloud = np.load(output / "surface-preview.npy", allow_pickle=False)
    return metrics, cloud, np.empty((0, 3))
