"""Validate the saved NeRF density contour on the model's pinned test captures."""

from pathlib import Path
import shutil

import numpy as np

from study_data import bounded
from study_nerf_surface import saved_model_report
from study_neural import digest
from study_tsdf_holdout import evaluate_mesh_depth, open_depth_export


def nerf_surface_holdout(options, output):
    report_path = Path(options["source_report"]).resolve(strict=True)
    model, source = saved_model_report(report_path)
    if source["operation"] != "nerf_surface":
        raise ValueError("Choose a saved NeRF density surface report")
    metrics = source["metrics"]
    binding = metrics.get("mesh_validation")
    if not binding or (metrics["status"] == "ready" and not (metrics.get("mesh_file") and metrics.get("mesh_sha256"))):
        raise ValueError("Re-extract density from a saved NeRF training or render report to record the original export and mesh hashes")
    manifest_path = options.get("export_manifest") or binding["export_manifest"]
    export = open_depth_export(manifest_path, binding["export_manifest_sha256"])
    _, _, groups, train_ids, test_ids, transforms_hash, manifest_hash = export
    training = [{key: frame[key] for key in ("source", "capture_id", "sha256")} for frame, *_ in groups["train"]]
    if transforms_hash != binding["checkpoint_transforms_sha256"] or training != binding["training_inputs"]:
        raise ValueError("Saved NeRF checkpoint cameras or training captures differ from the selected export")

    status = metrics["status"]
    mesh = {"status": status, "vertices": metrics["vertices"], "faces": metrics["faces"]}
    if status == "ready":
        mesh_file = (model.parent / metrics["mesh_file"]).resolve(strict=True)
        if not mesh_file.is_relative_to(model.parent) or digest(mesh_file) != metrics["mesh_sha256"]:
            raise ValueError("The saved NeRF density mesh changed after extraction")
        destination = output / "nerf-isosurface.ply"
        shutil.copyfile(mesh_file, destination)
        if digest(destination) != metrics["mesh_sha256"]:
            raise ValueError("The saved NeRF density mesh changed while opening it")
        mesh.update(file=destination.name, sha256=metrics["mesh_sha256"])

    tolerance = bounded(options, "depth_tolerance_m", .005, .0001, .2)
    evaluation, vertices = evaluate_mesh_depth(export, mesh, output, tolerance, "nerf_isosurface")
    result = {"status": evaluation["status"], "method": "Capture-disjoint NeRF isosurface validation",
              "mesh": mesh, "evaluation": evaluation, "fit_views": len(training), "fit_capture_ids": train_ids,
              "heldout_capture_ids": test_ids, "density_threshold_m_inv": metrics["density_threshold_m_inv"],
              "source_checkpoint_sha256": metrics["checkpoint_sha256"], "source_report_sha256": digest(report_path),
              "export_manifest_sha256": manifest_hash, "transforms_sha256": transforms_hash}
    return result, vertices if vertices is not None else np.empty((0, 3)), np.empty((0, 3))
