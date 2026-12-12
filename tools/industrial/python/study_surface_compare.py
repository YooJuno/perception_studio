"""Compare two saved mesh projections on the same masked depth pixels."""

from pathlib import Path

import numpy as np

from study_data import read_json
from study_neural import digest
from study_progress import checkpoint
from study_render_compare import (common_depth, fit_provenance, heldout_reference_digest, preview_paired_depth,
                                  verified_heldout_reference)
from study_tsdf_holdout import open_depth_export, read_depth_view


SURFACE_RUNS = {"tsdf_holdout", "nerf_surface_holdout"}


def surface_run(path):
    path = Path(path).resolve(strict=True)
    report = read_json(path)
    study = report["dataset_study"]
    if report.get("units") != "meters" or not study.get("dataset_only") or study.get("operation") not in SURFACE_RUNS:
        raise ValueError("Choose a saved TSDF or NeRF surface depth evaluation")
    evaluation = study["metrics"]["evaluation"]
    if not evaluation.get("depth_only") or evaluation.get("render_grid") != "dataset" or not evaluation.get("export_manifest_sha256"):
        raise ValueError("Expected surface evaluations on the original calibrated pixel grid")
    folder = path.parent if study.get("result_bundle") else Path(study["output"]).resolve(strict=True)
    rows = {row["view"]: row for row in evaluation["views"]}
    if len(rows) != len(evaluation["views"]):
        raise ValueError("Surface evaluation contains duplicate views")
    return path, study, folder, evaluation, rows


def saved_depth(folder, row, shape):
    expected = row.get("depth_sha256")
    if not expected:
        if row["status"] == "measured": raise ValueError("Saved surface depth has no file hash")
        return None
    file = (folder / row["file"]).resolve(strict=True)
    if not file.is_relative_to(folder) or file.stat().st_size > np.prod(shape) * 4 + 1024 or digest(file) != expected:
        raise ValueError("A saved surface depth file changed after evaluation")
    depth = np.load(file, allow_pickle=False)
    if not isinstance(depth, np.ndarray):
        depth.close()
        raise ValueError("Expected a saved float32 depth array")
    if depth.shape != shape or depth.dtype != np.float32 or not np.isfinite(depth).all() or np.any(depth < 0):
        raise ValueError("Saved surface depth does not match the evaluation grid")
    return depth


def surface_label(study):
    metrics = study["metrics"]
    if study["operation"] == "tsdf_holdout":
        return f"TSDF · {metrics['voxel_m'] * 1000:g} mm voxels"
    return f"NeRF surface · {metrics['density_threshold_m_inv']:g} /m"


def compare_surface_depth(options, output):
    left_path, left, left_folder, a, left_rows = surface_run(options["baseline_report"])
    right_path, right, right_folder, b, right_rows = surface_run(options["candidate_report"])
    hashes = (a["export_manifest_sha256"], b["export_manifest_sha256"])
    manifest_paths = [a["export_manifest"], b["export_manifest"]]
    override = options.get("export_manifest")
    proof = {"reference_match": "same_export"}
    if hashes[0] == hashes[1]:
        # Either saved evaluation can still point to an available copy of a moved export.
        manifest = override or next((path for path in manifest_paths if Path(path).is_file()), manifest_paths[0])
        source = open_depth_export(manifest, hashes[0])
        exports = (source, source)
        content = read_json(source[0])
        manifests = (content, content)
    else:
        if override:
            checksum = digest(override)
            if checksum not in hashes:
                raise ValueError("Choose one of the original input exports with its matching manifest hash")
            manifest_paths[hashes.index(checksum)] = override
        exports = tuple(open_depth_export(path, expected) for path, expected in zip(manifest_paths, hashes))
        manifests = tuple(read_json(export[0]) for export in exports)
        try:
            ref_a, ref_b = (verified_heldout_reference(export[0], manifest, evaluation, depth_only=True)
                            for export, manifest, evaluation in zip(exports, manifests, (a, b)))
        except (OSError, KeyError, TypeError) as error:
            raise ValueError(f"Cross-export comparison requires verifiable held-out depth references: {error}") from error
        if ref_a != ref_b:
            raise ValueError("Cross-export surface comparison requires identical held-out depth, masks and camera calibration")
        proof.update(reference_match="identical_heldout_views",
                     heldout_reference_sha256=heldout_reference_digest(a["render_grid"], ref_a))
    _, root, groups, *_ = exports[0]
    labels = {record[0]["source"] for record in groups["test"]}
    for study, rows, export in zip((left, right), (left_rows, right_rows), exports):
        _, _, _, fit_ids, test_ids, transforms_hash, _ = export
        metrics = study["metrics"]
        if set(rows) != labels or metrics["fit_capture_ids"] != fit_ids or metrics["heldout_capture_ids"] != test_ids or metrics["transforms_sha256"] != transforms_hash:
            raise ValueError("A saved surface evaluation disagrees with its input captures or camera calibration")

    views, previews = [], []
    for index, record in enumerate(groups["test"]):
        frame, _, _, height, width = record
        label = frame["source"]
        checkpoint(f"Comparing surface depth: {label}", index / len(labels))
        first, second = left_rows[label], right_rows[label]
        row = {"view": label, "status": "unavailable", "baseline_status": first["status"], "candidate_status": second["status"]}
        baseline = saved_depth(left_folder, first, (height, width))
        candidate = saved_depth(right_folder, second, (height, width))
        if baseline is None or candidate is None:
            row["reason"] = first.get("reason") or second.get("reason") or "Saved surface depth is unavailable"
        else:
            reference = read_depth_view(root, record)
            row.update(common_depth(reference.depth, baseline, candidate, reference.mask))
            row.update(baseline_depth_sha256=first["depth_sha256"], candidate_depth_sha256=second["depth_sha256"])
            if row["common_depth_pixels"]:
                row["status"] = "measured"
            else:
                row["reason"] = "The two surfaces share no measured depth pixels"
            if row["reference_depth_pixels"]:
                preview = preview_paired_depth(reference.depth, baseline, candidate, reference.mask,
                    f"{index:06}-surface-depth.png", output)
                previews.append(dict(preview, label=label, file=preview["depth_file"]))
        views.append(row)
    measured = sum(row["status"] == "measured" for row in views)
    result = {"status": "ready" if measured == len(views) else "incomplete", "method": "Held-out surface depth comparison",
        "depth_only": True, "preferred_display": "depth", "views": views, "preview_frames": previews,
        "total": len(views), "measured": measured, "baseline_label": surface_label(left), "candidate_label": surface_label(right),
        "baseline_method": left["metrics"]["method"], "candidate_method": right["metrics"]["method"],
        "baseline_report": str(left_path), "candidate_report": str(right_path), "baseline_report_sha256": digest(left_path),
        "candidate_report_sha256": digest(right_path), "export_manifest_sha256": hashes[0],
        "export_manifest": str(exports[0][0]), "render_grid": a["render_grid"],
        "baseline_export_manifest": str(exports[0][0]), "candidate_export_manifest": str(exports[1][0]),
        "baseline_export_manifest_sha256": hashes[0], "candidate_export_manifest_sha256": hashes[1],
        "baseline_fit": fit_provenance(manifests[0]), "candidate_fit": fit_provenance(manifests[1]), **proof,
        "depth_policy": "Both RMSE values use the same valid reference pixels where both meshes predict depth."}
    return result, np.empty((0, 3)), np.empty((0, 3))
