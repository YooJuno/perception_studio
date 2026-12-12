"""Run a dataset-only geometry study and return a saved native-viewer report."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
import cv2

from study_data import load_views, read_json
from study_geometry import calibrate, registration, tsdf
from study_neural import evaluate_render, export_neural
from study_analysis import analyze
from study_bundle import bundle_adjustment
from study_point_render import render_baseline
from study_nerf import train_nerf
from study_render_compare import compare_renders
from study_surface_compare import compare_surface_depth
from study_nerf_surface import extract_nerf_surface
from study_nerf_surface_holdout import nerf_surface_holdout
from study_tsdf_holdout import tsdf_holdout
from study_3dgs_holdout import prepare_3dgs_holdout, import_3dgs_renders
from study_gaussian_cpu import run_gaussian_cpu
from study_guidance import evaluate_guidance
from study_fast_foundationstereo import run_fast_foundationstereo
from study_progress import configure, checkpoint, watch_owner, write_worker_reply


def _run(job_path, output):
    job = read_json(job_path)
    if job.get("schema_version") != 1 or job.get("units") != "meters":
        raise ValueError("Expected a dataset study job with schema_version 1 and units meters")
    options = job["dataset_study"]
    operation = options["operation"]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "report.json"
    if destination.exists():
        raise ValueError("Choose a new study output folder")
    configure(output)
    checkpoint("Preparing dataset study", 0.)
    started = time.perf_counter()
    if operation == "fast_foundationstereo":
        metrics, cloud, comparison, inputs = run_fast_foundationstereo(options, output)
    elif operation == "mapanything_reconstruction":
        from study_mapanything import reconstruct_mapanything
        views, inputs = load_views(options)
        metrics, cloud, comparison = reconstruct_mapanything(views, options, output)
    elif operation == "nerf_surface":
        metrics, cloud, comparison = extract_nerf_surface(options, output)
        inputs = {"source_report": str(Path(options["source_report"]).resolve())}
    elif operation == "nerf_surface_holdout":
        metrics, cloud, comparison = nerf_surface_holdout(options, output)
        inputs = {"source_report": str(Path(options["source_report"]).resolve()),
                  "export_manifest": metrics["evaluation"]["export_manifest"]}
    elif operation == "compare_renders":
        metrics, cloud, comparison = compare_renders(options, output)
        inputs = {key: str(Path(options[key]).resolve()) for key in ("baseline_report", "candidate_report")}
    elif operation == "compare_surface_depth":
        metrics, cloud, comparison = compare_surface_depth(options, output)
        inputs = {key: str(Path(options[key]).resolve()) for key in ("baseline_report", "candidate_report", "export_manifest") if key in options}
    elif operation in ("train_nerf", "render_nerf"):
        metrics, cloud, comparison = train_nerf(options, output)
        inputs = {"export_manifest": str(Path(options["export_manifest"]).resolve())}
    elif operation in ("train_gaussian_cpu", "render_gaussian_cpu"):
        metrics, cloud, comparison = run_gaussian_cpu(options, output)
        inputs = {"export_manifest": metrics["evaluation"]["export_manifest"]}
        if operation == "render_gaussian_cpu":
            inputs["source_report"] = str(Path(options["source_report"]).resolve())
    elif operation == "render_baseline":
        metrics, cloud, comparison = render_baseline(options, output)
        inputs = {"export_manifest": str(Path(options["export_manifest"]).resolve())}
    elif operation == "tsdf_holdout":
        metrics, cloud, comparison = tsdf_holdout(options, output)
        inputs = {"export_manifest": str(Path(options["export_manifest"]).resolve())}
    elif operation == "prepare_3dgs_holdout":
        metrics, cloud, comparison = prepare_3dgs_holdout(options, output)
        inputs = {"export_manifest": metrics["export_manifest"]}
    elif operation == "evaluate_3dgs_holdout":
        metrics, cloud, comparison = import_3dgs_renders(options, output)
        inputs = {"export_manifest": metrics["evaluation"]["export_manifest"],
                  "render_plan": metrics["render_plan"], "external_render_directory": str(Path(options["render_directory"]).resolve())}
    elif operation == "evaluate_guidance":
        metrics, cloud, comparison = evaluate_guidance(options, output)
        inputs = {"root": str(Path(options["root"]).resolve()), "scene": metrics["scene"], "capture": metrics["capture"]}
    elif operation == "analyze_perception":
        metrics, cloud, comparison = analyze(options, output)
        inputs = {key: str(Path(options[key]).resolve()) for key in ("benchmark_summary", "reference_summary") if key in options}
    elif operation == "evaluate_render":
        metrics, cloud, comparison = evaluate_render(options, output)
        inputs = {"export_manifest": str(Path(options["export_manifest"]).resolve()),
                  "render_directory": str(Path(options["render_directory"]).resolve())}
    else:
        # Validate operation before reading a potentially large dataset.
        functions = {"registration": registration, "tsdf": tsdf, "export_neural": export_neural,
                     "calibration": calibrate, "bundle_adjustment": bundle_adjustment}
        if operation not in functions:
            raise ValueError("Unsupported dataset study operation: " + str(operation))
        views, inputs = load_views(options)
        metrics, cloud, comparison = functions[operation](views, options, output)
    def preview(points):
        return points[::max(1, (len(points) + 11999) // 12000)].tolist()
    files = sorted(Path(__file__).parent.glob("*.py"))
    code = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
    preview_frame = "rectified_left_optical" if operation == "fast_foundationstereo" else "dataset_world"
    result = {"schema_version": 1, "units": "meters", "dataset_study": {
        "operation": operation, "dataset_only": True, "output": str(output), "metrics": metrics,
        "inputs": inputs, "options": options, "elapsed_ms": (time.perf_counter() - started) * 1000,
        "code_sha256": code, "runtime": {"python": sys.version, "numpy": np.__version__,
                                          "scipy": scipy.__version__, "opencv": cv2.__version__}},
        "study_preview": {"frame": preview_frame, "points_m": preview(cloud), "comparison_m": preview(comparison)}}
    temporary = output / "report.json.pending"
    try:
        temporary.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        checkpoint("Saving dataset study", 1.)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def run(job_path, output):
    try:
        return _run(job_path, output)
    finally:
        configure(None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker: watch_owner(args.output)
    try:
        payload = {"report": str(run(args.job, args.output))}
    except Exception as error:
        payload = {"error": str(error)}
    if args.worker:
        write_worker_reply(payload)
    else:
        print(json.dumps(payload, allow_nan=False))
    return int("error" in payload)


if __name__ == "__main__":
    raise SystemExit(main())
