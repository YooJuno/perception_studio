"""Trace perception failures and compare benchmark runs without changing inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from study_data import read_json
from study_pose_metrics import PoseMetrics
from study_progress import checkpoint, configure, watch_owner, write_worker_reply

KEYS = ("name", "scene", "sensor", "image", "instance", "object_id")


def case_key(row):
    return tuple(row[key] for key in KEYS)


def read_pinned_json(path, expected, label):
    with Path(path).open("rb") as stream:
        data = stream.read(128 * 1024 * 1024 + 1)
    if len(data) > 128 * 1024 * 1024:
        raise ValueError(f"{label} exceeds the 128 MiB report limit")
    checksum = hashlib.sha256(data).hexdigest()
    if expected and checksum != expected:
        raise ValueError(f"{label} changed after analysis. Restore the original file or analyze the benchmark again.")
    return data, json.loads(data), checksum


def require_case_identity(detail, row):
    dataset = detail.get("dataset", {})
    if not isinstance(dataset, dict) or any(dataset.get(key) != row[key] for key in KEYS):
        raise ValueError("Saved pose report does not match the benchmark case. Restore the matching case or analyze again.")


def read_benchmark(path, expected=None):
    if not Path(path).is_file():
        raise ValueError("Benchmark summary is missing. Open its original summary or a result bundle that includes it.")
    path = Path(path).resolve(strict=True)
    _, content, checksum = read_pinned_json(path, expected, "Benchmark summary")
    rows = content.get("cases")
    if not isinstance(rows, list) or not 0 < len(rows) <= 10000 or "summary" not in content:
        raise ValueError("Expected a bounded benchmark summary.json with cases and summary")
    indexed = {}
    for row in rows:
        key = case_key(row)
        if key in indexed:
            raise ValueError("Benchmark contains duplicate dataset cases")
        indexed[key] = row
    return path, content, indexed, checksum


def comparable(first, second):
    a, b = first.get("inputs"), second.get("inputs")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return "unverified_inputs"
    for key in ("color", "depth", "model"):
        if a.get("files", {}).get(key, {}).get("sha256") != b.get("files", {}).get(key, {}).get("sha256"):
            return "different_inputs"
        if not a.get("files", {}).get(key, {}).get("sha256"):
            return "unverified_inputs"
    for key in ("camera_matrix", "depth_scale_m", "model_scale_m", "mask_shape"):
        if key not in a or key not in b:
            return "unverified_inputs"
        if a.get(key) != b.get(key):
            return "different_inputs"
    return "same_rgbd_cad"


def analyze(options, output):
    path, benchmark, cases, checksum = read_benchmark(options["benchmark_summary"], options.get("benchmark_sha256"))
    reference_path, reference, prior, reference_checksum = None, None, {}, None
    if options.get("reference_summary"):
        reference_path, reference, prior, reference_checksum = read_benchmark(options["reference_summary"])
    rows, buckets = [], {}
    surface = PoseMetrics()
    all_keys = list(cases)
    all_keys.extend(key for key in prior if key not in cases)
    for key in all_keys:
        checkpoint(f"Analyzing saved benchmark case {len(rows) + 1}/{len(all_keys)}")
        current = cases.get(key)
        baseline = prior.get(key)
        row = {**dict(zip(KEYS, key)), "status": "missing_case", "report": ""}
        if current is not None:
            pose = current.get("foundationpose", {})
            pcl = current.get("pcl", {})
            iou = current.get("mask_iou")
            passed = bool(pose.get("within_20mm_15deg", False))
            if passed:
                status = "passed"
            elif "position_mm" not in pose:
                status = "missing_mask_or_inference"
            elif iou is not None and iou < .5:
                status = "segmentation_failure"
            else:
                status = "pose_failure"
            row.update(status=status, mask_iou=iou, foundationpose=pose, pcl=pcl,
                       reason=current.get("error", pose.get("error", "")))
            if current.get("report"):
                report = (path.parent / current["report"]).resolve()
                if not report.is_relative_to(path.parent):
                    raise ValueError("Benchmark case report escapes its run folder")
                if report.is_file():
                    try:
                        _, detail, case_checksum = read_pinned_json(report, current.get("report_sha256"), "Saved pose report")
                        require_case_identity(detail, row)
                    except (ValueError, OSError, TypeError) as error:
                        row.update(status="inconsistent_report", reason=str(error))
                        buckets[row["status"]] = buckets.get(row["status"], 0) + 1
                        rows.append(row)
                        continue
                    row.update(report=str(report), report_sha256=case_checksum)
                    row["symmetric_object"] = detail.get("reference", {}).get("object_has_symmetry", False)
                    row["surface_errors"] = surface.score(detail)
        if reference is not None:
            state = comparable(current, baseline) if current is not None and baseline is not None else "missing_case"
            row["comparison"] = state
            if baseline is not None:
                row["reference_foundationpose"] = baseline.get("foundationpose", {})
            if state == "same_rgbd_cad":
                original = baseline.get("foundationpose", {})
                estimate = current.get("foundationpose", {})
                if "position_mm" in original and "position_mm" in estimate:
                    row["position_change_mm"] = estimate["position_mm"] - original["position_mm"]
                    row["rotation_change_deg"] = estimate["rotation_deg"] - original["rotation_deg"]
        buckets[row["status"]] = buckets.get(row["status"], 0) + 1
        rows.append(row)
    metrics = {"status": "ready", "method": "dataset perception failure analysis", "total": len(rows),
        "buckets": buckets, "cases": rows, "benchmark_summary": str(path),
        "benchmark_sha256": checksum, "source_summary": benchmark["summary"],
        "classification_policy": "missing estimate; otherwise mask IoU <0.5 separates segmentation/pose failures; explanatory heuristic, not causal proof"}
    if reference is not None:
        metrics.update(reference_summary=str(reference_path), reference_sha256=reference_checksum,
                       reference_source_summary=reference["summary"],
                       comparable_cases=sum(row.get("comparison") == "same_rgbd_cad" for row in rows),
                       reference_policy="per-case deltas require identical RGB/depth/CAD hashes, intrinsics, scales and image grids; masks may differ")
    return metrics, np.empty((0, 3)), np.empty((0, 3))


def open_saved_case(row, output):
    path = Path(row["report"])
    if not path.is_file():
        raise ValueError("Saved pose report is missing. Open its result bundle or restore the case file.")
    data, detail, _ = read_pinned_json(path, row.get("report_sha256"), "Saved pose report")
    require_case_identity(detail, row)
    if detail.get("schema_version") != 1 or detail.get("units") != "meters":
        raise ValueError("Expected a saved benchmark pose report in meters")
    checkpoint("Opening verified benchmark case", 1.)
    path = output / "case-report.json"
    with path.open("xb") as stream:
        stream.write(data)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    configure(args.output)
    if args.worker:
        watch_owner(args.output)
    try:
        payload = {"report": str(open_saved_case(read_json(args.job), args.output))}
    except Exception as error:
        payload = {"error": str(error)}
    finally:
        configure(None)
    if args.worker:
        write_worker_reply(payload)
    else:
        print(json.dumps(payload, allow_nan=False))
    return int("error" in payload)


if __name__ == "__main__":
    raise SystemExit(main())
