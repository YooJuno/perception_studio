"""Measure how each approved loop affects a saved pose graph when held out."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .pose_graph import (DisconnectedGraph, align_components, graph_edges, loop_metrics, node_key,
                             optimize, reference_metrics, reference_positions, reviewed_candidates, write_worker_reply)
else:
    from pose_graph import (DisconnectedGraph, align_components, graph_edges, loop_metrics, node_key,
                            optimize, reference_metrics, reference_positions, reviewed_candidates, write_worker_reply)


def pose_matrices(rows, key):
    values = np.asarray([row[key] for row in rows], dtype=float)
    if (values.shape != (len(rows), 7) or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values[:, 3:], axis=1), 1., atol=1e-6)):
        raise ValueError(f"The graph has invalid {key} scan poses")
    poses = np.repeat(np.eye(4)[None], len(rows), axis=0)
    poses[:, :3, :3] = Rotation.from_quat(values[:, 3:]).as_matrix()
    poses[:, :3, 3] = values[:, :3]
    return poses


def read_graph(report):
    if report.get("type") != "LoopPoseGraph" or report.get("schema_version") != 1:
        raise ValueError("Expected a LoopPoseGraph report")
    rows = report.get("scan_poses", [])
    if len(rows) != report["pose_count"] or len(rows) < 2 or rows[0].get("segment_start") is not True:
        raise ValueError("Re-run pose optimization to include the source scan poses and segments")

    nodes, segments = [], []
    for index, row in enumerate(rows):
        if row["segment_start"]:
            segments.append([])
        nodes.append(node_key(row["recording"], row["scene"], row["frame_id"], row["timestamp_ns"],
                              row["timestamp_domain"]))
        segments[-1].append(index)
    if len(set(nodes)) != len(rows) or len(segments) != report["components_before_loops"]:
        raise ValueError("The graph scan identities or segments are inconsistent")
    initial, optimized = pose_matrices(rows, "initial"), pose_matrices(rows, "optimized")
    if "gnss" not in report and not np.allclose(initial[0], optimized[0], atol=1e-7):
        raise ValueError("The graph no longer shares a fixed first scan pose")
    return nodes, segments, initial, optimized


def leave_one_out(initial, baseline, segments, odometry, loops, sigmas, references, index):
    retained = loops[:index] + loops[index + 1:]
    try:
        aligned, _ = align_components(initial, segments, retained)
    except DisconnectedGraph:
        return {"status": "disconnects_graph"}

    fitted, solver = optimize(aligned, odometry, retained, sigmas)
    if not solver.success:
        return {"status": "solver_incomplete", "message": str(solver.message)}
    held_out = loop_metrics(fitted, [loops[index]])[0]
    shift = np.linalg.norm((baseline - fitted)[:, :3, 3], axis=1)
    quality = reference_metrics(references, baseline, fitted)
    for row in quality:
        row["all_loops_ape_rmse_m"] = row.pop("initialized_ape_rmse_m")
        row["without_candidate_ape_rmse_m"] = row.pop("optimized_ape_rmse_m")
    return {"status": "evaluated", "held_out_residual": held_out, "max_pose_shift_m": float(shift.max()),
            "reference_position_checks": quality}


def evaluate(graph, candidate=None):
    started = time.monotonic()
    summary = graph / "summary.json"
    report = json.loads(summary.read_text(encoding="utf-8"))
    if "gnss" in report:
        raise ValueError("Assess loop impact using the source LiDAR graph before GNSS fusion")
    nodes, segments, initial, baseline = read_graph(report)
    if not report["solver_success"]:
        raise ValueError("Complete pose optimization before measuring constraint impact")

    approved, digest = reviewed_candidates(Path(report["review"]))
    if report.get("review_sha256", digest) != digest or len(approved) != report["approved_loops"]:
        raise ValueError("Loop approvals changed since this graph was optimized")
    odometry, loops = graph_edges(initial, nodes, segments, [row for _, row in approved])
    for pose, key in ((initial, "initial_loop_errors"), (baseline, "optimized_loop_errors")):
        expected = report[key]
        measured = loop_metrics(pose, loops)
        if len(expected) != len(measured) or any(
                not np.isclose(row[metric], prior[metric], atol=1e-6)
                for row, prior in zip(measured, expected) for metric in row):
            raise ValueError("The approved constraints do not reproduce the saved graph residuals")
    scales = report["noise_scales"]
    sigmas = tuple(scales[key] for key in ("odometry_m", "odometry_rad", "loop_m", "loop_rad"))
    if not np.isfinite(sigmas).all() or min(sigmas) <= 0:
        raise ValueError("Graph noise scales must be finite and positive")

    selection = [(index, ordinal, row) for index, (ordinal, row) in enumerate(approved)
                 if candidate is None or ordinal == candidate]
    if not selection:
        raise ValueError("Choose an approved candidate from the saved graph")
    references = reference_positions(nodes)
    rows = []
    for index, ordinal, row in selection:
        diagnostic = leave_one_out(initial, baseline, segments, odometry, loops, sigmas, references, index)
        rows.append({"candidate": ordinal, "anchor_frame": row["anchor"]["frame_id"],
                     "query_frame": row["query"]["frame_id"], **diagnostic})
    return {"type": "LoopConstraintImpact", "schema_version": 1, "graph": str(summary.resolve()),
            "review_sha256": digest, "pose_count": len(nodes), "approved_loops": len(loops),
            "elapsed_s": round(time.monotonic() - started, 3), "candidates": rows}


def write_report(destination, result):
    if destination.exists():
        raise ValueError(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".loop-impact-", dir=destination.parent))
    try:
        (staging / "impact.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--candidate", type=int, help="Original review number. Default: analyze all approved candidates")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        result = evaluate(args.graph, args.candidate)
        write_report(args.output.resolve(), result)
        if not args.worker:
            print(f"Analyzed {len(result['candidates'])} approved loops in {result['elapsed_s']} s: {args.output / 'impact.json'}")
            return
    except (OSError, ValueError, KeyError) as error:
        if not args.worker:
            parser.exit(1, f"Loop impact: {error}\n")
        result = {"error": str(error)}
    write_worker_reply(result)


if __name__ == "__main__":
    main()
