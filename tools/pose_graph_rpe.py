"""Evaluate local drift before and after loop optimization with the original evo CLI."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .loop_validation import ReferenceRecordings
    from .mapping_evaluation import score_evo, write_tum
    from .pose_graph import write_worker_reply
    from .pose_graph_impact import read_graph
else:
    from loop_validation import ReferenceRecordings
    from mapping_evaluation import score_evo, write_tum
    from pose_graph import write_worker_reply
    from pose_graph_impact import read_graph

RELATIVE_TOLERANCE = .1
METRICS = (("translation_m", "trans_part"), ("rotation_deg", "angle_deg"))


def reference_runs(nodes, segments, references):
    for segment in segments:
        run = []
        for index in segment:
            recording, scene, frame, stamp, clock = nodes[index]
            _, pose, _ = references.resolve({"recording": recording, "scene": scene, "frame_id": frame,
                                             "timestamp_ns": stamp, "timestamp_domain": clock})
            if pose is None:
                if run:
                    yield run
                    run = []
            else:
                run.append((index, stamp, pose))
        if run:
            yield run


def write_poses(path, stamps, poses):
    xyz_quat = np.column_stack((poses[:, :3, 3], Rotation.from_matrix(poses[:, :3, :3]).as_quat()))
    write_tum(path, dict(zip(stamps, xyz_quat)), stamps)


def read_scored_pairs(result):
    with ZipFile(result) as archive:
        arrays = [np.load(BytesIO(archive.read(name)), allow_pickle=False)
                  for name in ("error_array.npy", "timestamps.npy")]
    errors, stamps = arrays
    if (errors.ndim != 1 or not len(errors) or errors.shape != stamps.shape or
            not np.isfinite(errors).all() or np.any(errors < 0) or not np.isfinite(stamps).all()):
        raise ValueError("evo did not return valid per-pair relative errors")
    return errors, stamps


def score_run(command, directory, run, initial, refined, distance):
    indices, stamps, reference = zip(*run)
    path = np.stack(reference)
    length = float(np.linalg.norm(np.diff(path[:, :3, 3], axis=0), axis=1).sum())
    if len(stamps) < 2 or length < distance * (1 - RELATIVE_TOLERANCE):
        return None
    if tuple(sorted(set(stamps))) != stamps:
        raise ValueError("Reference timestamps must be unique and increasing within an odometry segment")

    directory.mkdir()
    reference_path = directory / "reference.tum"
    write_poses(reference_path, stamps, path)
    scored, expected_times = {}, None
    delta = ("--delta", str(distance), "--delta_unit", "m", "--delta_tol", str(RELATIVE_TOLERANCE),
             "--all_pairs", "--pairs_from_reference")
    for name, poses in (("initial", initial), ("optimized", refined)):
        estimate = directory / f"{name}.tum"
        write_poses(estimate, stamps, poses[list(indices)])
        for key, relation in METRICS:
            output = directory / f"{name}-{key}.zip"
            try:
                score_evo(command, reference_path, estimate, output, "--pose_relation", relation, *delta, capture=True)
            except subprocess.CalledProcessError as problem:
                output_text = (problem.stdout or "") + (problem.stderr or "")
                if expected_times is None and "produced an empty index list" in output_text:
                    shutil.rmtree(directory)
                    return None
                raise ValueError(f"evo failed for {directory.name}: {output_text.strip() or problem}") from problem
            errors, pair_times = read_scored_pairs(output)
            if expected_times is not None and not np.array_equal(expected_times, pair_times):
                raise ValueError("The relative comparisons use different scan pairs")
            expected_times = pair_times
            scored[f"{name}_{key}"] = float(errors @ errors)
    return len(expected_times), scored, length


def choose_evo(binary_directory):
    search = str(binary_directory) if binary_directory is not None else None
    if binary_directory is None and (Path(sys.executable).parent / "evo_rpe").is_file():
        search = str(Path(sys.executable).parent)
    tool, package = (shutil.which(name, path=search) for name in ("evo_rpe", "evo"))
    if not tool or not package:
        raise ValueError("Install evo==1.38.3 in the Studio Python environment for relative evaluation")
    version = subprocess.check_output([package, "pkg", "--version"], text=True).strip()
    return tool, version


def evaluate(graph, destination, distance=5., evo_bin=None):
    if destination.exists():
        raise ValueError(f"Output already exists: {destination}")
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Relative evaluation needs a positive distance in metres")
    source = graph / "summary.json"
    nodes, segments, initial, optimized = read_graph(json.loads(source.read_text(encoding="utf-8")))
    tool, version = choose_evo(evo_bin)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".pose-graph-rpe-", dir=destination.parent))
    try:
        totals, details = {}, []
        for index, run in enumerate(reference_runs(nodes, segments, ReferenceRecordings()), 1):
            capture, scene, _, _, _ = nodes[run[0][0]]
            folder = f"segment-{index}"
            outcome = score_run(tool, staging / folder, run, initial, optimized, distance)
            context = {"recording": capture, "scene": scene, "matched_scans": len(run),
                       "first_timestamp_ns": run[0][1], "last_timestamp_ns": run[-1][1]}
            if outcome is None:
                details.append({**context, "pair_count": 0})
                continue
            count, squared, length = outcome
            details.append({**context, "pair_count": count, "source": folder, "reference_travel_m": length})
            total = totals.setdefault((capture, scene), {"pair_count": 0, **dict.fromkeys(squared, 0.)})
            total["pair_count"] += count
            for key, quantity in squared.items():
                total[key] += quantity
        evaluation = []
        for (capture, scene), values in totals.items():
            count = values["pair_count"]
            row = {"recording": capture, "scene": scene, "pair_count": count}
            row.update({f"{key}_rmse": float(np.sqrt(number / count))
                        for key, number in values.items() if key != "pair_count"})
            evaluation.append(row)
        result = {"schema_version": 1, "type": "PoseGraphRelativeErrors", "graph": str(source.resolve()),
                  "engine": f"evo {version}", "distance_m": distance, "relative_distance_tolerance": RELATIVE_TOLERANCE,
                  "segments": details, "recordings": evaluation}
        (staging / "relative-errors.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                      encoding="utf-8")
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--distance", type=float, default=5.)
    parser.add_argument("--evo-bin", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        result = evaluate(args.graph, args.output.resolve(), args.distance, args.evo_bin)
        if not args.worker:
            print(json.dumps(result["recordings"], allow_nan=False))
            return
        result.pop("segments")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        if not args.worker:
            parser.exit(1, f"Pose graph RPE: {error}\n")
        result = {"error": str(error)}
    write_worker_reply(result)


if __name__ == "__main__":
    main()
