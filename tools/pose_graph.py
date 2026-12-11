"""Optimize measured LiDAR odometry using explicitly approved loop constraints."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

POSITION_FACTOR_COST_TOLERANCE = 1e-5
POSITION_FACTOR_LINEAR_TOLERANCE = 1e-10

if __package__:
    from .loop_validation import ReferenceRecordings
    from .mapping_evaluation import read_estimate
    from .perception_data import rigid_transform
    from .research_results import records
else:
    from loop_validation import ReferenceRecordings
    from mapping_evaluation import read_estimate
    from perception_data import rigid_transform
    from research_results import records


class DisconnectedGraph(ValueError):
    pass


def reviewed_candidates(path):
    data = path.read_bytes()
    review = json.loads(data)
    if review.get("type") != "ReviewedLoopClosures" or review.get("schema_version") != 1:
        raise ValueError("Open the loop review in Studio and export its approval decisions first")
    original = review["original_review"]
    candidates, decisions = original["candidates"], review["decisions"]
    if (original.get("type") != "LoopClosureReview" or original.get("schema_version") != 1
            or not isinstance(candidates, list) or not isinstance(decisions, list)
            or len(decisions) != len(candidates)
            or any(value not in {"approved", "rejected", "unreviewed"} for value in decisions)):
        raise ValueError("The loop revision does not match its source candidates")
    accepted = [(index, row) for index, (row, decision) in enumerate(zip(candidates, decisions), 1)
                if decision == "approved"]
    if not accepted or [row for _, row in accepted] != review["approved_candidates"]:
        raise ValueError("No consistent approved loop selection was found")
    return accepted, hashlib.sha256(data).hexdigest()


def approved_edges(path):
    return [row for _, row in reviewed_candidates(path)[0]]


def manifest_path(path):
    path = Path(path).resolve()
    return path / "frames.jsonl" if path.is_dir() else path


def find_recordings(review, estimates):
    manifests = {manifest_path(candidate[key]["recording"])
                 for candidate in approved_edges(review) for key in ("anchor", "query")}
    timestamps = {manifest: {row["timestamp_ns"] for row in records(manifest)} for manifest in manifests}
    inputs = []
    for estimate in estimates:
        with estimate.open(newline="") as file:
            times = {int(row["timestamp_ns"]) for row in csv.DictReader(file)}
        matches = [manifest for manifest, known in timestamps.items() if times and times <= known]
        if len(matches) != 1:
            raise ValueError(f"{estimate.name} must match the scan timestamps of one reviewed recording")
        inputs.append((matches[0], estimate))
    return inputs


def node_key(recording, scene, frame, timestamp, clock):
    return str(manifest_path(recording)), scene, frame, int(timestamp), clock


def file_nodes(inputs):
    poses = []
    nodes = []
    groups = []
    existing = set()
    recordings = {}
    for source, trajectory in inputs:
        recording = manifest_path(source)
        if recording not in recordings:
            table = {}
            intervals = {}
            previous = {}
            for row in records(recording):
                timestamp = row["timestamp_ns"]
                if timestamp in table:
                    raise ValueError(f"Ambiguous scan timestamp in {recording.name}")
                table[timestamp] = row
                section = row["scene"], row["timestamp_domain"]
                if section in previous and previous[section] < timestamp:
                    intervals.setdefault(section, []).append(timestamp - previous[section])
                previous[section] = timestamp
            nominal = {section: float(np.median(values)) for section, values in intervals.items()}
            recordings[recording] = table, nominal
        table, nominal = recordings[recording]
        trajectory = Path(trajectory).resolve()
        accepted, messages = read_estimate(trajectory, table, False)
        if not accepted:
            raise ValueError(f"No accepted odometry poses in {trajectory}")
        previous_stamp, previous_section = None, None
        for stamp, pose in accepted.items():
            row = table[stamp]
            section = row["scene"], row["timestamp_domain"]
            if not section[1]:
                raise ValueError("Prepared scans need a timestamp domain")
            origin = messages[stamp]["status"] == "Origin"
            break_in_recording = previous_stamp is None or previous_section != section
            if not break_in_recording:
                if stamp <= previous_stamp:
                    raise ValueError(f"Trajectory poses must be in capture order: {trajectory}")
                break_in_recording = stamp - previous_stamp > 3 * nominal.get(section, 0)
            if origin or break_in_recording:
                groups.append([])
            key = node_key(recording, row["scene"], row["frame"], stamp, row["timestamp_domain"])
            if key in existing:
                raise ValueError("Two input trajectories contain the same prepared scan")
            existing.add(key)
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
            matrix[:3, 3] = pose[:3]
            groups[-1].append(len(nodes))
            poses.append(matrix)
            nodes.append(key)
            previous_stamp, previous_section = stamp, section
    if len(poses) < 2:
        raise ValueError("The pose graph needs at least two scans")
    return np.stack(poses), nodes, groups


def endpoint_key(endpoint):
    return node_key(endpoint["recording"], endpoint["scene"], endpoint["frame_id"],
                    endpoint["timestamp_ns"], endpoint["timestamp_domain"])


def graph_edges(poses, nodes, groups, approved):
    node_indices = {key: index for index, key in enumerate(nodes)}
    odometry = [(a, b, np.linalg.solve(poses[a], poses[b]))
                for group in groups for a, b in zip(group, group[1:])]
    loops = []
    pairs = set()
    for row in approved:
        try:
            a, b = (node_indices[endpoint_key(row[key])] for key in ("anchor", "query"))
        except KeyError as error:
            raise ValueError("An approved loop endpoint is missing from the supplied trajectories") from error
        pair = frozenset((a, b))
        if a == b or pair in pairs:
            raise ValueError("An approved loop joins a scan to itself or repeats a constraint")
        pairs.add(pair)
        loops.append((a, b, rigid_transform(row["T_anchor_lidar_from_query_lidar"])))
    return odometry, loops


def align_components(poses, groups, loops):
    component = {node: index for index, group in enumerate(groups) for node in group}
    corrected = poses.copy()
    placed = {0}
    seeds = []
    while len(placed) < len(groups):
        for index, (a, b, transform) in enumerate(loops):
            ca, cb = component[a], component[b]
            if (ca in placed) == (cb in placed):
                continue
            if cb in placed:
                a, b, ca, cb, transform = b, a, cb, ca, np.linalg.inv(transform)
            alignment = corrected[a] @ transform @ np.linalg.inv(poses[b])
            corrected[groups[cb]] = alignment @ poses[groups[cb]]
            placed.add(cb)
            seeds.append(index)
        if not seeds or not any((component[a] in placed) != (component[b] in placed) for a, b, _ in loops):
            if len(placed) < len(groups):
                raise DisconnectedGraph("Approved loop constraints leave trajectory components disconnected")
    return corrected, seeds


def edge_errors(poses, edges):
    a, b, expected = edges
    relative_rotation = poses[a, :3, :3].transpose(0, 2, 1) @ poses[b, :3, :3]
    relative_translation = (poses[a, :3, :3].transpose(0, 2, 1)
                            @ (poses[b, :3, 3] - poses[a, :3, 3])[:, :, None])[:, :, 0]
    rotation_delta = expected[:, :3, :3].transpose(0, 2, 1) @ relative_rotation
    return relative_translation - expected[:, :3, 3], Rotation.from_matrix(rotation_delta).as_rotvec()


def optimize(initial, odometry, loops, sigmas, position_factors=None):
    combined = odometry + loops
    a = np.array([row[0] for row in combined], dtype=int)
    b = np.array([row[1] for row in combined], dtype=int)
    expected = np.stack([row[2] for row in combined])
    scale = np.array([[sigmas[0]]*3 + [sigmas[1]]*3] * len(odometry)
                     + [[sigmas[2]]*3 + [sigmas[3]]*3] * len(loops))
    first_variable = 1 if position_factors is None else 0
    position_pairs = () if position_factors is None else position_factors.pairs
    columns = 6 * (len(initial) - first_variable)
    blocks = lil_matrix((6*len(a) + 3*len(position_pairs), columns), dtype=bool)
    for edge, pair in enumerate(zip(a, b)):
        for index in pair:
            if index >= first_variable:
                start = 6 * (index - first_variable)
                blocks[6*edge:6*(edge+1), start:start + 6] = True
    for edge, pair in enumerate(position_pairs):
        row = 6 * len(a) + 3 * edge
        for index in pair:
            blocks[row:row + 3, 6*index:6*(index + 1)] = True

    def corrected(values):
        delta = values.reshape(-1, 6)
        result = initial.copy()
        result[first_variable:, :3, :3] = Rotation.from_rotvec(delta[:, 3:]).as_matrix() @ initial[first_variable:, :3, :3]
        result[first_variable:, :3, 3] += delta[:, :3]
        return result

    def residual(values):
        poses = corrected(values)
        translation, rotation = edge_errors(poses, (a, b, expected))
        relative = (np.c_[translation, rotation] / scale).ravel()
        if position_factors is None:
            return relative
        return np.concatenate((relative, position_factors.residual(poses).ravel()))

    # Overlapping LIO trajectories can start far from a shared alignment.
    # Let robust loop residuals settle while retaining cost-based early stopping.
    options = {"max_nfev": 400, "ftol": 1e-6}
    if position_factors is not None:
        # The absolute factors sparsely constrain the common frame. Resolve
        # the weak global directions more accurately in the linear solve.
        options.update(max_nfev=1100, ftol=POSITION_FACTOR_COST_TOLERANCE,
                       tr_options={"atol": POSITION_FACTOR_LINEAR_TOLERANCE,
                                   "btol": POSITION_FACTOR_LINEAR_TOLERANCE, "maxiter": 3000})
    result = least_squares(residual, np.zeros(columns), jac_sparsity=blocks.tocsr(),
                           loss="huber", x_scale="jac", xtol=1e-7, **options)
    if not np.isfinite(result.x).all() or result.status < 0:
        raise ValueError(f"Pose graph solve failed: {result.message}")
    return corrected(result.x), result


def loop_metrics(poses, loops):
    if not loops:
        return []
    a = np.array([row[0] for row in loops], dtype=int)
    b = np.array([row[1] for row in loops], dtype=int)
    translation, rotation = edge_errors(poses, (a, b, np.stack([row[2] for row in loops])))
    return [{"translation_m": float(t), "rotation_deg": float(r)}
            for t, r in zip(np.linalg.norm(translation, axis=1), np.degrees(np.linalg.norm(rotation, axis=1)))]


def reference_positions(nodes):
    recordings = ReferenceRecordings()
    scenes, worlds = {}, {}
    for index, (recording, scene, frame, stamp, clock) in enumerate(nodes):
        _, pose, world = recordings.resolve({"recording": recording, "scene": scene, "frame_id": frame,
                                             "timestamp_ns": stamp, "timestamp_domain": clock})
        if pose is not None:
            match = (index, pose[:3, 3])
            scenes.setdefault((recording, scene), []).append(match)
            if world:
                worlds.setdefault(world, {}).setdefault((recording, scene), []).append(match)
    groups = [({"recording": recording, "scene": scene}, matches) for (recording, scene), matches in scenes.items()]
    for world, captures in worlds.items():
        if len(captures) > 1:
            groups.append(({"scene": world, "scope": "shared_world",
                            "recordings": sorted({recording for recording, _ in captures})},
                           [match for matches in captures.values() for match in matches]))
    references = []
    for metadata, matches in groups:
        indices, points = zip(*matches)
        reference = np.stack(points)
        dst = reference - reference.mean(axis=0)
        if len(indices) < 3 or np.linalg.matrix_rank(dst) < 2:
            continue
        references.append((metadata, np.array(indices), dst))
    return references


def reference_metrics(references, initial, optimized):
    results = []
    for metadata, indices, dst in references:

        def ape(poses):
            estimate = poses[indices, :3, 3]
            src = estimate - estimate.mean(axis=0)
            u, _, vh = np.linalg.svd(src.T @ dst)
            fix = np.diag([1., 1., np.linalg.det(u @ vh)])
            aligned = src @ (u @ fix @ vh)
            return float(np.sqrt(np.mean(np.sum((aligned - dst)**2, axis=1))))

        results.append({**metadata, "matched_scans": len(indices),
                        "initialized_ape_rmse_m": ape(initial), "optimized_ape_rmse_m": ape(optimized)})
    return results


def execute(review, inputs, destination, sigmas):
    if destination.exists():
        raise ValueError(f"Output already exists: {destination}")
    if not np.isfinite(sigmas).all() or min(sigmas) <= 0:
        raise ValueError("Graph noise scales must be finite and positive")
    start = time.monotonic()
    accepted, review_hash = reviewed_candidates(review)
    poses, nodes, groups = file_nodes(inputs)
    odometry, loops = graph_edges(poses, nodes, groups, [row for _, row in accepted])
    initial, seeds = align_components(poses, groups, loops)
    refined, solver = optimize(initial, odometry, loops, sigmas)
    summary = {
        "schema_version": 1, "type": "LoopPoseGraph", "review": str(review.resolve()),
        "review_sha256": review_hash,
        "solver": f"SciPy {scipy_version} least_squares (sparse TRF, Huber)",
        "trajectory_inputs": [{"recording": str(manifest_path(source)), "trajectory": str(Path(csv_path).resolve())}
                              for source, csv_path in inputs],
        "pose_count": len(poses), "components_before_loops": len(groups),
        "sequential_edges": len(odometry), "approved_loops": len(loops), "alignment_seed_loops": seeds,
        "noise_scales": {"odometry_m":sigmas[0], "odometry_rad":sigmas[1], "loop_m":sigmas[2], "loop_rad":sigmas[3]},
        "initial_loop_errors": loop_metrics(initial, loops), "optimized_loop_errors": loop_metrics(refined, loops),
        "reference_position_checks": reference_metrics(reference_positions(nodes), initial, refined),
        "solver_success": bool(solver.success), "solver_message": solver.message, "solver_cost": float(solver.cost),
    }
    summary["elapsed_s"] = round(time.monotonic() - start, 3)
    return write_graph(destination, summary, nodes, groups, initial, refined)


def write_graph(destination, summary, nodes, groups, initial, refined):
    rotations = [Rotation.from_matrix(trajectory[:, :3, :3]).as_quat() for trajectory in (initial, refined)]
    pose_rows = [np.column_stack((trajectory[:, :3, 3], rotation)).tolist()
                 for trajectory, rotation in zip((initial, refined), rotations)]
    segment_starts = {group[0] for group in groups}
    summary["scan_poses"] = [
        {"recording": recording, "scene": scene, "frame_id": frame, "timestamp_ns": stamp,
         "timestamp_domain": clock, "segment_start": i in segment_starts,
         "initial": pose_rows[0][i], "optimized": pose_rows[1][i]}
        for i, (recording, scene, frame, stamp, clock) in enumerate(nodes)
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".pose-graph-", dir=destination.parent))
    try:
        for name, trajectory in zip(("initial", "optimized"), pose_rows):
            with (staging / f"{name}.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("frame", "timestamp_ns", "status", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw",
                                 "recording", "scene", "frame_id", "timestamp_domain"))
                for i, ((recording, scene, frame, stamp, clock), pose) in enumerate(zip(nodes, trajectory)):
                    writer.writerow((i+1, stamp, "Origin" if i in segment_starts else "Registered", *pose,
                                     recording, scene, frame, clock))
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--trajectory", action="append", nargs=2, metavar=("RECORDING", "CSV"))
    group.add_argument("--estimate", action="append", type=Path, help="Match trajectory by exact scan timestamps")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--noise", nargs=4, type=float, default=(.10, .03, .25, .06),
                        metavar=("ODOM_M", "ODOM_RAD", "LOOP_M", "LOOP_RAD"))
    args = parser.parse_args()
    try:
        inputs = args.trajectory or find_recordings(args.review, args.estimate)
        result = execute(args.review, inputs, args.output.resolve(), args.noise)
        payload = {key: result[key] for key in ("pose_count", "approved_loops", "solver_success", "solver_message",
                   "reference_position_checks", "elapsed_s", "initial_loop_errors", "optimized_loop_errors")}
        if not args.worker:
            print(json.dumps(payload))
            return
    except (OSError, ValueError, KeyError) as error:
        if not args.worker:
            parser.exit(1, f"Pose graph: {error}\n")
        payload = {"error": str(error)}
    write_worker_reply(payload)


def write_worker_reply(payload):
    message = json.dumps(payload, allow_nan=False).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<I", len(message)) + message)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
