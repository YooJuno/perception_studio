"""Fuse timestamped GNSS antenna positions with a reviewed LiDAR pose graph."""

import argparse
from bisect import bisect_left
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

if __package__:
    from .loop_validation import ReferenceRecordings
    from .pose_graph import (POSITION_FACTOR_COST_TOLERANCE, POSITION_FACTOR_LINEAR_TOLERANCE,
                             graph_edges, loop_metrics, manifest_path, optimize, reference_metrics,
                             reference_positions, reviewed_candidates, write_graph, write_worker_reply)
    from .pose_graph_impact import read_graph
else:
    from loop_validation import ReferenceRecordings
    from pose_graph import (POSITION_FACTOR_COST_TOLERANCE, POSITION_FACTOR_LINEAR_TOLERANCE,
                            graph_edges, loop_metrics, manifest_path, optimize, reference_metrics,
                            reference_positions, reviewed_candidates, write_graph, write_worker_reply)
    from pose_graph_impact import read_graph


@dataclass(frozen=True)
class PositionFactors:
    pairs: np.ndarray
    fractions: np.ndarray
    antenna: np.ndarray
    observations: np.ndarray
    sigma: np.ndarray

    def predicted(self, poses):
        a, b = self.pairs.T
        t = self.fractions[:, None]
        left, right = poses[a, :3, :3], poses[b, :3, :3]
        relative = Rotation.from_matrix(left.transpose(0, 2, 1) @ right).as_rotvec()
        rotation = left @ Rotation.from_rotvec(relative * t).as_matrix()
        translation = poses[a, :3, 3] * (1 - t) + poses[b, :3, 3] * t
        return translation + (rotation @ self.antenna[:, :, None])[:, :, 0]

    def residual(self, poses):
        return (self.predicted(poses) - self.observations) / self.sigma


def associate_positions(nodes, groups, samples):
    captures = {}
    for group in groups:
        recording, scene, _, _, clock = nodes[group[0]]
        key = recording, scene, clock
        if any((nodes[index][0], nodes[index][1], nodes[index][4]) != key for index in group):
            raise ValueError("A pose graph segment crosses a recording or clock domain")
        stamps = [nodes[index][3] for index in group]
        if stamps != sorted(set(stamps)):
            raise ValueError("Pose graph segment timestamps must be unique and ordered")
        captures.setdefault(key, []).append((stamps, group))

    indexed = []
    seen = set()
    for row in samples:
        key = str(manifest_path(row["recording"])), row["scene"], row["timestamp_domain"]
        stamp = row["timestamp_ns"]
        if isinstance(stamp, bool) or not isinstance(stamp, int) or (key, stamp) in seen:
            raise ValueError("GNSS observations need unique integer timestamps per recording and clock")
        seen.add((key, stamp))
        candidates = [(stamps, group) for stamps, group in captures.get(key, ()) if stamps[0] <= stamp <= stamps[-1]]
        if not candidates:
            continue
        if len(candidates) != 1:
            raise ValueError("A GNSS fix overlaps multiple odometry segments")
        stamps, group = candidates[0]
        right = bisect_left(stamps, stamp)
        left = right if stamp == stamps[right] else right - 1
        fraction = 0. if left == right else (stamp - stamps[left]) / (stamps[right] - stamps[left])
        values = np.asarray([row[k] for k in ("lidar_to_antenna_m", "position_m", "sigma_m")], dtype=float)
        if values.shape != (3, 3) or not np.isfinite(values).all() or min(values[2]) <= 0:
            raise ValueError("GNSS position, antenna offset and positive uncertainty must be finite XYZ values")
        indexed.append((key, stamp, (group[left], group[right]), fraction, values))
    return captures, indexed


def outage_windows(captures, indexed, seconds):
    windows = {}
    if seconds == 0:
        return windows
    span = int(round(seconds * 1_000_000_000))
    for key in {row[0] for row in indexed}:
        low = min(stamps[0] for stamps, _ in captures[key])
        high = max(stamps[-1] for stamps, _ in captures[key])
        if span >= high - low:
            raise ValueError(f"The simulated outage is longer than the captured trajectory in {key[1]}")
        start = (low + high - span) // 2
        windows[key] = (start, start + span)
    return windows


def is_withheld(key, stamp, windows):
    interval = windows.get(key)
    return interval is not None and interval[0] <= stamp <= interval[1]


def position_factors(rows, minimum_sigma):
    if len(rows) < 3:
        raise ValueError("At least three associated GNSS positions outside the outage are required")
    _, _, pairs, fractions, values = zip(*rows)
    antenna, observations, sigma = np.stack(values).transpose(1, 0, 2)
    return PositionFactors(np.asarray(pairs), np.asarray(fractions), antenna, observations, np.maximum(sigma, minimum_sigma))


def initialize_world(poses, factors):
    predicted = factors.predicted(poses)
    observed = factors.observations
    weights = 1. / np.mean(factors.sigma**2, axis=1)
    weights /= weights.sum()
    src_mean, dst_mean = weights @ predicted, weights @ observed
    x, y = predicted - src_mean, observed - dst_mean
    u, spread, vh = np.linalg.svd((x * weights[:, None]).T @ y)
    if spread[1] <= max(1e-8, 1e-5 * spread[0]):
        raise ValueError("GNSS positions do not constrain a 3D alignment; include a route with a turn")
    reflection = np.diag([1., 1., np.linalg.det(u @ vh)])
    basis = (u @ reflection @ vh).T
    translation = dst_mean - basis @ src_mean

    def residual(delta):
        placed = Rotation.from_rotvec(delta[3:]).apply(predicted @ basis.T + translation - dst_mean)
        return ((placed + dst_mean + delta[:3] - observed) / factors.sigma).ravel()

    result = least_squares(residual, np.zeros(6), loss="huber", x_scale="jac")
    if not result.success:
        raise ValueError("GNSS alignment could not converge from the observed position pairs")
    change = Rotation.from_rotvec(result.x[3:]).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = change @ basis
    transform[:3, 3] = change @ (translation - dst_mean) + dst_mean + result.x[:3]
    return transform @ poses


def rmse(differences):
    return float(np.sqrt(np.mean(np.sum(differences**2, axis=1))))


def fixed_reference_checks(nodes, initial, optimized, windows, world):
    references = ReferenceRecordings()
    captures = {}
    for index, (recording, scene, frame, stamp, clock) in enumerate(nodes):
        _, reference, frame_world = references.resolve({"recording": recording, "scene": scene, "frame_id": frame,
                                                        "timestamp_ns": stamp, "timestamp_domain": clock})
        if reference is not None and frame_world == world:
            captures.setdefault((recording, scene, clock), []).append((stamp, index, reference[:3, 3]))
    results = []
    for key, matches in captures.items():
        stamps, ids, positions = zip(*sorted(matches))
        reference = np.stack(positions)
        before, after = [poses[list(ids), :3, 3] for poses in (initial, optimized)]
        checks = {"recording": key[0], "scene": key[1], "scans": len(ids),
                  "initial_rmse_m": rmse(before - reference), "fused_rmse_m": rmse(after - reference)}
        inside = [i for i, stamp in enumerate(stamps) if is_withheld(key, stamp, windows)]
        if inside:
            first, last = inside[0], inside[-1]
            relative = reference[last] - reference[first]
            checks["outage"] = {"scans": len(inside), "window_ns": windows[key],
                                "initial_rmse_m": rmse(before[inside] - reference[inside]),
                                "fused_rmse_m": rmse(after[inside] - reference[inside])}
            if last > first:
                checks["outage"].update(initial_drift_m=float(np.linalg.norm(before[last] - before[first] - relative)),
                                        fused_drift_m=float(np.linalg.norm(after[last] - after[first] - relative)))
        results.append(checks)
    return results


def fuse(graph, positions, destination, outage_seconds=0., minimum_sigma=.75):
    if destination.exists():
        raise ValueError(f"Output already exists: {destination}")
    if not np.isfinite([outage_seconds, minimum_sigma]).all() or outage_seconds < 0 or minimum_sigma <= 0:
        raise ValueError("Provide a nonnegative outage duration and positive GNSS uncertainty floor")
    started = time.monotonic()
    source = graph / "summary.json"
    report = json.loads(source.read_text(encoding="utf-8"))
    if not report.get("solver_success") or "gnss" in report:
        raise ValueError("Choose a completed LiDAR pose graph before GNSS fusion")
    nodes, groups, odometry_poses, baseline = read_graph(report)
    reviewed, digest = reviewed_candidates(Path(report["review"]))
    if report.get("review_sha256", digest) != digest or len(reviewed) != report["approved_loops"]:
        raise ValueError("Loop approvals changed since the LiDAR graph was saved")
    odometry, loops = graph_edges(odometry_poses, nodes, groups, [row for _, row in reviewed])
    noise = report["noise_scales"]
    sigmas = tuple(noise[key] for key in ("odometry_m", "odometry_rad", "loop_m", "loop_rad"))
    points_bytes = positions.read_bytes()
    points = json.loads(points_bytes)
    world = points.get("reference_world_frame")
    if (points.get("type") != "GnssPositionObservations" or points.get("schema_version") != 1 or
            not isinstance(world, str) or not world.strip() or not isinstance(points.get("observations"), list)):
        raise ValueError("Expected GNSS position observations in one named Cartesian navigation frame")

    captures, indexed = associate_positions(nodes, groups, points["observations"])
    windows = outage_windows(captures, indexed, outage_seconds)
    training = [row for row in indexed if not is_withheld(row[0], row[1], windows)]
    factors = position_factors(training, minimum_sigma)
    initialized = initialize_world(baseline, factors)
    refined, solver = optimize(initialized, odometry, loops, sigmas, factors)
    report.update(source_graph=str(source.resolve()), solver=report["solver"] + " with GNSS position factors",
                  initial_loop_errors=loop_metrics(initialized, loops), optimized_loop_errors=loop_metrics(refined, loops),
                  reference_position_checks=reference_metrics(reference_positions(nodes), initialized, refined),
                  solver_success=bool(solver.success), solver_message=str(solver.message), solver_cost=float(solver.cost),
                  solver_function_evaluations=solver.nfev, solver_optimality=float(solver.optimality),
                  solver_cost_relative_tolerance=POSITION_FACTOR_COST_TOLERANCE,
                  solver_linear_tolerance=POSITION_FACTOR_LINEAR_TOLERANCE,
                  elapsed_s=round(time.monotonic() - started, 3), gnss={
                      "observations": str(positions.resolve()), "observations_sha256": hashlib.sha256(points_bytes).hexdigest(),
                      "reference_world_frame": world, "source": points.get("source"), "used": len(training),
                      "withheld": len(indexed) - len(training), "unmatched": len(points["observations"]) - len(indexed),
                      "outage_seconds": outage_seconds, "minimum_sigma_m": minimum_sigma,
                      "initial_observation_rmse_m": rmse(factors.predicted(initialized) - factors.observations),
                      "fused_observation_rmse_m": rmse(factors.predicted(refined) - factors.observations),
                      "fixed_reference_checks": fixed_reference_checks(nodes, initialized, refined, windows, world),
                  })
    return write_graph(destination, report, nodes, groups, initialized, refined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--positions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--outage-seconds", type=float, default=0.)
    parser.add_argument("--minimum-sigma", type=float, default=.75)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        report = fuse(args.graph, args.positions, args.output.resolve(), args.outage_seconds, args.minimum_sigma)
        result = {key: report[key] for key in ("pose_count", "approved_loops", "solver_success", "solver_message",
                                               "initial_loop_errors", "optimized_loop_errors", "reference_position_checks", "gnss")}
        if not args.worker:
            print(json.dumps(result))
            return
    except (OSError, ValueError, KeyError) as error:
        if not args.worker:
            parser.exit(1, f"Pose graph GNSS: {error}\n")
        result = {"error": str(error)}
    write_worker_reply(result)


if __name__ == "__main__":
    main()
