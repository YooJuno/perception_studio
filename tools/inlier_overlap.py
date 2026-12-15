"""Post-search surface agreement on two LiDAR keyframes using independent reference poses."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

VOXEL_M = 0.5
SUPPORT_M = 0.75
MIN_RANGE_M = 3.0
MAX_RANGE_M = 50.0


def pose(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all() or abs(np.linalg.norm(values[3:]) - 1.0) > 1e-5:
        raise ValueError("Invalid revisit pose")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
    matrix[:3, 3] = values[:3]
    return matrix


def sample(points):
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("Expected XYZ scan points")
    squared = np.einsum("ij,ij->i", xyz, xyz)
    xyz = xyz[(squared >= MIN_RANGE_M**2) & (squared <= MAX_RANGE_M**2)]
    if not len(xyz):
        return np.empty((0, 3))
    # One centroid per occupied local cell, independent of beam density.
    dim = int(2 * MAX_RANGE_M / VOXEL_M) + 1
    coords = np.floor((xyz + MAX_RANGE_M) / VOXEL_M).astype(np.int64)
    keys = coords @ [dim * dim, dim, 1]
    _, inverse, count = np.unique(keys, return_inverse=True, return_counts=True)
    return np.stack([np.bincount(inverse, weights=v) / count for v in xyz.T], axis=1)


def direction_difference(a, q):
    """Absolute wrapped heading difference, measured in the reference horizontal plane."""
    u, v = a[:2, 0], q[:2, 0]
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-6:
        return None
    return float(np.rad2deg(np.arctan2(abs(u[0] * v[1] - u[1] * v[0]), u @ v)))


def compare(a, q, reference, odometry):
    relative = np.linalg.solve(reference[0], reference[1])
    error = np.linalg.solve(relative, np.linalg.solve(odometry[0], odometry[1]))
    result = dict(
        reference_transform=relative.tolist(),
        heading_deg=direction_difference(*reference),
        distance_m=float(np.linalg.norm(relative[:3, 3])),
        odometry_error_m=float(np.linalg.norm(error[:3, 3])),
        odometry_error_deg=float(np.rad2deg(Rotation.from_matrix(error[:3, :3]).magnitude())),
        anchor_cells=len(a),
        query_cells=len(q),
    )
    if not len(a) or not len(q):
        return dict(result, overlap=None)
    placed = q @ relative[:3, :3].T + relative[:3, 3]

    def count_hits(points, target):
        distances = cKDTree(target).query(points, distance_upper_bound=np.nextafter(SUPPORT_M, np.inf))[0]
        return int(np.count_nonzero(distances <= SUPPORT_M))

    a_hits, q_hits = count_hits(a, placed), count_hits(placed, a)
    return dict(
        result,
        anchor_supported=a_hits,
        query_supported=q_hits,
        overlap=0.5 * (a_hits / len(a) + q_hits / len(q)),
    )


def measure(pairs, read):
    @lru_cache(maxsize=16)
    def cloud(index):
        return sample(read(index))

    rows = []
    for pair in pairs:
        anchor, query = pair["anchor"], pair["query"]
        points = [cloud(r["index"]) for r in (anchor, query)]
        reference = [pose(r["truth"]) for r in (anchor, query)]
        odometry = [pose(r["estimate"]) for r in (anchor, query)]
        result = compare(*points, reference, odometry)
        for key, endpoint in (("anchor", anchor), ("query", query)):
            result[key] = {k: endpoint[k] for k in ("timestamp_ns", "session_frame", "frame_id")}
        if pair["crosses_gap"]:
            # A registration reset invalidates relative odometry across the break.
            result["odometry_error_m"] = result["odometry_error_deg"] = None
        rows.append(dict(result, stage=pair["stage"], crosses_gap=pair["crosses_gap"]))
    return dict(
        schema_version=1,
        voxel_m=VOXEL_M,
        support_m=SUPPORT_M,
        min_range_m=MIN_RANGE_M,
        max_range_m=MAX_RANGE_M,
        rows=rows,
    )


def main():
    from inlier.eval.datasets.generic import Generic_Handler

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reader = Generic_Handler(verbose=False, bin_cols=4)
    scans = reader.list_scan_files(args.recording)
    pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
    result = measure(pairs, lambda i: reader.load_scan_file(scans[i]))
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
