"""Keep the normal fused detections and recover pedestrians from current RF-DETR masks."""

from collections import Counter, deque

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .driving_frustum import obstacle_returns
    from .pedestrian_depth_detection import recover_missed_depths
    from .pedestrian_label_recovery import ObstacleSweep
    from .pedestrian_mask_detection import MaskGeometry, nearby, new_pedestrians
    from .pedestrian_sparse_depth import recover_sparse_depths
else:
    from driving_frustum import obstacle_returns
    from pedestrian_depth_detection import recover_missed_depths
    from pedestrian_label_recovery import ObstacleSweep
    from pedestrian_mask_detection import MaskGeometry, nearby, new_pedestrians
    from pedestrian_sparse_depth import recover_sparse_depths


MAX_SWEEPS = 4
MAX_AGE_NS = 220_000_000
MIN_RECOVERY_SCORE = .45
BACKGROUND_RADIUS_M = 1.4
BACKGROUND_ANGLES = np.arange(36) * np.pi / 36
BACKGROUND_NORMALS = np.stack((np.cos(BACKGROUND_ANGLES), np.sin(BACKGROUND_ANGLES)))
BACKGROUND_OFFSETS = np.arange(-.38, .39, .08)


def has_planar_background(points, center):
    """Require a thin upright surface across the candidate and on both sides."""
    local = points - center
    local = local[(np.linalg.norm(local[:, :2], axis=1) < BACKGROUND_RADIUS_M) & (np.abs(local[:, 2]) < .78)]
    if len(local) < 12:
        return False
    normal = local[:, :2] @ BACKGROUND_NORMALS
    lateral = local[:, :2] @ np.stack((-BACKGROUND_NORMALS[1], BACKGROUND_NORMALS[0]))
    most = 0
    height = 0.
    for distance, along in zip(normal.T, lateral.T, strict=True):
        center_band, left, right = np.abs(along) < .35, along < -.48, along > .48
        for offset in BACKGROUND_OFFSETS:
            on_plane = np.abs(distance - offset) < .09
            count = np.count_nonzero(on_plane)
            if count <= most or count < .60 * len(local):
                continue
            groups = [local[on_plane & band, 2] for band in (center_band, left, right)]
            if min(map(len, groups)) < 3:
                continue
            span = min(np.ptp(group) for group in groups)
            if span >= .35:
                most, height = count, span
    return height >= .70


def planar_depth_rejections(scans, additions):
    if len(scans) < 3:
        return set()
    candidates = [box for box in additions if len(box["camera_evidence"]) == 1 and
                  box["depth_review"]["current_returns"] <= 4]
    if not candidates:
        return set()
    centers = np.asarray([box["center"] for box in candidates])
    low, high = centers[:, :2].min(axis=0) - BACKGROUND_RADIUS_M, centers[:, :2].max(axis=0) + BACKGROUND_RADIUS_M
    points = np.vstack([scan[((scan[:, :2] >= low) & (scan[:, :2] <= high)).all(axis=1)] for scan in scans])
    local = cKDTree(points[:, :2]).query_ball_point(centers[:, :2], BACKGROUND_RADIUS_M)
    return {id(box) for box, center, neighbors in zip(candidates, centers, local, strict=True)
            if has_planar_background(points[neighbors], center)}


class PedestrianMaskRecovery:
    def __init__(self):
        self.recent = deque(maxlen=MAX_SWEEPS)
        self.counts = Counter(mask=0, foreground=0, sparse=0, background_rejected=0)

    def recover(self, frame, points, fused, native, views, earlier, read_points):
        pose = frame["detector_from_lidar"]
        stamp = frame["timestamp_ns"]
        world = frame["world_from_lidar"]
        recent = tuple(reversed(self.recent))
        self.recent.append((stamp, world, points))
        if not any(view["detections"] for view in views):
            return [], []
        aligned_scans = [points]
        scans = [ObstacleSweep(0, *obstacle_returns(points, pose))]
        if earlier:
            for sweep in earlier:
                if not 0 < sweep.age_ns <= MAX_AGE_NS:
                    raise ValueError("RF-DETR recovery needs an earlier LiDAR sweep within 220 ms.")
                raw = read_points(dict(frame, cloud=sweep.path))
                aligned = sweep.align(raw)
                aligned_scans.append(aligned)
                scans.append(ObstacleSweep(sweep.age_ns, *obstacle_returns(aligned, pose)))
        else:
            for source_time, source_pose, scan in recent:
                age = stamp - source_time
                if not 0 < age <= MAX_AGE_NS:
                    break
                current_from_source = np.linalg.solve(world, source_pose)
                aligned = scan @ current_from_source[:3, :3].T + current_from_source[:3, 3]
                aligned_scans.append(aligned)
                scans.append(ObstacleSweep(age, *obstacle_returns(aligned, pose)))
        fixed = [box for box in fused if box["class_name"] == "pedestrian"]

        def separate(box):
            return all(not nearby(box["center"], other) for other in fixed)

        geometry = MaskGeometry(points, scans)
        masked = new_pedestrians(frame, points, fused, views, inspect=True, geometry=geometry)
        masks = [box for box in masked if separate(box)]
        depth = recover_missed_depths(frame, points, fused + masks, native, views, sweeps=scans, inspect=True,
                                     geometry=geometry)
        foreground = [box for box in depth if not box["occluded_depth"] and
                      box["confidence"] >= MIN_RECOVERY_SCORE and separate(box)]
        recovered = recover_sparse_depths(frame, points, fused + masks + foreground, views, scans,
                                          inspect=True, geometry=geometry)
        sparse = [box for box in recovered if box["confidence"] >= MIN_RECOVERY_SCORE]
        rejected = planar_depth_rejections(aligned_scans, foreground + sparse)
        foreground = [box for box in foreground if id(box) not in rejected]
        sparse = [box for box in sparse if id(box) not in rejected]
        self.counts.update(mask=len(masks), foreground=len(foreground), sparse=len(sparse), background_rejected=len(rejected))
        result = [dict(box, frustum=True) for box in masks + foreground + sparse]
        return result, [sweep.age_ns for sweep in scans[1:]]
