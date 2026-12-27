"""Keep the normal fused detections and recover pedestrians from current RF-DETR masks."""

from collections import Counter, deque

import numpy as np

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


class PedestrianMaskRecovery:
    def __init__(self):
        self.recent = deque(maxlen=MAX_SWEEPS)
        self.counts = Counter(mask=0, foreground=0, sparse=0)

    def recover(self, frame, points, fused, native, views, earlier, read_points):
        pose = frame["detector_from_lidar"]
        stamp = frame["timestamp_ns"]
        world = frame["world_from_lidar"]
        recent = tuple(reversed(self.recent))
        self.recent.append((stamp, world, points))
        if not any(view["detections"] for view in views):
            return [], []
        scans = [ObstacleSweep(0, *obstacle_returns(points, pose))]
        if earlier:
            for sweep in earlier:
                if not 0 < sweep.age_ns <= MAX_AGE_NS:
                    raise ValueError("RF-DETR recovery needs an earlier LiDAR sweep within 220 ms.")
                raw = read_points(dict(frame, cloud=sweep.path))
                scans.append(ObstacleSweep(sweep.age_ns, *obstacle_returns(sweep.align(raw), pose)))
        else:
            for source_time, source_pose, scan in recent:
                age = stamp - source_time
                if not 0 < age <= MAX_AGE_NS:
                    break
                current_from_source = np.linalg.solve(world, source_pose)
                aligned = scan @ current_from_source[:3, :3].T + current_from_source[:3, 3]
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
        self.counts.update(mask=len(masks), foreground=len(foreground), sparse=len(sparse))
        result = [dict(box, frustum=True) for box in masks + foreground + sparse]
        return result, [sweep.age_ns for sweep in scans[1:]]
