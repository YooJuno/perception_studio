"""Offline cross-scan verification of weak pedestrian tracks in world space."""
from collections import defaultdict
from math import ceil, dist

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .fusion_static import image_support
    from .fusion_tracker import transform_box
    from .fusion_visibility import SweepVisibility
    from .perception_data import rotation_xyzw
else:
    from fusion_static import image_support
    from fusion_tracker import transform_box
    from fusion_visibility import SweepVisibility
    from perception_data import rotation_xyzw


def surface_points(sensor, box):
    """Collect visible returns away from the ground and the top face."""
    rays = sensor.check(box)
    if rays.surface < 2 or rays.blocked > rays.surface:
        return None
    half = np.asarray(box["size"]) * [.62, .62, .40]
    offset = np.subtract(box["center"], sensor.origin)
    ranges, directions = sensor.rays(offset @ sensor.rotation, np.linalg.norm(half))
    points = (directions * ranges[:, None]) @ sensor.rotation.T
    delta = (points - offset) @ rotation_xyzw(box["orientation_xyzw"])
    points = points[np.all(np.abs(delta) < half, axis=1)]
    if len(points) < 4:
        return None
    return points[::ceil(len(points) / 96)] + sensor.origin


def repeated_surfaces(samples):
    """A surface must recur in two other scans at least one second away."""
    trees = [(stamp, cKDTree(points)) for stamp, points in samples]
    count = 0
    for stamp, points in samples:
        hits = 0
        for other, tree in trees:
            if abs(stamp - other) < 1_000_000_000:
                continue
            distances = tree.query(points, distance_upper_bound=.12)[0]
            if np.count_nonzero(np.isfinite(distances)) > .30 * len(points):
                hits += 1
                if hits == 2:
                    count += 1
                    break
    return count


class SurfaceReview:
    """Retain raw observations for short, uncertain tracks only. No reference labels."""
    def __init__(self):
        self.protected = set()
        self.samples = defaultdict(list)

    def observe(self, stamp, tracks, world, ego_xy, cameras, points):
        sensor = None
        local = np.linalg.inv(world)
        for box in tracks:
            key = box["id"]
            if box["class_name"] != "pedestrian" or box["coasting"] or key in self.protected:
                continue
            sample = transform_box(box, local)
            if (not cameras or points is None or dist(sample["center"][:2], ego_xy) > 30. or
                    box["confidence"] >= .90 or len(self.samples[key]) >= 64):
                self.protected.add(key)
                self.samples.pop(key, None)
                continue
            support = image_support(sample, cameras)
            if sensor is None:
                sensor = SweepVisibility(points, world)
            cloud = surface_points(sensor, box) if support is not None else None
            self.samples[key].append((stamp, support, cloud))

    def candidates(self):
        findings = {}
        for key, observations in self.samples.items():
            visible = [(stamp, cloud) for stamp, _, cloud in observations if cloud is not None]
            positive = sum(score is not None and score >= .03 for _, score, _ in observations)
            if len(visible) < 5 or 4 * len(visible) < 3 * len(observations) or 4 * positive > len(visible):
                continue
            repeated = repeated_surfaces(visible)
            if repeated >= 4 and 2 * repeated >= len(visible):
                findings[key] = dict(observed=len(observations), visible=len(visible), repeated=repeated,
                                     camera_support=positive)
        return findings

    def finish(self, groups, stats, *, retain=False):
        """Keep filtered tracks available to the reviewer, outside scored results."""
        rejected = self.candidates()
        stats["surface_review"] = rejected
        if rejected:
            for group in groups:
                if retain:
                    for box in group:
                        if box["id"] in rejected:
                            box["surface_review"] = rejected[box["id"]]
                else:
                    group[:] = [box for box in group if box["id"] not in rejected]
        self.samples.clear()
        self.protected.clear()
