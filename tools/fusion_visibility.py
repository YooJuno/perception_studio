"""Current-sweep visibility of tracked cuboids from the LiDAR origin."""
from dataclasses import dataclass
from math import asin, atan2, pi

import numpy as np

if __package__:
    from .perception_data import rotation_xyzw
else:
    from perception_data import rotation_xyzw


CORE = [.65, .65, .55]
SURFACE_MARGIN_M = .20


@dataclass(frozen=True)
class RaySupport:
    surface: int = 0
    blocked: int = 0
    through: int = 0


def interval(origin, directions, extent):
    """Ray/box slab test in box coordinates, including rays parallel to a face."""
    parallel = np.abs(directions) < 1.e-10
    valid = ~np.any(parallel & (np.abs(origin) > extent), axis=1)
    inverse = np.divide(1., directions, out=np.zeros_like(directions), where=~parallel)
    a = (-extent - origin) * inverse
    b = (extent - origin) * inverse
    entry = np.max(np.where(parallel, -np.inf, np.minimum(a, b)), axis=1)
    exit_ = np.min(np.where(parallel, np.inf, np.maximum(a, b)), axis=1)
    return entry, exit_, valid & (exit_ > np.maximum(0., entry))


class SweepVisibility:
    """Count only actual rays intersecting a box core. No return gives no evidence."""
    def __init__(self, points, world_from_lidar):
        points = np.asarray(points)
        if points.ndim != 2 or points.shape[1] < 3 or not np.isfinite(points[:, :3]).all():
            raise ValueError("Expected finite LiDAR XYZ returns")
        xyz = points[:, :3].astype(float, copy=False)
        ranges = np.linalg.norm(xyz, axis=1)
        usable = ranges > .1
        xyz = xyz[usable]
        ranges = ranges[usable]
        angles = np.arctan2(xyz[:, 1], xyz[:, 0])
        order = np.argsort(angles)
        self.angles = angles[order]
        self.ranges = ranges[order]
        self.directions = xyz[order] / self.ranges[:, None]
        world = np.asarray(world_from_lidar)
        self.rotation = world[:3, :3]
        self.origin = world[:3, 3]

    def rays(self, center, radius):
        distance = np.hypot(*center[:2])
        if distance <= radius:
            return self.ranges, self.directions
        yaw = atan2(center[1], center[0])
        span = asin(radius / distance)
        low, high = yaw - span, yaw + span
        if low < -pi or high > pi:
            # A box behind the LiDAR may straddle the -pi/pi seam.
            a, b = self.angles.searchsorted([low + 2*pi if low < -pi else low,
                                             high - 2*pi if high > pi else high])
            return (np.concatenate((self.ranges[a:], self.ranges[:b])),
                    np.concatenate((self.directions[a:], self.directions[:b])))
        a, b = self.angles.searchsorted([low, high])
        return self.ranges[a:b], self.directions[a:b]

    def box_rays(self, box, extent):
        center = np.subtract(box["center"], self.origin)
        return self.rays(center @ self.rotation, np.linalg.norm(extent))

    def depth_window(self, box, directions):
        center = np.subtract(box["center"], self.origin)
        axes = rotation_xyzw(box["orientation_xyzw"])
        origin = -center @ axes
        half = np.asarray(box["size"]) * .5
        if np.all(np.abs(origin) <= half):
            return np.zeros(len(directions), dtype=bool), np.empty(0), np.empty(0)
        # Disregard grazing rays near box edges, roof and road. Test the
        # full box for surface hits so a return at the facing side counts.
        local = directions @ (self.rotation.T @ axes)
        _, _, intersect = interval(origin, local, half * CORE)
        entry, exit_, _ = interval(origin, local[intersect], half)
        return intersect, entry, exit_

    def check(self, box):
        distances, directions = self.box_rays(box, np.asarray(box["size"]) * .5 * CORE)
        intersect, entry, exit_ = self.depth_window(box, directions)
        ranges = distances[intersect]
        blocked = int(np.count_nonzero(ranges < entry - SURFACE_MARGIN_M))
        through = int(np.count_nonzero(ranges > exit_ + SURFACE_MARGIN_M))
        return RaySupport(len(ranges) - blocked - through, blocked, through)

    def shared_surface_returns(self, first, second):
        """Count beams whose measured depth agrees with both cuboids."""
        ranges, directions = self.box_rays(first, np.asarray(first["size"]) * .5 * CORE)

        def supported(box):
            intersect, entry, exit_ = self.depth_window(box, directions)
            observed = ranges[intersect]
            compatible = (observed >= entry - SURFACE_MARGIN_M) & (observed <= exit_ + SURFACE_MARGIN_M)
            return np.flatnonzero(intersect)[compatible]

        return len(np.intersect1d(supported(first), supported(second), assume_unique=True))

    def shared_body_returns(self, first, second):
        """Count actual XYZ points in the middle 70% of both bodies."""
        def body(box):
            return np.asarray(box["size"]) * [.5, .5, .35]

        ranges, directions = self.box_rays(first, body(first))
        points = (ranges[:, None] * directions) @ self.rotation.T + self.origin
        for box in (first, second):
            local = (points - box["center"]) @ rotation_xyzw(box["orientation_xyzw"])
            points = points[np.all(np.abs(local) <= body(box), axis=1)]
        return len(points)
