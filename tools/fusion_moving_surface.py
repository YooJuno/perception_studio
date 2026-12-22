"""Time-align nuScenes returns to compare the same moving vehicle surfaces."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .fusion_vehicle_surface import SurfaceRange, inside_detection
    from .fusion_visibility import CORE, interval
    from .perception_data import rotation_xyzw
else:
    from fusion_vehicle_surface import SurfaceRange, inside_detection
    from fusion_visibility import CORE, interval
    from perception_data import rotation_xyzw


SWEEP_SECONDS = .05
MAX_MOVING_SPEED_MPS = 26.


def firing_offsets(rings):
    """Approximate the 20 Hz sweep clock from the untouched HDL-32E firing columns."""
    columns, remainder = divmod(len(rings), 32)
    if remainder or not 900 <= columns <= 1250 or not np.all(rings.reshape(-1, 32) == np.arange(32)):
        return None
    return np.repeat((np.arange(columns) / columns - 1.) * SWEEP_SECONDS, 32)


@dataclass
class TimedSweep:
    stamp: int
    offsets: np.ndarray
    origins: np.ndarray
    points: np.ndarray
    azimuth: np.ndarray
    rotation: np.ndarray
    origin: np.ndarray
    ego_speed: float

    @classmethod
    def from_poses(cls, stamp, points, offsets, pose, previous):
        if points is None or offsets is None or previous is None or len(points) != len(offsets):
            return None
        dt = (stamp - previous[0]) * 1.e-9
        if not .045 <= dt <= .70:
            return None
        pose = np.asarray(pose)
        origin = pose[:3, 3]
        ego_velocity = (origin - np.asarray(previous[1])[:3, 3]) / dt
        rotation = pose[:3, :3]
        azimuth = np.arctan2(points[:, 1], points[:, 0])
        # nuScenes positions have already been deskewed to the sweep reference pose.
        # The original ray still starts at the sensor position at its firing time.
        return cls(stamp, offsets, origin + offsets[:, None] * ego_velocity,
                   points @ rotation.T + origin, azimuth, rotation, origin,
                   float(np.linalg.norm(ego_velocity)))

    def camera_phase(self, view):
        delta = (view.stamp - self.stamp) * 1.e-9
        if not -.054 <= delta <= 0.:
            return None
        axial = view.projection[2, :3] @ self.rotation
        near_capture = np.abs(self.offsets - delta) < .004
        phase = angular_difference(self.azimuth[near_capture], np.arctan2(axial[1], axial[0]))
        return delta if np.any(np.abs(phase) <= .10) else None


def angular_difference(theta, center):
    offset = theta - center
    return np.arctan2(np.sin(offset), np.cos(offset))


@dataclass
class SurfaceReference:
    stamp: int
    points: np.ndarray
    size: np.ndarray
    rotation: np.ndarray
    view_direction: np.ndarray


def capture_reference(sweep, box, velocity):
    center = np.asarray(box["center"])
    rotation = rotation_xyzw(box["orientation_xyzw"])
    size = np.asarray(box["size"])
    speed = np.r_[velocity, 0.]
    toward_sensor = ((sweep.origin - center) @ rotation)[:2]
    distance = np.linalg.norm(toward_sensor)
    if not 2. <= distance <= 35.:
        return None
    offset = sweep.points - center - sweep.offsets[:, None] * speed
    local = offset @ rotation
    inside = np.all(np.abs(local) <= size * [.53, .53, .44], axis=1)
    if np.count_nonzero(inside) >= 10:
        return SurfaceReference(sweep.stamp, local[inside], size, rotation, toward_sensor / distance)
    return None


def align_reference(reference, box, returns, origin, axis):
    center = np.asarray(box["center"])
    rotation = rotation_xyzw(box["orientation_xyzw"])
    flip = np.dot(rotation[:, 0], reference.rotation[:, 0]) < 0.
    direction = ((origin - center) @ rotation)[:2]
    old_direction = -reference.view_direction if flip else reference.view_direction
    if (np.dot(old_direction, direction / np.linalg.norm(direction)) < .94 or
            np.max(np.abs(np.divide(reference.size, box["size"]) - 1.)) > .15):
        return None
    reference_points = reference.points * [-1., -1., 1.] if flip else reference.points
    reference_world = reference_points @ rotation.T
    current = returns - center
    tangent = np.array([-axis[1], axis[0]])
    old_cross = np.column_stack((reference_world[:, :2] @ tangent, reference_world[:, 2]))
    new_cross = np.column_stack((current[:, :2] @ tangent, current[:, 2]))
    distances, neighbors = cKDTree(old_cross).query(new_cross)
    _, reverse = cKDTree(new_cross).query(old_cross)
    pairs = (distances <= .27) & (reverse[neighbors] == np.arange(len(current)))
    if np.count_nonzero(pairs) < 5:
        return None
    span = float(np.ptp(new_cross[pairs, 0]))
    if span < .65:
        return None
    residuals = (current[pairs, :2] - reference_world[neighbors[pairs], :2]) @ axis
    return pairs, residuals, span


def measure(sweep, box, view, velocity, velocity_covariance, reference):
    camera_time = sweep.camera_phase(view)
    radial = np.subtract(box["center"], sweep.origin)
    distance = np.linalg.norm(radial[:2])
    if camera_time is None or not 2. <= distance <= 35.:
        return None
    axis = radial[:2] / distance
    speed = np.r_[velocity, 0.]
    half = np.asarray(box["size"]) * .5
    radius = np.linalg.norm(half) + SWEEP_SECONDS * (np.linalg.norm(speed) + sweep.ego_speed) + .4
    center = radial @ sweep.rotation
    angle = angular_difference(sweep.azimuth, np.arctan2(center[1], center[0]))
    selected = np.abs(angle) <= np.arcsin(radius / distance) if radius < distance else slice(None)
    points, origins, offsets = sweep.points[selected], sweep.origins[selected], sweep.offsets[selected]
    displacement = points - origins
    ranges = np.linalg.norm(displacement, axis=1)
    directions = np.divide(displacement, ranges[:, None], out=np.zeros_like(displacement), where=ranges[:, None] > .1)
    rotation = rotation_xyzw(box["orientation_xyzw"])
    local_origins = (origins - box["center"] - offsets[:, None] * speed) @ rotation
    local_rays = directions @ rotation
    _, _, intersect = interval(local_origins, local_rays, half * CORE)
    if np.count_nonzero(intersect) < 5:
        return None
    entry, exit_, _ = interval(local_origins[intersect], local_rays[intersect], half)
    points, offsets, ranges = points[intersect], offsets[intersect], ranges[intersect]
    inside = inside_detection(points + (camera_time - offsets)[:, None] * speed, view)
    residual = ranges - entry
    support = inside & (entry > 0.) & (residual >= -.50) & (ranges <= exit_ + .20)
    count = np.count_nonzero(support)
    if (count < 5 or np.count_nonzero(inside & (residual < -.50)) > count // 2 or
            np.count_nonzero(inside & (ranges > exit_ + .20)) > count // 2):
        return None

    matches = align_reference(reference, box, points[support] - offsets[support, None] * speed, sweep.origin, axis)
    if matches is None:
        return None
    pairs, corrections, span = matches
    median = float(np.median(corrections))
    mad = float(np.median(np.abs(corrections - median)))
    if abs(median) > .50 or mad > .24:
        return None
    point_age = float(-np.median(offsets[support][pairs]))
    speed_sigma = np.sqrt(axis @ velocity_covariance @ axis)
    sigma = float(max(.30, 1.4826 * mad, np.hypot(speed_sigma * point_age, .10)))
    return SurfaceRange(axis, median, sigma, len(corrections), span, point_age * 1.e3)
