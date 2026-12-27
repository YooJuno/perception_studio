"""Causal camera-guided pedestrian proposals from a short history of LiDAR returns."""

from collections import deque
from dataclasses import dataclass
from math import atan2, cos, sin

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .driving_frustum import SHAPES, obstacle_returns
    from .perception_data import _rotation_quaternion, rotation_xyzw
    from .surround_depth import project
else:
    from driving_frustum import SHAPES, obstacle_returns
    from perception_data import _rotation_quaternion, rotation_xyzw
    from surround_depth import project


MAX_AGE_S = .36
HISTORY_SWEEPS = 3
MAX_SPEED_MPS = 2.7
MAX_CURRENT_RETURNS = 6
MIN_IMAGE_SCORE = .60
MIN_HISTORY_SCORE = .50
TRACK_MEMORY_NS = 750_000_000


def transform_points(points, pose):
    return np.asarray(points) @ pose[:3, :3].T + pose[:3, 3]


@dataclass(frozen=True)
class Observation:
    camera: str
    bounds: tuple
    score: float
    center: np.ndarray
    points: np.ndarray
    height: float
    yaw: float


@dataclass(frozen=True)
class Sweep:
    index: int
    timestamp: int
    observations: tuple
    world: np.ndarray | None = None
    tree: cKDTree | None = None


@dataclass(frozen=True)
class TrackAnchor:
    timestamp: int
    camera_timestamp: int | None
    center: np.ndarray
    velocity: np.ndarray
    height: float
    yaw: float
    confidence: float
    measurements: int


def image_overlap(a, b):
    left, top = np.maximum(a[:2], b[:2])
    right, bottom = np.minimum(a[2:], b[2:])
    intersection = max(0., right - left) * max(0., bottom - top)
    area_a, area_b = [(r - l) * (bot - t) for l, t, r, bot in (a, b)]
    return intersection / (area_a + area_b - intersection)


def scene_observations(frame, scan, cameras, people, obstacles=None):
    shape = SHAPES["pedestrian"]
    detector_pose = frame["detector_from_lidar"]
    world_from_detector = frame["world_from_lidar"] @ np.linalg.inv(detector_pose)
    points, aligned, floors = obstacles if obstacles is not None else obstacle_returns(scan, detector_pose)
    found = []
    for camera, detections in zip(cameras, people, strict=True):
        if not detections:
            continue
        pixels = project(points, camera, with_indices=True)
        if not len(pixels):
            continue
        intrinsics = camera["K"]
        detector_from_camera = detector_pose @ np.linalg.inv(camera["T_camera_source"])
        width, height = camera["image_size"]
        u, v, depth = pixels[:, :3].T
        for detection in detections:
            left, top, right, bottom = bounds = tuple(detection["bbox_xyxy"])
            score = detection["confidence"]
            w, h = right - left, bottom - top
            if (score < MIN_HISTORY_SCORE or w < 8 or h < 16 or not .15 <= w / h <= 1.05
                    or not (2 <= left < right <= width - 2 and 2 <= top < bottom <= height - 2)):
                continue
            apparent = h * depth / intrinsics[1, 1]
            inside = ((u >= left + .18 * w) & (u <= right - .18 * w) &
                      (v >= top + .15 * h) & (v <= bottom - .14 * h) &
                      (depth >= 2.) & (depth <= 35.) &
                      (apparent >= shape.height_limits[0]) & (apparent <= shape.height_limits[1]))
            samples = pixels[inside]
            if not len(samples):
                continue
            samples = samples[np.argsort(samples[:, 2], kind="stable")]
            ray = detector_from_camera[:3, :3] @ np.linalg.solve(intrinsics, [(left + right) / 2., (top + bottom) / 2., 1.])
            axis = world_from_detector[:3, :3] @ ray
            yaw = atan2(axis[1], axis[0])
            clusters = []
            start = 0
            while start < len(samples):
                end = np.searchsorted(samples[:, 2], samples[start, 2] + shape.depth_window, side="right")
                clusters.append(samples[start:end])
                start = end
            for cluster in sorted(clusters, key=len, reverse=True)[:3]:
                distance = float(np.median(cluster[:, 2]))
                indices = cluster[:, 3].astype(int)
                apparent_height = float(np.clip(h * distance / intrinsics[1, 1], 1.25, 1.95))
                center = detector_from_camera[:3, 3] + distance * ray + shape.center_offset * ray / np.linalg.norm(ray)
                center[2] = np.median(floors[indices]) + apparent_height * .5
                found.append(Observation(camera["camera_id"], bounds, score, transform_points(center, world_from_detector),
                                         transform_points(aligned[indices], world_from_detector), apparent_height, yaw))
    return tuple(found)


def match_history(candidate, history, stamp, velocity_prior=None):
    matched = []
    for sweep in history:
        age = (stamp - sweep.timestamp) * 1.e-9
        if not 0. < age <= MAX_AGE_S:
            continue
        expected = candidate.center[:2] if velocity_prior is None else candidate.center[:2] - age * velocity_prior
        limit = .30 + (MAX_SPEED_MPS * age if velocity_prior is None else .85 * age)
        best = limit
        nearest = None
        for old in sweep.observations:
            if old.camera != candidate.camera or image_overlap(old.bounds, candidate.bounds) < .18:
                continue
            if abs(old.center[2] - candidate.center[2]) > .45 or abs(old.height - candidate.height) > .65:
                continue
            distance = np.linalg.norm(old.center[:2] - expected)
            if distance < best:
                best, nearest = distance, old
        if nearest is not None:
            matched.append((sweep, age, nearest))
    return matched


def motion_fit(candidate, matched, velocity_prior=None):
    if len(matched) < 2:
        return None
    times = -np.array([age for _, age, _ in matched])
    displacements = np.asarray([obs.center[:2] - candidate.center[:2] for _, _, obs in matched])
    velocity = times @ displacements / (times @ times)
    if np.linalg.norm(velocity) > MAX_SPEED_MPS:
        return None
    if np.linalg.norm(displacements - times[:, None] * velocity, axis=1).max() > .28:
        return None
    if velocity_prior is not None and np.linalg.norm(velocity - velocity_prior) > 1.4:
        return None
    return velocity


def evidence_layer(index, stamp, age, points):
    sample = np.linspace(0, len(points) - 1, min(24, len(points)), dtype=int)
    return dict(frame_index=index, timestamp_ns=stamp, age_ms=round(age * 1000., 3),
                point_count=len(points), points=points[sample].round(4).tolist())


def support_near(sweep, expected):
    nearby = sweep.tree.query_ball_point(expected[:2], .43)
    points = sweep.world[nearby]
    return points[np.abs(points[:, 2] - expected[2]) <= .61]


def track_proposal(anchor, current, history, lidar_from_world):
    elapsed = current.timestamp - anchor.timestamp
    if (anchor.measurements < 2 or not 0 < elapsed <= TRACK_MEMORY_NS or anchor.camera_timestamp is None
            or current.timestamp - anchor.camera_timestamp > TRACK_MEMORY_NS):
        return None
    velocity = np.r_[anchor.velocity, 0.]
    if np.linalg.norm(velocity) > MAX_SPEED_MPS:
        return None
    center = anchor.center + velocity * elapsed * 1.e-9
    local = transform_points(center, lidar_from_world)
    if np.linalg.norm(local[:2]) > 32.:
        return None
    current_points = support_near(current, center)
    if not 1 <= len(current_points) <= MAX_CURRENT_RETURNS:
        return None
    layers = [evidence_layer(current.index, current.timestamp, 0., transform_points(current_points, lidar_from_world))]
    past = []
    for sweep in history:
        age = (current.timestamp - sweep.timestamp) * 1.e-9
        if not 0. < age <= MAX_AGE_S:
            continue
        shift = velocity * age
        points = support_near(sweep, center - shift) + shift
        if len(points) < 2:
            continue
        past.append(points)
        layers.append(evidence_layer(sweep.index, sweep.timestamp, age, transform_points(points, lidar_from_world)))
    if len(past) < 2:
        return None
    history_points = np.concatenate(past)
    if (np.ptp(np.r_[history_points[:, 2], current_points[:, 2]]) < .42 or
            np.linalg.norm(np.median(current_points[:, :2], axis=0) - np.median(history_points[:, :2], axis=0)) > .30):
        return None
    # The scan provides new evidence, while the previous track supplies the depth prior.
    correction = np.median(current_points[:, :2], axis=0) - center[:2]
    center[:2] += correction * .25
    c, s = cos(anchor.yaw), sin(anchor.yaw)
    rotation = lidar_from_world[:3, :3] @ np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
    return dict(class_name="pedestrian", center=transform_points(center, lidar_from_world).tolist(),
                size=[.62, .58, anchor.height], orientation_xyzw=_rotation_quaternion(rotation),
                confidence=anchor.confidence, camera_evidence=[], camera_recovered=True, frustum=True,
                lidar_returns=len(current_points), sweep_support=layers)


class PedestrianSweeps:
    def __init__(self):
        self.history = deque(maxlen=HISTORY_SWEEPS)
        self.track_priors = {}

    def observe_tracks(self, frame, objects):
        world = frame["world_from_lidar"]
        ego = frame["world_from_ego"]
        stamp = frame["timestamp_ns"]
        self.track_priors = {key: value for key, value in self.track_priors.items()
                             if stamp - value.timestamp <= TRACK_MEMORY_NS}
        for obj in objects:
            if obj["class_name"] != "pedestrian" or obj["coasting"] or obj.get("sweep_support"):
                continue
            old = self.track_priors.get(obj["id"])
            center = transform_points(obj["center"], world)
            velocity = ego[:2, :2] @ obj["velocity_ego"] if obj.get("velocity_ego") is not None else np.zeros(2)
            if obj.get("velocity_ego") is None and old is not None:
                velocity = (center[:2] - old.center[:2]) / ((stamp - old.timestamp) * 1.e-9)
            camera_timestamp = stamp if obj["camera_evidence"] else old.camera_timestamp if old is not None else None
            direction = world[:3, :3] @ rotation_xyzw(obj["orientation_xyzw"])[:, 0]
            self.track_priors[obj["id"]] = TrackAnchor(stamp, camera_timestamp, center, velocity, obj["size"][2],
                                                       atan2(direction[1], direction[0]), obj["confidence"],
                                                       old.measurements + 1 if old is not None else 1)

    def supplement(self, frame, scan, boxes, cameras, people):
        obstacles = obstacle_returns(scan, frame["detector_from_lidar"])
        world = transform_points(obstacles[0], frame["world_from_lidar"])
        current = Sweep(frame["index"], frame["timestamp_ns"],
                        scene_observations(frame, scan, cameras, people, obstacles),
                        world, cKDTree(world[:, :2]))
        stamp = current.timestamp
        age = (stamp - self.history[-1].timestamp) * 1.e-9 if self.history else 0.
        if self.history and not 0. < age <= MAX_AGE_S:
            self.history.clear()
            self.track_priors.clear()
        matched_images = {(hit["camera"], tuple(hit["bounds"])) for box in boxes for hit in box["camera_evidence"]}
        lidar_from_world = np.linalg.inv(frame["world_from_lidar"])
        pedestrian_centers = [box["center"][:2] for box in boxes if box["class_name"] == "pedestrian"]
        proposals = []
        for candidate in current.observations:
            if (candidate.score < MIN_IMAGE_SCORE or len(candidate.points) > MAX_CURRENT_RETURNS
                    or (candidate.camera, candidate.bounds) in matched_images):
                continue
            center = transform_points(candidate.center, lidar_from_world)
            if any(np.linalg.norm(center[:2] - xy) < .85 for xy in pedestrian_centers):
                continue
            distances = [(np.linalg.norm(candidate.center[:2] - (anchor.center[:2] +
                          (stamp - anchor.timestamp) * 1.e-9 * anchor.velocity)), anchor.velocity)
                         for anchor in self.track_priors.values() if 0 < stamp - anchor.timestamp <= TRACK_MEMORY_NS]
            nearest = min(distances, key=lambda pair: pair[0], default=(np.inf, None))
            prior = nearest[1] if nearest[0] < .65 else None
            matched = match_history(candidate, self.history, stamp, prior)
            velocity = motion_fit(candidate, matched, prior)
            if velocity is None:
                continue
            layers = [evidence_layer(current.index, stamp, 0., transform_points(candidate.points, lidar_from_world))]
            stack = [candidate.points]
            for source, lag, old in matched:
                compensated = old.points + np.r_[lag * velocity, 0.]
                stack.append(compensated)
                layers.append(evidence_layer(source.index, source.timestamp, lag, transform_points(compensated, lidar_from_world)))
            returns = np.concatenate(stack)
            if len(returns) < 6 or np.ptp(returns[:, 2]) < .35:
                continue
            c, s = cos(candidate.yaw), sin(candidate.yaw)
            rotation = lidar_from_world[:3, :3] @ np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
            proposals.append(dict(class_name="pedestrian", center=center.tolist(), size=[.62, .58, candidate.height],
                                  orientation_xyzw=_rotation_quaternion(rotation), confidence=candidate.score,
                                  camera_evidence=[dict(camera=candidate.camera, bounds=candidate.bounds, score=candidate.score,
                                                        iou=0., lidar_returns=len(candidate.points))],
                                  camera_recovered=True, frustum=True, lidar_returns=len(candidate.points),
                                  sweep_support=layers))
        for anchor in self.track_priors.values():
            predicted = transform_points(anchor.center +
                                         (stamp - anchor.timestamp) * 1.e-9 * np.r_[anchor.velocity, 0.], lidar_from_world)
            if any(np.linalg.norm(predicted[:2] - xy) < .85 for xy in pedestrian_centers):
                continue
            proposal = track_proposal(anchor, current, self.history, lidar_from_world)
            if proposal is not None:
                proposals.append(proposal)
        self.history.append(current)
        accepted = []
        for box in sorted(proposals, key=lambda item: (-len(item["sweep_support"]), -item["confidence"])):
            xy = box["center"][:2]
            if all(np.linalg.norm(np.subtract(xy, other["center"][:2])) >= .85 for other in accepted):
                accepted.append(box)
        return boxes + accepted
