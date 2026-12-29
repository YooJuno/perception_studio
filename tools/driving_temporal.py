"""Causal, track-conditioned camera and LiDAR fusion in world coordinates."""

from collections import deque
from dataclasses import dataclass
from math import cos, sin

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .driving_pedestrian_sweeps import (Sweep, evidence_layer, motion_fit, scene_observations,
                                            support_near, transform_points)
    from .driving_frustum import obstacle_returns
    from .fusion_visibility import SweepVisibility
    from .driving_verification import (PedestrianEvidence, RiderPairs, consistent_depths,
                                       stationary_column, verify_prediction)
    from .perception_data import _rotation_quaternion
else:
    from driving_pedestrian_sweeps import (Sweep, evidence_layer, motion_fit, scene_observations,
                                           support_near, transform_points)
    from driving_frustum import obstacle_returns
    from fusion_visibility import SweepVisibility
    from driving_verification import (PedestrianEvidence, RiderPairs, consistent_depths,
                                       stationary_column, verify_prediction)
    from perception_data import _rotation_quaternion


MAX_GAP_NS = 650_000_000
MAX_HISTORY_NS = 1_150_000_000
MAX_PRIOR_NS = 800_000_000


@dataclass
class Prior:
    stamp: int
    center: np.ndarray
    velocity: np.ndarray
    kind: str
    variance: float
    hits: int
    score: float
    camera_stamp: int | None

    def predict(self, stamp):
        dt = (stamp - self.stamp) * 1.e-9
        return self.center + np.r_[dt * self.velocity, 0.]


def aligned_pedestrian(candidate, current, history, local, velocity):
    """Fit a short motion trajectory, rejecting ambiguous matches and stale returns."""
    matched = []
    for old in reversed(history):
        dt = (current.timestamp - old.timestamp) * 1.e-9
        if not 0 < dt <= MAX_HISTORY_NS * 1.e-9:
            continue
        expected = candidate.center[:2] - dt * velocity if velocity is not None else candidate.center[:2]
        limit = .30 + (.85 if velocity is not None else 2.7) * dt
        nearby = []
        for item in old.observations:
            if abs(item.center[2] - candidate.center[2]) > .45 or abs(item.height - candidate.height) > .65:
                continue
            distance = np.linalg.norm(item.center[:2] - expected)
            if distance <= limit:
                nearby.append((distance, item))
        nearby.sort(key=lambda pair: pair[0])
        if not nearby or (len(nearby) > 1 and nearby[1][0] - nearby[0][0] < .12):
            continue
        matched.append((old, dt, nearby[0][1]))
    motion = motion_fit(candidate, matched, velocity)
    if motion is None:
        return None
    stack = [candidate.points]
    layers = [evidence_layer(current.index, current.timestamp, 0., transform_points(candidate.points, local))]
    for old, dt, obs in matched:
        points = obs.points + np.r_[motion * dt, 0.]
        stack.append(points)
        layers.append(evidence_layer(old.index, old.timestamp, dt, transform_points(points, local)))
    points = np.concatenate(stack)
    if len(points) < 6 or np.ptp(points[:, 2]) < .35:
        return None
    c, s = cos(candidate.yaw), sin(candidate.yaw)
    rotation = local[:3, :3] @ np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
    return dict(class_name="pedestrian", center=transform_points(candidate.center, local).tolist(),
                size=[.62, .58, candidate.height], orientation_xyzw=_rotation_quaternion(rotation),
                confidence=candidate.score, camera_evidence=[dict(camera=candidate.camera, bounds=candidate.bounds,
                score=candidate.score, iou=0., lidar_returns=len(candidate.points))], camera_recovered=True,
                frustum=True, lidar_returns=len(candidate.points), sweep_support=layers, motion_aligned=True, confirmed_birth=True)


class TemporalFusion:
    def __init__(self):
        self.history = deque(maxlen=3)
        self.priors = {}
        self.scene = None
        self.evidence = {}
        self.riders = RiderPairs()

    def supplement(self, frame, scan, raw, fused, cameras, people):
        stamp = frame["timestamp_ns"]
        if self.scene != frame["scene"] or (self.history and not 0 < stamp - self.history[-1].timestamp <= MAX_GAP_NS):
            self.history.clear()
            self.priors.clear()
            self.evidence.clear()
            self.riders = RiderPairs()
        self.scene = frame["scene"]
        self.priors = {k: p for k, p in self.priors.items() if 0 < stamp - p.stamp <= MAX_PRIOR_NS}
        world = frame["world_from_lidar"]
        obstacles = obstacle_returns(scan, frame["detector_from_lidar"])
        points = transform_points(obstacles[0], world)
        local = np.linalg.inv(world)
        candidates = scene_observations(frame, scan, cameras, people, obstacles)
        current = Sweep(frame["index"], stamp, consistent_depths(candidates, local, cameras),
                        points, cKDTree(points[:, :2]))
        self.scan = scan
        self.cameras = cameras
        self.people = people
        result = list(fused)
        used = {(hit["camera"], tuple(hit["bounds"])) for box in fused for hit in box["camera_evidence"]}
        centers = [transform_points(box["center"], world)[:2] for box in fused if box["class_name"] == "pedestrian"]
        mature = [(p.predict(stamp), p) for p in self.priors.values() if p.kind == "pedestrian" and p.hits >= 2]
        for obs in sorted(current.observations, key=lambda o: -o.score):
            if (obs.score < .60 or not len(obs.points) or (obs.camera, obs.bounds) in used
                    or any(np.linalg.norm(obs.center[:2] - xy) < .85 for xy in centers)):
                continue
            near = [p.velocity for pos, p in mature if np.linalg.norm(obs.center[:2] - pos[:2]) < .65]
            if len(near) > 1:
                continue
            box = aligned_pedestrian(obs, current, self.history, local, near[0] if near else None)
            if box is not None:
                result.append(box)
                centers.append(obs.center[:2])
                used.add((obs.camera, obs.bounds))
        self.recover_weak(current, world, raw, result)
        self.history.append(current)
        return result

    def recover_weak(self, current, world, raw, result):
        """Rescue a low-score observation only for one established, unmatched track."""
        stamp = current.timestamp
        active = {}
        for b in result:
            active.setdefault(b["class_name"], []).append(transform_points(b["center"], world)[:2])
        active = {k: np.array(xy) for k, xy in active.items()}
        weak = [(b, transform_points(b["center"], world)) for b in raw if b["confidence"] < .35]
        for ident, prior in self.priors.items():
            if prior.hits < 2 or prior.variance > .45:
                continue
            recent_camera = prior.camera_stamp is not None and stamp - prior.camera_stamp <= MAX_PRIOR_NS
            if not recent_camera and prior.score < .55:
                continue
            person = prior.kind == "pedestrian"
            gate = min(.6 if person else 1.3, 2. * np.sqrt(prior.variance + (.06 if person else .20)))
            expected = prior.predict(stamp)
            occupied = active.get(prior.kind)
            if occupied is not None and np.any(np.linalg.norm(occupied - expected[:2], axis=1) < gate * 1.6):
                continue
            matches = [(b, pos) for b, pos in weak if b["class_name"] == prior.kind and
                       np.linalg.norm(pos[:2] - expected[:2]) < gate and abs(pos[2] - expected[2]) < .65]
            if len(matches) != 1:
                continue
            box, pos = matches[0]
            if person:
                # Each scan must independently support the moving surface.
                now = support_near(current, pos)
                if not len(now):
                    continue
                aligned = []
                for old in self.history:
                    dt = (stamp - old.timestamp) * 1.e-9
                    if dt > MAX_PRIOR_NS * 1.e-9:
                        continue
                    shift = np.r_[dt * prior.velocity, 0.]
                    past = support_near(old, pos - shift)
                    if len(past):
                        aligned.append(past + shift)
                if not aligned:
                    continue
                stack = np.concatenate([now, *aligned])
                if len(stack) < 5 or np.ptp(stack[:, 2]) < .4:
                    continue
            result.append(dict(box, camera_evidence=[], camera_recovered=False, temporal_track=ident))
            active[prior.kind] = pos[None, :2] if occupied is None else np.vstack((occupied, pos[:2]))

    def observe_tracks(self, frame, objects):
        """Track memory is renewed only by direct observations, never by its own predictions."""
        stamp = frame["timestamp_ns"]
        visible = []
        visibility = None
        self.evidence = {k: e for k, e in self.evidence.items() if k in self.priors}
        for obj in objects:
            ident = obj["id"]
            prior = self.priors.get(ident)
            if not obj["coasting"] and not obj.get("temporal_track"):
                velocity = obj["velocity_ego"]
                velocity = frame["world_from_ego"][:2, :2] @ velocity if velocity is not None else np.zeros(2)
                xx, xy, yy = obj["position_covariance_world"]
                camera = stamp if obj["camera_evidence"] else prior.camera_stamp if prior else None
                score = obj["confidence"]
                prior = Prior(stamp, transform_points(obj["center"], frame["world_from_lidar"]), velocity,
                              obj["class_name"], max(xx, yy) + abs(xy), 1 + (prior.hits if prior else 0),
                              .65 * prior.score + .35 * score if prior else score, camera)
                self.priors[ident] = prior
            if prior is None:
                continue
            confirmed = prior.camera_stamp is not None and stamp - prior.camera_stamp <= MAX_PRIOR_NS
            if prior.kind == "pedestrian":
                evidence = self.evidence.setdefault(ident, PedestrianEvidence())
                evidence.update(obj, stamp)
                if obj["coasting"]:
                    obj = dict(obj, confidence=min(obj["confidence"], evidence.score))
                if not confirmed:
                    center = transform_points(obj["center"], frame["world_from_lidar"])
                    if (prior.score < .55 and np.linalg.norm(prior.velocity) < .5
                            and stationary_column(self.history, center, obj["size"][2])):
                        continue
                    check_camera = self.cameras and stamp > evidence.protected_until
                    if obj["coasting"] or check_camera:
                        if visibility is None:
                            visibility = SweepVisibility(self.scan, np.eye(4))
                        rays = visibility.check(obj)
                        if check_camera and evidence.contradicted(obj, center, rays, self.cameras, self.people):
                            continue
                        if obj["coasting"]:
                            tentative = prior.hits < 3 and prior.score < .50
                            obj = verify_prediction(obj, rays, tentative)
                            if obj is None:
                                continue
            visible.append(obj)
        return self.riders.resolve(visible, stamp)
