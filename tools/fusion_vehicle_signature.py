"""Causal vehicle re-identification from overlapping LiDAR body profiles."""

from collections import deque
from dataclasses import dataclass, field
from functools import cached_property
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .fusion_vehicle_links import MEMORY_NS, MIN_GAP_NS, eligible
    from .perception_data import rotation_xyzw
else:
    from fusion_vehicle_links import MEMORY_NS, MIN_GAP_NS, eligible
    from perception_data import rotation_xyzw


PROFILE_LENGTH_M = 4.
MAX_PROFILE_POINTS = 640
MAX_LIDAR_ONLY_GAP_NS = 2_550_000_000


def provenance():
    return {"vehicle_signature_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


@dataclass
class BodySignature:
    points: np.ndarray
    roof: np.ndarray
    size: np.ndarray
    heading: np.ndarray

    @cached_property
    def neighbors(self):
        return cKDTree(self.points)


@dataclass
class VehicleProfiles:
    track: object
    profiles: deque = field(default_factory=lambda: deque(maxlen=4))
    # Capture motion at the measured scan, before later camera observations and prediction.
    measured_speed: tuple[int, float] | None = None


def signature(sweep, box):
    center = np.asarray(box["center"])
    size = np.asarray(box["size"])
    if not 2. <= np.linalg.norm((center - sweep.origin)[:2]) <= 38.:
        return None
    rotation = rotation_xyzw(box["orientation_xyzw"])
    extent = size * [.52, .53, .48]
    ranges, rays = sweep.box_rays(box, extent)
    body = ((rays * ranges[:, None]) @ sweep.rotation.T + sweep.origin - center) @ rotation
    interior = np.all((body >= size * [-.52, -.53, -.25]) & (body <= extent), axis=1)
    body = body[interior]
    if len(body) < 22:
        return None
    if len(body) > MAX_PROFILE_POINTS:
        body = body[np.linspace(0, len(body) - 1, MAX_PROFILE_POINTS, dtype=int)]
    # The profile uses height above the measured box floor and a common longitudinal scale.
    along = body[:, 0] / size[0]
    above_floor = body[:, 2] + size[2] * .5
    indices = np.clip((along + .50) * 8, 0, 7).astype(int)
    roof = np.full(8, np.nan)
    for index in range(len(roof)):
        heights = above_floor[indices == index]
        if len(heights) >= 3:
            roof[index] = np.quantile(heights, .85)
    return BodySignature(np.column_stack((along * PROFILE_LENGTH_M, above_floor)), roof, size, rotation[:, 0])


def match_profile(previous, current):
    flip = previous.heading @ current.heading < 0.
    # Reverse the longitudinal axis together with the roof bins for a detector yaw flip.
    axes = [-1., 1.] if flip else [1., 1.]
    distance, neighbor = previous.neighbors.query(current.points * axes)
    reverse_distance, reverse = current.neighbors.query(previous.points * axes)
    mutual = (distance <= .20) & (reverse[neighbor] == np.arange(len(current.points)))
    pairs = int(np.count_nonzero(mutual))
    if pairs < 14:
        return None
    along_span = float(np.ptp(current.points[mutual, 0]))
    if along_span < 1.6:
        return None
    old_roof = previous.roof[::-1] if flip else previous.roof
    visible = np.isfinite(old_roof) & np.isfinite(current.roof)
    if np.count_nonzero(visible) < 3:
        return None
    height_errors = np.abs(old_roof[visible] - current.roof[visible])
    roof_error = float(np.median(height_errors))
    coverage = float(.5 * (np.mean(distance <= .20) + np.mean(reverse_distance <= .20)))
    profile_error = float(.5 * (np.median(distance) + np.median(reverse_distance)))
    size_error = float(np.max(np.abs(np.log(current.size / previous.size))))
    if (roof_error > .19 or np.max(height_errors) > .50 or coverage < .64 or
            profile_error > .23 or size_error > .13):
        return None
    cost = (.36 * roof_error / .19 + .24 * size_error / .13 + .16 * profile_error / .23 +
            .10 * (1. - coverage) / .36)
    span = along_span * float(current.size[0]) / PROFILE_LENGTH_M
    return cost, dict(pairs=pairs, span_m=span, roof_error_m=roof_error)


class VehicleShapeMemory:
    """Retain measured profiles during a short gap in a confirmed track."""

    def __init__(self, *, stabilize_velocity=False):
        self.tracks = {}
        self.recovered = 0
        self.stabilize_velocity = stabilize_velocity

    def remember(self, live, stamp, visibility):
        self.tracks = {identity: history for identity, history in self.tracks.items()
                       if stamp - history.track.last_lidar <= MEMORY_NS}
        for track in live:
            if not (track.last_lidar == stamp and track.hits >= 2 and track.confirmed and eligible(track.box)):
                continue
            history = self.tracks.get(track.identity)
            observed = signature(visibility(), track.box)
            if observed is not None:
                if history is None:
                    history = self.tracks[track.identity] = VehicleProfiles(track)
                history.profiles.append((stamp, observed))
            if self.stabilize_velocity and history is not None:
                history.measured_speed = stamp, float(np.linalg.norm(track.state[3:]))

    def reconnect(self, live, stamp, births, visibility, *, gallery=None, crops=None):
        missing = [history for history in self.tracks.values()
                   if MIN_GAP_NS <= stamp - history.track.last_lidar <= MEMORY_NS and eligible(history.track.box)]
        candidates = [(j, box) for j, box in enumerate(births) if eligible(box)]
        if not missing or not candidates:
            return births
        gallery = gallery or {}
        crops = crops or {}
        measured = [t.state[:2] for t in live if t.last_lidar == stamp and t.box["class_name"] == "car"]
        costs = np.full((len(missing), len(candidates)), np.inf)
        evidence = {}
        samples = {}
        for i, history in enumerate(missing):
            track = history.track
            elapsed = (stamp - track.last_lidar) * 1.e-9
            limit = 1.50 + .8 * elapsed
            track.predict(stamp)
            heading = rotation_xyzw(track.box["orientation_xyzw"])[:, 0]
            previous_views = gallery.get(track.identity, (None, {}))[1]
            if not previous_views and stamp - track.last_lidar > MAX_LIDAR_ONLY_GAP_NS:
                continue
            for j, (_, box) in enumerate(candidates):
                if previous_views.keys() & crops.get(box["id"], {}).keys():
                    continue
                center = np.asarray(box["center"])
                axis = rotation_xyzw(box["orientation_xyzw"])[:, 0]
                residual = float(np.linalg.norm(center[:2] - track.state[:2]))
                if (residual > limit or abs(center[2] - track.anchor[2]) > .60 or abs(heading @ axis) < .80 or
                        np.linalg.norm(center[:2] - track.anchor[:2]) > 1. + 22. * elapsed or
                        any(np.linalg.norm(center[:2] - position) < 1.35 for position in measured)):
                    continue
                if j not in samples:
                    samples[j] = signature(visibility(), box)
                current = samples[j]
                if current is None:
                    continue
                for when, old in history.profiles:
                    if stamp - when > MEMORY_NS or (match := match_profile(old, current)) is None:
                        continue
                    cost, proof = match
                    if not previous_views and proof["roof_error_m"] > .14:
                        continue
                    cost += .14 * residual / limit
                    if cost < costs[i, j]:
                        costs[i, j] = cost
                        evidence[i, j] = dict(proof, gap_s=elapsed, residual_m=residual,
                                              camera_history=bool(previous_views))
        used = set()
        for i, j in zip(*np.nonzero(np.isfinite(costs))):
            alternative = min(np.delete(costs[i], j).min(initial=np.inf), np.delete(costs[:, j], i).min(initial=np.inf))
            if alternative - costs[i, j] < .13:
                continue
            history = missing[i]
            track = history.track
            k, box = candidates[j]
            motion = track.observe_shape_return(box, history.measured_speed)
            proof = evidence[i, j]
            if motion is not None:
                proof["velocity_update"] = motion
            track.vehicle_shape_relink = stamp, proof
            if track not in live:
                live.append(track)
            used.add(k)
        self.recovered += len(used)
        return [box for j, box in enumerate(births) if j not in used]
