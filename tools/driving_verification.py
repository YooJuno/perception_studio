"""Causal checks for ambiguous pedestrian measurements in Möbius temporal fusion."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from math import hypot

import numpy as np

if __package__:
    from .camera_cuboid_projection import project_image_box
    from .perception_data import box_corners
else:
    from camera_cuboid_projection import project_image_box
    from perception_data import box_corners


def consistent_depths(observations, lidar_from_world, cameras):
    """Drop a background depth only when the same image box has a stronger foreground."""
    groups = defaultdict(list)
    for index, obs in enumerate(observations):
        groups[obs.camera, obs.bounds].append(index)
    views = {c["camera_id"]: c for c in cameras}
    rejected = set()
    for (channel, bounds), indices in groups.items():
        if len(indices) < 2 or channel not in views:
            continue
        camera = views[channel]
        group = [observations[i] for i in indices]
        pose = camera["T_camera_source"] @ lidar_from_world
        centers = np.array([obs.center for obs in group]) @ pose[:3, :3].T + pose[:3, 3]
        pixels = centers @ camera["K"].T
        if np.any(pixels[:, 2] <= 0):
            continue
        # The center's elevation is estimated from the local floor, independently
        # of the pixel used to cast the viewing ray.
        offset = np.abs((pixels[:, 1] / pixels[:, 2] - bounds[1]) / (bounds[3] - bounds[1]) - .5)
        for i, far in enumerate(group):
            if offset[i] <= .30:
                continue
            if any(offset[j] <= .20 and centers[j, 2] + 1. < centers[i, 2]
                   and len(near.points) >= max(4, 2 * len(far.points)) and np.ptp(near.points[:, 2]) >= .35
                   for j, near in enumerate(group)):
                rejected.add(indices[i])
    return tuple(obs for i, obs in enumerate(observations) if i not in rejected)


def rider_overlap(person, bike):
    """Require the torso above the bicycle and the legs overlapping it in the same view."""
    supported = False
    for p in person["camera_evidence"]:
        for b in bike["camera_evidence"]:
            if p["camera"] != b["camera"] or min(p["score"], b["score"]) < .55:
                continue
            left, top, right, bottom = p["bounds"]
            x0, y0, x1, y1 = b["bounds"]
            mid = .5 * (left + right)
            if not (x0 < mid < x1 and min(right, x1) - max(left, x0) >= .65 * (right - left)
                    and top + .35 * (bottom - top) < y0 < bottom - .15 * (bottom - top)
                    and bottom <= y1 + .1 * (y1 - y0)):
                return False
            supported = True
    return supported


class RiderPairs:
    """Merge only unambiguous pairs for display and scoring. Keep the tracker independent."""

    def __init__(self):
        self.confirmed = {}

    def resolve(self, objects, stamp):
        people = [o for o in objects if o["class_name"] == "pedestrian"]
        matches = {}
        for bike in objects:
            if bike["class_name"] != "bicycle" or bike["coasting"] or bike["size"][2] < 1.3:
                continue
            velocity = bike["velocity_ego"]
            if velocity is None or np.linalg.norm(velocity) < 2.:
                continue
            for person in people:
                delta = np.subtract(person["center"], bike["center"])
                if np.linalg.norm(delta[:2]) > .75 or abs(delta[2]) > .6:
                    continue
                motion = person["velocity_ego"]
                if motion is not None and np.linalg.norm(np.subtract(velocity, motion)) > 1.5:
                    continue
                pair = person["id"], bike["id"]
                if not person["coasting"] and rider_overlap(person, bike):
                    matches[pair] = stamp
                elif person["coasting"] and motion is not None and pair in self.confirmed:
                    last = self.confirmed[pair]
                    if 0 < stamp - last <= 350_000_000:
                        matches[pair] = last

        counts = Counter(ident for pair in matches for ident in pair)
        self.confirmed = {(p, b): last for (p, b), last in matches.items() if counts[p] == counts[b] == 1}
        if not self.confirmed:
            return objects
        riders = {b: p for p, b in self.confirmed}
        people_by_id = {p["id"]: p for p in people}
        hidden = set(riders.values())
        result = []
        for obj in objects:
            if obj["id"] in hidden:
                continue
            if obj["id"] in riders:
                rider = people_by_id[riders[obj["id"]]]
                obj = dict(obj, rider_track=rider["id"], rider_evidence=rider["camera_evidence"])
            result.append(obj)
        return result


def column_axis(sweep, center, height):
    """Find a slim vertical surface continuing above the predicted head, in world XY."""
    indices = sweep.tree.query_ball_point(center[:2], .45)
    if len(indices) < 10:
        return None
    nearby = sweep.world[indices]
    z = nearby[:, 2] - center[2]
    above = nearby[z > .5 * height + .20]
    if len(above) < 2:
        return None
    body = nearby[(z > -.40 * height) & (z < .42 * height)]
    if len(body) < 8 or np.ptp(body[:, 2]) < .8:
        return None
    axis = np.median(body[:, :2], axis=0)
    widths = np.linalg.norm(body[:, :2] - axis, axis=1)
    if np.count_nonzero(widths > .14) > .1 * len(body):
        return None
    high = above[np.linalg.norm(above[:, :2] - axis, axis=1) <= .14]
    if len(high) >= 2 and high[:, 2].max() - body[:, 2].min() >= 2.:
        return axis
    return None


def stationary_column(history, center, height):
    """Require the same axis twice. A stopped person or a sparse scan is insufficient."""
    if len(history) < 2:
        return False
    now = column_axis(history[-1], center, height)
    if now is None:
        return False
    before = column_axis(history[-2], center, height)
    return before is not None and np.linalg.norm(now - before) < .10


def verify_prediction(obj, rays, tentative):
    """Treat unobstructed beams as negative evidence. Never refresh tracker confidence."""
    other = rays.surface + rays.blocked
    if rays.through < 2 or rays.through <= other:
        return obj
    if tentative and rays.through > 2 * other:
        return None
    # Strong tracks survive a single contradiction. Only discount the emitted
    # prediction, so a later direct observation retains its detector score.
    fraction = rays.through / (rays.through + other)
    return dict(obj, confidence=obj["confidence"] * (1. - .5 * fraction),
                through_returns=rays.through)


def camera_miss(obj, cameras, people):
    """Require a full, resolvable projection. A nearby unassigned person is a veto."""
    corners = box_corners(obj)
    exposed = False
    for camera, detections in zip(cameras, people, strict=True):
        bounds = project_image_box(corners, camera)
        if bounds is None:
            continue
        left, top, right, bottom = bounds
        for candidate in detections:
            x0, y0, x1, y1 = candidate["bbox_xyxy"]
            if min(right, x1) > max(left, x0) and min(bottom, y1) > max(top, y0):
                return False
        width, height = camera["image_size"]
        if min(left, top, width - right, height - bottom) >= 3 and bottom - top >= 80:
            exposed = True
    return exposed


@dataclass
class PedestrianEvidence:
    """Per-ID existence score and time-limited camera contradictions in world coordinates."""

    stamp: int | None = None
    score: float = 0.
    protected_until: int = 0
    negatives: deque = field(default_factory=lambda: deque(maxlen=128))

    def update(self, obj, stamp):
        # Adapt Fusion-Poly's decayed Noisy-OR to irregular sensor intervals.
        # Neither prediction nor weak reassociation is independent evidence.
        if self.stamp is not None:
            self.score *= 2. ** (-(stamp - self.stamp) / 350_000_000)
        self.stamp = stamp
        if obj["coasting"] or obj.get("temporal_track"):
            return
        lidar = obj["confidence"]
        if obj["camera_evidence"]:
            camera = max(hit["score"] for hit in obj["camera_evidence"])
            observation = .5 * (lidar + camera)
            self.protected_until = stamp + 2_000_000_000
        else:
            observation = .7 * lidar
            if lidar >= .60:
                self.protected_until = max(self.protected_until, stamp + 1_000_000_000)
        self.score = 1. - (1. - self.score) * (1. - observation)

    def contradicted(self, obj, center, rays, cameras, people):
        """Never suppress on lack of coverage, sparse returns or an intervening surface."""
        stamp = self.stamp
        velocity = obj["velocity_ego"]
        if stamp <= self.protected_until or (velocity is not None and hypot(*velocity) >= .5):
            self.negatives.clear()
            return False
        if (rays.surface < 4 or 2 * rays.blocked >= rays.surface or rays.through > rays.surface
                or not camera_miss(obj, cameras, people)):
            return False
        while self.negatives and stamp - self.negatives[0][0] > 1_500_000_000:
            self.negatives.popleft()
        direct = not obj["coasting"] and not obj.get("temporal_track")
        self.negatives.append((stamp, center[:2], direct))
        local = [(ts, measured) for ts, xy, measured in self.negatives if hypot(*(xy - center[:2])) < .25]
        return (len(local) >= 6 and stamp - local[0][0] >= 1_000_000_000
                and sum(measured for _, measured in local) >= 2)
