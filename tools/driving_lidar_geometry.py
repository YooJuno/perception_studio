"""Check isolated pedestrian proposals against rigid corners in causal LiDAR scans."""

from collections import deque
from dataclasses import dataclass

import numpy as np

if __package__:
    from .perception_data import rotation_xyzw
else:
    from perception_data import rotation_xyzw


ANGLES = np.arange(18) * np.pi / 36
NORMALS = np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=1)
TANGENTS = np.stack((-NORMALS[:, 1], NORMALS[:, 0]), axis=1)
OFFSETS = np.arange(-.44, .45, .02)
MAX_EVIDENCE_AGE_NS = 900_000_000
VIEW_SEPARATION_COS = np.cos(np.deg2rad(8.))


def vertical_faces(normal, lateral, height):
    """Find thin, upright panels with enough returns across each dimension."""
    bands = np.abs(normal[:, None] - OFFSETS) <= .025
    for index in np.flatnonzero(bands.sum(axis=0) >= 12):
        keep = bands[:, index]
        samples = np.column_stack((lateral[keep], height[keep]))
        last = len(samples) - 1
        trim = last // 10
        extent = np.partition(samples, (trim, last - trim), axis=0)[[trim, last - trim]]
        width, span = extent[1] - extent[0]
        if width >= .30 and span >= .28:
            yield keep, np.median(normal[keep]), extent[:, 0]


def rigid_corner(points):
    """Find two meeting vertical panels that explain most of the returns."""
    projections = points[:, :2] @ NORMALS.T
    tangents = points[:, :2] @ TANGENTS.T
    best_count = max(25, np.ceil(.60 * len(points)) - 1)
    corner = None
    for axis, (normal, lateral) in enumerate(zip(projections.T, tangents.T, strict=True)):
        cross_faces = list(vertical_faces(lateral, normal, points[:, 2]))
        if not cross_faces:
            continue
        for first, offset, width in vertical_faces(normal, lateral, points[:, 2]):
            for second, other, length in cross_faces:
                if np.min(np.abs(other - width)) > .10 or np.min(np.abs(offset - length)) > .10:
                    continue
                count = np.count_nonzero(first | second)
                if count > best_count:
                    best_count = count
                    corner = offset * NORMALS[axis] + other * TANGENTS[axis]
    return corner


@dataclass
class CornerObservation:
    center: np.ndarray
    corner: np.ndarray
    bearing: np.ndarray
    confirmed: bool


class LidarPedestrianGeometry:
    def __init__(self, minimum_score):
        self.minimum_score = minimum_score
        self.history = deque(maxlen=16)
        self.scene = None
        self.timestamp = None

    def rejected(self, frame, points, boxes):
        scene, stamp = frame["scene"], frame["timestamp_ns"]
        if scene != self.scene or (self.timestamp is not None and stamp <= self.timestamp):
            self.history.clear()
        self.scene, self.timestamp = scene, stamp
        while self.history and stamp - self.history[0][0] > MAX_EVIDENCE_AGE_NS:
            self.history.popleft()
        candidates = [(index, box) for index, box in enumerate(boxes) if box["class_name"] == "pedestrian"]
        nearby_people = np.asarray([box["center"][:2] for _, box in candidates if box["confidence"] >= .25]).reshape(-1, 2)
        pose = frame["world_from_lidar"]
        current, rejected = [], set()
        for index, box in candidates:
            if not self.minimum_score <= box["confidence"] < .65:
                continue
            center = np.asarray(box["center"])
            if (np.hypot(*center[:2]) > 35.
                    or np.count_nonzero(np.linalg.norm(nearby_people - center[:2], axis=1) < 1.6) > 1):
                continue

            x_strip = points[np.abs(points[:, 0] - center[0]) < 1.1]
            delta = x_strip - center
            delta = delta[(np.abs(delta[:, 1:]) < 1.1).all(axis=1)]
            if len(delta) < 32:
                continue
            box_points = delta @ rotation_xyzw(box["orientation_xyzw"])
            half_size = np.asarray(box["size"]) * .5
            if np.count_nonzero((np.abs(box_points) < half_size + .03).all(axis=1)) < 12:
                continue
            aligned = delta @ pose[:3, :3].T
            height = box["size"][2]
            body = aligned[(np.abs(aligned[:, :2]) < .65).all(axis=1) &
                           (aligned[:, 2] > -.25 * height) & (aligned[:, 2] < .55 * height)]
            if len(body) < 32:
                continue

            offset = pose[:3, :3] @ center
            world_center = offset + pose[:3, 3]
            earlier = [item for _, scan in self.history for item in scan
                       if np.linalg.norm(item.center - world_center) < .28]
            corner = rigid_corner(body)
            if corner is None:
                if any(item.confirmed for item in earlier):
                    rejected.add(index)
                continue
            world_corner = world_center[:2] + corner
            bearing = offset[:2] / max(.01, np.linalg.norm(offset[:2]))
            confirmed = any(np.linalg.norm(item.corner - world_corner) < .18
                            and (item.confirmed or item.bearing @ bearing < VIEW_SEPARATION_COS) for item in earlier)
            current.append(CornerObservation(world_center, world_corner, bearing, confirmed))
            if confirmed:
                rejected.add(index)
        if current:
            self.history.append((stamp, current))
        return rejected
