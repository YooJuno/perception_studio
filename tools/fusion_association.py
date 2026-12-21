"""Resolve competing camera/LiDAR observations using LCF3D-style group assignment."""
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

if __package__:
    from .camera_confirmation import MIN_IOU, overlap
    from .perception_data import rotation_xyzw
else:
    from camera_confirmation import MIN_IOU, overlap
    from perception_data import rotation_xyzw


def vehicle_axis(box):
    if box.get("frustum") or box["class_name"] not in ("car", "bus", "truck"):
        return None
    axis = rotation_xyzw(box["orientation_xyzw"])[:2, 0]
    norm = np.linalg.norm(axis)
    return axis / norm if norm > .5 else None


def initial_vehicle_velocity(axis, speed=8., lateral=1.5):
    """Covariance for the first two-dimensional velocity estimate in world axes."""
    # A new object has no measured speed. It can travel several metres along its
    # length between keyframes, but rarely crosses a lane sideways. The outer
    # product gives the same prior for forwards, reverse and a 180 degree yaw flip.
    return lateral**2 * np.eye(2) + (speed**2 - lateral**2) * np.outer(axis, axis)


def _rectangle(box):
    x, y, z, w = box["orientation_xyzw"]
    heading = math.degrees(math.atan2(2. * (x*y + w*z), 1. - 2. * (y*y + z*z)))
    return tuple(box["center"][:2]), tuple(box["size"][:2]), heading


def bev_iou(a, b):
    """Rotated footprints, with lengths aligned to the local X axis."""
    _, points = cv2.rotatedRectangleIntersection(_rectangle(a), _rectangle(b))
    if points is None:
        return 0.
    intersection = cv2.contourArea(cv2.convexHull(points))
    area = a["size"][0] * a["size"][1] + b["size"][0] * b["size"][1]
    return min(1., intersection / max(area - intersection, 1.e-9))


def proposal_groups(boxes, threshold=.55):
    """Disjoint complete-link groups. Never merge two adjacent objects via an intermediate box."""
    if len(boxes) < 2:
        return [[i] for i in range(len(boxes))]
    xy = np.array([box["center"][:2] for box in boxes])
    distance = cdist(xy, xy)
    radii = .5 * np.linalg.norm([box["size"][:2] for box in boxes], axis=1)
    near = np.triu(distance < radii[:, None] + radii[None, :], k=1)
    adjacent = np.eye(len(boxes), dtype=bool)
    for i, j in zip(*np.nonzero(near)):
        left, right = boxes[i], boxes[j]
        if left["class_name"] != right["class_name"]:
            continue
        if abs(left["center"][2] - right["center"][2]) >= .5 * (left["size"][2] + right["size"][2]):
            continue
        if bev_iou(left, right) > threshold:
            adjacent[i, j] = adjacent[j, i] = True
    groups = []
    # Highest-confidence member represents each group, including when the best
    # camera projection comes from a lower-confidence member.
    for i in sorted(range(len(boxes)), key=lambda j: -boxes[j]["confidence"]):
        for group in groups:
            if all(adjacent[i, j] for j in group):
                group.append(i)
                break
        else:
            groups.append([i])
    return groups


def match_view(boxes, camera, projected, groups, *, prefer_above=None):
    """Maximize total image IoU for valid pairs, with a distinct assignment per view."""
    detections = camera["detections"]
    if not detections or not groups:
        return {}
    kinds = ["pedestrian" if d["class_name"] == "person" else d["class_name"] for d in detections]
    weights = np.zeros((len(groups), len(detections)))
    for row, group in enumerate(groups):
        visible = [projected[i] for i in group if projected[i] is not None]
        if not visible:
            continue
        for j, obj in enumerate(detections):
            if kinds[j] != boxes[group[0]]["class_name"]:
                continue
            best = max(overlap(rect, obj["bbox_xyxy"]) for rect in visible)
            if best >= MIN_IOU:
                weights[row, j] = best
    objective = weights
    if prefer_above is not None:
        # Maximize the number of supported, reliable LiDAR proposals before IoU.
        # Weak-only recoveries must not steal a mature object's only camera hit.
        reliable = np.array([boxes[g[0]]["confidence"] >= prefer_above for g in groups])
        objective = weights + (weights > 0) * reliable[:, None] * (min(weights.shape) + 1)
    matches = {}
    for row, j in zip(*linear_sum_assignment(objective, maximize=True)):
        if weights[row, j] > 0:
            obj = detections[j]
            matches[groups[row][0]] = dict(camera=camera["camera_id"], iou=float(weights[row, j]),
                                           score=obj["confidence"], bounds=obj["bbox_xyxy"])
    return matches
