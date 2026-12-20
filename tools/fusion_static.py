"""Identify recurring, unconfirmed pedestrian proposals at fixed world positions."""
from collections import deque
from math import dist

import numpy as np

if __package__:
    from .camera_confirmation import overlap
    from .camera_cuboid_projection import project_image_box
    from .fusion_scores import category
    from .perception_data import box_corners
else:
    from camera_confirmation import overlap
    from camera_cuboid_projection import project_image_box
    from fusion_scores import category
    from perception_data import box_corners


def image_support(box, cameras):
    """Keep even weak, unassigned 2D evidence. Missing and clipped views abstain."""
    corners = box_corners(box)
    support = None
    for camera in cameras:
        rect = project_image_box(corners, camera)
        if rect is None:
            continue
        x, y, right, bottom = rect
        width, height = camera["image_size"]
        if (right - x < 12 or bottom - y < max(26., right - x) or
                x < 2 or right > width - 2 or y < 2 or bottom > height - 2):
            continue
        score = max((overlap(rect, obj["bbox_xyxy"]) * obj["confidence"]
                     for obj in camera["detections"] if category(obj) == "pedestrian"), default=0.)
        support = max(score, support or 0.)
    return support


class StaticPedestrianGuard:
    """Count distinct LiDAR times, never cameras or both scans from one update."""
    def __init__(self, minimum):
        self.minimum = minimum
        self.history = deque()
        self.discarded = 0

    def filter(self, stamp, boxes, cameras, world, ego_xy):
        while self.history and stamp - self.history[0][0] > 3_100_000_000:
            self.history.popleft()
        if not cameras:
            return boxes
        current = []
        for i, box in enumerate(boxes):
            if (category(box) != "pedestrian" or box["confidence"] < self.minimum or
                    dist(box["center"][:2], ego_xy) > 28.):
                continue
            score = image_support(box, cameras)
            if score is None:
                continue
            position = world[:3, :3] @ box["center"] + world[:3, 3]
            suspect = score < .03 and box["confidence"] < .80 and not box.get("frustum")
            current.append((i, position, suspect))
        self.history.append((stamp, current))
        rejected = set()
        for i, position, suspect in current:
            if not suspect:
                continue
            # A pedestrian may pause. Preserve every candidate near any recent
            # positive cue, including a weak 2D match before the stop.
            times = set()
            supported = False
            for time, observations in self.history:
                for _, other, absent in observations:
                    if dist(position, other) <= .45:
                        supported |= not absent
                        times.add(time)
            if not supported and len(times) >= 4 and stamp - min(times) >= 1_000_000_000:
                rejected.add(i)
        self.discarded += len(rejected)
        return [box for i, box in enumerate(boxes) if i not in rejected] if rejected else boxes
