"""Reconcile car/truck labels across independent views and recorded LiDAR updates."""
from collections import Counter, defaultdict
from math import dist

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .camera_confirmation import overlap
    from .camera_cuboid_projection import project_image_box
    from .fusion_tracker import transform_box
    from .perception_data import box_corners
else:
    from camera_confirmation import overlap
    from camera_cuboid_projection import project_image_box
    from fusion_tracker import transform_box
    from perception_data import box_corners


VEHICLES = ("car", "truck", "bus")


def view_votes(boxes, cameras, world):
    """One-to-one projection matches across vehicle classes. At most one vote per scan."""
    local = np.linalg.inv(world)
    corners = [box_corners(transform_box(box, local)) for box in boxes]
    votes = [None] * len(boxes)
    for camera in cameras:
        images = [d for d in camera["detections"] if d["class_name"] in VEHICLES]
        if not images:
            continue
        cost = np.zeros((len(boxes), len(images)))
        for i, vertices in enumerate(corners):
            rect = project_image_box(vertices, camera)
            if rect is not None:
                for j, image in enumerate(images):
                    cost[i, j] = overlap(rect, image["bbox_xyxy"])
        cost[cost < .30] = 0.
        for i, j in zip(*linear_sum_assignment(cost, maximize=True)):
            iou = float(cost[i, j])
            image = images[j]
            weight = iou * image["confidence"]
            if not weight or (votes[i] and votes[i][1] >= weight):
                continue
            hit = dict(camera=camera["camera_id"], iou=iou, score=image["confidence"], bounds=image["bbox_xyxy"])
            votes[i] = image["class_name"], weight, hit
    return votes


def plausible_truck(sizes):
    if len(sizes) < 4:
        return False
    length, width, height = np.median(sizes, axis=0)
    return length >= 5. and width >= 2. and height >= 1.85


class VehicleReview:
    """Decide once per trajectory before the offline fragment association."""

    def __init__(self):
        self.scans = []
        self.sizes = defaultdict(list)

    def observe(self, frame, live, cameras):
        stamp = frame["timestamp_ns"]
        world = np.asarray(frame["world_from_lidar"])
        ego = np.asarray(frame["world_from_ego"])[:2, 3]
        observations = {}
        for track in live:
            box = track.box
            if (track.last_lidar != stamp or box["class_name"] not in VEHICLES or
                    dist(box["center"][:2], ego) > 45.):
                continue
            # Replay emits the same dictionary as a detection, then replaces its
            # center and orientation. Keep the measurements used for gap checks.
            observations[track.identity] = box.copy()
            if box["class_name"] == "car":
                self.sizes[track.identity].append(box["size"])
        self.scans.append((observations, world, cameras))

    def review(self, published, tentative, detections=None):
        eligible = {key for key, sizes in self.sizes.items() if plausible_truck(sizes)}
        support, reliable = Counter(), Counter()
        weights, truck = Counter(), Counter()
        hits = {}
        for i, (boxes, world, cameras) in enumerate(self.scans):
            if not cameras or eligible.isdisjoint(boxes):
                continue
            votes = view_votes(boxes.values(), cameras, world)
            for key, vote in zip(boxes, votes, strict=True):
                if vote is None or key not in eligible:
                    continue
                kind, weight, hit = vote
                weights[key] += weight
                if kind == "truck":
                    support[key] += 1
                    reliable[key] += int(weight >= .40)
                    truck[key] += weight
                    hits[i, key] = hit
        decisions = {}
        for key in sorted(eligible):
            count = len(self.sizes[key])
            if (support[key] >= 4 and reliable[key] >= 2 and 2 * support[key] >= count and
                    truck[key] >= .70 * weights[key]):
                decisions[key] = dict(original="car", support=support[key], observed=count,
                                      share=truck[key] / weights[key])

        for i, ((measured, _, _), current, early) in enumerate(zip(self.scans, published, tentative, strict=True)):
            def correct(box, key):
                hit = hits.get((i, key))
                box.update(class_name="truck", vehicle_review=decisions[key], camera_recovered=False,
                           camera_evidence=[hit] if hit is not None else [])

            for box in current + early:
                if box["id"] in decisions:
                    correct(box, box["id"])
            if detections is not None:
                identities = {box["id"]: key for key, box in measured.items() if key in decisions}
                for box in detections[i]:
                    if box["id"] in identities:
                        correct(box, identities[box["id"]])
        return decisions
