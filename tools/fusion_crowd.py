"""Resolve a missing neighbor when one 3D detection covers two camera pedestrians."""
from itertools import combinations
from math import dist

import numpy as np

if __package__:
    from . import driving_frustum as frustum
    from .camera_confirmation import overlap
    from .camera_cuboid_projection import image_box
    from .fusion_scores import category
else:
    import driving_frustum as frustum
    from camera_confirmation import overlap
    from camera_cuboid_projection import image_box
    from fusion_scores import category


def pairs(view):
    people = [obj for obj in view["detections"] if category(obj) == "pedestrian" and obj["confidence"] >= .45]
    for a, b in combinations(sorted(people, key=lambda d: sum(d["bbox_xyxy"][::2])), 2):
        left, top, right, bottom = a["bbox_xyxy"]
        x, y, r, t = b["bbox_xyxy"]
        height = .5 * (bottom - top + t - y)
        if height < 16 or min(right-left, r-x) < 8:
            continue
        separation = .5 * (x + r - left - right)
        if separation > height or separation < .09 * height:
            continue
        if abs(bottom-t) > .42 * height or abs(top-y) > .5 * height:
            continue
        if overlap(np.asarray(a["bbox_xyxy"]), np.asarray(b["bbox_xyxy"])) >= .5:
            continue
        yield a, b


def measure(view, a, b, pixels, aligned, floors, mount):
    """Partition even overlapping image boxes. One return cannot support both people."""
    mid = .25 * (sum(a["bbox_xyxy"][::2]) + sum(b["bbox_xyxy"][::2]))
    boxes = []
    for obj, side in ((a, pixels[:, 0] < mid), (b, pixels[:, 0] > mid)):
        found = frustum.proposal(obj, view, pixels[side], aligned, floors, mount, sparse=True)
        if found is None:
            return None
        box, indices = found
        hit = box["camera_evidence"][0]
        support = hit.pop("support")
        if len(indices) < 3 or support["nearer_fraction"] > .25 or support["vertical_span"] < .1:
            return None
        rect = image_box(box, view)
        if rect is None:
            return None
        hit["iou"] = overlap(rect, np.asarray(hit["bounds"]))
        if hit["iou"] < .25:
            return None
        boxes.append(box)
    return boxes


def missing(boxes, fixed):
    """Anchor just one side to a published observation. Veto a second possible match."""
    a, b = boxes
    offset = dist(a["center"][:2], b["center"][:2])
    if not .40 <= offset < 1.55 or not fixed:
        return None
    distances = [[dist(x["center"][:2], other["center"][:2]) for other in fixed] for x in boxes]
    if min(distances[1]) < min(distances[0]):
        a, b = b, a
        distances.reverse()
    anchor = int(np.argmin(distances[0]))
    if distances[0][anchor] > .36 or min(distances[1]) < .41:
        return None
    if any(d < .8 for i, d in enumerate(distances[1]) if i != anchor):
        return None
    return b, offset, a


def surplus(view, candidate, fixed):
    """A packed group must have more image observations than nearby projected detections."""
    left, top, right, bottom = candidate["camera_evidence"][0]["bounds"]
    height = bottom-top

    def close(rect):
        if rect is None:
            return False
        x, y, r, t = rect
        return (abs((x+r) - (left+right)) < 3. * height and abs(t-bottom) < .5 * height
                and abs(y-top) < .55 * height)

    people = sum(1 for obj in view["detections"] if category(obj) == "pedestrian"
                 and obj["confidence"] >= .35 and close(obj["bbox_xyxy"]))
    if people < 2:
        return False
    seen = sum(1 for b in fixed if dist(b["center"][:2], candidate["center"][:2]) <= 2.65
               and close(image_box(b, view)))
    return seen < people


def recover(frame, views, fixed, ego, read_points):
    if not fixed:
        return []
    obstacles = None
    candidates = []
    for view in views:
        nearby = list(pairs(view))
        if not nearby:
            continue
        if obstacles is None:
            mount = np.asarray(frame["detector_from_lidar"])
            obstacles = frustum.obstacle_returns(read_points(frame), mount)
        scan, aligned, floors = obstacles
        pixels = frustum.project(scan, view, with_indices=True)
        for a, b in nearby:
            boxes = measure(view, a, b, pixels, aligned, floors, mount)
            if not boxes or any(dist(x["center"][:2], ego) > 30. for x in boxes):
                continue
            result = missing(boxes, fixed)
            if result is None:
                continue
            box, offset, partner = result
            score = min(hit["score"] * hit["iou"] for x in boxes for hit in x["camera_evidence"])
            candidates.append((view, dict(box, pair_separation_m=offset, detail_returns=box["lidar_returns"],
                                          partner_evidence=partner["camera_evidence"][0],
                                          detail_score=score, previous_sweep=False,
                                          confidence=min(.46, .35 + .16 * score))))
    accepted = []
    used = set()
    for view, box in sorted(candidates, key=lambda x: -x[1]["detail_score"]):
        hit = box["camera_evidence"][0]
        key = (hit["camera"], tuple(hit["bounds"]))
        if key in used or not surplus(view, box, fixed + accepted):
            continue
        if any(dist(box["center"][:2], q["center"][:2]) < .75 for q in accepted):
            continue
        used.add(key)
        accepted.append(dict(box, id=f"neighbor-{len(accepted)}"))
    return accepted
