"""Link two disjoint parked vehicle observations only when LiDAR explains the gap."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import dist, hypot

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .fusion_association import bev_iou
    from .fusion_tracker import vehicle_axis
    from .fusion_visibility import SweepVisibility
else:
    from fusion_association import bev_iou
    from fusion_tracker import vehicle_axis
    from fusion_visibility import SweepVisibility


@dataclass
class Footprint:
    first: int
    last: int
    box: dict
    axis: np.ndarray
    items: list


def footprint(items):
    hits = [(i, b) for i, b in items if not b["coasting"] and not b.get("frustum")]
    if len(hits) < 4 or len({b["class_name"] for _, b in items}) > 1:
        return None
    if np.quantile([hypot(*b["velocity"]) for _, b in hits], .8) > .65:
        return None
    points = np.asarray([b["center"] for _, b in hits])
    center = np.median(points, axis=0)
    radius = np.linalg.norm(points[:, :2] - center[:2], axis=1)
    if np.quantile(radius, .8) > .65 or max(radius) > 1.6:
        return None
    # A sustained slow roll should not be joined as parked.
    if dist(points[:2, :2].mean(axis=0), points[-2:, :2].mean(axis=0)) > .9:
        return None
    representative = hits[int(np.argmin(radius))][1]
    axis = vehicle_axis(representative)
    if axis is None:
        return None
    size = np.median([b["size"] for _, b in hits], axis=0)
    box = dict(representative, center=center.tolist(), size=size.tolist())
    return Footprint(hits[0][0], hits[-1][0], box, axis, items)


def compatible(a, b, stamps):
    gap = stamps[b.first] - stamps[a.last]
    if (a.items[-1][0] >= b.items[0][0] or b.first - a.last < 4 or not 0 < gap <= 10_000_000_000 or
            a.box["class_name"] != b.box["class_name"]):
        return False
    if any(stamps[i] - stamps[i-1] > 850_000_000 for i in range(a.last + 1, b.first + 1)):
        return False
    shift = np.subtract(b.box["center"], a.box["center"])
    if (abs(shift[2]) > .6 or abs(a.axis @ b.axis) < .90 or
            max(abs(shift[0] * axis[1] - shift[1] * axis[0]) for axis in (a.axis, b.axis)) > .75 or
            max(abs(np.log(np.divide(a.box["size"], b.box["size"])))) > .25):
        return False
    return bev_iou(a.box, b.box) >= .40


def link(frames, groups, read_points):
    history = defaultdict(list)
    for i, group in enumerate(groups):
        for box in group:
            if box["class_name"] in ("car", "truck", "bus"):
                history[box["id"]].append((i, box))
    nodes = [node for items in history.values() if (node := footprint(items)) is not None]
    if len(nodes) < 2:
        return 0
    stamps = [frame["timestamp_ns"] for frame in frames]
    tree = cKDTree([node.box["center"][:2] for node in nodes])
    pairs = []
    degree = Counter()
    for i, j in sorted(tree.query_pairs(1.6)):
        a, b = sorted((nodes[i], nodes[j]), key=lambda node: node.first)
        if compatible(a, b, stamps):
            pairs.append((a, b))
            degree.update((a.box["id"], b.box["id"]))

    # Group by frame so point data is never retained for a whole scene.
    pending = defaultdict(list)
    candidates = []
    for a, b in pairs:
        old, new = a.box["id"], b.box["id"]
        if degree[old] != 1 or degree[new] != 1:
            continue
        center = np.mean([a.box["center"], b.box["center"]], axis=0).tolist()
        mask = dict(a.box, center=center)
        indices = range(a.last + 1, b.first)
        if any(other["id"] not in (old, new) and not other["coasting"] and
               other["class_name"] in ("car", "truck", "bus") and
               dist(other["center"][:2], center[:2]) < 1.5 for i in indices for other in groups[i]):
            continue
        votes = Counter()
        for i in indices:
            pending[i].append((mask, votes))
        candidates.append((old, b.items, votes, len(indices)))
    for i, requests in pending.items():
        sensor = SweepVisibility(read_points(frames[i]), frames[i]["world_from_lidar"])
        for box, votes in requests:
            ray = sensor.check(box)
            if ray.through >= 4 and ray.through >= ray.surface:
                votes["free"] += 1
            elif ray.blocked >= 4 and ray.blocked > ray.surface:
                votes["blocked"] += 1
            elif ray.surface >= 4:
                votes["surface"] += 1
    count = 0
    for old, items, votes, total in candidates:
        if votes["free"] or 3 * (votes["blocked"] + votes["surface"]) < 2 * total:
            continue
        evidence = dict(blocked=votes["blocked"], surface=votes["surface"], scans=total)
        for _, box in items:
            box.setdefault("input_id", box["id"])
            box.update(id=old, parked_link=evidence)
        count += 1
    return count
