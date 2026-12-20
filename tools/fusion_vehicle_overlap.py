"""Separate nearby vehicles when an identity jumps onto a different parked car."""
from collections import Counter, defaultdict
from math import dist

import numpy as np

if __package__:
    from .fusion_association import bev_iou
    from .fusion_tracker import vehicle_axis
    from .perception_data import rotation_xyzw
else:
    from fusion_association import bev_iou
    from fusion_tracker import vehicle_axis
    from perception_data import rotation_xyzw


def stable(items, stamps):
    """Summarize a short cluster using real 3D measurements only."""
    if any(stamps[j] - stamps[i] > 1.2 for (i, _), (j, _) in zip(items, items[1:])):
        return None
    centers = np.asarray([b["center"] for _, b in items])
    center = np.median(centers, axis=0)
    radius = np.linalg.norm(centers[:, :2] - center[:2], axis=1)
    if np.quantile(radius, .8) > .8 or max(radius) > 1.6:
        return None
    if sum(b["confidence"] >= .5 for _, b in items) < 2:
        return None
    size = np.median([b["size"] for _, b in items], axis=0)
    return dict(items[int(np.argmin(radius))][1], center=center.tolist(), size=size.tolist())


def fragments(stamps, history, starts):
    """Find a split with two simultaneous, spatially distinct successors."""
    for key, hits in history.items():
        for cut in range(2, len(hits) - 2):
            before, last = hits[cut-1]
            at, first = hits[cut]
            step = dist(last["center"][:2], first["center"][:2])
            if step < 2. or stamps[at] - stamps[before] > 1.6:
                continue
            prefix = stable(hits[max(0, cut-6):cut], stamps)
            tail = hits[cut:cut+6]
            other = stable(tail, stamps)
            if prefix is None or other is None or dist(prefix["center"][:2], other["center"][:2]) < 2.:
                continue
            for j in range(at, min(len(stamps), at + 4)):
                if stamps[j] - stamps[at] > 1.2:
                    break
                for new in starts[j]:
                    candidate = history[new][:6]
                    if (new == key or len(candidate) < 3 or
                            len({i for i, _ in candidate} & {i for i, _ in tail}) < 3):
                        continue
                    same = stable(candidate, stamps)
                    if same is None or same["class_name"] != prefix["class_name"]:
                        continue
                    if (dist(prefix["center"], same["center"]) > 1.5 or
                            abs(vehicle_axis(prefix) @ vehicle_axis(same)) < .90 or
                            np.max(np.abs(np.log(np.divide(prefix["size"], same["size"])))) > .25):
                        continue
                    overlap = bev_iou(prefix, same)
                    if overlap >= .5 and bev_iou(same, other) < .1:
                        yield key, new, at, dict(step_m=step, overlap=overlap)


def repair(stamps, published, tentative, scans):
    history = defaultdict(list)
    starts = defaultdict(list)
    invalid = set()
    for i, (group, early) in enumerate(zip(published, tentative, strict=True)):
        for box in group + early:
            if box["class_name"] not in ("car", "truck", "bus") or box["coasting"]:
                continue
            key = box["id"]
            raw = scans[i][0].get(key)
            if raw is None or vehicle_axis(raw) is None or raw["class_name"] != box["class_name"]:
                invalid.add(key)
                continue
            if not history[key]:
                starts[i].append(key)
            elif history[key][0][1]["class_name"] != raw["class_name"]:
                invalid.add(key)
            history[key].append((i, raw))

    proposals = [pair for pair in fragments(stamps, history, starts)
                 if pair[0] not in invalid and pair[1] not in invalid]
    claims = Counter(key for a, b, _, _ in proposals for key in (a, b))
    swap = {}
    for a, b, cut, evidence in proposals:
        if claims[a] == claims[b] == 1:
            swap[a] = b, cut, evidence
            swap[b] = a, cut, evidence
    if not swap:
        return published, tentative, 0

    def apply(i, box):
        key = box["id"]
        if key not in swap or i < swap[key][1]:
            return box
        new, _, evidence = swap[key]
        return dict(box, id=new, input_id=key, identity_repair=evidence)

    def rewrite(rows):
        return [[apply(i, b) for b in row] for i, row in enumerate(rows)]

    return rewrite(published), rewrite(tentative), len(swap) // 2


def check_gaps(frames, groups, read_points):
    """Validate interpolation across a repaired ID boundary against the current scan."""
    affected = {b["id"] for group in groups for b in group if "identity_repair" in b}
    pending = defaultdict(list)
    history = {key: [] for key in affected}
    for i, group in enumerate(groups):
        for box in group:
            if box["id"] in affected:
                history[box["id"]].append((i, box))
    for items in history.values():
        hits = [(pos, i, b) for pos, (i, b) in enumerate(items) if not b["coasting"]]
        for (lo, start, a), (hi, end, b) in zip(hits, hits[1:]):
            if "identity_repair" not in b or "identity_repair" in a or hi == lo + 1:
                continue
            first = frames[start]["timestamp_ns"]
            duration = frames[end]["timestamp_ns"] - first
            if not 0 < duration <= 2_100_000_000:
                continue
            delta = np.subtract(b["center"], a["center"])
            velocity = delta[:2] / (duration * 1.e-9)
            for i, predicted in items[lo+1:hi]:
                alpha = (frames[i]["timestamp_ns"] - first) / duration
                center = np.asarray(a["center"]) + delta * alpha
                pending[i].append((predicted, center, velocity))

    stats = Counter(supported=0, withheld=0)
    for i, candidates in pending.items():
        world = np.asarray(frames[i]["world_from_lidar"])
        cloud = read_points(frames[i])[:, :3] @ world[:3, :3].T + world[:3, 3]
        for box, center, velocity in candidates:
            # Count points inside the cuboid, away from the road and roof.
            local = (cloud - center) @ rotation_xyzw(box["orientation_xyzw"])
            half = np.asarray(box["size"]) * [.5, .5, .4]
            hits = int(np.count_nonzero(np.all(np.abs(local) < half, axis=1)))
            if hits < 3 or any(other["id"] != box["id"] and other["class_name"] in ("car", "bus", "truck")
                               and dist(other["center"][:2], center[:2]) < 1.5 for other in groups[i]):
                # Only retract synthetic interpolation. Retain the forward track if one existed.
                if box.get("interpolated") and "input_id" not in box:
                    groups[i].remove(box)
                    stats["withheld"] += 1
                continue
            box.update(center=center.tolist(), velocity=velocity.tolist(), interpolated=True,
                       camera_evidence=[], camera_recovered=False, previous_sweep=False,
                       repair_returns=hits)
            stats["supported"] += 1
    return dict(stats)
