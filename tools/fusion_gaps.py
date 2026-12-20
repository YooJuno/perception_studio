"""Short, evidence-gated pedestrian gaps for the recorded two-scan pass."""
from collections import Counter, defaultdict
from math import dist, hypot

import numpy as np

if __package__:
    from .fusion_static import image_support
    from .fusion_tracker import transform_box
    from .fusion_visibility import SweepVisibility
else:
    from fusion_static import image_support
    from fusion_tracker import transform_box
    from fusion_visibility import SweepVisibility


def proposals(stamps, history, *, detail_only=False):
    """Use only measured endpoints, with a consistent approach or departure."""
    for j, ((start, a), (end, b)) in enumerate(zip(history, history[1:])):
        if detail_only and ("detail_link" not in b or "detail_link" in a):
            continue
        duration = stamps[end] - stamps[start]
        if end <= start + 1 or not 0 < duration <= 2.1:
            continue
        delta = np.subtract(b["center"], a["center"])
        velocity = delta[:2] / duration
        if not .35 <= hypot(*velocity) <= 2.5:
            continue

        def discrepancy(index, at, box):
            if not 0 <= index < len(history):
                return float("inf")
            other, sample = history[index]
            dt = stamps[at] - stamps[other]
            if not 0 < abs(dt) < 1.05:
                return float("inf")
            prior = np.subtract(box["center"][:2], sample["center"][:2]) / dt
            return dist(prior, velocity)

        approach = discrepancy(j - 1, start, a)
        departure = discrepancy(j + 2, end, b)
        if min(approach, departure) > .8:
            continue
        for i in range(start + 1, end):
            ratio = (stamps[i] - stamps[start]) / duration
            center = np.asarray(a["center"]) + delta * ratio
            source = a if ratio <= .5 else b
            # An interpolated box must not inherit either endpoint's camera detection.
            box = dict(id=a["id"], class_name="pedestrian", center=center.tolist(),
                       size=source["size"], orientation_xyzw=source["orientation_xyzw"],
                       velocity=velocity.tolist(), confidence=.75 * min(a["confidence"], b["confidence"]),
                       coasting=True, interpolated=True, camera_evidence=[], camera_recovered=False)
            yield i, box, max(approach, departure) <= .75


def support(box, sensor, local, cameras, consistent_both):
    rays = sensor.check(box)
    if rays.through > max(3, 2 * rays.surface):
        return None
    score = image_support(transform_box(box, local), cameras)
    if score is not None and score >= .08:
        return "camera"
    if rays.surface >= 2:
        return "lidar"
    if rays.blocked >= 3 and consistent_both:
        return "occluded"
    return None


def bridge(frames, groups, views, read_points, *, detail_only=False):
    """Repair only missing or coasting boxes. Never change the measured positions or IDs."""
    history = defaultdict(list)
    timestamps = []
    for i, (frame, group, _) in enumerate(zip(frames, groups, views, strict=True)):
        timestamps.append((frame["timestamp_ns"] - frames[0]["timestamp_ns"]) * 1.e-9)
        for box in group:
            if box["class_name"] == "pedestrian" and not box["coasting"] and "surface_review" not in box:
                history[box["id"]].append((i, box))
    pending = defaultdict(list)
    for samples in history.values():
        for index, box, consistent in proposals(timestamps, samples, detail_only=detail_only):
            pending[index].append((box, consistent))

    counts = Counter(added=0, corrected=0, camera=0, lidar=0, occluded=0)
    for index, candidates in pending.items():
        frame = frames[index]
        group = groups[index]
        world = np.asarray(frame["world_from_lidar"])
        ego = np.asarray(frame["world_from_ego"])[:2, 3]
        local = np.linalg.inv(world)
        sensor = None
        for box, consistent in sorted(candidates, key=lambda item: -item[0]["confidence"]):
            xy = box["center"][:2]
            if dist(xy, ego) > 30.:
                continue
            if any(other["id"] != box["id"] and other["class_name"] == "pedestrian" and
                   "surface_review" not in other and dist(xy, other["center"][:2]) < .60 for other in group):
                continue
            if sensor is None:
                sensor = SweepVisibility(read_points(frame), world)
            cue = support(box, sensor, local, views[index], consistent)
            if not cue:
                continue
            box["gap_support"] = cue
            existing = next((j for j, other in enumerate(group) if other["id"] == box["id"]), None)
            if existing is not None:
                if not group[existing]["coasting"]:
                    continue
                # Reposition the original prediction without changing the track's
                # confidence. Interpolation is not an independent measurement.
                box["confidence"] = group[existing]["confidence"]
                group[existing] = box
                counts["corrected"] += 1
            else:
                group.append(box)
                counts["added"] += 1
            counts[cue] += 1
    return dict(counts)


def stabilize_vehicles(frames, groups, scans):
    """Remove a short prediction excursion between two nearby measured vehicle boxes."""
    kinds = ("car", "truck", "bus")
    stamps = [f["timestamp_ns"] for f in frames]
    history = defaultdict(list)
    for i, group in enumerate(groups):
        for box in group:
            if box["class_name"] in kinds:
                history[box["id"]].append((i, box))

    count = 0
    for items in history.values():
        previous = None
        for at, (end, b) in enumerate(items):
            if b["coasting"]:
                continue
            actual = scans[end][0].get(b.get("input_id", b["id"]))
            before = previous
            previous = None
            if not actual or actual.get("frustum") or actual["confidence"] < .5:
                continue
            previous = (at, end, b, actual)
            if before is None:
                continue
            pos, start, a, raw = before
            span = stamps[end] - stamps[start]
            if at == pos + 1 or not 0 < span <= 2_100_000_000 or a["class_name"] != b["class_name"]:
                continue
            # Check raw endpoints too. The smoothed positions alone can mask an ID change.
            if (dist(raw["center"][:2], actual["center"][:2]) > 1. or
                    dist(a["center"][:2], b["center"][:2]) > .75):
                continue
            delta = np.subtract(b["center"], a["center"])
            for i, box in items[pos + 1:at]:
                ratio = (stamps[i] - stamps[start]) / span
                center = np.asarray(a["center"]) + delta * ratio
                if not .4 <= dist(center[:2], box["center"][:2]) <= 3.:
                    continue
                if any(other["id"] != box["id"] and other["class_name"] in kinds and
                       dist(other["center"][:2], center[:2]) < 1.5 for other in groups[i]):
                    continue
                box.update(center=center.tolist(), velocity=(delta[:2] / (span * 1.e-9)).tolist(),
                           interpolated=True, gap_support="vehicle", camera_recovered=False,
                           camera_evidence=[], previous_sweep=False)
                count += 1
    return count
