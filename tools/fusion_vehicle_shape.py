"""Estimate a persistent vehicle envelope from recorded LiDAR observations."""
from collections import Counter, defaultdict
from math import dist, hypot

import numpy as np

if __package__:
    from .perception_data import rotation_xyzw
else:
    from perception_data import rotation_xyzw


def dimensions(observations):
    """Use complete observations preferentially, without trusting a single oversized fit."""
    sizes = np.array([box["size"] for _, box in observations if not box.get("frustum")])
    if len(sizes) < 4:
        return None
    lower, median, upper = np.quantile(sizes, [.2, .5, .8], axis=0)
    if np.any(upper - lower > .35 * median):
        return None
    return np.minimum(upper, median * 1.1)


def adjusted_xy(box, size, origin):
    """Anchor the visible side. At a grazing angle its influence falls to zero."""
    center = np.asarray(box["center"])
    axes = rotation_xyzw(box["orientation_xyzw"])
    view = ((center - origin) @ axes)[:2]
    direction = view / max(1., np.linalg.norm(view))
    # A partial return misses the far side. An oversized cluster can
    # include neighbors on either side, so shrinking it must not move its center.
    delta = .5 * (size[:2] - box["size"][:2])
    return center[:2] + axes[:2, :2] @ (direction * np.clip(delta, 0., .25))


def stationary_xy(observations, adjusted):
    if len(observations) < 5:
        return None
    speeds = [hypot(*box["velocity"]) for _, box in observations]
    if np.quantile(speeds, .80) > .55:
        return None
    points = np.asarray([adjusted[i] for i, _ in observations])
    median = np.median(points, axis=0)
    radius = np.linalg.norm(points - median, axis=1)
    if np.max(radius) > .95 or np.quantile(radius, .90) > .55:
        return None
    # A slow departure can remain inside a small radius. Check the ends separately.
    # Check the measured trajectory too. Changing the last box size can hide a departure.
    raw = np.asarray([box["center"][:2] for _, box in observations])
    for path in (raw, points):
        if dist(np.mean(path[:2], axis=0), np.mean(path[-2:], axis=0)) > .60:
            return None
    return median


def apply(box, size, aligned, parked, count):
    before = box["center"]
    stationary = parked is not None and dist(before[:2], parked) <= 1.
    xy = parked if stationary else aligned
    if stationary:
        box["velocity"] = [0., 0.]
    box["vehicle_shape"] = dict(observed=count, shift_m=dist(before[:2], xy), stationary=stationary)
    box["size"] = size.tolist()
    box["center"] = [float(xy[0]), float(xy[1]), before[2]]


def refine(groups, scans, detections=None):
    identities = defaultdict(list)
    for i, group in enumerate(groups):
        for box in group:
            if box["class_name"] in ("car", "truck", "bus"):
                identities[box["id"]].append((i, box))

    stats = Counter(tracks=0, stationary=0)
    origins = [np.asarray(world)[:3, 3] for _, world, _ in scans]
    detected = [{b["id"]: b for b in row} for row in detections] if detections is not None else None
    for items in identities.values():
        observations = [(i, box) for i, box in items if not box["coasting"]]
        size = dimensions(observations)
        if size is None:
            continue
        count = sum(not b.get("frustum") for _, b in observations)
        # A prediction does not observe a surface from the current sensor pose.
        aligned = {i: (box["center"][:2] if box["coasting"] or box.get("frustum")
                       else adjusted_xy(box, size, origins[i])) for i, box in items}
        parked = stationary_xy([(i, box) for i, box in observations if not box.get("frustum")], aligned)
        stats["tracks"] += 1
        stats["stationary"] += int(parked is not None)
        for i, box in items:
            apply(box, size, aligned[i], parked, count)
            if detected is None or box["coasting"]:
                continue
            raw = scans[i][0].get(box.get("input_id", box["id"]))
            if raw is not None and raw["id"] in detected[i]:
                measurement = detected[i][raw["id"]]
                xy = (measurement["center"][:2] if measurement.get("frustum")
                      else adjusted_xy(measurement, size, origins[i]))
                apply(measurement, size, xy, parked, count)
    return dict(stats)
