"""Conservative offline pedestrian positions and speeds from measured world-frame positions."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from math import dist, hypot

import numpy as np


def changes_course(times, xy):
    """A clear two-segment path is evidence of a real stop, start or turn."""
    if len(times) < 5:
        return False
    elapsed = times - times[0]
    duration = elapsed[-1]
    if duration <= 0.:
        return True
    direct = xy[0] + (xy[-1] - xy[0]) * (elapsed / duration)[:, None]
    error = np.linalg.norm(xy - direct, axis=1)
    for k in range(2, len(times) - 2):
        left, right = elapsed[k], duration - elapsed[k]
        if min(left, right) < .8 or error[k] < .20:
            continue
        before = (xy[k] - xy[0]) / left
        after = (xy[-1] - xy[k]) / right
        if dist(before, after) < .45:
            continue
        predicted = xy[k] + (times - times[k])[:, None] * np.where((times < times[k])[:, None], before, after)
        residual = np.linalg.norm(xy - predicted, axis=1)
        if residual.max() <= .16 and residual.mean() < .45 * error.mean():
            return True
    return False


def fit(times, xy, confidence):
    """Offline-Poly Eq. 10 with local constant velocity and robust XY residuals."""
    if len(times) < 4 or not times[0] < 0. < times[-1] or np.min(abs(times)) > .85:
        return None
    if not np.any(confidence > 0.):
        return None
    prior = confidence / (1. + (times / 1.8)**2)
    weight = prior
    for _ in range(4):
        center = weight @ xy / weight.sum()
        mean = weight @ times / weight.sum()
        dt = times - mean
        denominator = weight @ (dt * dt)
        if denominator < 1.e-6:
            return None
        velocity = (weight * dt) @ (xy - center) / denominator
        center -= mean * velocity
        residual = np.linalg.norm(xy - center - times[:, None] * velocity, axis=1)
        # Downweight an isolated, poorly localized measurement without adding
        # confidence for a paired sweep of the same physical returns.
        weight = prior / (1. + (residual / .27)**2)

    support = np.flatnonzero(residual <= .30)
    if (len(support) < max(4, .7 * len(times)) or not times[support[0]] < 0. < times[support[-1]]
            or hypot(*velocity) > 2.5):
        return None
    if len(support) >= 5:
        left, mid, right = support[0], support[len(support) // 2], support[-1]
        before = (xy[mid] - xy[left]) / (times[mid] - times[left])
        after = (xy[right] - xy[mid]) / (times[right] - times[mid])
        if dist(before, after) > .85:
            return None
    return center, velocity, residual[support]


def propose(box, dt, xy, confidence):
    primary = abs(dt) <= 2.1
    if changes_course(dt[primary], xy[primary]):
        return None
    result = fit(dt[primary], xy[primary], confidence[primary])
    weak = box["coasting"] or box["confidence"] < .6
    if result is None and weak and len(dt) >= 5 and not primary.all() and not changes_course(dt, xy):
        result = fit(dt, xy, confidence)
    if result is None:
        return None
    position, velocity, residual = result
    original = np.asarray(box["center"][:2])
    delta = dist(position, original)
    speed = hypot(*velocity)
    if delta > .85 or (speed > .6 and dist(velocity, box["velocity"]) > 1.7):
        return None
    # Do not pull a stationary person toward another walking past them.
    if speed < .3 and delta > .3:
        position = original
    elif delta > .18:
        consistent = weak and speed >= .6 and residual.max() <= .22 and residual.mean() <= .12
        limit = (.8 if box["coasting"] else .55) if consistent else .12
        position = original + (position - original) * min(1., limit / delta)
    return position, velocity, len(residual), float(residual.mean())


def resolve(people, proposals):
    """Check both proposed positions together. A veto may affect a third neighbor."""
    original = np.asarray([b["center"][:2] for b in people])
    xy = original.copy()
    for i, (position, *_) in proposals.items():
        xy[i] = position
    if len(people) < 2:
        return xy
    left, right = np.triu_indices(len(people), 1)
    delta = original[left] - original[right]
    minimum = np.minimum(.55, np.linalg.norm(delta, axis=1))
    while True:
        updated = xy[left] - xy[right]
        conflicts = ((np.linalg.norm(updated, axis=1) < minimum - 1.e-8) |
                     ((updated * delta).sum(axis=1) < 0.))
        if not np.any(conflicts):
            return xy
        rejected = np.r_[left[conflicts], right[conflicts]]
        xy[rejected] = original[rejected]


def refine(frames, groups):
    """Freeze observations before fitting. A coast may be corrected but never votes."""
    stamps = [(f["timestamp_ns"] - frames[0]["timestamp_ns"]) * 1.e-9 for f in frames]
    times = defaultdict(list)
    samples = defaultdict(list)
    persons = []
    for stamp, group in zip(stamps, groups, strict=True):
        people = [b for b in group if b["class_name"] == "pedestrian" and "surface_review" not in b]
        persons.append(people)
        for b in people:
            if not b["coasting"]:
                times[b["id"]].append(stamp)
                samples[b["id"]].append([*b["center"][:2], b["confidence"]])

    counts = Counter(positions=0, velocities=0)
    for stamp, people in zip(stamps, persons, strict=True):
        proposals = {}
        for i, box in enumerate(people):
            key = box["id"]
            start = bisect_left(times[key], stamp - 3.1)
            end = bisect_right(times[key], stamp + 3.1)
            if end - start < 4:
                continue
            dt = np.array(times[key][start:end]) - stamp
            data = np.array(samples[key][start:end])
            result = propose(box, dt, data[:, :2], data[:, 2])
            if result is not None:
                proposals[i] = result
        if not proposals:
            continue
        xy = resolve(people, proposals)
        for i, (_, velocity, observed, residual) in proposals.items():
            box = people[i]
            shift = dist(box["center"][:2], xy[i])
            if shift < .005:
                shift = 0.
            else:
                box["center"] = [*xy[i].tolist(), box["center"][2]]
                counts["positions"] += 1
            # Preserve the five-frame wavelet estimate in isolated tracks.
            speed = not box.get("velocity_refined")
            if speed:
                box["velocity"] = velocity.tolist()
                counts["velocities"] += 1
            if shift or speed:
                box["pedestrian_motion"] = dict(observed=observed, residual=residual, shift=shift, velocity=speed)
    return dict(counts)
