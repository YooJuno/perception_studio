"""Relink a pair of pedestrian paths when an observed queue is split by an ID jump."""
from collections import Counter, defaultdict
from math import dist

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def _locations(times, rows):
    """Find repeated world positions using measurements only, independent of assigned ID."""
    samples = [(i, b["center"][:2]) for i, row in enumerate(rows)
               for b in row.values() if not b["coasting"]]
    if len(samples) < 15:
        return []
    frames, xy = map(np.asarray, zip(*samples, strict=True))
    stamps = times[frames]
    tree = cKDTree(xy)
    candidates = []
    for k, center in enumerate(xy):
        near = sorted(tree.query_ball_point(center, .32))
        if len(near) < 5:
            continue
        cuts = np.flatnonzero(np.diff(stamps[near]) > 1.25) + 1
        for run in np.split(np.asarray(near), cuts):
            if len(run) < 5 or k not in run:
                continue
            t = stamps[run]
            if t[-1] - t[0] < 2. or len(np.unique(t)) < max(5, .85 * len(run)):
                continue
            position = np.median(xy[run], axis=0)
            delta = xy[run] - position
            dt = t - t.mean()
            speed = np.linalg.norm(dt @ delta / (dt @ dt))
            scatter = np.median(np.linalg.norm(delta, axis=1))
            if speed <= .14 and scatter <= .23:
                candidates.append((len(run), -scatter, position, t[0], t[-1]))
    locations = []
    for _, _, center, start, end in sorted(candidates, key=lambda x: x[:2], reverse=True):
        if not any(dist(center, other) < .55 and max(start - stop, begin - end) < 1.5
                   for other, begin, stop in locations):
            locations.append((center, start, end))
    # Require at least two other nearby positions observed at the same time.
    return [(c, a, b) for c, a, b in locations
            if sum(dist(c, p) < 3.5 and min(b, r) - max(a, l) >= 1. for p, l, r in locations) >= 3]


def _places(stamp, row, locations):
    nearby = [(k, p) for k, (p, start, end) in enumerate(locations) if start - 1. <= stamp <= end + 1.]
    keys = [k for k, b in row.items() if not b["coasting"]]
    if not nearby or not keys:
        return {}
    centers = np.array([p for _, p in nearby])
    people = np.array([row[k]["center"][:2] for k in keys])
    cost = np.linalg.norm(centers[:, None, :] - people[None, :, :], axis=2)
    matches = linear_sum_assignment(np.where(cost <= .34, cost, 1.e6))
    return {keys[j]: nearby[i][0] for i, j in zip(*matches, strict=True) if cost[i, j] <= .34}


def _distance(a, b):
    return dist(a["center"][:2], b["center"][:2])


def _pairs(earlier, prior, current, before, after):
    """Only accept reciprocal swaps among existing tracks, never invent a new identity."""
    # A prediction may lie in the previous frame, but both current identities
    # need actual returns. A coasting track must never take an observed ID.
    common = sorted(k for k in prior.keys() & current.keys() if not current[k]["coasting"])
    switches = [k for k in common if k in before and before[k] != after.get(k)
                and _distance(prior[k], current[k]) >= .65]
    if not switches:
        return
    keys = [k for k in common if any(_distance(current[k], current[t]) <= 1.6 for t in switches)]
    last = np.array([prior[k]["center"][:2] for k in keys])
    now = np.array([current[k]["center"][:2] for k in keys])
    step = np.linalg.norm(last[:, None] - now[None, :], axis=2)
    close = np.linalg.norm(now[:, None] - now[None, :], axis=2) <= 1.6
    same = np.array([[before.get(a, -1) == after.get(b, -2) for b in keys] for a in keys])
    changed = ~np.eye(len(keys), dtype=bool)
    # A change has a cost. A repeated measurement at the same place earns a discount.
    cost = step + .08 * changed - .22 * same
    cost[changed & (~close | (step > 1.6))] = 1.e6
    order = linear_sum_assignment(cost)[1]
    for i, j in enumerate(order):
        if i >= j or order[j] != i:
            continue
        a, b = keys[i], keys[j]
        if not ((same[i, j] and a in switches) or (same[j, i] and b in switches)):
            continue
        # A one-frame excursion followed by a return is not a lasting ID change.
        if any(k in earlier and earlier[k]["id"] == prior[k]["id"]
               and _distance(earlier[k], current[k]) <= .3 and _distance(earlier[k], prior[k]) > .3
               for k in (a, b)):
            continue
        yield a, b


def _refit(times, rows, affected):
    """Recompute velocity near a splice from measured positions on its new path."""
    tracks = defaultdict(list)
    for i, row in enumerate(rows):
        for b in row.values():
            if b["id"] in affected:
                tracks[b["id"]].append((times[i], b))
    count = 0
    for key, samples in tracks.items():
        for stamp, box in samples:
            if box["coasting"] or not any(abs(stamp - t) <= .60 for t in affected[key]):
                continue
            measured = [(t - stamp, *b["center"][:2]) for t, b in samples
                        if not b["coasting"] and abs(t - stamp) <= 1.1]
            if len(measured) < 3:
                continue
            data = np.array(measured)
            t, xy = data[:, 0], data[:, 1:]
            a, b = np.triu_indices(len(t), 1)
            valid = t[b] - t[a] >= .25
            if not np.any(valid):
                continue
            # Median pairwise slope rejects an occasional measurement on another path.
            a, b = a[valid], b[valid]
            speed = np.median((xy[b] - xy[a]) / (t[b] - t[a])[:, None], axis=0)
            origins = xy - t[:, None] * speed
            good = np.linalg.norm(origins - np.median(origins, axis=0), axis=1) <= .30
            t, xy = t[good], xy[good]
            if len(t) < 3 or t[-1] - t[0] < .7 or t[0] > .55 or t[-1] < -.55:
                continue
            dt = t - t.mean()
            speed = (dt @ (xy - xy.mean(axis=0))) / (dt @ dt)
            if np.linalg.norm(speed) > 2.5:
                continue
            box["velocity"] = speed.tolist()
            box["standing_speed"] = len(t)
            box.pop("velocity_refined", None)
            if "pedestrian_motion" in box:
                box["pedestrian_motion"] = dict(box["pedestrian_motion"], velocity=False)
            count += 1
    return count


def refine(frames, groups):
    """Apply one permutation to each suffix. No edits to boxes, scores, counts or order."""
    stats = Counter(locations=0, pairs=0, relinked_boxes=0, speeds=0)
    if not frames:
        return dict(stats)
    times = np.array([(f["timestamp_ns"] - frames[0]["timestamp_ns"]) * 1.e-9 for f in frames])
    rows = [{b["id"]: b for b in group if b["class_name"] == "pedestrian" and "surface_review" not in b}
            for group in groups]
    locations = _locations(times, rows)
    if not locations:
        return dict(stats)
    stats["locations"] = len(locations)
    rename, previous = {}, {}
    affected = defaultdict(list)
    for i, (stamp, row) in enumerate(zip(times, rows, strict=True)):
        places = _places(stamp, row, locations)
        if i and 0. < stamp - times[i - 1] <= .75:
            earlier = rows[i - 2] if i >= 2 and stamp - times[i - 2] <= 1.5 else {}
            for a, b in _pairs(earlier, rows[i - 1], row, previous, places):
                rename[a], rename[b] = rename.get(b, b), rename.get(a, a)
                stats["pairs"] += 1
                for k, partner in ((a, b), (b, a)):
                    prior = rows[i - 1]
                    affected[rename[k]].append(stamp)
                    row[k]["standing_link"] = dict(previous=prior[k]["id"],
                                                    step_m=_distance(prior[k], row[k]),
                                                    linked_m=_distance(prior[partner], row[k]),
                                                    repeated=k in places and places[k] == previous.get(partner))
        for k, box in row.items():
            if k in rename and k != rename[k]:
                box["id"] = rename[k]
                stats["relinked_boxes"] += 1
        previous = places
    stats["speeds"] = _refit(times, rows, affected)
    return dict(stats)
