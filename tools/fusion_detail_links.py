"""Recover an ended pedestrian ID only from an unambiguous run of camera and LiDAR hits."""
from collections import defaultdict
from math import dist, hypot

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .fusion_offline import fit
else:
    from fusion_offline import fit


def _unique(costs, margin):
    """Reject near ties on either side of the assignment, including crossing pedestrians."""
    if not costs.size:
        return
    for i, j in zip(*linear_sum_assignment(costs)):
        best = costs[i, j]
        if (best < 1.e5 and np.count_nonzero(costs[i] <= best + margin) == 1 and
                np.count_nonzero(costs[:, j] <= best + margin) == 1):
            yield i, j


def fragments(stamps, untracked):
    """Build short, disjoint sequences without crossing a missing frame."""
    pieces = []
    previous = []
    for i, row in enumerate(untracked):
        active = [b for b in row if "detail_track" not in b]
        dt = stamps[i] - stamps[i - 1] if i else 0.
        costs = np.full((len(previous), len(active)), 1.e6)
        proximity = costs.copy()
        if 0. < dt <= .75:
            for left, seq in enumerate(previous):
                at, previous_box = seq[-1]
                a = previous_box["center"]
                expected = np.asarray(a[:2])
                if len(seq) >= 2:
                    earlier, previous_box = seq[-2]
                    step = expected - previous_box["center"][:2]
                    expected = expected + step * dt / (stamps[at] - stamps[earlier])
                for right, box in enumerate(active):
                    b = box["center"]
                    delta = dist(a[:2], b[:2])
                    if abs(a[2] - b[2]) <= .55 and delta <= .25 + 2.4 * dt:
                        proximity[left, right] = delta
                        residual = dist(expected, b[:2])
                        if len(seq) == 1 or residual <= .25 + .5 * dt:
                            costs[left, right] = residual
        # Accept only if both position and short-term motion agree. A close
        # crossing is a reason to stop a sequence, even when one cost is clear.
        near = set(_unique(proximity, .35))
        parents = {j: previous[k] for k, j in _unique(costs, .35) if (k, j) in near}
        previous = []
        for j, box in enumerate(active):
            if j not in parents:
                parents[j] = []
                pieces.append(parents[j])
            parents[j].append((i, box))
            previous.append(parents[j])
    return [piece for piece in pieces if len(piece) >= 3]


def motion_cost(before, after, gap):
    """Compare two local motion fits projected to their shared gap midpoint."""
    p, v = before
    q, w = after
    speeds = hypot(*v[:2]), hypot(*w[:2])
    if (min(speeds) < .3 or max(speeds) > 2.8 or abs(p[2] - q[2]) > .6 or
            v[:2] @ w[:2] < .5 * speeds[0] * speeds[1] or dist(v, w) > 1.25):
        return None
    forward = dist(p[:2] + v[:2] * gap, q[:2])
    midpoint = dist(p[:2] + .5 * v[:2] * gap, q[:2] - .5 * w[:2] * gap)
    # Allow stride variation along the heading. A jump toward a parallel
    # walker is less plausible, even when both have nearly identical speeds.
    cross = abs((q[0] - p[0]) * v[1] - (q[1] - p[1]) * v[0]) / speeds[0]
    if cross > .45 or forward > min(.60, .30 + .25 * gap) or midpoint > .45 + .25 * gap:
        return None
    return .5 * (forward + midpoint) + .25 * dist(v, w)


def reconnect(frames, groups, extra):
    """Attach a later sequence to an existing ID. Never rewrite an earlier association."""
    if sum(any("detail_track" not in b for b in row) for row in extra) < 3:
        return 0
    stamps = [(frame["timestamp_ns"] - frames[0]["timestamp_ns"]) * 1.e-9 for frame in frames]
    pieces = fragments(stamps, extra)
    if not pieces:
        return 0
    observed = defaultdict(list)
    last = {}
    for i, group in enumerate(groups):
        for box in group:
            if box["class_name"] == "pedestrian" and "surface_review" not in box:
                last[box["id"]] = i
                if not box["coasting"]:
                    observed[box["id"]].append((i, box))

    ends = []
    for key, items in observed.items():
        end = items[-1][0]
        recent = [(i, box) for i, box in items if stamps[end] - stamps[i] <= 1.6]
        if len(recent) >= 3 and stamps[end] - stamps[recent[0][0]] >= .8:
            ends.append((key, end, fit(stamps, recent, stamps[end])))
    costs = np.full((len(ends), len(pieces)), 1.e6)
    for j, piece in enumerate(pieces):
        start = piece[0][0]
        if any(other["class_name"] == "pedestrian" and "surface_review" not in other and
               dist(box["center"][:2], other["center"][:2]) < .70
               for i, box in piece for other in groups[i]):
            continue
        after = fit(stamps, piece, stamps[start])
        for i, (key, end, before) in enumerate(ends):
            gap = stamps[start] - stamps[end]
            if last[key] >= start or not 0. < gap <= 2.1:
                continue
            cost = motion_cost(before, after, gap)
            if cost is not None:
                costs[i, j] = cost
    count = 0
    for i, j in _unique(costs, .3):
        key, end, _ = ends[i]
        piece = pieces[j]
        info = dict(observations=len(piece), gap_s=stamps[piece[0][0]] - stamps[end])
        for at, box in piece:
            _, velocity = fit(stamps, piece, stamps[at])
            box.update(detail_track=key, velocity=velocity[:2].tolist())
            groups[at].append(dict(box, id=key, coasting=False, detail_link=info))
            count += 1
    return count
