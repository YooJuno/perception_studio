"""Offline identity association for non-overlapping camera + LiDAR KF fragments."""

from collections import defaultdict
from functools import lru_cache
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def signature(image, box):
    """Central crop avoids much of the background of a loose bounding box."""
    x, y, right, bottom = box
    dx, dy = (right - x) * 0.2, (bottom - y) * 0.15
    if right - x < 12 or bottom - y < 24:
        return None
    patch = image[max(0, int(y + dy)) : int(bottom - dy), max(0, int(x + dx)) : int(right - dx)]
    if not patch.size:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    bins = cv2.calcHist([hsv], [0, 1, 2], None, [8, 3, 4], [0, 180, 0, 256, 0, 256])
    return np.sqrt(bins / bins.sum()).flatten()


def velocity(part, first):
    samples = part[:4] if first else part[-4:]
    t = np.array([s[1] for s in samples])
    pos = np.array([s[2]["xy"] for s in samples])
    t -= t.mean()
    return t @ pos / (t @ t)


def motion_cost(left, right):
    # Both directions must predict a plausible reappearance in a short gap.
    _, end, a = left[-1]
    _, start, b = right[0]
    dt = start - end
    if a["kind"] != b["kind"] or not 0 < dt <= 3.0:
        return None
    person = a["kind"] == "person"
    delta = np.subtract(b["xy"], a["xy"])
    if np.linalg.norm(delta) > 1 + (3 if person else 14) * dt:
        return None
    va, vb = velocity(left, False), velocity(right, True)
    distance = np.linalg.norm(delta)
    if max(np.linalg.norm(va), np.linalg.norm(vb)) < 1.0 and distance < (1.1 if person else 1.7):
        return 0.5 * distance / (1.1 if person else 1.7)
    gate = (1.0 + 0.65 * dt) if person else (1.5 + 1.2 * dt)
    error = max(np.linalg.norm(delta - va * dt), np.linalg.norm(delta - vb * dt))
    if error > gate:
        return None
    return 0.72 * error / gate


def associate_scene(rows, indices, describe):
    fragments = defaultdict(list)
    ends = {}
    t0 = rows[indices[0]]["timestamp_ns"]
    previous = -1
    for i in indices:
        stamp = rows[i]["timestamp_ns"]
        if stamp <= previous:
            raise ValueError("Non-increasing timestamps for surround association")
        previous = stamp
        for track in rows[i]["depth_kf"]:
            ident = track["id"]
            ends[ident] = i
            if track["views"]:
                fragments[ident].append((i, (stamp - t0) * 1.0e-9, track))
    ids = [k for k, v in fragments.items() if len(v) >= 2]
    n = len(ids)
    if not n:
        return {}
    # Each row can select a later fragment or decline to link via a dummy column.
    costs = np.full((n, 2 * n), 0.88)
    costs[:, :n] = 1.0e6
    for i, k in enumerate(ids):
        left = fragments[k]
        for j, h in enumerate(ids):
            right = fragments[h]
            if ends[k] >= right[0][0]:
                continue
            distance = motion_cost(left, right)
            if distance is None:
                continue
            first, last = describe(left[-1]), describe(right[0])
            if first is None or last is None:
                continue
            appearance = np.sqrt(max(0.0, 1.0 - float(first @ last)))
            if appearance > 0.72:
                continue
            costs[i, j] = distance + 0.42 * appearance + 0.04 * (right[0][1] - left[-1][1])
    parent = {}
    for i, j in zip(*linear_sum_assignment(costs)):
        cost = costs[i, j]
        if j >= n or cost >= 0.88:
            continue
        if (
            min(np.min(np.delete(costs[i], j)), np.min(np.delete(costs[:, j], i), initial=1.0e6))
            < cost + 0.06
        ):
            continue
        parent[ids[j]] = ids[i]
    return parent


def relink(rows, root):
    """Only copy identities. Keep original observations, positions and coasting decisions intact."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["scene"]].append(i)

    @lru_cache(maxsize=6)
    def read(path):
        image = cv2.imdecode(np.frombuffer((root / path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Missing camera image for track association")
        return image

    @lru_cache(maxsize=512)
    def descriptor(path, box):
        return signature(read(path), box)

    def describe(sample):
        index, _, track = sample
        view = track["views"][0]
        return descriptor(rows[index]["cameras"][view["camera"]]["image"], tuple(view["box"]))

    durations = []
    for indices in groups.values():
        start = time.perf_counter()
        parent = associate_scene(rows, indices, describe)
        for i in indices:
            linked = []
            for obj in rows[i]["depth_kf"]:
                ident = obj["id"]
                while ident in parent:
                    ident = parent[ident]
                track = dict(obj, id=ident, source_id=obj["id"])
                track.pop("position_covariance", None)
                linked.append(track)
            if len({o["id"] for o in linked}) != len(linked):
                raise ValueError("Overlapping fragment IDs")
            rows[i]["depth_link"] = linked
        durations.append((time.perf_counter() - start) * 1000)
    read.cache_clear()
    return dict(zip(("p50", "p95"), np.percentile(durations, [50, 95])))
