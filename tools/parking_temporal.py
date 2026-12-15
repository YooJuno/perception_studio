"""Offline and causal consensus of directed parking entrances across registered AVM frames."""

from collections import deque

import numpy as np
from scipy.spatial import cKDTree


def consensus(stamps, transforms, candidates, ppm):
    """Align each continuous segment to its first frame. An interruption clears all votes."""
    if not len(stamps) == len(transforms) == len(candidates) or any(
        b <= a for a, b in zip(stamps, stamps[1:])
    ):
        raise ValueError("Expected one transform and proposal set per increasing timestamp")
    start = 0
    out = []
    for i in range(1, len(stamps) + 1):
        if i < len(stamps) and transforms[i] is not None and stamps[i] - stamps[i - 1] <= 200_000_000:
            continue
        out.extend(_segment(np.asarray(stamps[start:i]), transforms[start:i], candidates[start:i], ppm))
        start = i
    return out


class CausalEntrances:
    """Only the current frame and the preceding 650 ms can vote. No retroactive edits."""

    def __init__(self, ppm):
        self.ppm = ppm
        self.history = deque()

    def step(self, stamp, transform, proposals):
        if self.history:
            dt = stamp - self.history[-1][0]
            if dt <= 0:
                raise ValueError("Expected increasing parking timestamps")
            if transform is None or dt > 200_000_000:
                self.history.clear()
        while self.history and stamp - self.history[0][0] > 650_000_000:
            self.history.popleft()
        self.history.append((stamp, transform, proposals))
        if len(self.history) < 3:
            return []
        stamps, transforms, candidates = zip(*self.history)
        return _segment(np.asarray(stamps), transforms, candidates, self.ppm, current_only=True)[0]


def _segment(stamps, transforms, candidates, ppm, current_only=False):
    minimum = 3 if current_only else 5
    poses = [np.eye(3)]
    for m in transforms[1:]:
        poses.append(np.vstack([m, [0, 0, 1]]) @ poses[-1])
    poses = np.asarray(poses)
    indices = np.repeat(np.arange(len(stamps)), [len(group) for group in candidates])
    if not len(indices):
        return [[]] if current_only else [[] for _ in stamps]
    raw = [obj for group in candidates for obj in group]
    corners = np.array([obj["polygon"][:2] for obj in raw], dtype=float)
    scores = np.array([obj["score"] for obj in raw])
    # Image motion is rigid, so transpose is the inverse rotation.
    floor = (corners - poses[indices, None, :2, 2]) @ poses[indices, :2, :2]
    time = (stamps - stamps[0]) * 1e-9
    radius = 0.65
    neighbors = cKDTree(np.column_stack([floor.reshape(-1, 4) / (0.25 * ppm), time[indices] / radius]))
    votes = [[] for _ in stamps]
    for i, group in enumerate(neighbors.query_ball_tree(neighbors, 1.0, p=np.inf)):
        if len(group) < minimum:
            continue
        # Each proposal set is spatially suppressed. Count at most one vote per image.
        ids = np.array(group)
        _, pick = np.unique(indices[ids], return_index=True)
        ids = ids[pick]
        if len(ids) < minimum:
            continue
        weights = scores[ids]
        if weights.mean() < 0.78 or (weights.max() < 0.86 and (weights > 0.79).sum() < 2):
            continue
        pair = np.median(floor[ids], axis=0)
        a = time[indices[ids].min()]
        b = time[indices[ids].max()]
        # Allow a very short projection beyond the observed support.
        lo = np.searchsorted(time, a - 0.21)
        hi = np.searchsorted(time, b + 0.21, side="right")
        strength = float(weights.mean() + 0.02 * min(len(ids), 8))
        for t in range(len(stamps) - 1 if current_only else lo, hi):
            votes[t].append((strength, i, pair, len(ids)))
    output = []
    for k in range(len(stamps) - 1 if current_only else 0, len(stamps)):
        bucket = votes[k]
        current = []
        centers = []
        for strength, _, pair, support in sorted(bucket, key=lambda x: -x[0]):
            a, b = pair @ poses[k, :2, :2].T + poses[k, :2, 2]
            if min(*a, *b) < 0 or max(*a, *b) >= 600:
                continue
            center = (a + b) * 0.5
            if any((center - c) @ (center - c) < (0.9 * ppm) ** 2 for c in centers):
                continue
            centers.append(center)
            shift = np.array([b[1] - a[1], a[0] - b[0]])
            length = np.linalg.norm(shift)
            if length < 1:
                continue
            shift *= 5 * ppm / length
            direct = any(
                obj["score"] > 0.79
                and np.linalg.norm(np.asarray(obj["polygon"][:2]) - [a, b], axis=1).max() <= 0.4 * ppm
                for obj in candidates[k]
            )
            current.append(
                dict(
                    polygon=np.rint([a, b, b + shift, a + shift]).astype(int).tolist(),
                    angle=90,
                    support=support,
                    inferred=not direct,
                    state=None,
                )
            )
        output.append(current)
    return output
