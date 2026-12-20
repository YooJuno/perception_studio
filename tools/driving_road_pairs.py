"""Confirm a local pair of road markings from actual paint returns before and after this scan."""
from dataclasses import dataclass
import json
import numpy as np

if __package__:
    from .driving_road_geometry import fit_markings
else:
    from driving_road_geometry import fit_markings


@dataclass
class PaintScan:
    index: int
    stamp: int
    rotation: np.ndarray
    origin: np.ndarray
    xy: np.ndarray
    traces: list

    @classmethod
    def collect(cls, frame, result):
        pose = np.asarray(frame["world_from_ego"])
        x, y = pose[:2, 0]
        norm = np.hypot(x, y)
        if not np.isfinite(norm) or norm < 1.e-6:
            return None
        rot = np.array([[x, -y], [y, x]]) / norm
        pts = [p[2:] for m in result["markings"] for p in m["matches"]]
        if not pts:
            return None
        return cls(frame["index"], frame["timestamp_ns"], rot, pose[:2, 3], np.asarray(pts), result["traces"])


def aligned(now, other):
    """BEV alignment in the horizontal plane. Only compare distinct viewpoints."""
    delta = other.origin - now.origin
    if not (0 < abs(now.stamp - other.stamp) <= 1_120_000_000 and .45 <= np.linalg.norm(delta) <= 16.
            and now.rotation[:, 0] @ other.rotation[:, 0] >= .968):
        return None
    xy = (other.xy @ other.rotation.T + delta) @ now.rotation
    mask = (xy[:, 0] >= 2.) & (xy[:, 0] <= 26.) & (abs(xy[:, 1]) <= 6.)
    return xy[mask] if np.count_nonzero(mask) >= 6 else None


def support(trace, points):
    """Require a baseline along the marking, not just many hits on one scanner ring."""
    x, y = points.T
    first, last = trace["samples"][0][0], trace["samples"][-1][0]
    delta = np.abs(y - trace["offset_m"] - trace["slope"] * (x - 10.))
    mask = (x >= first - .6) & (x <= last + .6) & (delta <= .23)
    hits = x[mask]
    if len(hits) < 3 or len(np.unique(hits // 2)) < 2 or np.ptp(hits) < 1.5:
        return 0
    return len(hits)


def plausible(left, right):
    # Geometry for a short local measurement. Reject crossings and diverging sides.
    width = left["offset_m"] - right["offset_m"]
    return (left["offset_m"] > 0 > right["offset_m"] and 2.60 <= width <= 4.60
            and abs(left["slope"] - right["slope"]) <= .10
            and abs(left["slope"] + right["slope"]) <= .34)


def pair_at(scans, i):
    """Never fill an empty frame. At least one complete side must be measured now."""
    now = scans[i]
    if now is None or not now.traces:
        return None
    neighbors = {}
    for j in range(max(0, i - 2), min(len(scans), i + 3)):
        if i == j or scans[j] is None:
            continue
        points = aligned(now, scans[j])
        if points is not None:
            neighbors[j] = points
    if not neighbors or min(neighbors) >= i or max(neighbors) <= i:
        return None

    candidates = []
    if len(now.traces) == 2:
        candidates.append(None)
    else:
        # A neighbor is only a source of measured points, never of inferred traces.
        # Also try each separately in case a crossing spoils the combined mask.
        for group in [list(neighbors.values())] + [[points] for points in neighbors.values()]:
            for tr in fit_markings(np.concatenate([now.xy] + group)):
                if tr["side"] != now.traces[0]["side"]:
                    candidates.append(tr)

    best = result = None
    for extra in candidates:
        pair = now.traces + ([extra] if extra else [])
        left, right = sorted(pair, key=lambda t: -t["offset_m"])
        if not plausible(left, right):
            continue
        votes = [support(t, now.xy) for t in (left, right)]
        if not all(votes):
            continue
        valid = [j for j, xy in neighbors.items() if support(left, xy) and support(right, xy)]
        if not valid or min(valid) >= i or max(valid) <= i:
            continue
        score = (len(valid), min(votes), sum(votes), -max(t["max_error_m"] for t in pair))
        if best is not None and best >= score:
            continue
        best = score
        result = dict(earlier=scans[max(j for j in valid if j < i)].index,
                      later=scans[min(j for j in valid if j > i)].index,
                      left_hits=votes[0], right_hits=votes[1])
        if extra:
            result["extra"] = extra
    return result


def write_pairs(folder, scans, events, atomic_json):
    """Add pair evidence after the scene is complete, keeping single-scan traces intact."""
    lookup = {e["index"]: e for e in events}
    paired = extended = 0
    for i, scan in enumerate(scans):
        pair = pair_at(scans, i)
        if pair is None:
            continue
        path = folder / "frames" / f"{scan.index}.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        row["marking_pair"] = pair
        atomic_json(path, row)
        lookup[scan.index]["kinds"].append("pair")
        paired += 1
        extended += int("extra" in pair)
    return dict(confirmed_pairs=paired, completed_pairs=extended)
