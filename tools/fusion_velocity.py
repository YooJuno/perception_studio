"""Paired world-frame tracking errors measured after replay, without tracker feedback."""
import numpy as np


def reference_velocities(frames, truth):
    """Central difference of the same in-range ground-truth identity across three samples."""
    targets = [{(t["kind"], t["id"]): t["xy"] for t in group} for group in truth]
    velocity = [{} for _ in frames]
    for i in range(1, len(frames) - 1):
        before, now, after = (f["timestamp_ns"] for f in frames[i - 1:i + 2])
        if not (0 < now - before <= 850_000_000 and 0 < after - now <= 850_000_000):
            continue
        dt = (after - before) * 1.e-9
        for key in targets[i].keys() & targets[i - 1].keys() & targets[i + 1].keys():
            velocity[i][key] = np.subtract(targets[i + 1][key], targets[i - 1][key]) / dt
    return velocity


class VelocityReview:
    def __init__(self, reference):
        self.reference = reference
        self.errors = {}
        self.shape_relinks = set()

    def record(self, index, matches, tracks):
        """Reuse the frame's ID evaluation assignment, including its continuity preference."""
        by_id = {t["id"]: t for t in tracks}
        for (kind, identity), expected in self.reference[index].items():
            track = by_id.get(matches.get(identity))
            if track is None:
                continue
            error = float(np.linalg.norm(np.subtract(track["velocity"], expected)))
            key = kind, index, identity
            self.errors[key] = error, track["id"]
            if kind == "car" and "vehicle_shape_relink" in track and not track.get("coasting", False):
                self.shape_relinks.add(key)

    def compare(self, baseline):
        """Pair by ground-truth ID and time, never by the assigned tracker number."""
        result = {}
        shared = self.errors.keys() & baseline.errors.keys()
        groups = {"car": (key for key in shared if key[0] == "car"),
                  "pedestrian": (key for key in shared if key[0] == "person"),
                  "lidar_shape_relink": shared & self.shape_relinks}
        for name, group in groups.items():
            keys = sorted(group)
            if not keys:
                continue
            a = np.array([baseline.errors[key][0] for key in keys])
            b = np.array([self.errors[key][0] for key in keys])
            delta = b - a
            index = int(np.argmax(delta))
            key = keys[index]
            row = dict(pairs=len(keys), mean_a=float(a.mean()), mean_b=float(b.mean()),
                       p95_a=float(np.percentile(a, 95)), p95_b=float(np.percentile(b, 95)))
            if delta[index] >= .005:
                row["largest_increase"] = dict(frame=key[1] + 1, track_a=baseline.errors[key][1],
                                               track_b=self.errors[key][1], error_a=float(a[index]),
                                               error_b=float(b[index]))
            result[name] = row
        return result
