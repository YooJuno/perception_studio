"""Validate weak, measured pedestrian detections against a recorded trajectory."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import dist, hypot


class TemporalReview:
    """Record actual LiDAR updates only. Coasts and camera events never add votes."""

    def __init__(self):
        self.strong = defaultdict(list)
        self.counts = defaultdict(int)
        self.candidates = []

    def observe(self, stamp, live):
        weak, strong = [], []
        for track in live:
            if track.last_lidar != stamp or not track.pedestrian:
                continue
            key = track.identity
            box = track.box
            self.counts[key] += 1
            if box["confidence"] >= .35:
                self.strong[key].append((stamp, box["confidence"]))
                strong.append(box["center"][:2])
            elif track.confirmed and .35 <= hypot(*track.state[3:]) <= 3.5:
                weak.append((key, dict(box, velocity=track.state[3:].tolist())))
        self.candidates.append([(key, box) for key, box in weak
                                if all(dist(xy, box["center"][:2]) >= .8 for xy in strong)])

    def finish(self, frames, groups):
        """Return the original low-score boxes. Mark their tracks without feeding back into association."""
        added = []
        for frame, tracks, candidates in zip(frames, groups, self.candidates, strict=True):
            accepted = []
            added.append(accepted)
            if not candidates:
                continue
            stamp = frame["timestamp_ns"]
            ego = [row[3] for row in frame["world_from_ego"][:2]]
            active = {b["id"]: b for b in tracks if b["class_name"] == "pedestrian"
                      and not b["coasting"] and "surface_review" not in b}
            for key, box in sorted(candidates, key=lambda item: -item[1]["confidence"]):
                track = active.get(key)
                if track is None or self.counts[key] < 4:
                    continue
                xy = box["center"][:2]
                if (dist(xy, ego) > 30. or dist(xy, track["center"][:2]) > .55 or
                        any(dist(xy, b["center"][:2]) < .8 for b in accepted)):
                    continue
                samples = self.strong[key]
                start = bisect_right(samples, (stamp - 2_100_000_000, 1.))
                end = bisect_left(samples, (stamp + 2_100_000_000,))
                if (end - start < 2 or
                        not any(abs(t - stamp) <= 1_050_000_000 for t, _ in samples[start:end])):
                    continue
                mean = sum(score for _, score in samples[start:end]) / (end - start)
                if mean < .5:
                    continue
                info = dict(measurement=box["confidence"], observations=end-start, mean=mean)
                track["temporal_support"] = info
                accepted.append(dict(box, temporal_support=info, temporal_track=key))
        return added
