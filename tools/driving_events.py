"""Find reviewable driving events in a completed perception run."""

import argparse
from dataclasses import dataclass
from itertools import groupby
import json
from pathlib import Path

import numpy as np

if __package__:
    from .driving_evaluation import completed_run, load_predictions, recording_frames
    from .perception_data import driving_ego_pose, rigid_transform
else:
    from driving_evaluation import completed_run, load_predictions, recording_frames
    from perception_data import driving_ego_pose, rigid_transform


ROAD_USERS = {"pedestrian", "bicycle"}
VEHICLES = {"car", "truck", "bus"}
MAX_GAP_NS = 650_000_000
MIN_DURATION_NS = 500_000_000
MAX_MOTION_NS = 3_000_000_000


@dataclass(frozen=True)
class Observation:
    index: int
    position: int
    stamp: int
    center: np.ndarray
    origin: np.ndarray
    forward: np.ndarray

    def relative(self, point):
        delta = point - self.origin
        return np.array([delta @ self.forward, delta @ np.array([-self.forward[1], self.forward[0]])])

    @property
    def distance(self):
        return float(np.linalg.norm(self.center - self.origin))


def contiguous(observations):
    start = 0
    for i in range(1, len(observations)):
        last, current = observations[i - 1:i + 1]
        if current.position != last.position + 1 or not 0 < current.stamp - last.stamp <= MAX_GAP_NS:
            yield observations[start:i]
            start = i
    if observations:
        yield observations[start:]


def event(kind, track, category, observations, peak, value):
    return dict(kind=kind, track_id=track, object_class=category, first=observations[0].index, frame=peak.index,
                last=observations[-1].index, timestamp_ns=peak.stamp, distance_m=peak.distance, magnitude=float(value),
                duration_s=(observations[-1].stamp - observations[0].stamp) / 1.e9, observations=len(observations))


def crossing(point, window):
    path = np.array([point.relative(item.center) for item in window])
    x, y = path.T
    if np.any((x < 2.) | (x > 30.)) or y[0] * y[-1] >= 0. or min(abs(y[0]), abs(y[-1])) < 1.3:
        return None
    distance = abs(y[-1] - y[0])
    if distance > 9. * (window[-1].stamp - point.stamp) / 1.e9:
        return None
    return window[int(np.argmin(np.abs(y)))], distance


def closing(point, window):
    relative = np.array([item.relative(item.center) for item in window])
    x, y = relative.T
    if np.any((x < 2.) | (x > 40.) | (np.abs(y) > 3.5)):
        return None
    elapsed_s = (window[-1].stamp - point.stamp) / 1.e9
    speed = (x[0] - x[-1]) / elapsed_s
    if elapsed_s < 1. or x[0] - x[-1] < 4. or speed < 2.:
        return None
    if np.count_nonzero(np.diff(x) > .3) > (len(x) - 1) * .25:
        return None
    return window[-1], speed


def motion_events(kind, track, category, observations, classify):
    next_start = 0
    for start, first in enumerate(observations):
        if start < next_start:
            continue
        for end in range(start + 2, len(observations)):
            duration = observations[end].stamp - first.stamp
            if duration > MAX_MOTION_NS:
                break
            if duration < MIN_DURATION_NS:
                continue
            window = observations[start:end + 1]
            match = classify(first, window)
            if match:
                peak, value = match
                yield event(kind, track, category, window, peak, value)
                # Keep the review windows disjoint.
                next_start = end + 1
                break


def find_events(tracks):
    found = []
    for (track, category), observations in tracks.items():
        for run in contiguous(observations):
            if category in ROAD_USERS:
                for nearby, region in groupby(run, lambda item: item.distance <= 15.):
                    window = list(region)
                    if nearby and len(window) >= 3 and window[-1].stamp - window[0].stamp >= MIN_DURATION_NS:
                        closest = min(window, key=lambda item: item.distance)
                        found.append(event("nearby", track, category, window, closest, closest.distance))
                found.extend(motion_events("crossing", track, category, run, crossing))
            elif category in VEHICLES:
                found.extend(motion_events("closing", track, category, run, closing))
    return sorted(found, key=lambda item: (item["frame"], item["kind"], item["track_id"]))


def analyze(recording, scene, run):
    frames, input_hash = recording_frames(recording, scene)
    receipt, digest = completed_run(run, frames, scene, input_hash)
    tracks = {}
    for position, (index, row) in enumerate(frames):
        world_from_lidar = rigid_transform(row["world_from_lidar"])
        pose = driving_ego_pose(row["dataset"], world_from_lidar, row["world_from_ego"])
        origin, forward = pose[:2, 3], pose[:2, 0]
        norm = np.linalg.norm(forward)
        if norm < 1.e-9:
            raise ValueError("Driving events need a horizontal ego heading.")
        predictions, _ = load_predictions(run, row, index, world_from_lidar, digest)
        for item in predictions:
            if item["coasting"]:
                continue
            key = item["id"], item["kind"]
            tracks.setdefault(key, []).append(Observation(index, position, row["timestamp_ns"], np.asarray(item["xy"]),
                                                          origin, forward / norm))
    return dict(type="DrivingEvents", schema_version=1, scene=scene, dataset=receipt["dataset"],
                camera_model=receipt["camera_model"], run=str(run), manifest_sha256=input_hash,
                prediction_sha256=digest.hexdigest(), recording_frames=len(frames), events=find_events(tracks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = analyze(args.recording, args.scene, args.run.resolve(strict=True))
        pending = args.output.with_suffix(".pending")
        with pending.open("x", encoding="utf-8") as output:
            json.dump(report, output, allow_nan=False, separators=(",", ":"))
            output.write("\n")
        pending.replace(args.output)
        print(f"{len(report['events'])} driving events")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Driving events: {error}\n")


if __name__ == "__main__":
    main()
