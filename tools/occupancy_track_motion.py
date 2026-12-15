"""Move observed occupancy cells with velocities derived from measured track history."""

from collections import defaultdict

import numpy as np

if __package__:
    from .perception_data import rigid_transform
    from .processing_queue import read_json
    from .static_scene import points_inside_boxes
else:
    from perception_data import rigid_transform
    from processing_queue import read_json
    from static_scene import points_inside_boxes

MOVABLE_CLASS = {"bicycle": 2, "bus": 3, "car": 4, "motorcycle": 6, "pedestrian": 7, "person": 7, "truck": 10}


def movements(files, recording_frames):
    by_frame = {(row["scene"], row["frame"]): row for row in recording_frames}
    output = defaultdict(list)
    seen = set()
    for path in files:
        revision = read_json(path)
        if (revision.get("type"), revision.get("schema_version"), revision.get("frame_id"), revision.get("units")) != (
                "ReviewedTracklets", 1, "lidar_flu", "meters"):
            raise ValueError("Choose a reviewed LiDAR track revision")
        for track in revision["tracks"]:
            scene = track["scene"]
            key = scene, track["profile"], track["track_id"]
            if key in seen:
                raise ValueError("Track revisions overlap in the same scene and profile")
            seen.add(key)
            history = []
            for row in sorted(track["observations"], key=lambda item: item["timestamp_ns"]):
                if row["evidence"] != "observed" or row["state"] == "rejected" or row["class_name"].lower() not in MOVABLE_CLASS:
                    continue
                frame = by_frame.get((scene, row["frame"]))
                if frame is None:
                    continue
                timestamp = row["timestamp_ns"]
                if timestamp != frame["timestamp_ns"] or row["timestamp_domain"] != frame["timestamp_domain"]:
                    raise ValueError("Track observation differs from the source frame timestamp")
                box = row["box_lidar"]
                lidar = rigid_transform(frame["world_from_lidar"])
                center = lidar[:3, :3] @ np.asarray(box["center_m"], dtype=float) + lidar[:3, 3]
                label = MOVABLE_CLASS[row["class_name"].lower()]
                history = [(t, p, c) for t, p, c in history if 0 < timestamp - t <= 2_000_000_000 and c == label]
                if len(history) > 1 and timestamp - history[0][0] >= 800_000_000:
                    velocity = np.median([(center - previous) / ((timestamp - t) / 1e9) for t, previous, _ in history], axis=0)
                    velocity[2] = 0.
                    if .5 <= np.linalg.norm(velocity) <= 35.:
                        ego = rigid_transform(frame["world_from_ego"])
                        output[(scene, frame["sample_token"])].append((label, box, np.linalg.solve(lidar, ego),
                                                                         ego[:3, :3].T @ velocity))
                history.append((timestamp, center, label))
    return output


def forecast(source, grid, active, elapsed, origin, voxel, free):
    result = source.reshape(-1).copy()
    removals = set()
    targets = []
    for label, box, lidar_from_ego, velocity in active:
        candidates = np.flatnonzero(source.reshape(-1) == label)
        xyz = grid[candidates] @ lidar_from_ego[:3, :3].T + lidar_from_ego[:3, 3]
        inside = points_inside_boxes(xyz, (box,), 0.)
        indices = np.array([index for index in candidates[inside] if index not in removals], dtype=np.int64)
        removals.update(indices)
        destination = np.floor((grid[indices] + velocity * elapsed - origin) / voxel).astype(np.int32)
        valid = np.all((destination >= 0) & (destination < source.shape), axis=1)
        targets.append((np.ravel_multi_index(destination[valid].T, source.shape), label))
    if removals:
        result[list(removals)] = free
        for index, label in targets:
            vacant = index[result[index] >= free]
            result[vacant] = label
    return result.reshape(source.shape), len(removals)
