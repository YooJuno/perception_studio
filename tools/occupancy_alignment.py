"""Offline diagnostic using the original nuScenes instance poses, never predicted tracks."""

from dataclasses import dataclass

import numpy as np

if __package__:
    from .nuscenes_labels import checked_frames, nusc
else:
    from nuscenes_labels import checked_frames, nusc


def reference_boxes(dataset, recording):
    metadata = dataset / "v1.0-mini"
    frames = checked_frames(dataset, recording, metadata)
    categories = nusc._index(nusc._records(metadata / "category.json"), "token", "category")
    return nusc._load_annotations(metadata, set(frames), categories)


@dataclass
class TrackedReturns:
    poses: dict
    crops: dict


def collect(points, world_from_lidar, annotations):
    """Keep only uniquely assigned returns in object coordinates. Overlaps stay in the original scan."""
    world = points @ world_from_lidar[:3, :3].T + world_from_lidar[:3, 3]
    order = np.argsort(world[:, 0])
    xs = world[order, 0]
    assignments = np.zeros(len(points), dtype=np.int32)
    poses, crops = {}, {}
    for box in annotations:
        if not box.category_name.startswith(("vehicle.", "human.pedestrian.")):
            continue
        key = box.instance_token
        if key in poses:
            raise ValueError("Duplicate nuScenes object in the same frame")
        rotation = np.asarray(nusc._rotation_matrix(box.rotation)).reshape(3, 3)
        center = np.asarray(box.translation)
        poses[key] = rotation, center
        half = np.asarray(box.size)[[1, 0, 2]] / 2
        radius = np.abs(rotation[0]) @ half
        start = xs.searchsorted(center[0] - radius)
        stop = xs.searchsorted(center[0] + radius, side="right")
        subset = order[start:stop]
        local = (world[subset] - center) @ rotation
        inside = np.all(np.abs(local) <= half, axis=1)
        if inside.any():
            indices = subset[inside]
            assignments[indices] += 1
            crops[key] = indices, local[inside]
    for key, (indices, local) in crops.items():
        unique = assignments[indices] == 1
        crops[key] = indices[unique], local[unique]
    return TrackedReturns(poses, crops)


def align(points, world_from_lidar, source, target):
    """Reposition just the matched past returns. Never synthesize or discard points."""
    aligned = points.astype(np.float64, copy=True)
    for key, (indices, local) in source.crops.items():
        if key not in target.poses or not len(indices):
            continue
        rotation, center = target.poses[key]
        moved = local @ rotation.T + center
        aligned[indices] = (moved - world_from_lidar[:3, 3]) @ world_from_lidar[:3, :3]
    return aligned


def changes(labels, free, before, after):
    return (before & ~after & (labels == free)), (after & ~before & (labels == free))
