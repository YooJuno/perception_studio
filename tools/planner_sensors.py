"""Causal nuScenes inputs for recorded trajectory comparisons."""

from pathlib import Path

import numpy as np

if __package__:
    from .imitate import key
    from .occupancy_coverage import read_scan
    from .perception_data import rigid_transform
else:
    from imitate import key
    from occupancy_coverage import read_scan
    from perception_data import rigid_transform


RIG = {"CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"}
MODELS = {"motion_residual": "Motion", "motion_camera_residual": "Cameras",
          "motion_lidar_residual": "LiDAR", "motion_fused_residual": "Cameras + LiDAR"}
# Ego FLU, four-metre cells with separate ground and elevated returns.
EDGES = (np.arange(-12, 41, 4), np.arange(-20, 21, 4), np.array([-1., .25, 3.5]))


def causal_targets(frames, targets):
    source = {key(frame): frame for frame in frames}
    valid = []
    for target in targets:
        frame = source[key(target)]
        cameras = frame["cameras"]
        if (frame["dataset"] != "nuscenes" or len(cameras) != len(RIG) or
                {camera["camera_id"] for camera in cameras} != RIG or not frame.get("lidar")):
            raise ValueError("Open nuScenes with LIDAR_TOP and all six cameras")
        time = target["timestamp_ns"]
        if (frame["timestamp_ns"] != time or frame["timestamp_domain"] != target["timestamp_domain"] or
                any(camera["timestamp_domain"] != frame["timestamp_domain"] or
                    abs(time - camera["timestamp_ns"]) > 50_000_000 for camera in cameras)):
            raise ValueError("Expected a LiDAR-time ego pose and cameras within 50 ms of it")
        if all(camera["timestamp_ns"] <= time for camera in cameras):
            valid.append(target)
    return valid


def cloud(frame):
    points = read_scan(Path(frame["lidar"]))
    transform = np.linalg.solve(rigid_transform(frame["world_from_ego"]), rigid_transform(frame["world_from_lidar"]))
    return points, points @ transform[:3, :3].T + transform[:3, 3]


def lidar_features(frame):
    _, points = cloud(frame)
    counts = np.histogramdd(points, bins=EDGES)[0]
    if not counts.any():
        raise ValueError(f"No LiDAR returns in the planning grid for {key(frame)}")
    return np.log1p(counts.ravel()) / np.log(256.)


def sensor_inputs(frames, targets, history, pixels, rig):
    source = {key(row): row for row in frames}
    lidar = np.stack([lidar_features(source[key(row)]) for row in targets])
    return {
        "motion_residual": (history, ("ego_history",)),
        "motion_camera_residual": (np.column_stack((history, pixels)), ("ego_history", *rig)),
        "motion_lidar_residual": (np.column_stack((history, lidar)), ("ego_history", "lidar_bev")),
        "motion_fused_residual": (np.column_stack((history, pixels, lidar)), ("ego_history", *rig, "lidar_bev")),
    }
