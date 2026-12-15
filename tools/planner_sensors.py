"""Causal nuScenes and KITTI Raw inputs for recorded trajectory comparisons."""

from pathlib import Path

import numpy as np

if __package__:
    from .imitate import key
    from .occupancy_coverage import read_scan
    from .perception_data import kitti_pose_tracks, lidar_pose_at, rigid_transform, world_lidar_at_scan
else:
    from imitate import key
    from occupancy_coverage import read_scan
    from perception_data import kitti_pose_tracks, lidar_pose_at, rigid_transform, world_lidar_at_scan


RIG = {"CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"}
KITTI_RIG = {"image_00", "image_01", "image_02", "image_03"}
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
        kitti = frame["dataset"] == "kitti-raw"
        rig = KITTI_RIG if kitti else RIG
        if (frame["dataset"] not in ("kitti-raw", "nuscenes") or len(cameras) != len(rig) or
                {camera["camera_id"] for camera in cameras} != rig or not frame.get("lidar")):
            raise ValueError("Expected a full nuScenes or KITTI Raw camera rig and a LiDAR scan")
        time = target["timestamp_ns"]
        if ((not kitti and frame["timestamp_ns"] != time) or frame["timestamp_domain"] != target["timestamp_domain"] or
                abs(frame["timestamp_ns"] - time) > 50_000_000 or
                any(camera["timestamp_domain"] != frame["timestamp_domain"] or
                    abs(time - camera["timestamp_ns"]) > 50_000_000 or
                    abs(frame["timestamp_ns"] - camera["timestamp_ns"]) > 50_000_000 for camera in cameras)):
            raise ValueError("Expected cameras, scan and pose within 50 ms of one another")
        if frame["timestamp_ns"] <= time and all(camera["timestamp_ns"] <= time for camera in cameras):
            valid.append(target)
    return valid


def align_inputs(frames, targets):
    source = {key(frame): frame for frame in frames}
    tracks = kitti_pose_tracks(frames)
    aligned = {}
    for target in targets:
        frame = source[key(target)]
        if frame["dataset"] == "kitti-raw":
            # Every query falls between the previous and current pose, never beyond the origin.
            scan_pose = world_lidar_at_scan(frame, tracks, 750_000_000)
            if scan_pose is None:
                raise ValueError(f"No bracketing poses for the scan at {key(frame)}")
            track = tracks[frame["scene"], frame["timestamp_domain"]]
            cameras = []
            for camera in frame["cameras"]:
                pose = lidar_pose_at(track, camera["timestamp_ns"], 750_000_000)
                if pose is None:
                    raise ValueError(f"No bracketing poses for camera {camera['camera_id']}")
                projected = rigid_transform(camera["T_camera_source"]) @ np.linalg.solve(pose, scan_pose)
                cameras.append(dict(camera, T_camera_source=projected.tolist()))
            mount = np.linalg.solve(rigid_transform(frame["world_from_ego"]), rigid_transform(frame["world_from_lidar"]))
            height = rigid_transform(frame["detector_from_lidar"])[2, 3] - mount[2, 3]
            frame = dict(frame, cameras=cameras, scan_pose=scan_pose, ego_height=height)
        aligned[key(target)] = frame
    return aligned


def cloud(frame):
    path = Path(frame["lidar"])
    if frame["dataset"] == "kitti-raw":
        if not path.stat().st_size or path.stat().st_size % 16:
            raise ValueError("Expected KITTI Raw XYZI returns")
        points = np.fromfile(path, dtype="<f4").reshape(-1, 4)[:, :3]
        if not np.isfinite(points).all():
            raise ValueError("Invalid KITTI LiDAR coordinates")
    else:
        points = read_scan(path)
    transform = ego_from_scan(frame)
    return points, points @ transform[:3, :3].T + transform[:3, 3]


def ego_from_scan(frame):
    pose = frame["scan_pose"] if frame["dataset"] == "kitti-raw" else rigid_transform(frame["world_from_lidar"])
    transform = np.linalg.solve(rigid_transform(frame["world_from_ego"]), pose)
    transform[2, 3] += frame.get("ego_height", 0.)
    return transform


def lidar_features(frame):
    _, points = cloud(frame)
    return grid_features(points)


def grid_features(points):
    counts = np.histogramdd(points, bins=EDGES)[0]
    if not counts.any():
        raise ValueError("No LiDAR returns in the planning grid")
    return np.log1p(counts.ravel()) / np.log(256.)


def sensor_inputs(frames, targets, history, pixels, rig):
    source = align_inputs(frames, targets)
    lidar = np.stack([lidar_features(source[key(row)]) for row in targets])
    return {
        "motion_residual": (history, ("ego_history",)),
        "motion_camera_residual": (np.column_stack((history, pixels)), ("ego_history", *rig)),
        "motion_lidar_residual": (np.column_stack((history, lidar)), ("ego_history", "lidar_bev")),
        "motion_fused_residual": (np.column_stack((history, pixels, lidar)), ("ego_history", *rig, "lidar_bev")),
    }


def low_speed_blend(targets, predictions):
    """Post-process held-out forecasts without consulting future poses or motion labels."""
    priors = {(t["scene"], t["frame"]): t for t in targets}
    result = []
    for prediction in predictions:
        target = priors[prediction["scene"], prediction["frame"]]
        prior = np.asarray(target["constant_velocity_xy"])
        speed = np.linalg.norm(prior[0]) * 1e9 / target["future_offset_ns"][0]
        weight = min(1., speed / 1.)  # Full learned correction at 1 m/s.
        xy = prior + weight * (np.asarray(prediction["predicted_xy"]) - prior)
        result.append(dict(prediction, predicted_xy=xy.tolist()))
    return result
