"""Sample the published KITTI-360 trajectory in the current Velodyne frame."""

import json
from functools import lru_cache
from urllib.parse import quote

import cv2
import numpy as np

if __package__:
    from .kitti360_calibration import rectified_camera_from_velodyne
    from .nuscenes_download import install_lock
    from .occtrack360_sequence import catalog_path, timestamp_stamp
    from .parking_data import acquire
else:
    from kitti360_calibration import rectified_camera_from_velodyne
    from nuscenes_download import install_lock
    from occtrack360_sequence import catalog_path, timestamp_stamp
    from parking_data import acquire


STEP_NS = 250_000_000
OFFSETS_NS = np.arange(-1_000_000_000,3_000_000_000+STEP_NS,STEP_NS,dtype=np.int64)
MAX_POSE_INTERVAL_NS = 200_000_000


def rigid(pose):
    result = pose.copy()
    u, _, vt = np.linalg.svd(pose[:3,:3])
    result[:3,:3] = u @ vt
    if np.linalg.det(result[:3,:3]) <= 0:
        raise ValueError("Invalid orientation in the recorded KITTI-360 pose")
    return result


def interpolated_pose(start, finish, fraction):
    first, second = rigid(start), rigid(finish)
    relative = first[:3,:3].T @ second[:3,:3]
    rotation = cv2.Rodrigues(cv2.Rodrigues(relative)[0]*fraction)[0]
    pose = np.eye(4)
    pose[:3,:3] = first[:3,:3] @ rotation
    pose[:3,3] = (1.-fraction)*first[:3,3]+fraction*second[:3,3]
    return pose


def sample_path(timestamps, captures, poses, anchor, offsets_ns=OFFSETS_NS):
    index = np.searchsorted(captures,anchor)
    if index >= len(captures) or captures[index] != anchor:
        raise ValueError("The selected capture has no recorded KITTI-360 pose")
    stamp = timestamps[index]
    anchor_from_world = np.linalg.inv(rigid(poses[index]))
    transforms = np.full((len(offsets_ns),4,4),np.nan)
    sources = np.full((len(offsets_ns),2),-1,dtype=np.int32)
    valid = np.zeros(len(offsets_ns),dtype=bool)
    connected = np.zeros(len(offsets_ns),dtype=bool)
    segments = np.r_[0,np.cumsum(np.diff(timestamps) > MAX_POSE_INTERVAL_NS)]
    previous_segment = None
    for slot, offset in enumerate(offsets_ns):
        target = stamp+offset
        right = np.searchsorted(timestamps,target)
        if right < len(timestamps) and timestamps[right] == target:
            left, pose = right, rigid(poses[right])
        elif 0 < right < len(timestamps) and timestamps[right]-timestamps[right-1] <= MAX_POSE_INTERVAL_NS:
            left = right-1
            fraction = (target-timestamps[left])/(timestamps[right]-timestamps[left])
            pose = interpolated_pose(poses[left],poses[right],fraction)
        else:
            previous_segment = None
            continue
        transforms[slot] = anchor_from_world @ pose
        sources[slot] = [captures[left],captures[right]]
        valid[slot] = True
        connected[slot] = previous_segment == segments[left]
        previous_segment = segments[right]
    return dict(anchor_timestamp_ns=stamp,sample_offset_s=offsets_ns.astype(float)/1e9,valid=valid,
                anchor_from_velodyne=transforms,source_capture_brackets=sources,connected_to_previous=connected)


def preview_ego_path(motion):
    return dict(samples=[
        dict(time_s=float(seconds),xy_m=pose[:2,3].tolist() if valid else None,continuous=bool(connected))
        for seconds,pose,valid,connected in zip(motion["sample_offset_s"],motion["anchor_from_velodyne"],
                                               motion["valid"],motion["connected_to_previous"],strict=True)
    ])


@lru_cache(maxsize=2)
def recorded_poses(folder, drive):
    catalog = json.loads(catalog_path(drive).read_bytes())
    base = f"https://huggingface.co/datasets/{catalog['dataset']}/resolve/{catalog['revision']}/"
    artifacts = {row["file"]:(base+quote(row["member"],safe="/"),None,row["bytes"],row["sha256"])
                 for row in catalog["metadata"] if row["file"] in {"timestamps.txt","cam0_to_world.txt",
                                                                 "calib_cam_to_velo.txt","perspective.txt"}}
    with install_lock(folder / ".lock",wait=True):
        for name in artifacts:
            acquire(folder,name,artifacts=artifacts)
    rows = np.loadtxt(folder / "cam0_to_world.txt")
    captures = rows[:,0].astype(np.int32)
    raw_times = (folder / "timestamps.txt").read_text(encoding="utf-8").splitlines()
    if (np.diff(captures) <= 0).any() or captures[0] < 0 or captures[-1] >= len(raw_times):
        raise ValueError("The KITTI-360 pose sequence has an invalid capture index")
    stamps = np.array([timestamp_stamp(raw_times[index]) for index in captures],dtype=np.int64)
    if (np.diff(stamps) <= 0).any():
        raise ValueError("The KITTI-360 pose clock is not ordered")
    poses = rows[:,1:].reshape(-1,4,4) @ rectified_camera_from_velodyne(folder)
    return stamps,captures,poses


def recorded_ego_path(folder, drive, anchor):
    return sample_path(*recorded_poses(folder,drive),anchor)
