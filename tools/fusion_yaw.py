"""Review a temporary yaw jump in recorded transforms, independently of fault injection.

Only accepted camera observations, ego/LiDAR poses and unconfirmed LiDAR
detections are inputs. This is a retrospective check for a changing transform.
A physically shifted sensor with unchanged metadata needs a different estimator.
"""
from collections import defaultdict
from statistics import median

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

if __package__:
    from .fusion_alignment import correspondences
else:
    from fusion_alignment import correspondences


def mount_series(stamps, world_ego, world_lidar, views):
    """Remove ego rotation between a scan and each exposure, without extrapolating."""
    time = np.asarray(stamps, dtype=np.int64)
    if len(time) < 9 or np.any(np.diff(time) <= 0) or np.any(np.diff(time) > 800_000_000):
        return {}
    poses = Rotation.from_matrix(np.asarray(world_ego)[:, :3, :3])
    interpolate = Slerp((time - time[0]) * 1.e-9, poses)
    series = defaultdict(dict)
    for i, (lidar, cameras) in enumerate(zip(world_lidar, views, strict=True)):
        for camera in cameras:
            stamp = camera["timestamp_ns"]
            if not time[0] <= stamp <= time[-1] or abs(stamp - time[i]) > 100_000_000:
                continue
            rotation = interpolate(float(stamp - time[0]) * 1.e-9).as_matrix()
            camera_lidar = np.asarray(camera["T_camera_source"])[:3, :3]
            series[camera["camera_id"]][i] = camera_lidar @ np.asarray(lidar)[:3, :3].T @ rotation
    return series


def plateau(mounts):
    """Require stable anchors on both sides, a single shift, and little pitch or roll."""
    if len(mounts) < 9 or max(mounts) - min(mounts) + 1 != len(mounts):
        return None
    values = np.asarray(list(mounts.values()))
    delta = Rotation.from_matrix(values @ values[0].T).as_rotvec(degrees=True)
    anchors = np.vstack((delta[:3], delta[-3:]))
    baseline = np.median(anchors, axis=0)
    relative = delta - baseline
    if np.max(np.abs(anchors - baseline)) > .17:
        return None
    yaw = relative[:, 1]
    active = np.flatnonzero(np.abs(yaw) >= .28)
    if len(active) < 3 or active[-1] - active[0] + 1 != len(active):
        return None
    angle = float(np.median(yaw[active]))
    if not .35 <= abs(angle) <= 1.1 or np.max(np.abs(yaw[active] - angle)) > .18:
        return None
    if np.max(np.abs(np.median(relative[active], axis=0)[[0, 2]])) > .12:
        return None
    return int(active[0] + min(mounts)), int(active[-1] + min(mounts) + 1), angle


def support(views, boxes, start, stop, channels, angle):
    """Test the direction and magnitude against independent cross-modal observations."""
    evidence = defaultdict(list)
    count = scans = 0
    for i in range(start, stop):
        selected = [c for c in views[i] if c["camera_id"] in channels]
        found = False
        for name, rows in correspondences(boxes[i], selected).items():
            gains = [abs(x) - abs(x - angle) for x, y, iou in rows if abs(y) <= 1.2 and iou >= .25]
            if gains:
                evidence[name].append(median(gains))
                count += len(gains)
                found = True
        scans += int(found)
    # A crowded camera cannot outvote the other views.
    votes = [median(samples) for samples in evidence.values() if len(samples) >= 2]
    agreeing = sum(g > .2 * abs(angle) for g in votes)
    enough = (count >= 10 and scans >= 4) if len(channels) == 1 else (
        count >= 8 and scans >= 3 and agreeing >= max(2, .6 * len(votes)))
    return dict(pairs=count, scans=scans, agreeing=agreeing, views=len(votes),
                gain_deg=median(votes) if votes else None,
                supported=bool(enough and votes and median(votes) > .25 * abs(angle)))


def estimate(stamps, world_ego, world_lidar, views, boxes):
    """Find one recoverable interval. Never read fault settings, labels or clean cameras."""
    series = mount_series(stamps, world_ego, world_lidar, views)
    proposals = {name: p for name, trace in series.items() if (p := plateau(trace))}
    if not proposals:
        return dict(applied=False, reason="no_stable_step")
    intervals = {(start, stop) for start, stop, _ in proposals.values()}
    angles = [p[2] for p in proposals.values()]
    if len(intervals) != 1 or max(angles) - min(angles) > .17:
        return dict(applied=False, reason="conflicting_steps")
    start, stop = intervals.pop()
    angle = median(angles)
    channels = sorted(proposals)
    check = support(views, boxes, start, stop, channels, angle)
    return dict(applied=check["supported"], reason="supported" if check["supported"] else "weak_evidence",
                first_frame=start + 1, frame_count=stop - start, shift_deg=angle,
                channels=channels, evidence=check)


def correct(views, plan):
    """Reproject about the camera center. Never change the recorded inputs or revive dropped views."""
    if not plan["applied"]:
        return views
    rotation = Rotation.from_euler("y", -plan["shift_deg"], degrees=True).as_matrix()
    result = list(views)
    start = plan["first_frame"] - 1
    for i in range(start, start + plan["frame_count"]):
        result[i] = []
        for camera in views[i]:
            if camera["camera_id"] in plan["channels"]:
                transform = np.array(camera["T_camera_source"], dtype=float)
                transform[:3] = rotation @ transform[:3]
                camera = dict(camera, T_camera_source=transform)
            result[i].append(camera)
    return result
