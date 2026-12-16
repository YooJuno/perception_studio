"""Associate returns from one calibrated nuScenes sweep with camera observations."""

from pathlib import Path
import numpy as np


def load_scan(frame):
    path = Path(frame["lidar"])
    size = path.stat().st_size
    if not size or size % 20 or size > 20 * 1_000_000:
        raise ValueError("Invalid nuScenes five-float LiDAR scan")
    xyz = np.fromfile(path, dtype="<f4").reshape(-1, 5)[:, :3]
    if not np.isfinite(xyz).all():
        raise ValueError("Non-finite LiDAR scan")
    mount = np.linalg.solve(frame["world_from_ego"], frame["world_from_lidar"])
    height = xyz @ mount[2, :3] + mount[2, 3]
    return xyz[(height > 0.2) & (height < 2.6)]


def project(scan, camera, *, with_indices=False):
    transform = np.asarray(camera["T_camera_source"])
    local = scan @ transform[:3, :3].T + transform[:3, 3]
    indices = np.flatnonzero((local[:, 2] > 0.5) & (local[:, 2] < 35.0))
    pixels = local[indices] @ np.asarray(camera["K"]).T
    pixels[:, :2] /= pixels[:, 2:]
    keep = ((pixels[:, :2] >= 0) & (pixels[:, :2] < camera["image_size"])).all(axis=1)
    return np.column_stack((pixels[keep], indices[keep])) if with_indices else pixels[keep]


def refine(camera, pose, detection, projected):
    """Use a supported depth mode inside the detection, otherwise retain the camera baseline."""
    x0, y0, x1, y1 = detection["bbox_xyxy"]
    w, h = x1 - x0, y1 - y0
    person = detection["class_name"] == "person"
    u, v = projected[:, :2].T
    inside = projected[(u > x0 + 0.14 * w) & (u < x1 - 0.14 * w) & (v > y0 + 0.15 * h) & (v < y1 - 0.1 * h)]
    minimum = 3 if person else 5
    if len(inside) < minimum:
        return None
    ordered = inside[inside[:, 2].argsort()]
    depths = ordered[:, 2]
    ends = np.searchsorted(depths, depths + (0.55 if person else 1.25))
    start = int(np.argmax(ends - np.arange(len(ordered))))
    cluster = ordered[start : ends[start]]
    if len(cluster) < max(minimum, 0.35 * len(inside)):
        return None
    depth = float(np.median(cluster[:, 2]))
    intrinsic = np.asarray(camera["K"])
    height = h * depth / intrinsic[1, 1]
    if not 0.45 < height < 3.1:
        return None
    # Surface measurements fall closer than the object center. Approximate the offset
    # by the apparent width. Side-on cars have less depth than end-on cars.
    width = w * depth / intrinsic[0, 0]
    offset = 0.16 if person else np.clip(3.1 - 0.57 * width, 0.85, 2.0)
    ray = np.linalg.solve(intrinsic, [(x0 + x1) / 2, (y0 + y1) / 2, 1.0])
    center = pose[:3, 3] + pose[:3, :3] @ (ray * (depth + offset / np.linalg.norm(ray)))
    marks = cluster[:: max(1, (len(cluster) + 63) // 64), :2].astype(int).tolist()
    evidence = dict(uv=marks, depth_m=depth, returns=len(cluster))
    if cluster.shape[1] == 4:
        evidence["support"] = frozenset(cluster[:,3].astype(int))
    return center[:2], evidence
