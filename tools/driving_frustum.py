"""Camera-guided 3D estimates supported by returns in the 2D detection frustum."""

from dataclasses import dataclass, replace
from math import atan2, cos, sin

import numpy as np

if __package__:
    from .perception_data import _rotation_quaternion
    from .surround_depth import project
else:
    from perception_data import _rotation_quaternion
    from surround_depth import project


@dataclass(frozen=True)
class Shape:
    nominal: tuple[float, float, float]
    height_limits: tuple[float, float]
    minimum_points: int
    depth_window: float
    center_offset: float
    separate_m: float


SHAPES = {
    "car": Shape((4.4, 1.8, 1.6), (.95, 2.35), 8, 1.45, 1.08, 2.35),
    "pedestrian": Shape((.62, .58, 1.65), (.95, 2.3), 4, .57, .23, .85),
    "bicycle": Shape((1.8, .67, 1.45), (.8, 2.35), 5, .91, .46, 1.1),
}
SPARSE_SHAPES = {kind: replace(SHAPES[kind], minimum_points=count)
                 for kind, count in (("pedestrian", 2), ("car", 4))}
SPARSE_IMAGE_SCORE = .25
MIN_IMAGE_SCORE = .65
MAX_DEPTH_M = 35.


def obstacle_returns(scan, detector_from_lidar):
    """Use the lower point envelope in occupied XY cells to remove road returns."""
    oriented = scan @ detector_from_lidar[:3, :3].T + detector_from_lidar[:3, 3]
    keep = (np.abs(oriented[:, :2]) < 42.).all(axis=1) & (np.abs(oriented[:, 2]) < 6.)
    scan, oriented = scan[keep], oriented[keep]
    if not len(scan):
        return scan, oriented, np.empty(0)
    cells = np.floor(oriented[:, :2] + 42.).astype(int) // 2
    keys = cells[:, 0] * 42 + cells[:, 1]
    sorted_by_height = np.lexsort((oriented[:, 2], keys))
    unique, starts, counts = np.unique(keys[sorted_by_height], return_index=True, return_counts=True)
    lows = oriented[sorted_by_height[starts + np.floor((counts - 1) * .2).astype(int)], 2]
    floors = np.full((42, 42), np.nan)
    # A plausible road return in an adjacent cell gives support when a vehicle covers its cell.
    reliable = (counts >= 6) & (lows > -1.1) & (lows < .43)
    floors.flat[unique[reliable]] = lows[reliable]
    padded = np.pad(floors, 1, constant_values=np.nan)
    floor = np.full(len(oriented), np.inf)
    for axis_0, axis_1 in ((1, 1), (0, 1), (2, 1), (1, 0), (1, 2)):
        nearby = padded[cells[:, 0] + axis_0, cells[:, 1] + axis_1]
        floor = np.minimum(floor, np.where(np.isfinite(nearby), nearby, np.inf))
    height = oriented[:, 2] - floor
    keep = (height >= .20) & (height <= 2.7)
    return scan[keep], oriented[keep], floor[keep]


def classified_obstacles(scan, detector_from_lidar, ground_mask):
    """Use classified nonground returns only where nearby ground supports a floor."""
    if ground_mask.shape != (len(scan),):
        raise ValueError("Ground mask does not match the current scan.")
    aligned = scan @ detector_from_lidar[:3, :3].T + detector_from_lidar[:3, 3]
    keep = (np.abs(aligned[:, :2]) < 42.).all(axis=1) & (np.abs(aligned[:, 2]) < 6.)
    scan, aligned, ground_mask = scan[keep], aligned[keep], ground_mask[keep]
    ground = ground_mask == 1
    if not ground.any():
        return scan[:0], aligned[:0], np.empty(0)

    cells = np.floor(aligned[:, :2] + 42.).astype(int) // 2
    keys = cells[:, 0] * 42 + cells[:, 1]
    ground_z, ground_keys = aligned[ground, 2], keys[ground]
    order = np.lexsort((ground_z, ground_keys))
    unique, starts, counts = np.unique(ground_keys[order], return_index=True, return_counts=True)
    medians = ground_z[order[starts + counts // 2]]
    floor = np.full((42, 42), np.inf)
    reliable = (counts >= 3) & (medians > -1.3) & (medians < .85)
    floor.flat[unique[reliable]] = medians[reliable]
    padded = np.pad(floor, 1, constant_values=np.inf)
    nearby = np.minimum.reduce([padded[x:x + 42, y:y + 42] for x in range(3) for y in range(3)])
    floor = np.where(np.isfinite(floor), floor, nearby)[cells[:, 0], cells[:, 1]]
    height = aligned[:, 2] - floor
    obstacle = (ground_mask == 0) & (height >= .12) & (height <= 2.7)
    return scan[obstacle], aligned[obstacle], floor[obstacle]


def best_depth_cluster(projection, bounds, shape):
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    u, v, depth = projection[:, :3].T
    good = ((u >= left + width * .16) & (u <= right - width * .16)
            & (v >= top + height * .16) & (v <= bottom - height * .12) & (depth <= MAX_DEPTH_M))
    candidates = projection[good]
    if len(candidates) < shape.minimum_points:
        return None
    candidates = candidates[np.argsort(candidates[:, 2], kind="stable")]
    distances = candidates[:, 2]
    ends = np.searchsorted(distances, distances + shape.depth_window, side="right")
    counts = ends - np.arange(len(candidates))
    first = int(np.argmax(counts))
    if counts[first] < max(shape.minimum_points, .55 * len(candidates)):
        return None
    cluster = candidates[first:ends[first]]
    scale = max(1., width * .5)
    if np.abs(np.median(cluster[:, 0]) - (left + right) / 2) > scale * .46:
        return None
    return cluster


def review_points(projection, cluster, bounds, method):
    left, top, right, bottom = bounds
    u, v = projection[:, :2].T
    inside = (u >= left) & (u <= right) & (v >= top) & (v <= bottom)
    rejected = projection[inside & ~np.isin(projection[:, 3], cluster[:, 3])]

    def sample(rows):
        indices = np.linspace(0, len(rows), min(len(rows), 96), endpoint=False, dtype=int)
        return rows[indices, :2].round(2).tolist()

    return dict(method=method, selected_count=len(cluster), rejected_count=len(rejected),
                selected=sample(cluster), rejected=sample(rejected))


def proposal(detection, camera, projection, aligned, floors, detector_from_lidar, *,
             sparse=False, segment=None, inspect=False, minimum_score=None):
    kind = "pedestrian" if detection["class_name"] == "person" else detection["class_name"]
    shape = (SPARSE_SHAPES if sparse else SHAPES).get(kind)
    cutoff = (SPARSE_IMAGE_SCORE if sparse else MIN_IMAGE_SCORE) if minimum_score is None else minimum_score
    if shape is None or detection["confidence"] < cutoff:
        return None
    left, top, right, bottom = detection["bbox_xyxy"]
    width_px, height_px = camera["image_size"]
    if not (2 <= left < right < width_px - 2 and 2 <= top < bottom < height_px - 2 and right-left >= 8 and bottom-top >= 12):
        return None
    bounds = detection["bbox_xyxy"]
    intrinsics = np.asarray(camera["K"])
    scale_y = (bottom - top) / intrinsics[1, 1]
    method = "box"
    cluster = None
    if segment is not None:
        if __package__:
            from .driving_frustum_mask import connected_returns
        else:
            from driving_frustum_mask import connected_returns
        method = "box_fallback"
        mask = segment(bounds)
        if mask is not None:
            cluster = best_depth_cluster(projection[mask(projection[:, :2])], bounds, shape)
            if cluster is not None:
                cluster = connected_returns(cluster, aligned, shape.minimum_points, vehicle=kind == "car")
            if cluster is not None and shape.height_limits[0] <= np.median(cluster[:, 2]) * scale_y <= shape.height_limits[1]:
                method = "mask"
            else:
                cluster = None
    if cluster is None:
        cluster = best_depth_cluster(projection, bounds, shape)
    if cluster is None:
        return None
    depth = float(np.median(cluster[:, 2]))
    apparent_height = (bottom - top) * depth / intrinsics[1, 1]
    if not shape.height_limits[0] <= apparent_height <= shape.height_limits[1]:
        return None
    indices = cluster[:, 3].astype(int)
    envelope = aligned[indices]
    detector_from_camera = detector_from_lidar @ np.linalg.inv(camera["T_camera_source"])
    optical_ray = np.linalg.solve(intrinsics, [(left + right) * .5, (top + bottom) * .5, 1.])
    ray = detector_from_camera[:3, :3] @ optical_ray
    surface = detector_from_camera[:3, 3] + depth * ray
    center = surface + shape.center_offset * ray / np.linalg.norm(ray)
    length, width, height = shape.nominal
    height = float(np.clip(apparent_height, height * .75, height * 1.2))
    center[2] = float(np.median(floors[indices])) + height * .5
    # Partial returns describe a surface, so use its major axis only if it is resolved.
    centered = envelope[:, :2] - np.median(envelope[:, :2], axis=0)
    eigenvalues, vectors = np.linalg.eigh(centered.T @ centered / len(envelope))
    axis = vectors[:, 1] if eigenvalues[1] > max(.04, 2.4 * eigenvalues[0]) else ray[:2]
    yaw = atan2(axis[1], axis[0])
    c, s = cos(yaw), sin(yaw)
    lidar_from_detector = np.linalg.inv(detector_from_lidar)
    rotation = lidar_from_detector[:3, :3] @ ((c, -s, 0), (s, c, 0), (0, 0, 1))
    center = lidar_from_detector[:3, :3] @ center + lidar_from_detector[:3, 3]
    confidence = detection["confidence"]
    hit = dict(camera=camera["camera_id"], bounds=detection["bbox_xyxy"], score=confidence, iou=0., lidar_returns=len(indices))
    if inspect:
        hit["frustum_points"] = review_points(projection, cluster, bounds, method)
    if sparse:
        # Local support for a second pass. Keep only statistics, never full point lists.
        u, v, ranges = projection[:, :3].T
        depths = ranges[(u >= left) & (u <= right) & (v >= top) & (v <= bottom)]
        relative = (envelope[:, 2] - floors[indices]) / height
        hit["support"] = dict(
            depth_span=float(np.ptp(cluster[:, 2])), vertical_span=float(np.ptp(cluster[:, 1]) / (bottom - top)),
            vertical_offset=float(abs((np.median(cluster[:, 1]) - top) / (bottom - top) - .5)),
            low=float(relative.min()), high=float(relative.max()), fraction=len(indices) / len(depths),
            nearer_fraction=float(np.mean(depths < depth - 1.)))
    return dict(class_name=kind, center=center.tolist(), size=[length, width, height], confidence=confidence,
                orientation_xyzw=_rotation_quaternion(rotation), camera_evidence=[hit], camera_recovered=True,
                frustum=True, lidar_returns=len(indices)), set(indices)


def supplement(scan, detector_from_lidar, boxes, cameras, detections, *, sparse=False, obstacles=None,
               segmenter=None, inspect=False):
    points, aligned, floors = obstacles if obstacles is not None else obstacle_returns(scan, detector_from_lidar)
    used = {(hit["camera"], tuple(hit["bounds"])) for box in boxes for hit in box["camera_evidence"]}
    candidates = []
    for camera, objects in zip(cameras, detections, strict=True):
        remaining = [obj for obj in objects if (camera["camera_id"], tuple(obj["bbox_xyxy"])) not in used]
        if not remaining:
            continue
        pixels = project(points, camera, with_indices=True)
        segment = segmenter(camera) if segmenter is not None else None
        for detection in remaining:
            fit = proposal(detection, camera, pixels, aligned, floors, detector_from_lidar,
                           sparse=sparse, segment=segment, inspect=inspect)
            if fit is not None:
                candidates.append(fit)

    accepted = []
    for box, support in sorted(candidates, key=lambda result: (-result[0]["confidence"], -result[0]["lidar_returns"])):
        kind = box["class_name"]
        center = box["center"][:2]
        if any(other["class_name"] == kind and np.linalg.norm(np.subtract(center, other["center"][:2])) < SHAPES[kind].separate_m
               for other in boxes):
            continue
        duplicate = next((entry for entry in accepted if entry[0]["class_name"] == kind and
                          (len(support & entry[1]) >= .35 * min(len(support), len(entry[1])) or
                           np.linalg.norm(np.subtract(center, entry[0]["center"][:2])) < SHAPES[kind].separate_m)), None)
        if duplicate is None:
            accepted.append((box, support))
        elif duplicate[0]["camera_evidence"][0]["camera"] != box["camera_evidence"][0]["camera"]:
            duplicate[0]["camera_evidence"].extend(box["camera_evidence"])
    return boxes + [box for box, _ in accepted]
