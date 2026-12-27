"""Recover a 3D pedestrian from sparse current returns and independent checks."""

from math import atan2, cos, sin

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .camera_confirmation import overlap
    from .camera_cuboid_projection import image_box
    from .driving_frustum import review_points
    from .fusion_visibility import SweepVisibility
    from .pedestrian_depth_detection import depth_modes, foreground_occludes, select_hypothesis
    from .pedestrian_mask_detection import mask_returns, nearby
    from .perception_data import _rotation_quaternion
    from .surround_depth import project
else:
    from camera_confirmation import overlap
    from camera_cuboid_projection import image_box
    from driving_frustum import review_points
    from fusion_visibility import SweepVisibility
    from pedestrian_depth_detection import depth_modes, foreground_occludes, select_hypothesis
    from pedestrian_mask_detection import mask_returns, nearby
    from perception_data import _rotation_quaternion
    from surround_depth import project


class LocalGround:
    def __init__(self, aligned):
        self.points = aligned[(aligned[:, 2] > -1.5) & (aligned[:, 2] < .7)]
        self.index = cKDTree(self.points[:, :2])

    def height(self, xy):
        points = self.points[self.index.query_ball_point(xy, 1.45)]
        if len(points) < 8:
            return None
        z = np.sort(points[:, 2])
        lower = z[:max(6, len(z) // 3)]
        if np.ptp(lower) > .23:
            return None
        return float(np.median(lower))


def sparse_geometry(frame, camera, bounds, mode, upright, ground):
    """Use current range for depth and measured LiDAR ground for the vertical position."""
    left, top, right, bottom = bounds
    camera_to_upright = frame["detector_from_lidar"] @ np.linalg.inv(camera["T_camera_source"])
    depth = float(np.median(mode[:, 2]))
    height = (bottom - top) * depth / camera["K"][1, 1]
    if not .92 <= height <= 2.22:
        return None
    rays = np.linalg.solve(camera["K"], [[(left + right) * .5] * 2, [(top + bottom) * .5, bottom], [1., 1.]])
    rays = camera_to_upright[:3, :3] @ rays
    surface, foot = (camera_to_upright[:3, 3, None] + depth * rays).T
    floor = ground.height(foot[:2])
    if floor is None:
        return None
    foot_error = abs(foot[2] - floor)
    if foot_error > .26:
        return None
    measured = upright[mode[:, 3].astype(int)]
    if (not (.20 <= measured[:, 2] - floor).all() or
            not (measured[:, 2] - floor <= height + .10).all() or
            np.ptp(measured[:, :2], axis=0).max() > .55):
        return None
    horizontal_ray = np.linalg.norm(rays[:2, 0])
    if horizontal_ray < 1.e-6:
        return None
    direction = rays[:2, 0] / horizontal_ray
    center = np.r_[surface[:2] + .14 * direction, floor + height * .5]
    lidar_from_upright = np.linalg.inv(frame["detector_from_lidar"])
    center = lidar_from_upright[:3, :3] @ center + lidar_from_upright[:3, 3]
    yaw = atan2(direction[1], direction[0])
    c, s = cos(yaw), sin(yaw)
    rotation = lidar_from_upright[:3, :3] @ ((c, -s, 0.), (s, c, 0.), (0., 0., 1.))
    return (dict(class_name="pedestrian", center=center.tolist(), size=[.72, .60, height],
                 orientation_xyzw=_rotation_quaternion(rotation)), measured, floor, foot_error)


def recent_surface(measured, prior, floor, height):
    """Count distinct earlier scans that agree with the current foreground surface."""
    center = np.median(measured[:, :2], axis=0)
    samples = [measured]
    returns = [len(measured)]
    for age_ns, points in prior:
        offsets = points[:, :2] - center
        heights = points[:, 2] - floor
        distance = np.linalg.norm(offsets, axis=1)
        valid = (distance <= .30 + 2.2e-9 * age_ns) & (heights >= .20) & (heights <= height + .10)
        if not valid.any():
            continue
        group = points[valid][np.argsort(distance[valid], kind="stable")[:6]]
        samples.append(group)
        returns.append(len(group))
    if len(samples) < 3 or sum(returns) < 4:
        return None
    vertical_span = float(np.ptp(np.concatenate(samples)[:, 2]))
    return (returns, vertical_span) if vertical_span >= max(.45, .28 * height) else None


def recover_sparse_depths(frame, points, baseline, views, sweeps, *, inspect=False, geometry=None):
    if len(sweeps) < 3:
        return []
    pose = frame["detector_from_lidar"]
    upright = points @ pose[:3, :3].T + pose[:3, 3]
    ground = LocalGround(upright)
    visibility = SweepVisibility(points, np.eye(4)) if geometry is None else geometry.visibility
    fixed = [box for box in baseline if box["class_name"] == "pedestrian"]
    candidates = []
    for camera in views:
        width, height = camera["image_size"]
        detections = [d for d in camera["detections"] if d["confidence"] >= .33 and
                      4. < d["bbox_xyxy"][0] < d["bbox_xyxy"][2] < width - 4. and
                      4. < d["bbox_xyxy"][1] < d["bbox_xyxy"][3] < height - 4.]
        if not detections:
            continue
        covered = [rect for box in fixed if (rect := image_box(box, camera)) is not None]
        pixels = project(points, camera, with_indices=True)
        previous = ([project(sweep.points, camera, with_indices=True) for sweep in sweeps[1:]]
                    if geometry is None else geometry.project(camera)[1:])
        for detection in detections:
            bounds = detection["bbox_xyxy"]
            if any(overlap(rect, bounds) >= .55 for rect in covered):
                continue
            roi, foreground = mask_returns(pixels, detection, camera)
            left, top, right, bottom = bounds
            u, v = foreground[:, :2].T
            body = ((u >= left + .10 * (right - left)) & (u <= right - .10 * (right - left)) &
                    (v >= top + .08 * (bottom - top)) & (v <= bottom - .10 * (bottom - top)))
            mode_depths = [x for x in depth_modes(foreground[body], minimum=1) if len(x) <= 3]
            if not mode_depths:
                continue
            prior = []
            for sweep, projection in zip(sweeps[1:], previous, strict=True):
                _, mask = mask_returns(projection, detection, camera)
                prior.append((sweep.age_ns, sweep.upright[mask[:, 3].astype(int)]))
            fits = []
            for mode in mode_depths:
                if foreground_occludes(foreground[body], bounds, float(np.median(mode[:, 2]))):
                    continue
                fit_geometry = sparse_geometry(frame, camera, bounds, mode, upright, ground)
                if fit_geometry is None:
                    continue
                box, measured, floor, foot_error = fit_geometry
                ego = frame["ego_from_lidar"]
                distance = np.linalg.norm(ego[:2, :3] @ box["center"] + ego[:2, 3])
                if not 8. <= distance <= 30. or any(nearby(box["center"], peer) for peer in fixed):
                    continue
                fitted = image_box(box, camera)
                iou = overlap(fitted, bounds) if fitted is not None else 0.
                if iou < .50:
                    continue
                rays = visibility.check(box)
                if rays.surface <= rays.through:
                    continue
                support = recent_surface(measured, prior, floor, box["size"][2])
                if support is None:
                    continue
                counts, vertical_span = support
                score = (.46 * detection["confidence"] + .21 * iou + .16 * (1. - foot_error / .26) +
                         .12 * rays.surface / (rays.surface + rays.through + 1.) + .045 * min(sum(counts), 8) / 8.)
                hit = dict(camera=camera["camera_id"], bounds=bounds, score=detection["confidence"],
                           iou=iou, lidar_returns=len(mode))
                if inspect:
                    hit["frustum_points"] = review_points(roi, mode, bounds, "sparse_mask")
                    box["depth_review"] = dict(surface_rays=rays.surface, through_rays=rays.through,
                                               sweeps=len(counts), current_returns=len(mode), aligned_returns=sum(counts),
                                               ground_error_m=foot_error, body_vertical_span_m=vertical_span)
                box.update(confidence=score, camera_evidence=[hit], camera_recovered=True,
                           depth_hypothesis=True, depth_route="sparse")
                fits.append((box, set(mode[:, 3].astype(int)), rays))
            if (best := select_hypothesis(fits)) is not None:
                candidates.append(best)
    accepted = []
    for box, support, _ in sorted(candidates, key=lambda candidate: -candidate[0]["confidence"]):
        if any(nearby(box["center"], peer) or support & indices for peer, indices in accepted):
            continue
        box["id"] = f"rfdetr-sparse-{len(accepted)}"
        accepted.append((box, support))
    return [box for box, _ in accepted]
