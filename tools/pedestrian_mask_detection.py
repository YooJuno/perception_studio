"""Accept frame-local RF-DETR pedestrian proposals with consistent LiDAR evidence."""

import numpy as np

if __package__:
    from .camera_confirmation import overlap
    from .camera_cuboid_projection import image_box
    from .driving_frustum import obstacle_returns, proposal, review_points
    from .driving_rfdetr import mask_pixels
    from .fusion_visibility import SweepVisibility
    from .perception_data import rotation_xyzw
    from .surround_depth import project
else:
    from camera_confirmation import overlap
    from camera_cuboid_projection import image_box
    from driving_frustum import obstacle_returns, proposal, review_points
    from driving_rfdetr import mask_pixels
    from fusion_visibility import SweepVisibility
    from perception_data import rotation_xyzw
    from surround_depth import project


class MaskGeometry:
    """Share current LiDAR visibility and calibrated obstacle projections within a frame."""

    def __init__(self, points, sweeps):
        self.sweeps = sweeps
        self.visibility = SweepVisibility(points, np.eye(4))
        self._projections = {}

    def project(self, camera):
        channel = camera["camera_id"]
        if channel not in self._projections:
            self._projections[channel] = tuple(project(sweep.points, camera, with_indices=True) for sweep in self.sweeps)
        return self._projections[channel]


def mask_returns(projected, detection, camera):
    bounds = np.asarray(detection["bbox_xyxy"])
    xy = projected[:, :2]
    inside = ((xy >= bounds[:2]) & (xy <= bounds[2:])).all(axis=1)
    roi = projected[inside]
    return roi, roi[mask_pixels(detection, roi[:, :2], camera["image_size"])]


def native_support(box, foreground, scan):
    point_ids = foreground[:, 3].astype(int)
    local = (scan[point_ids] - box["center"]) @ rotation_xyzw(box["orientation_xyzw"])
    # The LiDAR head predicts a full body. Allow a small margin around the measured surface.
    return foreground[(np.abs(local) <= np.asarray(box["size"]) * .5 + [.10, .10, .08]).all(axis=1)]


def visibility_agrees(visibility, box):
    rays = visibility.check(box)
    return rays.surface >= 2 and rays.through <= rays.surface


def nearby(center, box):
    return np.linalg.norm(np.subtract(center[:2], box["center"][:2])) < .65


def crop_requests(frame, native, baseline, views, limit):
    """Spend image resolution on a few weak LiDAR boxes that are still unconfirmed."""
    fixed = [box for box in baseline if box["class_name"] == "pedestrian" and box["confidence"] >= .35]
    pending = [box for box in native if box["class_name"] == "pedestrian" and .15 <= box["confidence"] < .35]
    ego = frame["ego_from_lidar"]
    requests = []
    for box in sorted(pending, key=lambda row: -row["confidence"]):
        if len(requests) >= limit:
            break
        center = box["center"]
        if (not 8. <= np.linalg.norm(ego[:2, :3] @ center + ego[:2, 3]) <= 30. or
                any(nearby(center, strong) for strong in fixed)):
            continue
        projections = [(view, bounds) for view in views if (bounds := image_box(box, view)) is not None]
        for camera, bounds in sorted(projections, key=lambda item: item[1][3] - item[1][1], reverse=True):
            width, height = camera["image_size"]
            left, top, right, bottom = bounds
            if not (5. < left < right < width - 5. and 5. < top < bottom < height - 5. and
                    16. <= bottom - top <= 112.):
                continue
            cx, cy = (left + right) * .5, (top + bottom) * .5
            half = max(75., 1.6 * (bottom - top))
            roi = (max(0, int(cx-half)), max(0, int(cy-half)), min(width, int(cx+half)), min(height, int(cy+half)))
            if any(view["camera_id"] == camera["camera_id"] and overlap(np.asarray(prior), roi) > .60
                   for view, prior, _ in requests):
                continue
            requests.append((camera, roi, box))
            break
    return requests


def crop_recoveries(view, native, detections, scan, visibility, *, inspect):
    bounds = image_box(native, view)
    if bounds is None or not visibility_agrees(visibility, native):
        return
    pixels = project(scan, view, with_indices=True)
    for detection in detections:
        image_bounds = detection["bbox_xyxy"]
        iou = overlap(bounds, image_bounds)
        score = iou * detection["confidence"]
        if detection["confidence"] < .60 or iou < .43 or score < .35:
            continue
        roi, foreground = mask_returns(pixels, detection, view)
        cluster = native_support(native, foreground, scan)
        if len(cluster) < 3 or np.ptp(cluster[:, 1]) < (image_bounds[3] - image_bounds[1]) * .17:
            continue
        support = set(cluster[:, 3].astype(int))
        hit = dict(camera=view["camera_id"], bounds=image_bounds, score=detection["confidence"],
                   iou=iou, lidar_returns=len(support))
        if inspect:
            hit["frustum_points"] = review_points(roi, cluster, image_bounds, "mask")
        yield dict(native, confidence=score, camera_recovered=True, camera_evidence=[hit], mask_crop=True), support


def new_pedestrians(frame, points, baseline, views, *, alternate=(), crops=(), inspect=False, geometry=None):
    """Only add detections measured in the current scan; preserve existing strong boxes."""
    fixed = [box for box in baseline if box["class_name"] == "pedestrian" and box["confidence"] >= .35]
    native = [box for box in alternate if box["class_name"] == "pedestrian" and box["confidence"] >= .35 and
              not box.get("frustum")]
    transform = frame["detector_from_lidar"]
    if geometry is None:
        scan, upright, floors = obstacle_returns(points, transform)
        visibility = SweepVisibility(points, np.eye(4))
    else:
        current = geometry.sweeps[0]
        scan, upright, floors = current.points, current.upright, current.floors
        visibility = geometry.visibility
    candidates = [proposal for view, native_box, detections in crops
                  for proposal in crop_recoveries(view, native_box, detections, scan, visibility, inspect=inspect)]
    for view in views:
        detections = [row for row in view["detections"] if row["confidence"] >= .45]
        if not detections:
            continue
        existing = [rectangle for box in fixed if (rectangle := image_box(box, view)) is not None]
        projected_native = [(box, rectangle) for box in native if (rectangle := image_box(box, view)) is not None]
        pixels = project(scan, view, with_indices=True) if geometry is None else geometry.project(view)[0]
        for detection in detections:
            bounds = detection["bbox_xyxy"]
            if any(overlap(rectangle, bounds) >= .55 for rectangle in existing):
                continue
            roi, foreground = mask_returns(pixels, detection, view)
            if len(foreground) < 3:
                continue
            fitting_native = [(overlap(rectangle, bounds), native_box) for native_box, rectangle in projected_native]
            for iou, native_box in sorted(fitting_native, key=lambda row: -row[0]):
                if iou < .50 or iou * detection["confidence"] < .32:
                    break
                cluster = native_support(native_box, foreground, scan)
                if (len(cluster) < 3 or np.ptp(cluster[:, 1]) < (bounds[3] - bounds[1]) * .17 or
                        not visibility_agrees(visibility, native_box)):
                    continue
                support = set(cluster[:, 3].astype(int))
                hit = dict(camera=view["camera_id"], bounds=bounds, score=detection["confidence"],
                           iou=iou, lidar_returns=len(support))
                if inspect:
                    hit["frustum_points"] = review_points(roi, cluster, bounds, "mask")
                candidates.append((dict(native_box, camera_recovered=True, camera_evidence=[hit]), support))
                break
            fit = proposal(detection, view, foreground, upright, floors, transform, sparse=True)
            if fit is None:
                continue
            box, indices = fit
            if len(indices) < 3:
                continue
            points_in_box = upright[sorted(indices)]
            vertical_extent = float(np.ptp(points_in_box[:, 2]))
            if vertical_extent < .28 or max(np.ptp(points_in_box[:, :2], axis=0)) > .72:
                continue
            projection = image_box(box, view)
            if projection is None:
                continue
            iou = overlap(projection, bounds)
            score = iou * detection["confidence"]
            ego = frame["ego_from_lidar"]
            x, y = ego[:2, :3] @ box["center"] + ego[:2, 3]
            if score < .35 or np.hypot(x, y) > 30. or not visibility_agrees(visibility, box):
                continue
            hit = box["camera_evidence"][0]
            hit["iou"] = iou
            if inspect:
                cluster = foreground[np.isin(foreground[:, 3], tuple(indices))]
                hit["frustum_points"] = review_points(roi, cluster, bounds, "mask")
            box["confidence"] = score
            candidates.append((box, indices))
    selected = []
    for box, points_used in sorted(candidates, key=lambda pair: (-pair[0]["confidence"], -len(pair[1]))):
        if any(nearby(box["center"], other) for other in fixed):
            continue
        if any(nearby(box["center"], prior) or len(points_used & support) >= .35 * min(len(points_used), len(support))
               for prior, support in selected):
            continue
        box["id"] = f"rfdetr-mask-{len(selected)}"
        selected.append((box, points_used))
    return [box for box, _ in selected]
