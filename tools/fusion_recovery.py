"""Camera-guided recovery of missed nuScenes objects using the current LiDAR sweep."""
from pathlib import Path

import numpy as np

if __package__:
    from .camera_confirmation import overlap
    from .camera_cuboid_projection import image_box
    from .driving_frustum import MIN_IMAGE_SCORE, SPARSE_IMAGE_SCORE, SHAPES, classified_obstacles, obstacle_returns, supplement
    from .fusion_association import match_view
    from .fusion_moving_surface import firing_offsets
    from .fusion_scores import category
    from .perception_data import rigid_transform
else:
    from camera_confirmation import overlap
    from camera_cuboid_projection import image_box
    from driving_frustum import MIN_IMAGE_SCORE, SPARSE_IMAGE_SCORE, SHAPES, classified_obstacles, obstacle_returns, supplement
    from fusion_association import match_view
    from fusion_moving_surface import firing_offsets
    from fusion_scores import category
    from perception_data import rigid_transform


def scan_points(frame, *, with_timing=False):
    path = Path(frame["lidar"])
    size = path.stat().st_size
    if size % 20 or not 0 < size <= 20 * 1_000_000:
        raise ValueError("Invalid nuScenes return layout for camera-guided recovery")
    scan = np.fromfile(path, dtype="<f4").reshape(-1, 5)
    points = scan[:, :3]
    if not np.isfinite(points).all():
        raise ValueError("Non-finite LiDAR returns")
    return (points, firing_offsets(scan[:, 4])) if with_timing else points


def unmatched(boxes, cameras, threshold, minimum):
    selected = [dict(box, class_name=category(box), camera_evidence=[])
                for box in boxes if box["confidence"] >= threshold]
    groups = [[i] for i in range(len(selected))]
    detections = []
    for camera in cameras:
        if not any(obj["confidence"] >= minimum and category(obj) in ("car", "pedestrian")
                   for obj in camera["detections"]):
            detections.append([])
            continue
        projected = [image_box(box, camera) for box in selected]
        hits = match_view(selected, camera, projected, groups)
        used = {tuple(hit["bounds"]) for hit in hits.values()}
        detections.append([obj for obj in camera["detections"]
                           if obj["confidence"] >= minimum and category(obj) in ("car", "pedestrian")
                           and tuple(obj["bbox_xyxy"]) not in used])
    return selected, detections


def recover(frame, boxes, cameras, ego_xy, threshold=.35, *, points=None, router=None, ground_mask=None):
    """Complete only unmatched camera detections. Never consume rejected sensors or labels."""
    selected, detections = unmatched(boxes, cameras, threshold, MIN_IMAGE_SCORE)
    if not any(detections) and router is None:
        return boxes
    transform = frame.get("detector_from_lidar")
    if transform is None:
        # Older prepared scenes have an ego pose but no explicit detector transform.
        transform = np.linalg.solve(frame["world_from_ego"], frame["world_from_lidar"])
    detector_from_lidar = rigid_transform(np.asarray(transform).tolist())
    if points is None:
        points = scan_points(frame)
    obstacles = (obstacle_returns(points, detector_from_lidar) if ground_mask is None else
                 classified_obstacles(points, detector_from_lidar, ground_mask))
    candidates = supplement(points, detector_from_lidar, selected, cameras, detections, obstacles=obstacles)
    views = {camera["camera_id"]: camera for camera in cameras}
    added = []
    for box in candidates[len(selected):]:
        if np.linalg.norm(np.subtract(box["center"][:2], ego_xy)) > 30.:
            continue
        # LCF3D eq. 7: an image alone cannot authorize a 3D box. Reproject
        # the fitted cuboid into the supporting view and check the detector fit.
        score = 0.
        for hit in box["camera_evidence"]:
            rect = image_box(box, views[hit["camera"]])
            hit["iou"] = overlap(rect, hit["bounds"]) if rect is not None else 0.
            score = max(score, hit["score"] * hit["iou"])
        if score >= threshold:
            added.append(dict(box, confidence=score, id=f"frustum-{len(added)}"))
    if router is not None:
        # Fixed high-confidence decisions cannot be displaced by the sparse pass.
        fixed, weak_views = unmatched(boxes + added, cameras, threshold, SPARSE_IMAGE_SCORE)
        extra = supplement(points, detector_from_lidar, fixed, cameras, weak_views, sparse=True, obstacles=obstacles)
        remaining = [box for box in extra[len(fixed):]
                     if np.linalg.norm(np.subtract(box["center"][:2], ego_xy)) <= 30.]
        added.extend(router.route(frame, fixed, remaining, views, ego_xy))
    if not added:
        return boxes
    # A weak proposal must not update a second identity for a recovered object.
    def redundant(box):
        if box["confidence"] >= threshold:
            return False
        return any(other["class_name"] == category(box) and
                   np.linalg.norm(np.subtract(other["center"][:2], box["center"][:2])) <
                   SHAPES[category(box)].separate_m for other in added)
    return [box for box in boxes if not redundant(box)] + added


def recover_with_ground(frame, boxes, cameras, ego_xy, points, ground_mask, router):
    candidates = recover(frame, boxes, cameras, ego_xy, points=points, router=router, ground_mask=ground_mask)
    existing = {id(box) for box in boxes}
    return boxes + [dict(box, id=f"ground-{i}", ground_recovered=True) for i, box in enumerate(candidates)
                    if id(box) not in existing and box["class_name"] == "pedestrian"]
