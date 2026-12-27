"""Lift camera masks into competing 3D hypotheses for pedestrians missed by the LiDAR head."""

import numpy as np

if __package__:
    from .camera_confirmation import overlap
    from .camera_cuboid_projection import image_box
    from .driving_frustum import obstacle_returns, proposal, review_points
    from .fusion_visibility import SweepVisibility
    from .pedestrian_label_recovery import fit_velocity
    from .pedestrian_mask_detection import mask_returns, nearby
    from .surround_depth import project
else:
    from camera_confirmation import overlap
    from camera_cuboid_projection import image_box
    from driving_frustum import obstacle_returns, proposal, review_points
    from fusion_visibility import SweepVisibility
    from pedestrian_label_recovery import fit_velocity
    from pedestrian_mask_detection import mask_returns, nearby
    from surround_depth import project


def depth_modes(foreground, minimum=2):
    """Keep distinct modes rather than requiring one cluster to dominate the entire mask."""
    ordered = foreground[np.argsort(foreground[:, 2], kind="stable")]
    ranges = ordered[:, 2]
    ends = np.searchsorted(ranges, ranges + .52, side="right")
    used = np.zeros(len(ordered), dtype=bool)
    modes = []
    for start in np.argsort(-(ends - np.arange(len(ordered))), kind="stable"):
        end = ends[start]
        if end - start < minimum:
            break
        if np.any(used[start:end]):
            continue
        modes.append(ordered[start:end])
        used[start:end] = True
        if len(modes) == 6:
            break
    return modes


def foreground_occludes(foreground, bounds, depth):
    """A coherent nearer surface owns the mask unless another view confirms the far box."""
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    u, v, ranges, _ = foreground.T
    closer = ((ranges + .85 < depth) & (u >= left + .13 * width) & (u <= right - .13 * width) &
              (v >= top + .12 * height) & (v <= bottom - .12 * height))
    return any(np.ptp(mode[:, 1]) >= .22 * height for mode in depth_modes(foreground[closer], minimum=5))


def other_view_support(box, points, source, views):
    hits = []
    for camera in views:
        if camera["camera_id"] == source["camera_id"]:
            continue
        bounds = image_box(box, camera)
        if bounds is None:
            continue
        projections = project(points, camera, with_indices=True)
        for detection in camera["detections"]:
            iou = overlap(bounds, detection["bbox_xyxy"])
            if detection["confidence"] < .40 or iou < .35:
                continue
            _, keep = mask_returns(projections, detection, camera)
            if len(keep) >= 2:
                hits.append(dict(camera=camera["camera_id"], score=detection["confidence"],
                                 bounds=detection["bbox_xyxy"], iou=iou, lidar_returns=len(keep)))
                break
    return hits


def hypothesis(frame, camera, detection, mode, scan, aligned, floors, visibility, views, *, scan_ends=None):
    # Reuse Studio's ground-aligned cuboid fit, but evaluate each local depth mode independently.
    fit = proposal(detection, camera, mode, aligned, floors, frame["detector_from_lidar"], sparse=True)
    if fit is None:
        return None
    box, indices = fit
    indices = sorted(indices)
    body = aligned[indices]
    if np.ptp(body[:, 2]) < .23 or np.ptp(body[:, :2], axis=0).max() > .70:
        return None
    ego = frame["ego_from_lidar"]
    distance = np.linalg.norm(ego[:2, :3] @ box["center"] + ego[:2, 3])
    if not 5. <= distance <= 30.:
        return None
    rect = image_box(box, camera)
    iou = overlap(rect, detection["bbox_xyxy"]) if rect is not None else 0.
    if iou < .45:
        return None
    rays = visibility.check(box)
    if rays.surface < (1 if scan_ends is not None else 2) or rays.through > rays.surface:
        return None
    current = indices
    used_scans = 1
    if scan_ends is not None:
        groups = np.searchsorted(scan_ends, indices, side="right")
        used_scans = len(np.unique(groups))
        current = [index for index, group in zip(indices, groups, strict=True) if group == 0]
        if not current or used_scans < 3 or len(indices) < 4:
            return None
    corroborating = other_view_support(box, scan[current], camera, views)
    if scan_ends is None and len(current) < 3 and not corroborating:
        return None
    # Reprojection and depth-tested real returns both have to support the proposal.
    reliability = rays.surface / (rays.surface + rays.through + 1.)
    score = .42 * detection["confidence"] + .32 * iou + .16 * reliability + .05 * min(len(indices), 4) / 4.
    if corroborating:
        score += .05
    if used_scans >= 3:
        score = min(1., score + .04)
    hit = box["camera_evidence"][0]
    hit["iou"] = iou
    box.update(confidence=score, depth_hypothesis=True, camera_evidence=[hit, *corroborating],
               depth_sweeps=used_scans, current_returns=len(current))
    return box, set(current), rays


def aligned_depth_support(frame, camera, detection, mode, sweeps, previous):
    """Align surface points from actual scans if their short displacement admits a stable fit."""
    indices = mode[:, 3].astype(int)
    groups = [(sweeps[0], indices)]
    centers = [np.median(sweeps[0].upright[indices], axis=0)]
    times = [0.]
    for sweep, pixels in zip(sweeps[1:], previous, strict=True):
        _, foreground = mask_returns(pixels, detection, camera)
        time = -sweep.age_ns * 1.e-9
        linked = []
        for cluster in depth_modes(foreground, minimum=1):
            selection = cluster[:, 3].astype(int)
            center = np.median(sweep.upright[selection], axis=0)
            distance = np.linalg.norm(center[:2] - centers[-1][:2])
            if abs(center[2] - centers[-1][2]) <= .47 and distance <= .18 + 3. * (times[-1] - time):
                linked.append((distance, center, selection))
        linked.sort(key=lambda item: item[0])
        if not linked:
            continue
        error, center, selection = linked[0]
        if len(linked) >= 2 and linked[1][0] - error < .10:
            break
        groups.append((sweep, selection))
        centers.append(center)
        times.append(time)
    velocity = fit_velocity(np.asarray(times), np.asarray(centers)[:, :2])
    if velocity is None or np.linalg.norm(velocity) > 2.8:
        return None
    # Leave the entire current obstacle scan in place so its indices still refer to real returns.
    points = [sweeps[0].points]
    aligned = [sweeps[0].upright]
    floors = [sweeps[0].floors]
    members = [indices]
    offset = len(points[0])
    for sweep, selection in groups[1:]:
        shift = np.r_[velocity * sweep.age_ns * 1.e-9, 0.]
        points.append(sweep.points[selection] + shift @ frame["detector_from_lidar"][:3, :3])
        aligned.append(sweep.upright[selection] + shift)
        floors.append(sweep.floors[selection])
        members.append(np.arange(offset, offset + len(selection)))
        offset += len(selection)
    scan = np.concatenate(points)
    member_ids = np.concatenate(members)
    pixels = project(scan[member_ids], camera, with_indices=True)
    pixels[:, 3] = member_ids[pixels[:, 3].astype(int)]
    _, mask = mask_returns(pixels, detection, camera)
    return mask, scan, np.concatenate(aligned), np.concatenate(floors), np.cumsum([len(group) for group in points])


def select_hypothesis(fits):
    ranked = sorted(fits, key=lambda result: -result[0]["confidence"])
    if not ranked:
        return None
    best = ranked[0]
    for other in ranked[1:]:
        if best[0]["confidence"] - other[0]["confidence"] >= .08:
            break
        if not nearby(best[0]["center"], other[0]):
            return None
    return best


def recover_missed_depths(frame, points, baseline, raw_boxes, views, *, sweeps=(), inspect=False, geometry=None):
    """Search masks without a current-frame CenterPoint proposal near the fitted depth."""
    fixed = [box for box in baseline if box["class_name"] == "pedestrian" and box["confidence"] >= .35]
    native = [box for box in raw_boxes if box["class_name"] == "pedestrian"]
    if sweeps:
        scan, aligned, floors = sweeps[0].points, sweeps[0].upright, sweeps[0].floors
    else:
        scan, aligned, floors = obstacle_returns(points, frame["detector_from_lidar"])
    visibility = SweepVisibility(points, np.eye(4)) if geometry is None else geometry.visibility
    candidates = []
    for camera in views:
        detections = [row for row in camera["detections"] if row["confidence"] >= .45]
        if not detections:
            continue
        covered = [rect for box in fixed if (rect := image_box(box, camera)) is not None]
        if geometry is None:
            pixels = project(scan, camera, with_indices=True)
            previous = [project(sweep.points, camera, with_indices=True) for sweep in sweeps[1:]]
        else:
            pixels, *previous = geometry.project(camera)
        for detection in detections:
            bounds = detection["bbox_xyxy"]
            if any(overlap(rect, bounds) >= .55 for rect in covered):
                continue
            roi, foreground = mask_returns(pixels, detection, camera)
            fits = []
            modes = depth_modes(foreground, minimum=1 if len(sweeps) >= 3 else 2)
            for mode in modes:
                if len(mode) >= 2:
                    fit = hypothesis(frame, camera, detection, mode, scan, aligned, floors, visibility, views)
                    if fit is not None:
                        fits.append(fit)
                if len(sweeps) >= 3:
                    support = aligned_depth_support(frame, camera, detection, mode, sweeps, previous)
                    if support is not None:
                        mask, moved, upright, ground, scan_ends = support
                        fit = hypothesis(frame, camera, detection, mask, moved, upright, ground, visibility, views,
                                         scan_ends=scan_ends)
                        if fit is not None:
                            fits.append(fit)
            best = select_hypothesis(fits)
            if best is None:
                continue
            box, support, rays = best
            if any(nearby(box["center"], existing) for existing in fixed + native):
                continue
            hit = box["camera_evidence"][0]
            cluster = foreground[np.isin(foreground[:, 3], tuple(support))]
            box["occluded_depth"] = bool(len(cluster) and len(box["camera_evidence"]) == 1 and
                                         foreground_occludes(foreground, bounds, float(np.median(cluster[:, 2]))))
            if inspect:
                hit["frustum_points"] = review_points(roi, cluster, bounds, "mask")
                box["depth_review"] = dict(modes=len(modes), geometrically_valid=len(fits),
                                           surface_rays=rays.surface, through_rays=rays.through,
                                           sweeps=box["depth_sweeps"], current_returns=box["current_returns"],
                                           aligned_returns=box["lidar_returns"], occluded_depth=box["occluded_depth"])
            candidates.append((box, support))
    accepted = []
    for box, support in sorted(candidates, key=lambda candidate: -candidate[0]["confidence"]):
        if any(nearby(box["center"], peer) or len(support & points_used) >= .35 * min(len(support), len(points_used))
               for peer, points_used in accepted):
            continue
        box["id"] = f"rfdetr-depth-{len(accepted)}"
        accepted.append((box, support))
    return [box for box, _ in accepted]
