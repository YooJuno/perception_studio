"""CPU multi-view optimization, projective TSDF and RGB-D sensor calibration."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from study_data import bounded, transform, voxel, write_ply
from study_progress import checkpoint


def normals(points):
    if len(points) < 20:
        raise ValueError("Need at least 20 surface points for point-to-plane optimization")
    _, neighbors = cKDTree(points).query(points, k=min(20, len(points)))
    local = points[neighbors]
    local -= local.mean(axis=1, keepdims=True)
    eigenvalues, axes = np.linalg.eigh(np.einsum("nki,nkj->nij", local, local))
    valid = eigenvalues[:, 0] < .15 * np.maximum(eigenvalues.sum(axis=1), 1e-15)
    return axes[:, :, 0], valid


def registration(views, options, output):
    size = bounded(options, "voxel_m", .002, .0001, .05)
    tolerance = bounded(options, "correspondence_m", size * 5, size, .2)
    iterations = int(bounded(options, "iterations", 4, 1, 12))
    clouds = []
    for view in views:
        checkpoint(f"Preparing surface normals: {view.label}")
        points = voxel(view.points()[0], size)
        clouds.append(points[::max(1, (len(points) + 3999) // 4000)])
    center = np.concatenate(clouds).mean(axis=0)
    clouds = [cloud - center for cloud in clouds]
    surface = [normals(cloud) for cloud in clouds]
    parameters = np.zeros((len(clouds), 6))

    def move(values):
        return [cloud @ Rotation.from_rotvec(row[:3]).as_matrix().T + row[3:]
                for cloud, row in zip(clouds, values)]

    def correspondences(values):
        moved = move(values)
        edges = []
        connected = {0}
        for i in range(len(moved)):
            ni = surface[i][0] @ Rotation.from_rotvec(values[i, :3]).as_matrix().T
            for j in range(i + 1, len(moved)):
                distance, nearest = cKDTree(moved[j]).query(moved[i])
                nj = surface[j][0] @ Rotation.from_rotvec(values[j, :3]).as_matrix().T
                valid = ((distance < tolerance) & surface[i][1] & surface[j][1][nearest] &
                         (np.abs(np.einsum("ij,ij->i", ni, nj[nearest])) > .7))
                source = np.flatnonzero(valid)
                if len(source) < 20:
                    continue
                source = source[::max(1, (len(source) + 999) // 1000)]
                edges.append((i, j, source, nearest[source], nj[nearest[source]]))
        for _ in clouds:
            for i, j, *_ in edges:
                if i in connected or j in connected:
                    connected.update((i, j))
        if len(connected) != len(clouds):
            raise ValueError("Insufficient overlapping surfaces: registration graph is disconnected")
        return edges

    def residual(values, edges, prior=True):
        checkpoint()
        moved = move(values)
        rows = [np.einsum("ij,ij->i", moved[i][a] - moved[j][b], normal) / tolerance
                for i, j, a, b, normal in edges]
        if prior:
            # Tangential point distance regularizes weakly observed rotations on
            # smooth/symmetric parts; it is never used as a reference pose target.
            rows.extend(((moved[i][a] - moved[j][b]) * .3 / tolerance).ravel()
                        for i, j, a, b, _ in edges)
            rows.append((values[1:, :3] / .1 * .05).ravel())
            rows.append((values[1:, 3:] / tolerance * .05).ravel())
        return np.concatenate(rows)

    history = []
    first_edges = correspondences(parameters)
    before = float(np.sqrt(np.mean(residual(parameters, first_edges, False) ** 2)) * tolerance)
    for iteration in range(iterations):
        checkpoint(f"Optimizing geometry {iteration + 1}/{iterations}", iteration / iterations)
        edges = correspondences(parameters)

        def unpack(flat):
            return np.vstack((np.zeros(6), flat.reshape(-1, 6)))

        fit = least_squares(lambda flat: residual(unpack(flat), edges), parameters[1:].ravel(),
            loss="huber", f_scale=.25, max_nfev=30, diff_step=1e-5,
            bounds=(np.tile([-.25] * 3 + [-tolerance * 2] * 3, len(clouds) - 1),
                    np.tile([.25] * 3 + [tolerance * 2] * 3, len(clouds) - 1)))
        proposal = unpack(fit.x)
        initial_error = np.mean(residual(parameters, edges, False) ** 2)
        final_error = np.mean(residual(proposal, edges, False) ** 2)
        if final_error > initial_error + 1e-12:
            break
        parameters = proposal
        history.append({"point_to_plane_rmse_m": float(np.sqrt(final_error) * tolerance),
                        "correspondences": sum(len(edge[2]) for edge in edges), "solver_success": bool(fit.success)})
    after = float(np.sqrt(np.mean(residual(parameters, first_edges, False) ** 2)) * tolerance)
    accepted = after <= before and bool(history)
    max_shift = bounded(options, "max_camera_shift_m", .02, .0001, .2)
    max_rotation = bounded(options, "max_camera_rotation_deg", 5., .1, 30.)
    shifts = [np.linalg.norm((view.world_camera[:3, 3] - center) @ Rotation.from_rotvec(row[:3]).as_matrix().T +
                             center + row[3:] - view.world_camera[:3, 3]) for view, row in zip(views, parameters)]
    excessive = max(shifts) > max_shift or max(np.linalg.norm(parameters[:, :3], axis=1)) > np.deg2rad(max_rotation)
    accepted = accepted and not excessive
    proposal_after = after
    if not accepted:
        parameters[:] = 0
        after = before
    moved = move(parameters)
    final = voxel(np.concatenate(moved) + center, size)
    initial = voxel(np.concatenate(clouds) + center, size)
    write_ply(output / "registered.ply", final)
    transforms = []
    for view, row in zip(views, parameters):
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_rotvec(row[:3]).as_matrix()
        delta[:3, 3] = center - delta[:3, :3] @ center + row[3:]
        transforms.append({"view": view.label, "T_world_camera_initial": view.world_camera.tolist(),
            "T_world_camera_optimized": (delta @ view.world_camera).tolist(),
            "camera_shift_m": float(np.linalg.norm((delta @ view.world_camera)[:3, 3] - view.world_camera[:3, 3])),
            "camera_rotation_change_deg": float(np.rad2deg(np.linalg.norm(row[:3])))})
    return {"status": "ready" if accepted else "rejected_large_correction" if excessive else "no_improvement",
        "method": "joint robust point-to-plane ICP with point-distance regularization",
        "anchor_view": views[0].label, "before_rmse_m": before, "after_rmse_m": after,
        "proposal_rmse_m": proposal_after, "max_camera_shift_m": max_shift, "max_camera_rotation_deg": max_rotation,
        "proposal_max_camera_shift_m": float(max(shifts)),
        "comparison_basis": "same initial correspondence pairs; geometry residual, not reference pose accuracy",
        "prior": "weak camera correction prior, first camera fixed; no CAD or object reference in optimization",
        "iterations": history, "camera_poses": transforms, "points": len(final), "file": "registered.ply"}, final, initial


def tsdf(views, options, output):
    from study_mesh import observed_mesh, write_mesh
    size = bounded(options, "voxel_m", .002, .0005, .05)
    truncation = bounded(options, "truncation_m", size * 4, size * 2, size * 20)
    min_views = int(bounded(options, "min_observations", 1, 1, len(views)))
    observed = voxel(np.concatenate([view.points()[0] for view in views]), size)
    lower, upper = observed.min(axis=0) - truncation, observed.max(axis=0) + truncation
    shape = np.ceil((upper - lower) / size).astype(int) + 1
    cells = int(np.prod(shape.astype(object)))
    if cells > 3_000_000:
        raise ValueError(f"TSDF needs {cells:,} voxels; increase voxel size or select one part (limit 3,000,000)")
    indices = np.indices(shape).reshape(3, -1).T
    coordinates = lower + indices * size
    total = np.zeros(cells, np.float32)
    weight = np.zeros(cells, np.uint16)
    for view_index, view in enumerate(views):
        checkpoint(f"Integrating depth: {view.label}", view_index / len(views))
        camera_world = np.linalg.inv(view.world_camera)
        for start in range(0, cells, 100_000):
            checkpoint()
            world = coordinates[start:start + 100_000]
            point = transform(world, camera_world)
            in_front = point[:, 2] > 1e-8
            projected = point @ view.K.T
            uv = np.zeros((len(point), 2), dtype=np.int64)
            uv[in_front] = np.rint(projected[in_front, :2] / projected[in_front, 2, None]).astype(np.int64)
            x, y = uv.T
            valid = in_front & (x >= 0) & (y >= 0) & (x < view.depth.shape[1]) & (y < view.depth.shape[0])
            selected = np.flatnonzero(valid)
            z = view.depth[y[selected], x[selected]]
            difference = z - point[selected, 2]
            keep = ((z > 0) & view.mask[y[selected], x[selected]] & (difference >= -truncation) &
                    (difference <= truncation))
            chosen = selected[keep] + start
            total[chosen] += np.clip(difference[keep] / truncation, -1, 1)
            weight[chosen] += 1
    field = np.ones(cells, np.float32)
    valid = weight >= min_views
    field[valid] = total[valid] / weight[valid]
    # Extract zero crossings only when both neighbors were actually observed.
    grid, known = field.reshape(shape), valid.reshape(shape)
    surfaces = []
    for axis in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        crossing = known[tuple(a)] & known[tuple(b)] & (grid[tuple(a)] * grid[tuple(b)] <= 0)
        selected = np.column_stack(np.nonzero(crossing))
        if not len(selected):
            continue
        va, vb = grid[tuple(a)][crossing], grid[tuple(b)][crossing]
        fraction = np.divide(va, va - vb, out=np.full(len(va), .5), where=np.abs(va - vb) > 1e-12)
        world = lower + selected * size
        world[:, axis] += fraction * size
        surfaces.append(world)
    if not surfaces:
        raise ValueError("No observed TSDF zero crossing; adjust voxel size or depth coverage")
    surface = voxel(np.concatenate(surfaces), size / 2)
    np.savez_compressed(output / "tsdf.npz", tsdf=grid, weight=weight.reshape(shape), origin_m=lower, voxel_m=size)
    write_ply(output / "surface.ply", surface)
    vertices, faces, mesh_status = observed_mesh(grid, known, lower, size)
    mesh = {"status": mesh_status, "policy": "marching tetrahedra; all eight cube corners must be observed; no unknown-space completion"}
    if mesh_status == "ready":
        write_mesh(output / "surface-mesh.ply", vertices, faces)
        mesh.update(vertices=len(vertices), faces=len(faces), file="surface-mesh.ply")
    distances, _ = cKDTree(surface).query(observed)
    return {"status": "ready", "method": "projective truncated signed distance fusion",
        "voxel_m": size, "truncation_m": truncation, "min_observations": min_views,
        "grid_shape": shape.tolist(), "observed_voxels": int(valid.sum()), "points": len(surface),
        "observed_to_surface_rmse_m": float(np.sqrt(np.mean(distances ** 2))),
        "file": "surface.ply", "volume_file": "tsdf.npz",
        "mesh": mesh,
        "surface_policy": "zero crossings between observed voxel neighbors only; unknown space is not completed"}, surface, observed


def calibration_capture_selection(options):
    keys = ("calibration_fit_capture_ids", "calibration_holdout_capture_ids")
    if not any(key in options for key in keys):
        return None
    selection = []
    for key in keys:
        values = options.get(key)
        if (not isinstance(values, list) or not values or
                any(type(value) is not int or value < 0 for value in values) or len(set(values)) != len(values)):
            raise ValueError(f"{key} must be a nonempty list of unique nonnegative integer capture IDs")
        selection.append(sorted(values))
    if set(selection[0]).intersection(selection[1]):
        raise ValueError("Calibration fitting and held-out capture IDs must be disjoint")
    return selection


def calibration_split(shared_ids, selection):
    if selection:
        return selection[0], selection[1], "capture_disjoint", "explicit disjoint fitting and held-out captures"
    if len(shared_ids) == 1:
        return shared_ids, shared_ids, "single_capture", "single shared capture; every fifth match held out"
    holdout_ids = shared_ids[1::5]
    return ([number for number in shared_ids if number not in holdout_ids], holdout_ids,
            "capture_disjoint", "every fifth shared capture after the first held out")


def calibration_correspondences(source, target, pairs, camera):
    inverse_source = np.linalg.inv(source.K)
    inverse_target = np.linalg.inv(target.K)
    matches = []
    for _, first, second in pairs:
        x, y = np.rint(first).astype(int)
        if not (0 <= x < source.depth.shape[1] and 0 <= y < source.depth.shape[0]):
            continue
        z = source.depth[y, x]
        if not np.isfinite(z) or z <= 0:
            continue
        point = z * (inverse_source @ [*first, 1])
        target_ray = inverse_target @ [*second, 1]
        common_pixel = camera @ target_ray
        x, y = np.rint(second).astype(int)
        target_z = target.depth[y, x] if 0 <= x < target.depth.shape[1] and 0 <= y < target.depth.shape[0] else 0
        measured = target_z * target_ray if np.isfinite(target_z) and target_z > 0 else [np.nan] * 3
        matches.append((point, common_pixel[:2] / common_pixel[2], measured, first, second))
    return matches


def fit_calibration(xyz, pixels, measured, camera, options):
    cv2.setRNGSeed(0)
    success, rotation, translation, inliers = cv2.solvePnPRansac(xyz, pixels, camera, None,
        iterationsCount=1000, reprojectionError=3., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not success or inliers is None or len(inliers) < 8:
        raise ValueError("PnP RANSAC did not find eight consistent fitting correspondences")
    selected = inliers.ravel()
    rotation, translation = cv2.solvePnPRefineLM(xyz[selected], pixels[selected], camera, None, rotation, translation)
    valid_metric_fit = selected[np.isfinite(measured[selected]).all(axis=1)]
    metric_enabled = options.get("metric_refinement", True)
    refinement = "PnP LM; target depth unavailable for metric refinement" if metric_enabled else "PnP LM; metric refinement disabled"
    metric_sigma = bounded(options, "calibration_depth_sigma_m", .005, .0005, .1)
    pnp_rotation, pnp_translation = rotation.copy(), translation.copy()
    if len(valid_metric_fit) >= 8 and metric_enabled:
        def rgbd_residual(parameters):
            checkpoint()
            matrix, _ = cv2.Rodrigues(parameters[:3])
            points = xyz @ matrix.T + parameters[3:]
            projected = points[selected] @ camera.T
            projected = projected[:, :2] / np.maximum(projected[:, 2, None], 1e-8)
            return np.r_[((projected - pixels[selected]) / 1.5).ravel(),
                         ((points[valid_metric_fit] - measured[valid_metric_fit]) / metric_sigma).ravel()]
        fit = least_squares(rgbd_residual, np.r_[rotation.ravel(), translation.ravel()],
                            loss="huber", f_scale=1., max_nfev=150)
        if fit.success and np.isfinite(fit.x).all():
            rotation, translation = fit.x[:3].reshape(3, 1), fit.x[3:].reshape(3, 1)
            refinement = "Huber RGB-D metric + image reprojection; fitting inliers only"
    details = dict(refinement=refinement, metric_fitting_matches=len(valid_metric_fit),
        calibration_depth_sigma_m=metric_sigma, pnp_initial_rvec=pnp_rotation.ravel().tolist(),
        pnp_initial_translation_m=pnp_translation.ravel().tolist())
    return rotation, translation, selected, details


def calibration_held_out_scores(error, depth_error, limit, depth_limit):
    scores = {"held_out_target_depth_matches": len(depth_error),
              "depth_check": "insufficient" if len(depth_error) else "unavailable"}
    if len(error):
        scores.update(held_out_inlier_fraction=float(np.mean(error <= limit)),
                      held_out_reprojection_median_px=float(np.median(error)),
                      held_out_reprojection_rmse_px=float(np.sqrt(np.mean(error ** 2))))
    if len(depth_error):
        scores.update(held_out_3d_median_m=float(np.median(depth_error)),
                      held_out_3d_rmse_m=float(np.sqrt(np.mean(depth_error ** 2))),
                      held_out_3d_limit_m=depth_limit)
        if len(depth_error) >= 4:
            scores["depth_check"] = "passed" if scores["held_out_3d_median_m"] <= depth_limit else "failed"
    return scores


def calibrate(views, options, output):
    from study_features import FeaturePairs
    from study_images import match_preview
    selection = calibration_capture_selection(options)
    reference = views[0]
    references = {view.number: view for view in views if view.sensor == reference.sensor}
    sensors = list(dict.fromkeys(view.sensor for view in views if view.sensor != reference.sensor))
    if not sensors:
        raise ValueError("Sensor calibration needs two different sensor streams")

    plans, feature_inputs = [], []
    for sensor in sensors:
        targets = {view.number: view for view in views if view.sensor == sensor and view.number in references}
        shared_ids = sorted(targets)
        fit_ids, held_ids, mode, policy = calibration_split(shared_ids, selection)
        selected_ids = set(fit_ids).union(held_ids)
        plans.append((sensor, targets, fit_ids, held_ids, mode, policy))
        feature_inputs.extend((references[number], targets[number]) for number in shared_ids if number in selected_ids)
    features = FeaturePairs(feature_inputs, options, output)
    minimum = int(bounded(options, "minimum_matches", 24, 12, 10000))
    limit = bounded(options, "reprojection_limit_px", 5., .1, 100.)
    depth_limit = bounded(options, "calibration_depth_limit_m", .02, .001, .2)

    checks, preview, previews = [], [], []
    for sensor, targets, fit_ids, held_ids, mode, policy in plans:
        checkpoint(f"Calibrating sensor pair: {reference.sensor} / {sensor}")
        shared_ids = sorted(targets)
        capture_checks = {}
        for number in sorted(set(shared_ids).union(fit_ids, held_ids)):
            role = ("fit_and_holdout" if mode == "single_capture" else
                    "fit" if number in fit_ids else "holdout" if number in held_ids else "excluded")
            available = number in targets
            status = "not_selected" if role == "excluded" else "no_matches" if available else "missing_capture"
            capture_checks[number] = dict(capture_id=number, role=role, available=available, status=status,
                feature_matches=0, valid_matches=0, fitting_matches=0, held_out_matches=0,
                fitting_inliers=0, held_out_target_depth_matches=0)

        row = dict(reference=reference.sensor, target=sensor, status="failed", split_mode=mode,
            split_status="no_shared_captures", shared_capture_ids=shared_ids, fit_capture_ids=fit_ids,
            held_out_capture_ids=held_ids, held_out_policy=policy, capture_checks=list(capture_checks.values()),
            captures=[], valid_matches=0, fitting_matches=0, held_out=0, eligible_for_acceptance=False)
        checks.append(row)
        if not shared_ids and selection is None:
            row["reason"] = "No shared capture IDs for this sensor pair"
            continue

        fit_camera_id = next((number for number in fit_ids if number in targets), None)
        # With no fitting camera, collect counts using each view's own image grid.
        camera = targets[fit_camera_id].K if fit_camera_id is not None else None
        xyz, pixels, measured, captures, held_out, image_points = [], [], [], [], [], []
        for number in shared_ids:
            capture = capture_checks[number]
            if capture["role"] == "excluded":
                continue
            source, target = references[number], targets[number]
            try:
                pairs = features.pair(source, target)
                capture["feature_matches"] = len(pairs)
                matches = calibration_correspondences(source, target, pairs, target.K if camera is None else camera)
            except (ValueError, cv2.error) as error:
                capture.update(status="matching_failed", reason=str(error))
                continue
            if not matches:
                continue
            points, projected, depths, first, second = zip(*matches)
            is_held = np.arange(len(matches)) % 5 == 0 if mode == "single_capture" else np.full(len(matches), number in held_ids)
            fitting_count = int((~is_held).sum())
            held_count = int(is_held.sum())
            capture.update(status="matched", valid_matches=len(matches), fitting_matches=fitting_count,
                held_out_matches=held_count, held_out_target_depth_matches=int(np.isfinite(depths).all(axis=1)[is_held].sum()))
            xyz.extend(points)
            pixels.extend(projected)
            measured.extend(depths)
            captures.extend([number] * len(matches))
            held_out.extend(is_held)
            image_points.extend(zip(first, second))

        captures = np.asarray(captures, dtype=np.int64)
        xyz, pixels, measured = (np.asarray(values, dtype=np.float64).reshape(-1, columns)
                                 for values, columns in ((xyz, 3), (pixels, 2), (measured, 3)))
        held_out = np.asarray(held_out, dtype=bool)
        train = ~held_out
        fitting_count, held_count = int(train.sum()), int(held_out.sum())
        row.update(captures=sorted(set(captures.tolist())), valid_matches=len(xyz), fitting_matches=fitting_count,
                   held_out=held_count, held_out_target_depth_matches=int(np.isfinite(measured[held_out]).all(axis=1).sum()))
        insufficient_held_out = [number for number in held_ids if capture_checks[number]["held_out_matches"] < 4]
        unavailable_fit = [number for number in fit_ids if not capture_checks[number]["fitting_matches"]]
        for number in insufficient_held_out:
            capture = capture_checks[number]
            if capture["status"] == "matched":
                capture["status"] = "insufficient_matches"
        reason = None
        if insufficient_held_out:
            status = "insufficient_heldout_capture_matches"
            reason = f"Need four held-out correspondences per capture; insufficient support for IDs {insufficient_held_out}"
        elif fitting_count < 8 or (selection is not None and unavailable_fit):
            status = "insufficient_fitting_capture_matches"
            reason = f"Need eight fitting correspondences; found {fitting_count}"
            if selection is not None and unavailable_fit:
                reason += f"; no fitting support for IDs {unavailable_fit}"
        elif len(xyz) < minimum:
            status = "insufficient_total_matches"
            reason = f"Need {minimum} valid depth/feature matches; found {len(xyz)}"
        else:
            status = "complete"
        row["split_status"] = status
        if reason:
            row["reason"] = reason
        if fitting_count < 8:
            continue

        try:
            rotation, translation, fit_inliers, fit_details = fit_calibration(
                xyz[train], pixels[train], measured[train], camera, options)
            selected = np.flatnonzero(train)[fit_inliers]
            estimated = np.eye(4)
            estimated[:3, :3], _ = cv2.Rodrigues(rotation)
            estimated[:3, 3] = translation.ravel()
            row.update(fit_details, T_target_source=estimated.tolist(), fitting_inliers=len(selected))

            projection, _ = cv2.projectPoints(xyz, rotation, translation, camera, None)
            error = np.linalg.norm(projection.reshape(-1, 2) - pixels, axis=1)
            estimated_points = transform(xyz, estimated)
            error[estimated_points[:, 2] <= 0] = 1e6
            depth_error = np.linalg.norm(estimated_points - measured, axis=1)
            valid_depth = held_out & np.isfinite(depth_error)
            row.update(calibration_held_out_scores(error[held_out], depth_error[valid_depth], limit, depth_limit))
            row["fit_reprojection_rmse_px"] = float(np.sqrt(np.mean(error[selected] ** 2)))
            expected = np.linalg.inv(targets[fit_camera_id].world_camera) @ references[fit_camera_id].world_camera
            observed_poses = [np.linalg.inv(targets[number].world_camera) @ references[number].world_camera
                              for number in row["captures"]]
            row.update(T_target_source_reference=expected.tolist(),
                reference_position_error_m=float(np.linalg.norm(estimated[:3, 3] - expected[:3, 3])),
                reference_rotation_error_deg=float(np.rad2deg(Rotation.from_matrix(expected[:3, :3].T @ estimated[:3, :3]).magnitude())),
                dataset_reference_rig_variation_m=max(float(np.linalg.norm(pose[:3, 3] - expected[:3, 3])) for pose in observed_poses))
            if held_count:
                row["matches"] = len(xyz)
            if status == "complete":
                row["eligible_for_acceptance"] = True
                row["status"] = "accepted" if row["held_out_inlier_fraction"] >= .5 else "outside_limits"
                if row["depth_check"] == "failed":
                    row.update(status="outside_depth_limits", reason="Held-out RGB-D consistency exceeds the metric limit")
            for number in row["captures"]:
                capture = capture_checks[number]
                indexes = np.flatnonzero(captures == number)
                source, target = references[number], targets[number]
                inliers = selected[captures[selected] == number]
                capture["fitting_inliers"] = len(inliers)
                if len(inliers):
                    capture["fit_reprojection_rmse_px"] = float(np.sqrt(np.mean(error[inliers] ** 2)))
                capture.update(calibration_held_out_scores(error[indexes[held_out[indexes]]],
                    depth_error[indexes[valid_depth[indexes]]], limit, depth_limit))
                if len(previews) < 16:
                    evidence = [(image_points[i][0], image_points[i][1],
                                 "outside" if error[i] > limit else "held" if held_out[i] else "fit") for i in indexes]
                    previews.append(match_preview(source, target, evidence, output, f"matches-{len(previews)}.png"))
                preview.extend(transform(xyz[indexes], source.world_camera))
        except (ValueError, cv2.error) as error:
            row["fit_error"] = str(error)
            if not reason:
                row["reason"] = str(error)
    points = np.asarray(preview) if preview else reference.points(4)[0]
    return {"status": "ready" if any(row["status"] == "accepted" for row in checks) else "no_accepted_pairs",
        "method": f"{features.method.upper()} + PnP RANSAC + robust RGB-D refinement when target depth is available",
        "features": features.provenance,
        "preview_frames": previews,
        "held_out_policy": "capture split fixed before matching; every fifth correspondence only for a single shared capture",
        "reference_policy": "dataset extrinsics used only for scoring and preview",
        "pairs": checks}, points, np.empty((0, 3))
