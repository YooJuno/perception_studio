"""Depth-anchored sparse bundle adjustment with held-out feature tracks."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from study_data import bounded, transform, write_ply
from study_progress import checkpoint
from study_features import FeaturePairs
from study_images import match_preview


def bundle_adjustment(views, options, output):
    if len(views) > 12:
        raise ValueError("Bundle adjustment supports up to 12 selected views")
    anchor = views[0]
    features = FeaturePairs([(anchor, view) for view in views[1:]], options, output)
    projection = [view.K @ np.linalg.inv(view.world_camera)[:3] for view in views]
    tracks = {}
    inverse = np.linalg.inv(anchor.K)
    for camera, view in enumerate(views[1:], 1):
        checkpoint(f"Tracking multi-view features: {view.label}")
        try:
            pairs = features.pair(anchor, view)
        except ValueError as error:
            if "No anchor" in str(error):
                raise
            continue
        relative = np.linalg.inv(view.world_camera) @ anchor.world_camera
        x, y, z = relative[:3, 3]
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        fundamental = np.linalg.inv(view.K).T @ skew @ relative[:3, :3] @ inverse
        for keypoint, first, second in pairs:
            u, v = np.rint(first).astype(int)
            if not (0 <= u < anchor.depth.shape[1] and 0 <= v < anchor.depth.shape[0]):
                continue
            depth = anchor.depth[v, u]
            if depth <= 0:
                continue
            a, b = np.r_[first, 1.], np.r_[second, 1.]
            fa, fb = fundamental @ a, fundamental.T @ b
            denominator = np.sqrt(np.sum(fa[:2] ** 2) + np.sum(fb[:2] ** 2))
            if denominator < 1e-12 or abs(b @ fa) / denominator > 3.:
                continue
            ray1 = anchor.world_camera[:3, :3] @ (inverse @ a)
            ray2 = view.world_camera[:3, :3] @ (np.linalg.inv(view.K) @ b)
            cosine = np.clip(ray1 @ ray2 / (np.linalg.norm(ray1) * np.linalg.norm(ray2)), -1, 1)
            if np.arccos(cosine) < np.deg2rad(.5):
                continue
            homogeneous = cv2.triangulatePoints(projection[0], projection[camera], first[:, None], second[:, None]).ravel()
            if abs(homogeneous[3]) < 1e-12:
                continue
            triangulated = homogeneous[:3] / homogeneous[3]
            anchor_point = transform(triangulated[None], np.linalg.inv(anchor.world_camera))[0]
            target_point = transform(triangulated[None], np.linalg.inv(view.world_camera))[0]
            if anchor_point[2] <= 0 or target_point[2] <= 0 or abs(anchor_point[2] - depth) > .03:
                continue
            world = transform((depth * (inverse @ a))[None], anchor.world_camera)[0]
            row = tracks.setdefault(keypoint, {"observations": {0: first}, "triangulated": [], "depth": depth, "world": world})
            row["observations"][camera] = second
            row["triangulated"].append(triangulated)
    tracks = [tracks[key] for key in sorted(tracks)[:500]]
    if len(tracks) < 20:
        raise ValueError(f"Need 20 geometrically valid feature tracks; found {len(tracks)}")
    selected_cameras = [0] + [camera for camera in range(1, len(views))
        if sum(camera in row["observations"] for i, row in enumerate(tracks) if i % 5 != 0) >= 8]
    if len(selected_cameras) < 2:
        raise ValueError("No target camera has eight fitting tracks")
    tracks = [row for row in tracks if any(camera in row["observations"] for camera in selected_cameras[1:])]
    fitting = [row for i, row in enumerate(tracks) if i % 5 != 0]
    held = [row for i, row in enumerate(tracks) if i % 5 == 0]
    if len(fitting) < 12 or len(held) < 4:
        raise ValueError("Need twelve fitting and four held-out feature tracks")
    views = [views[camera] for camera in selected_cameras]
    camera_world = [np.linalg.inv(view.world_camera) for view in views]
    count, cameras = len(fitting), len(views)
    initial = np.asarray([np.mean(row["triangulated"], axis=0) for row in fitting])
    observations = []
    for index, row in enumerate(fitting):
        for camera, original in enumerate(selected_cameras):
            if original in row["observations"]:
                observations.append((camera, index, row["observations"][original]))
    groups = []
    for camera in range(cameras):
        rows = [row for row in observations if row[0] == camera]
        groups.append((np.asarray([row[1] for row in rows]), np.asarray([row[2] for row in rows])))
    depths = np.asarray([row["depth"] for row in fitting])
    variables = count * 3 + (cameras - 1) * 6
    residual_count = len(observations) * 2 + count + (cameras - 1) * 6
    sparsity = lil_matrix((residual_count, variables), dtype=int)
    offset = 0
    for camera, (indices, _) in enumerate(groups):
        for point in indices:
            sparsity[offset:offset + 2, point * 3:point * 3 + 3] = 1
            if camera:
                sparsity[offset:offset + 2, count * 3 + (camera - 1) * 6:count * 3 + camera * 6] = 1
            offset += 2
    for point in range(count):
        sparsity[offset + point, point * 3:point * 3 + 3] = 1
    offset += count
    for index in range((cameras - 1) * 6):
        sparsity[offset + index, count * 3 + index] = 1
    depth_sigma = bounded(options, "depth_sigma_m", .005, .0001, .1)

    def unpack(parameters):
        return parameters[:count * 3].reshape(count, 3), np.vstack((np.zeros(6), parameters[count * 3:].reshape(-1, 6)))

    def project(points, camera, correction):
        point = transform(points, camera_world[camera])
        point = point @ Rotation.from_rotvec(correction[:3]).as_matrix().T + correction[3:]
        pixels = point @ views[camera].K.T
        return pixels[:, :2] / np.maximum(pixels[:, 2, None], 1e-8)

    def residual(parameters):
        checkpoint()
        points, corrections = unpack(parameters)
        rows = [(project(points[indices], camera, corrections[camera]) - pixels).ravel()
                for camera, (indices, pixels) in enumerate(groups)]
        rows.append((transform(points, camera_world[0])[:, 2] - depths) / depth_sigma)
        rows.append((corrections[1:] / [.1, .1, .1, .02, .02, .02] * .1).ravel())
        return np.concatenate(rows)

    def held_errors(corrections):
        rows = []
        points = np.asarray([row["world"] for row in held])
        for camera, original in enumerate(selected_cameras[1:], 1):
            indices = [index for index, row in enumerate(held) if original in row["observations"]]
            pixels = np.asarray([held[index]["observations"][original] for index in indices])
            if indices:
                rows.extend(np.linalg.norm(project(points[indices], camera, corrections[camera]) - pixels, axis=1))
        return np.asarray(rows)

    start = np.r_[initial.ravel(), np.zeros((cameras - 1) * 6)]
    lower = np.r_[np.full(count * 3, -np.inf), np.tile([-.1] * 3 + [-.02] * 3, cameras - 1)]
    upper = np.r_[np.full(count * 3, np.inf), np.tile([.1] * 3 + [.02] * 3, cameras - 1)]
    checkpoint("Optimizing camera poses and triangulated landmarks")
    evaluations = int(bounded(options, "solver_evaluations", 150, 20, 500))
    fit = least_squares(residual, start, jac_sparsity=sparsity.tocsr(), bounds=(lower, upper),
                        loss="huber", f_scale=1.5, x_scale="jac", max_nfev=evaluations, ftol=1e-6)
    points, corrections = unpack(fit.x)
    before, after = held_errors(np.zeros((cameras, 6))), held_errors(corrections)
    before_rmse, after_rmse = float(np.sqrt(np.mean(before ** 2))), float(np.sqrt(np.mean(after ** 2)))
    accepted = np.isfinite(after_rmse) and after_rmse <= before_rmse * 1.05 + .05
    proposal_rmse = after_rmse
    if not accepted:
        points, corrections = initial, np.zeros((cameras, 6))
        after_rmse = before_rmse
    transforms = []
    for camera, (view, row) in enumerate(zip(views, corrections)):
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_rotvec(row[:3]).as_matrix()
        delta[:3, 3] = row[3:]
        transforms.append({"view": view.label, "T_world_camera_initial": view.world_camera.tolist(),
                           "T_world_camera_optimized": np.linalg.inv(delta @ camera_world[camera]).tolist()})
    write_ply(output / "bundle-adjusted.ply", points)
    previews = []
    held_ids = {id(row) for row in held}
    for camera, original in enumerate(selected_cameras[1:], 1):
        evidence = [(row["observations"][0], row["observations"][original], "held" if id(row) in held_ids else "fit")
                    for row in tracks if original in row["observations"]]
        previews.append(match_preview(anchor, views[camera], evidence, output, f"tracks-{camera}.png"))
    result = {"status": ("ready" if fit.success else "iteration_limit") if accepted else "rejected_heldout_regression",
        "method": "depth-anchored sparse multi-view bundle adjustment", "fitting_tracks": count,
        "features": features.provenance,
        "preview_frames": previews,
        "held_out_tracks": len(held), "cameras": cameras, "observations": len(observations),
        "held_out_before_rmse_px": before_rmse, "held_out_after_rmse_px": after_rmse,
        "proposal_held_out_rmse_px": proposal_rmse, "camera_poses": transforms,
        "solver_success": bool(fit.success), "solver_message": str(fit.message), "solver_evaluations": int(fit.nfev),
        "depth_sigma_m": depth_sigma,
        "gauge": "first camera fixed; metric scale anchored by measured source depth",
        "held_out_policy": "every fifth complete track excluded from fitting; held-out 3D positions use measured anchor depth",
        "points": len(points), "file": "bundle-adjusted.ply"}
    return result, points, initial
