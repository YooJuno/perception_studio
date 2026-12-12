"""Measure a training-only surface mesh with held-out calibrated depth."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from study_data import View, bounded, image, rigid, transform, validate_neural_sensor_holdout
from study_geometry import tsdf
from study_neural import depth_metrics, digest, preview_depth
from study_progress import checkpoint


NEAR_M = .001
MAX_FRAME_PIXELS = 8_500_000
MAX_EXPORT_PIXELS = 48_000_000
MAX_BOX_PIXELS_PER_VIEW = 40_000_000
MAX_FACES = 400_000


def export_asset(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Export asset escapes the input folder")
    return path


def open_depth_export(path, expected_sha256=None):
    path = Path(path).resolve(strict=True)
    root = path.parent
    manifest_bytes = path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_sha256 is not None and manifest_hash != expected_sha256:
        raise ValueError("Choose the original input export with the matching manifest hash")
    manifest = json.loads(manifest_bytes)
    if manifest.get("type") != "DatasetNeuralExport" or manifest.get("units") != "meters":
        raise ValueError("Choose a metric neural-manifest.json from Dataset lab")
    transforms = export_asset(root, "transforms.json")
    transforms_bytes = transforms.read_bytes()
    transforms_hash = hashlib.sha256(transforms_bytes).hexdigest()
    if manifest.get("transforms_sha256") != transforms_hash:
        raise ValueError("Prepare a fresh neural export with unchanged camera calibration")
    frames = manifest["frames"]
    if not 2 <= len(frames) <= 64:
        raise ValueError("TSDF validation needs two to 64 exported views")
    labels = {frame["source"] for frame in frames}
    image_paths = {frame["file_path"] for frame in frames}
    transforms = json.loads(transforms_bytes)
    validate_neural_sensor_holdout(root, manifest, transforms)
    camera_rows = transforms["frames"]
    cameras = {row["file_path"]: row for row in camera_rows}
    if (len(labels) != len(frames) or len(image_paths) != len(frames) or
            len(cameras) != len(camera_rows) or set(cameras) != image_paths):
        raise ValueError("Expected unique exported views and matching camera calibration")
    depth_paths = {export_asset(root, frame["depth_file_path"]) for frame in frames}
    if len(depth_paths) != len(frames):
        raise ValueError("Each exported view needs its own depth file")
    groups = {"train": [], "test": []}
    pixels = 0
    for frame in frames:
        split = frame["split"]
        if split not in groups or type(frame["capture_id"]) is not int:
            raise ValueError("Expected train/test labels and integer capture IDs")
        camera = cameras[frame["file_path"]]
        width, height = camera["w"], camera["h"]
        if (type(width) is not int or type(height) is not int or
                min(width, height) < 1 or max(width, height) > 8192 or
                width * height > MAX_FRAME_PIXELS):
            raise ValueError("TSDF validation needs bounded image dimensions")
        pixels += width * height
        K = np.array([[camera["fl_x"], 0., camera["cx"] - .5],
                      [0., camera["fl_y"], camera["cy"] - .5], [0., 0., 1.]])
        if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError("Invalid exported pinhole calibration")
        pose = rigid(np.asarray(camera["transform_matrix"]) @ np.diag([1., -1., -1., 1.]))
        groups[split].append((frame, K, pose, height, width))
    train_ids, test_ids = [{view[0]["capture_id"] for view in groups[split]} for split in ("train", "test")]
    if not train_ids or not test_ids or train_ids & test_ids:
        raise ValueError("TSDF validation needs capture-disjoint training and held-out views")
    if pixels > MAX_EXPORT_PIXELS:
        raise ValueError("Select fewer exported views for the TSDF image budget")
    return path, root, groups, sorted(train_ids), sorted(test_ids), transforms_hash, manifest_hash


def read_depth_view(root, record):
    frame, K, pose, height, width = record
    files = {}
    for key in ("depth_file_path", "mask_path"):
        path = export_asset(root, frame[key])
        if digest(path) != frame["sha256"][key]:
            raise ValueError("Exported depth or mask changed: " + frame["source"])
        files[key] = path
    raw = image(files["depth_file_path"], cv2.IMREAD_UNCHANGED)
    mask = image(files["mask_path"], cv2.IMREAD_GRAYSCALE) > 0
    if raw.shape != (height, width) or mask.shape != raw.shape or raw.dtype != np.uint16:
        raise ValueError("Expected millimetre depth and a matching dataset-grid mask")
    depth = raw.astype(np.float32) * .001
    colors = np.broadcast_to(np.zeros(3, dtype=np.uint8), (height, width, 3))
    return View(frame["source"], frame["sensor"], frame["capture_id"], colors, depth, mask, K, pose, {}, None)


def read_generated_mesh(path, mesh):
    """Read the bounded ASCII triangle PLY written by study_mesh.write_mesh."""
    n_vertices, n_faces = mesh["vertices"], mesh["faces"]
    if not 0 < n_faces <= MAX_FACES or not 0 < n_vertices <= 3 * n_faces:
        raise ValueError("Invalid generated triangle count")
    with path.open("r", encoding="ascii") as stream:
        for _ in range(20):
            if stream.readline().rstrip() == "end_header":
                break
        else:
            raise ValueError("Malformed generated mesh header")
        vertices = np.loadtxt(stream, dtype=float, ndmin=2, max_rows=n_vertices)
        polygons = np.loadtxt(stream, dtype=np.int64, ndmin=2, max_rows=n_faces)
    if (vertices.shape != (n_vertices, 3) or not np.isfinite(vertices).all() or
            polygons.shape != (n_faces, 4) or np.any(polygons[:, 0] != 3)):
        raise ValueError("Malformed generated triangle mesh")
    faces = polygons[:, 1:]
    if np.any(faces < 0) or np.any(faces >= n_vertices):
        raise ValueError("Generated face references are out of bounds")
    return vertices, faces


def clip_near(triangle):
    polygon = []
    previous = triangle[-1]
    for vertex in triangle:
        previous_inside, inside = previous[2] >= NEAR_M, vertex[2] >= NEAR_M
        if inside != previous_inside:
            fraction = (NEAR_M - previous[2]) / (vertex[2] - previous[2])
            intersection = previous + fraction * (vertex - previous)
            intersection[2] = NEAR_M
            polygon.append(intersection)
        if inside:
            polygon.append(vertex)
        previous = vertex
    return [np.asarray([polygon[0], polygon[index], polygon[index + 1]]) for index in range(1, len(polygon) - 1)]


def rasterize_mesh_depth(vertices, faces, world_camera, K, shape):
    """Rasterize the nearest two-sided triangle at each integer OpenCV pixel center."""
    height, width = shape
    if min(shape) < 1 or height * width > MAX_FRAME_PIXELS or len(faces) > MAX_FACES:
        raise ValueError("Rasterization exceeds the mesh or image budget")
    zbuffer = np.full(shape, np.inf, np.float32)
    camera_vertices = transform(vertices, np.linalg.inv(world_camera))
    bounded_pixels = 0
    for first in range(0, len(faces), 1024):
        checkpoint()
        triangles = camera_vertices[faces[first:first + 1024]]
        front = triangles[:, :, 2] >= NEAR_M
        crossing = [piece for triangle in triangles[front.any(axis=1) & ~front.all(axis=1)] for piece in clip_near(triangle)]
        triangles = triangles[front.all(axis=1)]
        if crossing:
            triangles = np.concatenate((triangles, crossing))
        if not len(triangles):
            continue
        reciprocal_depth = 1. / triangles[:, :, 2]
        pixels = (triangles @ K.T)[:, :, :2] * reciprocal_depth[:, :, None]
        # Clip to this image before converting projected extents to integer storage.
        low = np.ceil(np.clip(pixels.min(axis=1) - 1e-9, [0, 0], [width, height])).astype(np.int32)
        high = np.floor(np.clip(pixels.max(axis=1) + 1e-9, [-1, -1], [width - 1, height - 1])).astype(np.int32)
        keep = (high >= low).all(axis=1)
        for xy, inverse_z, minimum, maximum in zip(pixels[keep], reciprocal_depth[keep], low[keep], high[keep]):
            left, top = minimum
            right, bottom = maximum
            a, b, c = xy
            ab, ac = b - a, c - a
            area = ab[0] * ac[1] - ab[1] * ac[0]
            if abs(area) <= 1e-12:
                continue
            bounded_pixels += int(right - left + 1) * int(bottom - top + 1)
            if bounded_pixels > MAX_BOX_PIXELS_PER_VIEW:
                raise ValueError("Triangle projection exceeds the per-view raster budget; use a coarser surface")
            x = np.arange(left, right + 1)[None, :] - a[0]
            # Bound temporary allocations and let cancellation interrupt large faces.
            for start in range(top, bottom + 1, 128):
                checkpoint()
                stop = min(start + 128, bottom + 1)
                y = np.arange(start, stop)[:, None] - a[1]
                weight_b = (x * ac[1] - y * ac[0]) / area
                weight_c = (y * ab[0] - x * ab[1]) / area
                weight_a = 1. - weight_b - weight_c
                inside = (weight_a >= -1e-9) & (weight_b >= -1e-9) & (weight_c >= -1e-9)
                if inside.any():
                    # Reciprocal camera depth is affine on the projected triangle.
                    depth = 1. / (weight_a[inside] * inverse_z[0] +
                                  weight_b[inside] * inverse_z[1] + weight_c[inside] * inverse_z[2])
                    patch = zbuffer[start:stop, left:right + 1]
                    patch[inside] = np.minimum(patch[inside], depth)
    zbuffer[~np.isfinite(zbuffer)] = 0
    return zbuffer


def measured_metrics(reference, prediction, mask, tolerance):
    values = depth_metrics(reference, prediction, mask)
    observed = mask & (reference > 0)
    valid = observed & (prediction > 0)
    errors = prediction[valid].astype(np.float64) - reference[valid]
    inliers = int(np.count_nonzero(np.abs(errors) <= tolerance))
    values["depth_inlier_pixels"] = inliers
    values["depth_inlier_ratio"] = inliers / values["reference_depth_pixels"] if values["reference_depth_pixels"] else None
    values["depth_bias_m"] = float(np.mean(errors)) if len(errors) else None
    return values


def preview_projection(view, prediction, filename, output):
    x, y, width, height = cv2.boundingRect(view.mask.astype(np.uint8))
    margin = max(8, round(max(width, height) * .08))
    left, top = max(0, x - margin), max(0, y - margin)
    right, bottom = min(view.depth.shape[1], x + width + margin), min(view.depth.shape[0], y + height + margin)
    roi = np.s_[top:bottom, left:right]
    preview = preview_depth(view.depth[roi], prediction[roi], view.mask[roi], filename, output)
    return dict(preview, file=preview["depth_file"], label=view.label, crop_px=[left, top, right - left, bottom - top])


def evaluate_mesh_depth(export, mesh, output, tolerance, source_kind):
    path, root, groups, _, _, _, manifest_hash = export
    source_label = "NeRF isosurface" if source_kind == "nerf_isosurface" else "TSDF"
    vertices, faces = read_generated_mesh(output / mesh["file"], mesh) if mesh["status"] == "ready" else (None, None)
    depth_dir = output / "surface-depth"
    depth_dir.mkdir()
    rows, previews = [], []
    test = groups["test"]
    for index, record in enumerate(test):
        frame = record[0]
        label = frame["source"]
        filename = f"{index:06}-depth.npy"
        row = {"view": label, "capture_id": frame["capture_id"], "sensor": frame["sensor"], "status": "failed",
               "depth_status": "not_evaluated", "file": f"surface-depth/{filename}"}
        checkpoint(f"Rendering held-out {source_label} depth: {label}", index / len(test))
        try:
            if vertices is None:
                raise ValueError(f"{source_label} mesh unavailable: " + mesh["status"])
            view = read_depth_view(root, record)
            prediction = rasterize_mesh_depth(vertices, faces, view.world_camera, view.K, view.depth.shape)
            score = measured_metrics(view.depth, prediction, view.mask, tolerance)
            if score["reference_depth_pixels"]:
                previews.append(preview_projection(view, prediction, f"{index:06}-depth.png", output))
            destination = depth_dir / filename
            np.save(destination, prediction, allow_pickle=False)
            row.update(score, depth_sha256=digest(destination))
            row["status"] = "measured" if score["depth_status"] == "measured" else "unavailable"
            if "depth_reason" in row:
                row["reason"] = row["depth_reason"]
        except InterruptedError:
            raise
        except (OSError, ValueError, KeyError) as error:
            row["reason"] = str(error)
        rows.append(row)
    measured = [row for row in rows if row["status"] == "measured"]
    reference_pixels = sum(row.get("reference_depth_pixels", 0) for row in rows)
    valid_pixels = sum(row["depth_pixels"] for row in measured)
    pooled_squared_error = sum(row["depth_rmse_m"] ** 2 * row["depth_pixels"] for row in measured)
    inlier_pixels = sum(row.get("depth_inlier_pixels", 0) for row in rows)
    status = "ready" if len(measured) == len(test) else "incomplete"
    evaluation = {"status": status, "method": f"held-out {source_label} triangle rasterization",
                  "source_kind": source_kind, "views": rows,
                  "measured": len(measured), "total": len(test), "failed": len(test) - len(measured),
                  "preview_frames": previews, "preferred_display": "depth", "depth_only": True,
                  "render_grid": "dataset", "depth_tolerance_m": tolerance,
                  "reference_depth_pixels": reference_pixels, "depth_pixels": valid_pixels,
                  "depth_coverage": valid_pixels / reference_pixels if reference_pixels else None,
                  "depth_inlier_ratio": inlier_pixels / reference_pixels if reference_pixels else None,
                  "depth_rmse_m": float(np.sqrt(pooled_squared_error / valid_pixels)) if valid_pixels else None,
                  "export_manifest": str(path), "export_manifest_sha256": manifest_hash,
                  "depth_policy": "Nearest mesh triangle at integer dataset pixels. Coverage and tolerance use all valid measured pixels in the visible mask of scored views. Error uses covered pixels."}
    return evaluation, vertices


def tsdf_holdout(options, output):
    export = open_depth_export(options["export_manifest"])
    _, root, groups, train_ids, test_ids, transforms_hash, manifest_hash = export
    tolerance = bounded(options, "depth_tolerance_m", .005, .0001, .2)
    views = [read_depth_view(root, record) for record in groups["train"]]
    checkpoint("Fusing training captures only")
    geometry, cloud, comparison = tsdf(views, options, output)
    mesh = geometry["mesh"]
    if mesh["status"] == "ready":
        mesh["sha256"] = digest(output / mesh["file"])
    evaluation, _ = evaluate_mesh_depth(export, mesh, output, tolerance, "tsdf")
    geometry.update(method="Capture-disjoint TSDF surface validation", status=evaluation["status"], evaluation=evaluation,
                    fit_views=len(views), fit_capture_ids=train_ids, heldout_capture_ids=test_ids,
                    export_manifest_sha256=manifest_hash, transforms_sha256=transforms_hash)
    return geometry, cloud, comparison
