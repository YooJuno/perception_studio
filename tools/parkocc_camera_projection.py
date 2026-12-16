"""Project original ParkOcc LiDAR returns into four calibrated fisheye images."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

if __package__:
    from .nuscenes_download import install_lock
    from .parking_avm_alignment import open_source
    from .parking_parkocc import CAMERAS, ROOT, ParkOccSource, acquire_members, lidar_returns, ocam_transform, project
    from .parking_parkocc_support import IMAGE_BIN_PX, image_foreground_ranges
    from .parkocc_occupancy import LOWER, OBSTACLES, VOXEL, acquire_labels, outside_vehicle
    from .parkocc_point_labels import write_bundle
else:
    from nuscenes_download import install_lock
    from parking_avm_alignment import open_source
    from parking_parkocc import CAMERAS, ROOT, ParkOccSource, acquire_members, lidar_returns, ocam_transform, project
    from parking_parkocc_support import IMAGE_BIN_PX, image_foreground_ranges
    from parkocc_occupancy import LOWER, OBSTACLES, VOXEL, acquire_labels, outside_vehicle
    from parkocc_point_labels import write_bundle


CELL_PIXELS = 4
DISPLAY_WIDTH = 1440
MAX_DEPTH_METERS = 18.
OCCLUSION_CLEARANCE_M = .50
PALETTE = np.array([(0, 0, 0), (85, 189, 236), (222, 144, 108), (103, 181, 163), (189, 99, 200),
                    (218, 182, 105), (140, 223, 118), (80, 122, 244), (168, 215, 251)], dtype=np.uint8)


def frontmost(xy, distance, width):
    stride = (width+CELL_PIXELS-1)//CELL_PIXELS
    bins = (xy[:, 1]//CELL_PIXELS)*stride+xy[:, 0]//CELL_PIXELS
    order = np.lexsort((distance, bins))
    positions = np.unique(bins[order], return_index=True)[1]
    return order[positions]


def project_camera(xyz, camera, mask):
    width, height = camera["size"]
    col, row, visible = project(xyz, camera)
    ocam = ocam_transform(camera)
    distances = np.linalg.norm(xyz @ ocam[:, :3].T + ocam[:, 3], axis=1)
    kept = np.flatnonzero(visible & (distances > .15) & (distances <= MAX_DEPTH_METERS))
    xy = np.floor(np.c_[col[kept], row[kept]]+.5).astype(np.int32)
    indices = frontmost(xy, distances[kept], width)
    xy, kept = xy[indices], kept[indices]
    label_ids = mask[xy[:, 1], xy[:, 0]]
    return dict(indices=kept, xy=xy, depth=distances[kept], labels=label_ids)


def agreement(annotations):
    present = annotations > 0
    shared = present.sum(axis=0) >= 2
    minimum = np.where(present, annotations, 255).min(axis=0)
    maximum = annotations.max(axis=0)
    return shared, shared & (minimum != maximum)


def potentially_occluded(evidence, camera, voxels):
    ocam = ocam_transform(camera)
    center = -ocam[:, :3].T @ ocam[:, 3]
    cols, rows, valid = project(voxels, camera)
    nearest = image_foreground_ranges(voxels, cols, rows, valid, center, camera["size"])
    pix = evidence["xy"]//IMAGE_BIN_PX
    return nearest[pix[:, 1], pix[:, 0]]+OCCLUSION_CLEARANCE_M < evidence["depth"]


def render_panels(raw, mask, evidence, disagreement):
    height, width = raw.shape[:2]
    scale = DISPLAY_WIDTH/width
    size = (DISPLAY_WIDTH, int(round(height*scale)))
    raw = cv2.resize(raw, size, interpolation=cv2.INTER_AREA)
    depth_view = raw.copy()
    id_view = raw.copy()
    difference_view = raw.copy()
    occlusion_view = raw.copy()
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    labelled = mask != 0
    id_view[labelled] = (.52*id_view[labelled]+.48*PALETTE[mask[labelled]]).astype(np.uint8)
    depth_colors = np.empty((0, 1, 3), dtype=np.uint8)
    if len(evidence["depth"]):
        encoded = np.rint(255*evidence["depth"]/MAX_DEPTH_METERS).astype(np.uint8)
        depth_colors = cv2.applyColorMap(encoded, cv2.COLORMAP_TURBO)
    differs_here = disagreement[evidence["indices"]] & (evidence["labels"] > 0)
    positions = np.rint(evidence["xy"]*scale).astype(np.int32)
    for pos, color, differs, hidden in zip(positions, depth_colors[:, 0], differs_here, evidence["occluded"], strict=True):
        xy = tuple(map(int, pos))
        cv2.circle(depth_view, xy, 3, (23, 22, 22), -1, cv2.LINE_AA)
        cv2.circle(depth_view, xy, 2, tuple(map(int, color)), -1, cv2.LINE_AA)
        cv2.circle(occlusion_view, xy, 3, (23, 22, 22), -1, cv2.LINE_AA)
        cv2.circle(occlusion_view, xy, 2, (75, 145, 255) if hidden else (195, 209, 93), -1, cv2.LINE_AA)
        if differs:
            cv2.circle(difference_view, xy, 4, (24, 23, 23), -1, cv2.LINE_AA)
            cv2.circle(difference_view, xy, 3, (75, 145, 255), -1, cv2.LINE_AA)
    return {"rgb": raw, "depth": depth_view, "masks": id_view, "differences": difference_view, "occlusion": occlusion_view}


def review(manifest, home, output, frame, expected_digest):
    contents = manifest.read_bytes()
    digest = sha256(contents).hexdigest()
    if digest != expected_digest:
        raise ValueError("The AVM recording changed. Analyze this frame again.")
    source = open_source(manifest, contents)
    if not isinstance(source, ParkOccSource) or not 0 <= frame < source.count:
        raise ValueError("Choose a calibrated ParkOcc frame")
    catalog = json.loads((ROOT / "config/parkocc-camera-semantic25.json").read_bytes())
    source_catalog = json.loads((ROOT / "config/parkocc-scene25.json").read_bytes())
    metadata = json.loads(contents)["provenance"]
    sample = source.indices[frame]
    if (metadata["version"] != catalog["version"] or metadata["scene"] != catalog["scene"] or
            sample not in catalog["frame_indices"]):
        raise ValueError("No published camera masks for this frame")
    source_hashes = {entry["file"]: entry["sha256"] for entry in source_catalog["files"]}
    raw_paths, _ = source.groups[frame]
    for path, name in [(source.lidars[frame], f"lidar-{sample:04d}.bin"),
                       *((path, f"{cam}-{sample:04d}.jpg") for cam, path in raw_paths.items())]:
        if sha256(path.read_bytes()).hexdigest() != source_hashes.get(name):
            raise ValueError("The source files do not match the published ParkOcc frame")
    mask_paths = {cam: f"{cam}-semantic-{sample:04d}.bin" for cam in CAMERAS}
    cache = home / "avm-alignment/examples/parkocc-25/camera-masks"
    cache.mkdir(parents=True, exist_ok=True)
    with install_lock(cache / ".lock"):
        acquire_members(cache, catalog | {"files": [item for item in catalog["files"] if item["file"] in mask_paths.values()]})
    occupancy_catalog = json.loads((ROOT / "config/parkocc-occupancy25.json").read_bytes())
    occupancy = acquire_labels(home, occupancy_catalog, sample)
    voxels = LOWER + (occupancy[:, :3]+.5)*VOXEL
    voxels = voxels[outside_vehicle(voxels) & np.isin(occupancy[:, 3], OBSTACLES)]
    raw = lidar_returns(source.lidars[frame])
    source_indices = np.flatnonzero(np.isfinite(raw[:, :3]).all(axis=1) & outside_vehicle(raw[:, :3]))
    xyzi = raw[source_indices]
    xyz = xyzi[:, :3]
    inputs = []
    annotations = np.zeros((len(CAMERAS), len(xyz)), dtype=np.uint8)
    clear_annotations = annotations.copy()
    projected = np.zeros_like(annotations, dtype=bool)
    occluded = projected.copy()
    for index, camera_name in enumerate(CAMERAS):
        camera = source.calibration[camera_name]
        width, height = camera["size"]
        image = cv2.imdecode(np.frombuffer(raw_paths[camera_name].read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        mask = np.fromfile(cache / mask_paths[camera_name], dtype=np.uint8)
        if image is None or image.shape[:2] != (height, width) or mask.size != width*height or mask.max() >= len(PALETTE):
            raise ValueError(f"Incompatible image, mask or OCam dimensions for {camera_name}")
        mask = mask.reshape(height, width)
        evidence = project_camera(xyz, camera, mask)
        hidden = potentially_occluded(evidence, camera, voxels)
        evidence["occluded"] = hidden
        annotations[index, evidence["indices"]] = evidence["labels"]
        clear_annotations[index, evidence["indices"][~hidden]] = evidence["labels"][~hidden]
        projected[index, evidence["indices"]] = True
        occluded[index, evidence["indices"][hidden]] = True
        inputs.append((camera_name, image, mask, evidence))
    shared, disagreement = agreement(annotations)
    clear_shared, clear_disagreement = agreement(clear_annotations)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".parkocc-camera-", dir=output.parent) as directory:
        staging = Path(directory)
        filename = f"parkocc-25-{sample:04d}-points.npz"
        provenance = dict(dataset="ParkOcc", dataset_version=catalog["version"], scene=catalog["scene"],
                          recorded_frame=sample, timestamp_ns=source.times[frame], input_sha256=digest,
                          lidar_sha256=source_hashes[f"lidar-{sample:04d}.bin"], cameras=CAMERAS,
                          projection_cell_px=CELL_PIXELS, projection_range_limit_m=MAX_DEPTH_METERS,
                          occlusion_clearance_m=OCCLUSION_CLEARANCE_M,
                          camera_calibration={name: source.calibration[name] for name in CAMERAS},
                          occupancy_sha256=next(item["sha256"] for item in occupancy_catalog["files"]
                                                if item["file"] == f"occupancy-{sample:04d}.npy"),
                          camera_mask_sha256={item["file"]: item["sha256"] for item in catalog["files"]
                                              if item["file"] in mask_paths.values()})
        bundle = write_bundle(staging / filename, xyzi, source_indices, occupancy, annotations, projected, occluded, provenance)
        views = []
        for camera_name, image, mask, evidence in inputs:
            for panel, preview in render_panels(image, mask, evidence, disagreement).items():
                ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    raise OSError(f"Cannot save {camera_name} camera projection")
                (staging / f"{camera_name}-{panel}.jpg").write_bytes(encoded.tobytes())
            selected = evidence["indices"]
            labelled = evidence["labels"] > 0
            views.append(dict(name=camera_name, projected=len(selected), mask_returns=int(labelled.sum()),
                              shared=int((shared[selected] & labelled).sum()),
                              different=int((disagreement[selected] & labelled).sum()),
                              mask_ids=np.bincount(evidence["labels"], minlength=len(PALETTE)).tolist(),
                              potential_occlusions=int(evidence["occluded"].sum())))
        report = dict(type="ParkOccCameraProjection", schema_version=1, frame=frame, recorded_frame=sample,
                      source=str(manifest.resolve()), input_digest=digest, cameras=views, timestamp_ns=source.times[frame],
                      shared=int(shared.sum()), different=int(disagreement.sum()), depth_max_m=MAX_DEPTH_METERS,
                      cell_px=CELL_PIXELS, occlusion_clearance_m=OCCLUSION_CLEARANCE_M,
                      shared_after_filter=int(clear_shared.sum()), different_after_filter=int(clear_disagreement.sum()),
                      point_label_bundle=bundle)
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        staging.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(review(args.manifest, args.home, args.output, args.frame, args.digest))
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"ParkOcc camera projection: {error}\n")
