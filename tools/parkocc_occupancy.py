"""Review published parking occupancy labels against one original LiDAR sweep."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules/vision/python"))
from studio_surround import local_file

if __package__:
    from .nuscenes_download import install_lock
    from .parking_parkocc import ROOT, REPOSITORY, acquire_members, floor_from_lidar, lidar_points
else:
    from nuscenes_download import install_lock
    from parking_parkocc import ROOT, REPOSITORY, acquire_members, floor_from_lidar, lidar_points

CLASSES = {1: "Car", 2: "Wall", 3: "Road", 4: "Parking", 5: "Person"}
OBSTACLES = (1, 2, 5)
GRID = (200, 200, 32)
LOWER = np.array([-10., -10., -2.6])
VOXEL = .10
COLORS = {1: (78, 175, 245), 2: (215, 153, 123), 3: (104, 115, 128),
          4: (118, 186, 132), 5: (161, 245, 247)}
BACKGROUND = (23, 19, 18)
NEAR_METERS = .20


def read_labels(path):
    arr = np.load(path, allow_pickle=False)
    if (arr.ndim != 2 or arr.shape[1] != 4 or not 0 < len(arr) <= np.prod(GRID) or
            not np.issubdtype(arr.dtype, np.number) or not np.isrealobj(arr) or
            not np.isfinite(arr).all() or not (arr == np.floor(arr)).all() or
            (arr < 0).any() or (arr[:, :3] >= GRID).any() or (arr[:, 3] > len(CLASSES)).any()):
        raise ValueError("Invalid ParkOcc occupancy voxels")
    return arr.astype(np.int32)


def compare(labels, xyz, plane, heights):
    # View forward is up and vehicle right is to the right. ParkOcc uses +x left and +y rear.
    lx, ly, lz = (LOWER + (labels[:, :3]+.5)*VOXEL).T
    relative = lz - (lx*plane[0]+ly*plane[1]+plane[2])
    rows, cols, classes = labels[:, 1], GRID[0]-1-labels[:, 0], labels[:, 3]
    outside = (abs(lx) > 1.1) | (ly < -2.7) | (ly > 2.3)
    band = (relative >= heights[0]) & (relative <= heights[1]) & outside
    by_class = np.zeros((len(CLASSES)+1, GRID[1], GRID[0]), dtype=bool)
    by_class[classes[band], rows[band], cols[band]] = True
    # Draw ground class beneath the highest obstacle in an annotated column.
    layer = np.zeros(GRID[:2], dtype=np.int32)
    bottom = np.isin(classes, (3, 4)) & outside
    np.maximum.at(layer, (rows[bottom], cols[bottom]), classes[bottom])
    upper = np.isin(classes, OBSTACLES) & band
    np.maximum.at(layer, (rows[upper], cols[upper]), (labels[upper, 2]+1)*8+classes[upper])
    layer %= 8

    x, y, z = xyz.T
    relative = z - (x*plane[0]+y*plane[1]+plane[2])
    xy_valid = ((xyz[:, :2] >= LOWER[:2]) & (xyz[:, :2] < LOWER[:2]+np.array(GRID[:2])*VOXEL)).all(axis=1)
    obstacle = (xy_valid & (z >= LOWER[2]) & (z < LOWER[2] + GRID[2]*VOXEL) &
                ((abs(x) > 1.1) | (y < -2.7) | (y > 2.3)) &
                (relative >= heights[0]) & (relative <= heights[1]))
    col, row = np.floor((xyz[obstacle, :2].astype(np.float64)-LOWER[:2])/VOXEL).astype(int).T
    lidar = np.zeros(GRID[:2], dtype=bool)
    lidar[row, GRID[0]-1-col] = True
    near = lidar.copy()
    if lidar.any():
        near = VOXEL*cv2.distanceTransform((~lidar).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= NEAR_METERS+1e-6
    annotated = by_class[list(OBSTACLES)].any(axis=0)
    scores = []
    for class_id in OBSTACLES:
        mask = by_class[class_id]
        scores.append(dict(name=CLASSES[class_id], annotated=int(mask.sum()),
                           same_cell=int((mask & lidar).sum()), near=int((mask & near).sum())))
    totals = dict(annotated=int(annotated.sum()), same_cell=int((annotated & lidar).sum()),
                  near=int((annotated & near).sum()), return_cells=int(lidar.sum()),
                  returns_outside_annotation=int((lidar & ~annotated).sum()))
    semantic = np.full((*GRID[:2], 3), BACKGROUND, dtype=np.uint8)
    coverage = semantic.copy()
    for class_id, color in COLORS.items():
        semantic[layer == class_id] = color
    coverage[layer == 3] = (43, 46, 53)
    coverage[layer == 4] = (47, 63, 58)
    coverage[lidar & ~annotated] = (123, 123, 123)
    coverage[annotated & ~near] = (139, 155, 244)
    coverage[annotated & near] = (197, 200, 83)
    return semantic, coverage, totals, scores


def review(manifest, home, output, frame, expected_digest, heights):
    if not np.isfinite(heights).all() or not 0 <= heights[0] <= heights[1] <= 4:
        raise ValueError("Choose a valid height band above the LiDAR floor")
    content = manifest.read_bytes()
    data = json.loads(content)
    digest = sha256(content).hexdigest()
    if digest != expected_digest or data["kind"] != "parkocc_avm":
        raise ValueError("Run camera alignment again to use the current ParkOcc recording")
    if not 0 <= frame < len(data["frames"]):
        raise ValueError("Choose a frame in this recording")
    row = data["frames"][frame]
    sample = row["index"]
    lidar = local_file(manifest.parent, row["lidar"])
    catalog = json.loads((ROOT / "config/parkocc-occupancy25.json").read_bytes())
    raw = json.loads((ROOT / "config/parkocc-scene25.json").read_bytes())
    lidar_hash = next((item["sha256"] for item in raw["files"] if item["file"] == f"lidar-{sample:04d}.bin"), None)
    if (data["provenance"]["version"] != catalog["version"] or data["provenance"]["scene"] != catalog["scene"] or
            sample not in catalog["frame_indices"] or sha256(lidar.read_bytes()).hexdigest() != lidar_hash):
        raise ValueError("This LiDAR sweep does not match the published ParkOcc sample")
    name = f"occupancy-{sample:04d}.npy"
    folder = home / "avm-alignment/examples/parkocc-25/occupancy"
    folder.mkdir(parents=True, exist_ok=True)
    with install_lock(folder / ".lock"):
        acquire_members(folder, catalog | {"files": [item for item in catalog["files"] if item["file"] == name]})
        labels = read_labels(folder / name)
    xyz = lidar_points(lidar)
    plane, method = floor_from_lidar(xyz)
    semantic, coverage, totals, scores = compare(labels, xyz, plane, heights)
    report = dict(type="ParkOccOccupancy", schema_version=1, frame=frame, recorded_frame=sample,
                  source=str(manifest.resolve()), input_digest=digest, dataset_version=catalog["version"],
                  dataset_source=REPOSITORY, annotated_voxels=len(labels), totals=totals, classes=scores,
                  cell_m=VOXEL, near_m=NEAR_METERS, obstacle_height_m=heights, floor_source=method,
                  floor_plane=plane.tolist(), timestamp_ns=row["time_ns"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".parkocc-labels-", dir=output.parent) as directory:
        staging = Path(directory)
        for panel, image in (("labels", semantic), ("returns", coverage)):
            if not cv2.imwrite(str(staging / f"{panel}.png"), image):
                raise OSError(f"Could not write {panel} image")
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
    parser.add_argument("--heights", nargs=2, type=float, default=(.20, 1.65))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(review(args.manifest, args.home, args.output, args.frame, args.digest, args.heights))
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"ParkOcc occupancy: {error}\n")
