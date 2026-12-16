"""Build a portable point-level label bundle in the original LiDAR coordinates."""

import json

import numpy as np

if __package__:
    from .parkocc_occupancy import CLASSES, GRID, LOWER, VOXEL, outside_vehicle
else:
    from parkocc_occupancy import CLASSES, GRID, LOWER, VOXEL, outside_vehicle


UNKNOWN = 255


def labels_at_returns(points, labels):
    grid = np.full(GRID, UNKNOWN, dtype=np.uint8)
    annotated = labels[labels[:, 3] > 0]
    grid[tuple(annotated[:, :3].T)] = annotated[:, 3]
    result = np.full(len(points), UNKNOWN, dtype=np.uint8)
    offsets = points.astype(np.float64)-LOWER
    inside = ((offsets >= 0) & (offsets < np.asarray(GRID)*VOXEL)).all(axis=1)
    indices = np.floor(offsets[inside]/VOXEL).astype(np.int32)
    result[inside] = grid[tuple(np.minimum(indices, np.asarray(GRID)-1).T)]
    return result


def write_bundle(path, xyzi, source_indices, labels, masks, projected, hidden, provenance):
    classes = labels_at_returns(xyzi[:, :3], labels)
    metadata = dict(provenance, schema_version=1, coordinate_frame="ParkOcc LiDAR (+x left, +y rear, +z up)",
                    units="meters", occupancy_voxel_m=VOXEL, occupancy_classes=CLASSES,
                    unlabeled_occupancy_id=UNKNOWN, unmapped_camera_mask_id=0)
    encoded = json.dumps(metadata, sort_keys=True, allow_nan=False).encode("utf-8")
    np.savez_compressed(path, points_xyzi=xyzi, source_index=source_indices.astype(np.int32),
                        occupancy_id=classes, camera_mask_id=masks.T, camera_projected=projected.T,
                        camera_potential_occlusion=hidden.T, metadata_utf8=np.frombuffer(encoded, dtype=np.uint8))
    return dict(file=path.name, points=len(xyzi), occupancy_labelled=int((classes != UNKNOWN).sum()),
                camera_labelled=int((masks != 0).any(axis=0).sum()))


def write_label_previews(folder, xyz, labels):
    centers = LOWER + (labels[:, :3]+.5)*VOXEL
    shown = (labels[:, 3] > 0) & outside_vehicle(centers)
    within_grid = ((xyz >= LOWER) & (xyz < LOWER+np.asarray(GRID)*VOXEL)).all(axis=1)
    displayed = xyz[within_grid]
    for filename, cloud, classes in (("labelled-returns.npy", displayed, labels_at_returns(displayed, labels)),
                                     ("occupancy-voxels.npy", centers[shown], labels[shown, 3])):
        # The display uses the Viewer convention (+x forward, +y left, +z up).
        points = np.c_[-cloud[:, 1], cloud[:, 0], cloud[:, 2], classes].astype("<f4")
        np.save(folder / filename, points, allow_pickle=False)
