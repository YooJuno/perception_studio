"""Build a portable point-level label bundle in the original LiDAR coordinates."""

import json

import numpy as np

if __package__:
    from .parkocc_occupancy import CLASSES, GRID, LOWER, VOXEL
else:
    from parkocc_occupancy import CLASSES, GRID, LOWER, VOXEL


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
