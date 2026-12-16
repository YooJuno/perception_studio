"""Fill static labels only where both pose-aligned neighbours agree."""

from itertools import product

import numpy as np

if __package__:
    from .occtrack360_sequence import GRID, ORIGIN, TRACKED_CLASSES, VOXEL_M
    from .occtrack360_static_map import STATIC_CLASSES
else:
    from occtrack360_sequence import GRID, ORIGIN, TRACKED_CLASSES, VOXEL_M
    from occtrack360_static_map import STATIC_CLASSES


MAX_NEIGHBOUR_GAP_S = 1.2


def point_labels(points, voxels):
    semantic = np.zeros(len(points),dtype=np.uint16)
    instance = np.zeros(len(points),dtype=np.uint32)
    flags = np.zeros(len(points),dtype=np.uint8)
    mapped = np.zeros(len(points),dtype=bool)
    xyz = (points[:,:3].astype(float)-ORIGIN)/VOXEL_M
    inside = np.flatnonzero(((xyz >= 0) & (xyz < GRID)).all(axis=1))
    cell = np.floor(xyz[inside]).astype(np.int32)
    flat = np.ravel_multi_index(cell.T,GRID)
    labelled = np.ravel_multi_index((voxels["x"],voxels["y"],voxels["z"]),GRID)
    if (np.diff(labelled) <= 0).any():
        raise ValueError("Prepare the OccTrack360 sequence again to restore the label index")
    lookup = np.searchsorted(labelled,flat)
    candidates = lookup < len(labelled)
    known = labelled[lookup[candidates]] == flat[candidates]
    positions = inside[candidates][known]
    data = voxels[lookup[candidates][known]]
    semantic[positions] = data["class_id"]
    instance[positions] = data["track_id"]
    flags[positions] = data["flags"]
    mapped[positions] = True
    return semantic,instance,flags,mapped


def eligible_points(points, voxels, direct_mask):
    indices = np.flatnonzero(~direct_mask)
    cells = (points[indices,:3].astype(float)-ORIGIN)/VOXEL_M
    inside = ((cells >= 0) & (cells < GRID)).all(axis=1)
    indices, cells = indices[inside], np.floor(cells[inside]).astype(np.int32)
    actors = voxels[np.isin(voxels["class_id"],sorted(TRACKED_CLASSES))]
    if not len(actors):
        return indices
    actor_cells = np.column_stack([actors["x"],actors["y"],actors["z"]]).astype(np.int32)
    exclusion = np.zeros(GRID,dtype=bool)
    for offset in product((-1,0,1),repeat=3):
        margin = actor_cells+offset
        valid = ((margin >= 0) & (margin < GRID)).all(axis=1)
        exclusion[tuple(margin[valid].T)] = True
    return indices[~exclusion[tuple(cells.T)]]


def align_points(points, current, neighbour):
    # Work near the sensor instead of adding and subtracting large world coordinates.
    relative_rotation = neighbour[:3,:3].T @ current[:3,:3]
    relative_translation = neighbour[:3,:3].T @ (current[:3,3]-neighbour[:3,3])
    return points @ relative_rotation.T + relative_translation


def confirmed_static_labels(points, voxels, direct_mask, pose, neighbours):
    indices = eligible_points(points,voxels,direct_mask)
    if not len(indices):
        return indices, np.empty(0,dtype=np.uint16)
    before, after = [
        point_labels(align_points(points[indices,:3],pose,neighbour_pose),labels)[0]
        for neighbour_pose, labels in neighbours
    ]
    confirmed = (before == after) & np.isin(before,STATIC_CLASSES)
    return indices[confirmed],before[confirmed]
