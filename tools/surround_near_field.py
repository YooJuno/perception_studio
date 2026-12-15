"""Near-field height and road evidence in the LiDAR keyframe's ego coordinates."""

import numpy as np

LIMIT = 17.0
FRONT = 3.6
REAR = 1.1
HALF_WIDTH = 1.1
DISTANCE = 8.0
MIN_HEIGHT = 0.22
MAX_HEIGHT = 2.3

# nuScenes lidarseg excludes flat surfaces, noise and the recording vehicle.
STRUCTURES = np.r_[1:24, 28:31]


def ego_points(points, frame):
    pose = np.linalg.solve(frame["world_from_ego"], frame["world_from_lidar"])
    return points @ pose[:3, :3].T + pose[:3, 3]


def ground_plane(xyz, road):
    """Fit a local plane to spatially distributed road observations."""
    usable = road & (abs(xyz[:, 0]) < 12) & (abs(xyz[:, 1]) < 9) & (abs(xyz[:, 2]) < 1.4)
    pts = xyz[usable]
    if len(pts) < 96:
        return None
    # Use one average per metre cell so dense near rows do not dominate the fit.
    _, cells = np.unique(np.floor(pts[:, :2]).astype(int), return_inverse=True, axis=0)
    total = np.bincount(cells)
    xyz_cells = np.column_stack([np.bincount(cells, weights=x) / total for x in pts.T])
    pts = xyz_cells
    for _ in range(4):
        if len(pts) < 20 or np.ptp(pts[:, 0]) < 4 or np.ptp(pts[:, 1]) < 2:
            return None
        A = np.c_[pts[:, :2], np.ones(len(pts))]
        p, _, rank, s = np.linalg.lstsq(A, pts[:, 2], rcond=None)
        if rank != 3 or s[-1] < 1.0 or np.linalg.norm(p[:2]) > 0.36:
            return None
        residual = pts[:, 2] - A @ p
        keep = abs(residual - np.median(residual)) <= 0.13
        if keep.all():
            break
        pts = pts[keep]
    if len(pts) < max(20, len(xyz_cells) * .45):
        return None
    A = np.c_[pts[:, :2], np.ones(len(pts))]
    p, _, rank, s = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    if rank != 3 or s[-1] < 1.0 or np.linalg.norm(p[:2]) > 0.36 or abs(p[2]) > 1.0:
        return None
    return p


def heights(xyz, plane):
    if plane is None:
        return xyz[:, 2]
    return xyz[:, 2] - (xyz[:, :2] @ plane[:2] + plane[2])


def nearby(xyz):
    return (abs(xyz[:, 0]) <= LIMIT) & (abs(xyz[:, 1]) <= LIMIT) & (abs(xyz[:, 2]) < 4.5)


def observed_band(height):
    return (height >= MIN_HEIGHT) & (height <= MAX_HEIGHT)


def evaluate_near_field(xyz, road, truth):
    use = nearby(xyz) & (abs(xyz[:, 1]) <= HALF_WIDTH) & (truth != 0) & (truth != 31)
    front = use & (xyz[:, 0] >= FRONT) & (xyz[:, 0] < FRONT + DISTANCE)
    rear = use & (xyz[:, 0] <= -REAR) & (xyz[:, 0] > -REAR - DISTANCE)
    estimated = ground_plane(xyz, road)
    reference = ground_plane(xyz, truth == 24)
    known_obstacles = np.isin(truth, STRUCTURES)
    fits = dict(predicted=estimated is not None, reference=reference is not None)
    result = dict(
        fits=fits,
        road_plane=None if estimated is None else estimated.tolist(),
        reference_plane=None if reference is None else reference.tolist(),
        front=None,
        rear=None,
    )
    if reference is None:
        return result
    target_band = observed_band(heights(xyz, reference))
    target = known_obstacles & target_band
    fixed = observed_band(xyz[:, 2])
    fitted = observed_band(heights(xyz, estimated))
    for direction, mask in (("front", front), ("rear", rear)):
        truth_mask = target[mask]
        result[direction] = dict()
        for name, proposal in (("ego", fixed), ("ground", fitted)):
            predicted = proposal[mask]
            result[direction][name] = [
                int((truth_mask & predicted).sum()),
                int((~truth_mask & predicted).sum()),
                int((truth_mask & ~predicted).sum()),
                int((~truth_mask & ~predicted).sum()),
            ]
    return result


def preview(xyz, road, truth):
    plane = ground_plane(xyz, road)
    reference = None if truth is None else ground_plane(xyz, truth == 24)
    use = nearby(xyz)
    labels = np.full(len(xyz), -1) if truth is None else truth
    return dict(
        plane=None if plane is None else plane.tolist(),
        reference_plane=None if reference is None else reference.tolist(),
        points=np.c_[xyz[use].round(4), road[use], labels[use]].tolist(),
    )
