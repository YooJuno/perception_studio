"""Frame-local road inference. Takes only the current calibrated sensor pair."""
import cv2
import numpy as np

if __package__:
    from .driving_road_geometry import project, fuse, road_surface
    from .driving_road_models import RoadNetworks
    from .driving_road_markings import lane_curves, crossing_bars, painted_segments
else:
    from driving_road_geometry import project, fuse, road_surface
    from driving_road_models import RoadNetworks
    from driving_road_markings import lane_curves, crossing_bars, painted_segments


def forward_camera(frame, cameras):
    """Choose the most forward optical axis, without channel names or dataset rules."""
    best, score = None, .85
    for camera in cameras:
        stamp = camera["timestamp_ns"]
        if max(stamp, camera.get("source_timestamp_ns", stamp)) > frame["timestamp_ns"]:
            continue
        axis = frame["ego_from_lidar"][:3, :3] @ camera["T_camera_source"][2, :3]
        if axis[0] > score:
            best, score = camera, axis[0]
    return best


def ground_grid(scan, masks):
    """LiDAR ground returns and local height estimates for the camera projection."""
    road, lane = masks
    height, width = road.shape
    scale = np.array([width, height]) / scan.size
    pixels = np.minimum((scan.pixels * scale).astype(int), [width - 1, height - 1])
    mask = (road > 0) | (lane > 0)
    support = road_surface(scan.xyz, mask[pixels[:, 1], pixels[:, 0]])
    # Only interpolate inside a small neighbourhood of actual ground returns.
    # Reproject every candidate cell so that vehicle silhouettes remain holes.
    x, y, z = scan.xyz[support].T
    rows = np.floor((x - 2.) * 4).astype(int)
    cols = np.floor((y + 9.) * 10).astype(int).clip(0, 179)
    samples = np.zeros((168, 180, 2), np.float32)
    np.add.at(samples[:, :, 0], (rows, cols), z)
    np.add.at(samples[:, :, 1], (rows, cols), 1.)
    sums = cv2.boxFilter(samples, -1, (13, 11), normalize=False, borderType=cv2.BORDER_CONSTANT)
    # Bridge ring spacing only between measured patches of similar elevation
    # in the same lateral column. Never extend beyond the available support.
    supported = sums[:, :, 1] >= 3
    levels = sums[:, :, 0] / np.maximum(1., sums[:, :, 1])
    row = np.arange(len(levels))[:, None]
    before = np.maximum.accumulate(np.where(supported, row, -100), axis=0)
    after = np.minimum.accumulate(np.where(supported, row, 300)[::-1], axis=0)[::-1]
    i, j = np.where(~supported & (after - before <= 12))
    a, b = before[i, j], after[i, j]
    dz = levels[b, j] - levels[a, j]
    levels[i, j] = levels[a, j] + dz * (i - a) / (b - a)
    supported[i, j] = np.abs(dz) < .30
    return scan.xyz[support], np.where(supported, levels, np.nan)


def road_strips(scan, masks, levels=None):
    """Sample the image mask on locally supported ground. Output [x, right, left] in metres."""
    if levels is None:
        _, levels = ground_grid(scan, masks)
    road, lane = masks
    height, width = road.shape
    scale = np.array([width, height]) / scan.size
    mask = (road > 0) | (lane > 0)
    i, j = np.where(np.isfinite(levels))
    centres = np.column_stack((2.125 + i * .25, -8.95 + j * .1, levels[i, j]))
    q = (centres - scan.camera_origin) @ np.linalg.inv(scan.pixel_to_ego).T
    valid = q[:, 2] > .5
    uv = q[valid, :2] / q[valid, 2:] * scale
    inside = (uv >= 0.).all(axis=1) & (uv < (width, height)).all(axis=1)
    u, v = uv[inside].astype(int).T
    cells = np.zeros(levels.shape, np.uint8)
    cells[i[valid][inside], j[valid][inside]] = mask[v, u] + (lane[v, u] > 0).astype(np.uint8)

    def spans(binary):
        edges = np.diff(np.pad(binary.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        row, begin = np.where(edges > 0)
        _, end = np.where(edges < 0)
        return np.column_stack((2. + row * .25, -9. + begin * .1, -9. + end * .1)).round(2).tolist()

    return spans(cells > 0), spans(cells == 2)


class LiveRoad:
    def __init__(self, folder, *, korean=False):
        self.model = RoadNetworks(folder, threads=1, cones=True, korean=korean, download=True)

    def infer(self, frame, camera, bgr, points):
        if list(bgr.shape[1::-1]) != camera["image_size"]:
            raise ValueError("Road camera calibration mismatch")
        hits, masks = self.model.infer(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), lanes=True)
        scan = project(points, frame, camera)
        result = fuse(scan, hits, masks)
        ground, levels = ground_grid(scan, masks)
        surface, paint = road_strips(scan, masks, levels)
        bars = crossing_bars(bgr, scan, ground, surface)
        curves = painted_segments(lane_curves(paint, bars), scan, levels, bgr)
        return dict(result, type="RoadFrame", schema_version=1, scene=frame["scene"],
                    frame=frame["frame"], index=frame["index"], timestamp_ns=frame["timestamp_ns"],
                    camera=camera["camera_id"], camera_timestamp_ns=camera["timestamp_ns"],
                    image_size=camera["image_size"], point_count=len(points), lanes=True,
                    cached=False, available=True, surface=surface, paint_strips=paint,
                    lane_curves=curves, crossing_bars=bars)
