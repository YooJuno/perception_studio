"""Camera road markings and traffic control candidates with support from this LiDAR scan."""
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass(frozen=True)
class ProjectedScan:
    pixels: np.ndarray
    xyz: np.ndarray
    size: tuple


def project(points, frame, camera):
    """T_camera_source uses the two different sensor times. XY for the map stays at the LiDAR time."""
    transform = camera["T_camera_source"]
    ego = frame["ego_from_lidar"]
    w, h = camera["image_size"]
    optical = points[:, :3] @ transform[:3, :3].T + transform[:3, 3]
    indexes = np.flatnonzero(optical[:, 2] > .5)
    q = optical[indexes] @ camera["K"].T
    uv = q[:, :2] / q[:, 2:]
    inside = (uv >= 0.).all(axis=1) & (uv < (w, h)).all(axis=1)
    xyz = points[indexes[inside], :3] @ ego[:3, :3].T + ego[:3, 3]
    return ProjectedScan(uv[inside], xyz, (w, h))


def region_support(hit, scan):
    """Depth of one compact cluster in the box, never a fabricated range at the optical center."""
    x, y, r, b = hit["bounds"]
    u, v = scan.pixels.T
    dx, dy = (r-x)*.10, (b-y)*.08
    inside = (u >= x+dx) & (u < r-dx) & (v >= y+dy) & (v < b-dy)
    points = scan.xyz[inside]
    result = dict(hit, returns=len(points))
    if len(points) < 3:
        return result
    ranges = np.linalg.norm(points[:, :2], axis=1)
    middle = float(np.median(ranges))
    near = np.abs(ranges - middle) <= min(.7, .25 + .01*middle)
    if near.sum() < max(3, .70 * len(points)):
        return result
    support = points[near]
    center = np.median(support, axis=0)
    low = 1.2 if hit["kind"] == "signal" else .45
    if not low <= center[2] <= 10. or not 2. <= middle <= 80.:
        return result
    # A single grazing ring across a background wall is insufficient to locate an elevated target.
    extent = np.ptp(support, axis=0)
    if extent[2] < .06 or np.linalg.norm(extent) > 3.:
        return result
    result.update(cluster=int(near.sum()), ego_xyz=center.tolist(), range_m=float(np.linalg.norm(center[:2])))
    return result


def road_surface(xyz, road):
    """Estimate a local road height for each two-metre band. Abstain where the road is not observed."""
    x, y, z = xyz.T
    possible = road & (x >= 2.) & (x < 45.) & (abs(y) < 9.) & (abs(z) < 2.)
    surface = np.zeros(len(x), dtype=bool)
    for start in range(2, 44, 2):
        area = possible & (x >= start) & (x < start + 2.)
        values = z[area]
        if len(values) < 6:
            continue
        # A lower quantile suppresses curbs and the lower portions of nearby vehicle masks.
        height = np.percentile(values, 35.)
        close = area & (abs(z-height) < .18)
        if np.count_nonzero(close) >= max(5, .45 * len(values)):
            surface |= close
    return surface


def markings(road, lane, scan):
    """Trace visible paint in the image. Keep only actual projected ground returns in the top view."""
    h, w = lane.shape
    u, v = np.minimum((scan.pixels * [w, h] / scan.size).astype(int), [w-1, h-1]).T
    labels, masks, stats, _ = cv2.connectedComponentsWithStats(lane, connectivity=8)
    surface = road_surface(scan.xyz, (road[v, u] > 0) | (lane[v, u] > 0))
    result = []
    scale = np.array(scan.size) / [w, h]
    for index in sorted(range(1, labels), key=lambda k: -stats[k, cv2.CC_STAT_AREA]):
        x, y, width, height, area = map(int, stats[index])
        if area < 18 or height < 5 or y + height < .4 * h or width > 6 * height:
            continue
        binary = (masks[y:y+height, x:x+width] == index).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = cv2.approxPolyDP(max(contours, key=cv2.contourArea), .95, True).reshape(-1, 2)
        if not 3 <= len(contour) <= 512:
            continue
        poly = (contour + (x, y) + .5) * scale
        pixels = surface & (masks[v, u] == index)
        xy = scan.xyz[pixels, :2]
        pts = np.column_stack((scan.pixels[pixels], xy))
        result.append(dict(outline=poly.round(2).tolist(), returns=len(pts),
                           matches=pts[::max(1, (len(pts)+255)//256)].round(3).tolist()))
        if len(result) == 32:
            break
    return result


def fuse(scan, hits, masks):
    return dict(objects=[region_support(hit, scan) for hit in hits],
                markings=markings(*masks, scan) if masks is not None else [])
