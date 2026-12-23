"""Camera road markings and traffic control candidates with support from this LiDAR scan."""
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass(frozen=True)
class ProjectedScan:
    pixels: np.ndarray
    xyz: np.ndarray
    size: tuple
    camera_origin: np.ndarray | None = None
    pixel_to_ego: np.ndarray | None = None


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
    ego_from_camera = ego @ np.linalg.inv(transform)
    directions = ego_from_camera[:3, :3] @ np.linalg.inv(camera["K"])
    return ProjectedScan(uv[inside], xyz, (w, h), ego_from_camera[:3, 3], directions)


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


def cone_floor(scan, center):
    near = np.max(np.abs(scan.xyz[:, :2]-center), axis=1) <= .85
    ground = scan.xyz[near, 2]
    ground = ground[np.abs(ground) <= 2.]
    if len(ground) < 6:
        return None
    floor = float(np.quantile(ground, .20))
    return floor if np.count_nonzero(np.abs(ground-floor) < .11) >= 4 else None


def cone_ground_range(hit, scan):
    """Intersect the camera ray through the cone base with locally observed LiDAR ground."""
    if scan.pixel_to_ego is None or scan.camera_origin is None:
        return None
    x, y, r, b = hit["bounds"]
    # Clipped feet provide no base pixel.
    if b >= scan.size[1]-1.:
        return None
    u, v = scan.pixels.T
    width, height, middle = r-x, b-y, .5*(x+r)
    ray = scan.pixel_to_ego @ [middle, b, 1.]
    if ray[2] >= -.025:
        return None
    inside = (abs(u-middle) <= .68*width) & (v >= b-max(2., .13*height)) & (v <= b+max(3., .18*height))
    ground = scan.xyz[inside]
    if len(ground) < 3:
        return None
    depth = np.linalg.norm(ground[:, :2], axis=1)
    order = np.argsort(depth)
    groups = np.split(order, np.flatnonzero(np.diff(depth[order]) > .35)+1)
    estimates = []
    for group in groups:
        if len(group) < 3:
            continue
        local = ground[group]
        center = np.median(local[:, :2], axis=0)
        floor = cone_floor(scan, center)
        if floor is None:
            continue
        on_floor = local[np.abs(local[:, 2]-floor) < .12]
        if len(on_floor) < 3:
            continue
        t = (floor-scan.camera_origin[2])/ray[2]
        if t <= 0.:
            continue
        base = scan.camera_origin + ray*t
        distance = float(np.linalg.norm(base[:2]))
        if 1.5 <= distance <= 45. and np.min(np.linalg.norm(on_floor[:, :2]-base[:2], axis=1)) <= .45:
            estimates.append(dict(ground=int(len(on_floor)), ego_xyz=base.tolist(), range_m=distance,
                                  position_source="ground"))
    return estimates[0] if len(estimates) == 1 else None


def cone_support(hit, scan):
    """Prefer cone returns, then use a localized camera ray and independently observed ground."""
    x, y, r, b = hit["bounds"]
    u, v = scan.pixels.T
    proportion = (v-y)/(b-y)
    taper = np.clip(.12 + .38*proportion, .12, .50)*(r-x)
    inside = (np.abs(u-.5*(x+r)) <= taper) & (proportion >= .08) & (proportion <= .99)
    returns = scan.xyz[inside]
    result = dict(hit, returns=len(returns))
    ranges = np.linalg.norm(returns[:, :2], axis=1)
    order = np.argsort(ranges)
    neighbors = np.split(order, np.flatnonzero(np.diff(ranges[order]) > .32)+1)
    candidates = []
    for part in neighbors:
        if len(part) < 2 or ranges[part[0]] < 1.5 or ranges[part[-1]] > 45.:
            continue
        local = returns[part]
        xy = np.median(local[:, :2], axis=0)
        floor = cone_floor(scan, xy)
        if floor is None:
            continue
        support = local[(local[:, 2] >= floor+.09) & (local[:, 2] <= floor+1.05)]
        if len(support) < 2 or np.ptp(support[:, 2]) < .035 or np.ptp(support[:, :2], axis=0).max() > .65:
            continue
        center = np.median(support[:, :2], axis=0)
        candidates.append((len(support), center, floor))
    # Competing compact clusters in a single image crop can be an occluder or a second cone.
    if len(candidates) == 1:
        count, center, floor = candidates[0]
        distance = float(np.linalg.norm(center))
        if 1.5 <= distance <= 45.:
            result.update(cluster=count, ego_xyz=[*center.tolist(), floor], range_m=distance, position_source="returns")
    elif not candidates and (ground := cone_ground_range(hit, scan)) is not None:
        result.update(ground)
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


def markings(lane, scan, surface, u, v):
    """Trace visible paint in the image. Keep only actual projected ground returns in the top view."""
    h, w = lane.shape
    labels, masks, stats, _ = cv2.connectedComponentsWithStats(lane, connectivity=8)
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


def _row_centers(xy):
    # Collapse dense near-field rings. Transverse strokes must not become a row of fit votes.
    centers = []
    for band in np.unique(xy[:, 0] // 2):
        row = xy[xy[:, 0] // 2 == band]
        row = row[np.argsort(row[:, 1])]
        for part in np.split(row, np.flatnonzero(np.diff(row[:, 1]) > .32) + 1):
            if np.ptp(part[:, 1]) <= .68:
                centers.append([band, *np.median(part, axis=0), len(part)])
    return np.asarray(centers)


def lane_traces(marks):
    """Trace one longitudinal marking per side. Offsets apply only at 10 m in front of the ego origin."""
    if not marks:
        return []
    points = np.array([p[2:] for m in marks for p in m["matches"]], dtype=float).reshape(-1, 2)
    return fit_markings(points)


def fit_markings(points):
    rows = _row_centers(points[(points[:, 0] >= 2.) & (points[:, 0] <= 26.) & (abs(points[:, 1]) <= 6.)])
    # Refuse pathological masks before computing the pairwise hypotheses.
    if not 4 <= len(rows) <= 72:
        return []
    band, x, y, count = rows.T
    # Deterministic two-point proposals instead of a random sample.
    a, b = np.nonzero(x[None, :] - x[:, None] >= 5.)
    slope = (y[b] - y[a]) / (x[b] - x[a])
    offset = y[a] - slope * (x[a] - 10.)
    use = (abs(slope) < .30) & (abs(offset) < 3.6) & (abs(offset) > .45)
    diff = abs(y[None, :] - offset[use, None] - slope[use, None] * (x[None, :] - 10.))
    best = {}
    seen = set()
    for error in diff:
        support = np.flatnonzero(error <= .24)
        if len(support) < 4:
            continue
        chosen = support[np.argsort(error[support])]
        indices = chosen[np.unique(band[chosen], return_index=True)[1]]
        if len(indices) < 4 or tuple(indices) in seen:
            continue
        seen.add(tuple(indices))
        xs, ys = x[indices], y[indices]
        votes = int(count[indices].sum())
        if xs[0] > 10. or xs[-1] < 10. or np.max(np.diff(xs)) > 7. or np.ptp(xs) < 5. or votes < 7:
            continue
        m, c = np.linalg.lstsq(np.column_stack([xs - 10., np.ones(len(xs))]), ys, rcond=None)[0]
        residual = np.abs(ys - (m * (xs - 10.) + c))
        if residual.max() > .25 or not .5 < abs(c) < 3.5 or abs(m) > .30 or np.any(ys * c <= 0.):
            continue
        side = "left" if c > 0 else "right"
        cost = (-len(xs), round(abs(c), 1), residual.mean())
        if side in best and cost >= best[side][0]:
            continue
        trace = np.column_stack([xs, ys])
        best[side] = cost, dict(side=side, samples=trace.round(3).tolist(), offset_m=round(float(c), 3),
                                slope=float(m), returns=votes, max_error_m=float(residual.max()))
    return [best[side][1] for side in ("left", "right") if side in best]


def ground_evidence(hit, scan, road, surface):
    """Separate pavement markings from upright signs using the full calibrated image box."""
    if hit["kind"] != "sign" or hit.get("reading"):
        return None
    x, y, r, b = hit["bounds"]
    if x >= r or y >= b:
        return None
    u, v = scan.pixels.T
    inside = (u >= x) & (u < r) & (v >= y) & (v < b)
    on_road = inside & surface
    count, total = int(on_road.sum()), int(inside.sum())
    if count < max(8, .55 * total) or np.max(np.abs(scan.xyz[inside, 2])) > .30:
        return None
    # A single ring near a signpost can be on the road even when the sign is real.
    spread = float(np.ptp(scan.xyz[on_road, 0]))
    coverage = float(np.ptp(v[on_road]) / (b-y))
    if spread < .45 or coverage < .30:
        return None
    h, w = road.shape
    scale = np.array([w, h]) / scan.size
    left, top = np.floor([x, y] * scale).astype(int).clip(0)
    right, bottom = np.ceil([r, b] * scale).astype(int)
    region = road[top:bottom, left:right]
    if not region.size or region.mean() < .5:
        return None
    return dict(bounds=hit["bounds"], score=hit["score"], ground=count, returns=total,
                spread_m=spread, coverage=coverage, road_share=float(region.mean()))


def fuse(scan, hits, masks):
    marks, objects, cones, excluded = [], [], [], []
    if masks is not None:
        road, lane = masks
        h, w = lane.shape
        drivable = (road > 0) | (lane > 0)
        u, v = np.minimum((scan.pixels * [w, h] / scan.size).astype(int), [w-1, h-1]).T
        surface = road_surface(scan.xyz, drivable[v, u])
        marks = markings(lane, scan, surface, u, v)
    for hit in hits:
        if hit["kind"] == "cone":
            cones.append(cone_support(hit, scan))
            continue
        evidence = ground_evidence(hit, scan, drivable, surface) if masks is not None else None
        if evidence is None:
            objects.append(region_support(hit, scan))
        else:
            excluded.append(evidence)
    return dict(objects=objects, cones=cones, ground_signs=excluded, markings=marks, traces=lane_traces(marks))
