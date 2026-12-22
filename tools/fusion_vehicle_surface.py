"""Measure range along the LiDAR line of sight to a camera-confirmed vehicle."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np


MAX_CAMERA_AGE_NS = 75_000_000
MAX_SPEED_MPS = 6.


def provenance():
    folder = Path(__file__).parent
    sources = (__file__, folder / "fusion_moving_surface.py", folder / "fusion_tracker.py", folder / "fusion_visibility.py")
    return {"vehicle_surface_sha256": sha256(b"\0".join(Path(source).read_bytes() for source in sources)).hexdigest()}


@dataclass(frozen=True)
class SurfaceView:
    stamp: int
    projection: np.ndarray
    hit: dict

    @classmethod
    def from_match(cls, stamp, projection, hit, image_size):
        if image_size is None or hit["score"] < .74 or hit["iou"] < .52:
            return None
        bounds = np.asarray(hit["bounds"])
        if np.all(bounds[:2] >= 2.) and np.all(bounds[2:] <= np.asarray(image_size) - 2.):
            return cls(stamp, projection, hit)
        return None


@dataclass(frozen=True)
class SurfaceRange:
    axis: np.ndarray
    residual: float
    sigma: float
    returns: int
    span: float
    point_age_ms: float | None = None


def inside_detection(points, view):
    uvw = points @ view.projection[:, :3].T + view.projection[:, 3]
    in_front = uvw[:, 2] > .1
    pixels = np.divide(uvw[:, :2], uvw[:, 2, None], out=np.zeros_like(uvw[:, :2]), where=in_front[:, None])
    top_left, bottom_right = np.asarray(view.hit["bounds"]).reshape(2, 2)
    margin = .05 * (bottom_right - top_left)
    return in_front & np.all((pixels >= top_left + margin) & (pixels <= bottom_right - margin), axis=1)


def measure(sweep, box, view):
    radial = np.subtract(box["center"][:2], sweep.origin[:2])
    distance = np.linalg.norm(radial)
    if not 2. <= distance <= 35.:
        return None
    axis = radial / distance
    ranges, directions = sweep.box_rays(box, np.asarray(box["size"]) * .5)
    intersect, entry, exit_ = sweep.depth_window(box, directions)
    if len(entry) < 5:
        return None
    ranges = ranges[intersect]
    points = (ranges[:, None] * directions[intersect]) @ sweep.rotation.T + sweep.origin
    inside = inside_detection(points, view)
    residuals = ranges - entry
    supported = inside & (residuals >= -.40) & (residuals <= .62) & (ranges <= exit_ + .15)
    count = int(np.count_nonzero(supported))
    foreground = np.count_nonzero(inside & (residuals < -.50))
    through = np.count_nonzero(inside & (ranges > exit_ + .20))
    if count < 5 or foreground > count // 2 or through > count // 2:
        return None
    span = float(np.ptp(points[supported, :2] @ np.array([-axis[1], axis[0]])))
    residual = float(np.median(residuals[supported]))
    mad = float(np.median(np.abs(residuals[supported] - residual)))
    if span < .65 or mad > .24:
        return None
    return SurfaceRange(axis, residual, max(.30, 1.4826 * mad), count, span)
