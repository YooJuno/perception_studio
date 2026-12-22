"""Causal vehicle re-identification using measured geometry and recorded camera crops."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .camera_confirmation import overlap
    from .camera_cuboid_projection import image_box
    from .perception_data import rotation_xyzw
    from . import surround_relink
else:
    from camera_confirmation import overlap
    from camera_cuboid_projection import image_box
    from perception_data import rotation_xyzw
    import surround_relink


MIN_SCORE = .50
MIN_GAP_NS = 1_100_000_000
MEMORY_NS = 4_800_000_000
MIN_SIMILARITY = .85
MIN_MARGIN = .07


def provenance():
    sources = (Path(__file__), Path(surround_relink.__file__))
    return {"vehicle_link_sha256": sha256(b"\0".join(path.read_bytes() for path in sources)).hexdigest()}


@dataclass(frozen=True)
class Crop:
    image: Path
    bounds: tuple[float, float, float, float]
    size: tuple[int, int]
    bearing: tuple[float, float] | None = None
    returns: int = 0


def sight_direction(box, camera):
    transform = camera.get("T_camera_source")
    if transform is None:
        return None
    transform = np.asarray(transform)
    sensor = -transform[:3, :3].T @ transform[:3, 3]
    ray = ((sensor - box["center"]) @ rotation_xyzw(box["orientation_xyzw"]))[:2]
    distance = np.linalg.norm(ray)
    if distance > .5:
        return tuple(ray / distance), distance
    return None


def eligible(box):
    return (box["class_name"] == "car" and box["confidence"] >= MIN_SCORE and
            not box.get("camera_recovered") and not box.get("frustum") and "sparse_probability" not in box)


def vehicle_crops(boxes, cameras):
    """Remember crop locations from admitted views; read pixels only for potential links."""
    views = {cam["camera_id"]: cam for cam in cameras}
    result = {}
    for box in boxes:
        if not eligible(box):
            continue
        for hit in box.get("camera_evidence", ()):
            channel = hit["camera"]
            camera = views.get(channel)
            if camera is None or hit["iou"] < .45 or hit["score"] < .60:
                continue
            bounds = tuple(hit["bounds"])
            left, top, right, bottom = bounds
            width, height = camera["image_size"]
            if (left < 2 or top < 2 or right > width - 2 or bottom > height - 2 or
                    right - left < 28 or bottom - top < 24):
                continue
            rect = np.asarray(bounds)
            if any(tuple(row["bbox_xyxy"]) != bounds and overlap(rect, row["bbox_xyxy"]) > .25
                   for row in camera["detections"] if row["class_name"] == "car" and row["confidence"] >= .3):
                continue
            sight = sight_direction(box, camera)
            result.setdefault(box["id"], {})[channel] = Crop(Path(camera["image"]), bounds, (width, height),
                                                             sight[0] if sight is not None else None)
    return result


class ProjectedVehicleCrops:
    """Find a current camera crop from a direct LiDAR box with visible returns."""

    def __init__(self, boxes, cameras, points, stamp):
        self.boxes = {box["id"]: box for box in boxes}
        self.cameras = {camera["camera_id"]: camera for camera in cameras}
        self.points = points
        self.stamp = stamp
        self.pixels = {}
        self.crops = {}

    def project(self, camera):
        channel = camera["camera_id"]
        if channel not in self.pixels:
            transform = np.asarray(camera["T_camera_source"])
            xyz = self.points @ transform[:3, :3].T + transform[:3, 3]
            uvw = xyz @ np.asarray(camera["K"]).T
            pixels = np.divide(uvw[:, :2], uvw[:, 2, None], out=np.full((len(xyz), 2), np.nan),
                               where=uvw[:, 2, None] > .1)
            self.pixels[channel] = pixels, xyz[:, 2]
        return self.pixels[channel]

    def measure(self, box, camera):
        if box["confidence"] < .60 or abs(camera["timestamp_ns"] - self.stamp) > 55_000_000:
            return None
        sight = sight_direction(box, camera)
        if sight is None or sight[1] > 34.:
            return None
        footprint = image_box(box, camera)
        if footprint is None:
            return None
        size = tuple(camera["image_size"])
        lower, upper = footprint.reshape(2, 2)
        extent = upper - lower
        if np.any(lower < 3.) or np.any(upper > np.asarray(size) - 3.) or np.any(extent < [32., 28.]):
            return None
        pixels, depth = self.project(camera)
        inner = np.all((pixels >= lower + .10 * extent) & (pixels <= upper - .10 * extent), axis=1)
        rotation = rotation_xyzw(box["orientation_xyzw"])
        dimensions = np.asarray(box["size"])
        forward = np.asarray(camera["T_camera_source"])[2]
        center_depth = forward[:3] @ box["center"] + forward[3]
        depth_radius = np.abs(forward[:3] @ rotation) @ (dimensions * [.54, .54, .48])
        # Cull by optical depth before testing in the measured cuboid's own axes.
        near = np.flatnonzero(inner & (np.abs(depth - center_depth) <= depth_radius))
        if len(near) < 8:
            return None
        local = (self.points[near] - box["center"]) @ rotation
        visible = np.all((local >= dimensions * [-.54, -.54, -.30]) &
                         (local <= dimensions * [.54, .54, .48]), axis=1)
        sample = near[visible]
        if len(sample) < 8 or np.any(np.ptp(pixels[sample], axis=0) / extent < [.28, .26]):
            return None
        foreground = np.count_nonzero(inner & (depth < np.quantile(depth[sample], .10) - .55))
        if foreground > len(sample) * .33:
            return None
        return Crop(Path(camera["image"]), tuple(footprint), size, sight[0], len(sample))

    def __call__(self, identity, channel):
        key = identity, channel
        if key not in self.crops:
            camera = self.cameras.get(channel)
            self.crops[key] = self.measure(self.boxes[identity], camera) if camera is not None else None
        return self.crops[key]


class VehicleMemory:
    """Keep recent appearances per view. Never publish a track from the gallery alone."""

    def __init__(self):
        self.tracks = {}
        self.recovered = 0
        self.projected_recovered = 0
        self.read_image = lru_cache(maxsize=4)(self.read_image)
        self.describe = lru_cache(maxsize=192)(self.describe)

    @staticmethod
    def read_image(crop_path, size):
        image = cv2.imread(str(crop_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None or image.shape[1::-1] != size:
            raise ValueError(f"Invalid vehicle appearance image: {crop_path.name}")
        return image

    def describe(self, crop):
        return surround_relink.signature(self.read_image(crop.image, crop.size), crop.bounds)

    def remember(self, live, stamp, crops):
        for track in live:
            if track.last_lidar != stamp or track.hits < 2 or not track.confirmed:
                continue
            views = crops.get(track.box["id"])
            if views:
                _, samples = self.tracks.setdefault(track.identity, (track, {}))
                samples.update({channel: (stamp, crop) for channel, crop in views.items()})

    def similarity(self, previous, current):
        scores = []
        for channel, crop in current.items():
            if channel not in previous:
                continue
            old = self.describe(previous[channel][1])
            observed = self.describe(crop)
            if old is not None and observed is not None:
                scores.append((min(1., float(old @ observed)), channel))
        return max(scores, default=(0., ""))

    def projected_match(self, previous, current, identity, project):
        best = 0., "", None
        for channel in previous.keys() - current.keys():
            reference = previous[channel][1]
            if reference.bearing is None:
                continue
            candidate = project(identity, channel)
            if candidate is None or np.dot(reference.bearing, candidate.bearing) < .90:
                continue
            old, new = self.describe(reference), self.describe(candidate)
            if old is not None and new is not None:
                score = min(1., float(old @ new)) - .025
                if score > best[0]:
                    best = score, channel, candidate
        return best

    def reconnect(self, live, stamp, births, crops, *, project=None):
        self.tracks = {
            ident: (track, recent)
            for ident, (track, samples) in self.tracks.items()
            if stamp - track.last_lidar <= MEMORY_NS and
            (recent := {channel: item for channel, item in samples.items() if stamp - item[0] <= MEMORY_NS})
        }
        missing = [(track, views) for track, views in self.tracks.values()
                   if stamp - track.last_lidar >= MIN_GAP_NS and eligible(track.box)]
        candidates = [(j, box) for j, box in enumerate(births)
                      if eligible(box) and (box["id"] in crops or project is not None)]
        if not missing or not candidates:
            return births
        matches = {}
        scores = np.zeros((len(missing), len(candidates)))
        measured = [track for track in live if track.last_lidar == stamp and track.box["class_name"] == "car"]
        for i, (track, previous) in enumerate(missing):
            elapsed = (stamp - track.last_lidar) * 1.e-9
            track.predict(stamp)
            axis = rotation_xyzw(track.box["orientation_xyzw"])[:, 0]
            for k, (_, box) in enumerate(candidates):
                current = crops.get(box["id"], {})
                if project is None and not (previous.keys() & current.keys()):
                    continue
                center = np.asarray(box["center"])
                motion_error = float(np.linalg.norm(center[:2] - track.state[:2]))
                displacement = np.linalg.norm(center[:2] - track.anchor[:2])
                other_axis = rotation_xyzw(box["orientation_xyzw"])[:, 0]
                if (abs(center[2] - track.anchor[2]) > .60 or abs(axis @ other_axis) < .80 or
                        np.max(np.abs(np.log(np.divide(box["size"], track.box["size"])))) > .28 or
                        displacement > 1. + 22. * elapsed or motion_error > 1.5 + .8 * elapsed or
                        any(np.linalg.norm(center[:2] - other.state[:2]) < 1.35 for other in measured)):
                    continue
                score, channel = self.similarity(previous, current)
                projected = None
                if score < MIN_SIMILARITY and project is not None:
                    alternative, view, crop = self.projected_match(previous, current, box["id"], project)
                    if alternative > score:
                        score, channel, projected = alternative, view, crop
                scores[i, k] = score
                matches[i, k] = dict(camera=channel, similarity=score, gap_s=elapsed, residual_m=motion_error)
                if projected is not None:
                    matches[i, k]["projected_crop"] = dict(bounds=projected.bounds, returns=projected.returns)

        linked = set()
        for i, k in zip(*np.nonzero(scores >= MIN_SIMILARITY)):
            # A match must beat alternatives in both directions.
            alternative = max(np.delete(scores[i], k).max(initial=0.), np.delete(scores[:, k], i).max(initial=0.))
            if scores[i, k] - alternative < MIN_MARGIN:
                continue
            track = missing[i][0]
            j, box = candidates[k]
            track.observe_lidar(box)
            track.vehicle_relink = stamp, matches[i, k]
            if "projected_crop" in matches[i, k]:
                self.projected_recovered += 1
            if track not in live:
                live.append(track)
            linked.add(j)
        self.recovered += len(linked)
        return [box for j, box in enumerate(births) if j not in linked]
