"""Causal vehicle re-identification using measured geometry and recorded camera crops."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .camera_confirmation import overlap
    from .perception_data import rotation_xyzw
    from . import surround_relink
else:
    from camera_confirmation import overlap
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
            result.setdefault(box["id"], {})[channel] = Crop(Path(camera["image"]), bounds, (width, height))
    return result


class VehicleMemory:
    """Keep recent appearances per view. Never publish a track from the gallery alone."""

    def __init__(self):
        self.tracks = {}
        self.recovered = 0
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

    def reconnect(self, live, stamp, births, crops):
        self.tracks = {
            ident: (track, recent)
            for ident, (track, samples) in self.tracks.items()
            if stamp - track.last_lidar <= MEMORY_NS and
            (recent := {channel: item for channel, item in samples.items() if stamp - item[0] <= MEMORY_NS})
        }
        missing = [(track, views) for track, views in self.tracks.values()
                   if stamp - track.last_lidar >= MIN_GAP_NS and eligible(track.box)]
        candidates = [(j, box) for j, box in enumerate(births) if eligible(box) and box["id"] in crops]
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
                if not (previous.keys() & crops[box["id"]].keys()):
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
                score, channel = self.similarity(previous, crops[box["id"]])
                scores[i, k] = score
                matches[i, k] = dict(camera=channel, similarity=score, gap_s=elapsed, residual_m=motion_error)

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
            if track not in live:
                live.append(track)
            linked.add(j)
        self.recovered += len(linked)
        return [box for j, box in enumerate(births) if j not in linked]
