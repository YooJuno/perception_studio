"""Image-plane association cues for the causal 3D tracker."""

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np

if __package__:
    from .camera_confirmation import overlap
    from .surround_relink import signature
else:
    from camera_confirmation import overlap
    from surround_relink import signature

# Limit work to nearby image times. Coordinates and thresholds here are pixels
# in the resized images, independent of the camera's native resolution.
MAX_IMAGE_GAP_NS = 600_000_000
MOTION_MARGIN = 1.5
INVALID_COST = 1.e6


class VisualImage:
    def __init__(self, sample):
        self.camera = sample.camera
        self.timestamp = self.camera.get("source_timestamp_ns", self.camera["timestamp_ns"])
        width, height = self.camera["image_size"]
        scale = min(1., 640. / max(width, height))
        self.size = (max(1, round(width * scale)), max(1, round(height * scale)))
        self.factors = np.array([self.size[0] / width, self.size[1] / height] * 2)
        self.raw = sample.image
        self.color = self.gray = None
        self.failed = False
        self.features = {}

    def pixels(self, read):
        if self.failed:
            return None
        if self.color is None:
            try:
                image = self.raw if self.raw is not None else read(self.camera)
                if image is None:
                    raise ValueError("Missing tracking image")
                self.color = (cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
                              if image.shape[1::-1] != self.size else image)
            except (OSError, ValueError, cv2.error):
                self.failed = True
                return None
            finally:
                self.raw = None
        return self.color

    def grayscale(self, read):
        if self.gray is None and (image := self.pixels(read)) is not None:
            self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return self.gray

    def appearance(self, bounds, read):
        if bounds not in self.features and (image := self.pixels(read)) is not None:
            self.features[bounds] = signature(image, bounds)
        return self.features.get(bounds)

    def release_pixels(self):
        self.raw = self.color = self.gray = None


class VisualBox(NamedTuple):
    image: VisualImage
    bounds: tuple
    quality: float


@dataclass
class VisualTrackingStats:
    candidate_pairs: int = 0
    scored_pairs: int = 0
    flow_pairs: int = 0
    appearance_pairs: int = 0


def predict_image_box(previous, current, bounds):
    """Translate a detection using a consensus of forward/backward LK tracks."""
    x0, y0, x1, y1 = bounds
    width, height = x1 - x0, y1 - y0
    if width < 8 or height < 12:
        return None
    left = max(0, int(x0 + .15 * width))
    top = max(0, int(y0 + .10 * height))
    right = min(previous.shape[1], int(x1 - .15 * width))
    bottom = min(previous.shape[0], int(y1 - .10 * height))
    if right - left < 5 or bottom - top < 5:
        return None
    points = cv2.goodFeaturesToTrack(previous[top:bottom, left:right], 24, .015, 3, blockSize=3)
    if points is None or len(points) < 4:
        return None
    points += np.float32([left, top])
    options = dict(winSize=(15, 15), maxLevel=2)
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **options)
    if moved is None or forward is None:
        return None
    good = forward.ravel().astype(bool) & np.isfinite(moved.reshape(-1, 2)).all(axis=1)
    points, moved = points[good], moved[good]
    if len(points) < 4:
        return None
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None, **options)
    if returned is None or backward is None:
        return None
    good = backward.ravel().astype(bool) & (np.linalg.norm(returned - points, axis=2).ravel() <= 1.5)
    displacement = (moved - points)[good].reshape(-1, 2)
    if len(displacement) < 4:
        return None
    median = np.median(displacement, axis=0)
    inliers = np.linalg.norm(displacement - median, axis=1) <= max(2., .10 * min(width, height))
    if np.count_nonzero(inliers) < max(4, .65 * len(displacement)):
        return None
    dx, dy = map(float, np.median(displacement[inliers], axis=0))
    return (x0 + dx, y0 + dy, x1 + dx, y1 + dy)


def height_iou(a, b):
    common = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return common / (max(a[3], b[3]) - min(a[1], b[1]))


class VisualAssociation:
    def __init__(self, method, read_camera):
        if method not in ("flow", "fusion_sort"):
            raise ValueError(f"Unknown vision tracking mode: {method}")
        self.method = method
        self.read_camera = read_camera
        self.previous = {}
        self.current = {}
        self.predictions = {}
        self.stats = VisualTrackingStats()

    def observations(self, boxes, inputs):
        """Use camera detections already associated with valid 3D boxes."""
        for stale in self.previous.values():
            stale.release_pixels()
        self.previous = self.current
        self.current = {}
        self.predictions.clear()
        result = [{} for _ in boxes]
        by_camera = {}
        for index, box in enumerate(boxes):
            if box.get("temporal_track"):
                continue
            for hit in box["camera_evidence"]:
                if hit["iou"] >= .30 and hit["score"] >= .50:
                    by_camera.setdefault(hit["camera"], []).append((index, hit))

        for sample in inputs:
            channel = sample.camera["camera_id"]
            if channel not in by_camera:
                continue
            image = self.current[channel] = VisualImage(sample)
            for index, hit in by_camera[channel]:
                bounds = tuple(np.asarray(hit["bounds"], dtype=float) * image.factors)
                if not np.isfinite(bounds).all() or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                    continue
                result[index][channel] = VisualBox(image, bounds, hit["score"] * hit["iou"])
        return result

    def _fit(self, channel, prior, current):
        before, after = prior.image, current.image
        if before.size != after.size or not 0 < after.timestamp - before.timestamp <= MAX_IMAGE_GAP_NS:
            return None
        flow = None
        if self.previous.get(channel) is before:
            key = (channel, prior.bounds)
            if key not in self.predictions:
                old = before.grayscale(self.read_camera)
                new = after.grayscale(self.read_camera)
                self.predictions[key] = predict_image_box(old, new, prior.bounds) if old is not None and new is not None else None
            flow = self.predictions[key]
        if self.method == "flow":
            if flow is None:
                return None
            return overlap(np.asarray(flow), current.bounds) - .50, True, False
        # Adapt FusionSORT's weighted cue fusion to the existing 3D gate.
        # Use normalized HSV appearance as a lightweight crop descriptor.
        old_feature = before.appearance(prior.bounds, self.read_camera)
        new_feature = after.appearance(current.bounds, self.read_camera)
        appearance = old_feature is not None and new_feature is not None
        if flow is None and not appearance:
            return None
        terms = []
        if flow is not None:
            terms.append((.55, overlap(np.asarray(flow), current.bounds) - .50))
        if appearance:
            similarity = float(np.clip(old_feature @ new_feature, 0., 1.))
            terms.append((.35, similarity - .75))
        terms.append((.10, height_iou(flow or prior.bounds, current.bounds) - .70))
        score = sum(weight * cue for weight, cue in terms) / sum(weight for weight, _ in terms)
        return score, flow is not None, appearance

    def adjust(self, costs, tracks, measurements):
        if not costs.size:
            return
        allowed = costs < INVALID_COST
        # Upstream spatial gating and direct matches take priority. An image cue
        # can break a tie, and cannot make a spatially invalid match admissible.
        direct = np.array(["update_only" not in box for box in measurements])
        eligible = np.where(allowed & direct, costs, np.inf)
        near_row = eligible <= eligible.min(axis=1)[:, None] + MOTION_MARGIN
        near_column = eligible <= eligible.min(axis=0)[None, :] + MOTION_MARGIN
        near_row &= np.isfinite(eligible)
        near_column &= np.isfinite(eligible)
        competing = ((near_row & (near_row.sum(axis=1)[:, None] > 1)) |
                     (near_column & (near_column.sum(axis=0)[None, :] > 1)))
        for i, j in zip(*np.nonzero(competing)):
            prior = tracks[i].visual
            current = measurements[j].get("visual", {})
            if not prior or not current:
                continue
            self.stats.candidate_pairs += 1
            best = None
            for channel, candidate in current.items():
                before = prior.get(channel)
                if before is None:
                    continue
                fit = self._fit(channel, before, candidate)
                if fit is None:
                    continue
                # Prefer the most reliable view instead of summing correlated cameras.
                reliability = min(before.quality, candidate.quality)
                if best is None or reliability > best[0]:
                    best = (reliability, *fit)
            if best is not None:
                reliability, score, flow, appearance = best
                costs[i, j] -= 2. * reliability * score
                self.stats.scored_pairs += 1
                self.stats.flow_pairs += flow
                self.stats.appearance_pairs += appearance
