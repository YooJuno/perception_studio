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
    candidate_groups: int = 0
    compared_groups: int = 0
    adjusted_groups: int = 0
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


def ambiguity_groups(competing):
    """Collect possible edges sharing a track or observation."""
    columns_by_track = [np.flatnonzero(row).tolist() for row in competing]
    tracks_by_column = [np.flatnonzero(column).tolist() for column in competing.T]
    visited_tracks = set()
    visited_columns = set()
    for first, neighbors in enumerate(columns_by_track):
        if first in visited_tracks or not neighbors:
            continue
        pending = [first]
        visited_tracks.add(first)
        pairs = []
        while pending:
            i = pending.pop()
            for j in columns_by_track[i]:
                pairs.append((i, j))
                if j in visited_columns:
                    continue
                visited_columns.add(j)
                for neighbor in tracks_by_column[j]:
                    if neighbor not in visited_tracks:
                        visited_tracks.add(neighbor)
                        pending.append(neighbor)
        if len(pairs) > 1:
            yield sorted(pairs)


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

    def _flow(self, channel, prior, current):
        before, after = prior.image, current.image
        if self.previous.get(channel) is not before:
            return None
        key = (channel, prior.bounds)
        if key not in self.predictions:
            old = before.grayscale(self.read_camera)
            new = after.grayscale(self.read_camera)
            self.predictions[key] = predict_image_box(old, new, prior.bounds) if old is not None and new is not None else None
        return self.predictions[key]

    def _view(self, channel, previous, current, pairs):
        old_time = {box.image.timestamp for box in previous.values()}
        new_time = {box.image.timestamp for box in current.values()}
        if len(old_time) != 1 or len(new_time) != 1:
            return None
        if not 0 < next(iter(new_time)) - next(iter(old_time)) <= MAX_IMAGE_GAP_NS:
            return None
        if len({box.image.size for box in (*previous.values(), *current.values())}) != 1:
            return None

        # Compare the same kinds of evidence for every edge in this view.
        flows = {i: self._flow(channel, box, current[pairs[0][1]]) for i, box in previous.items()}
        use_flow = all(flow is not None for flow in flows.values())
        use_appearance = False
        if self.method == "fusion_sort":
            old_features = {i: box.image.appearance(box.bounds, self.read_camera) for i, box in previous.items()}
            new_features = {j: box.image.appearance(box.bounds, self.read_camera) for j, box in current.items()}
            use_appearance = all(feature is not None for feature in (*old_features.values(), *new_features.values()))
        if not (use_flow or use_appearance):
            return None

        scores = []
        for i, j in pairs:
            bounds = current[j].bounds
            prediction = flows[i] if use_flow else previous[i].bounds
            if self.method == "flow":
                scores.append(overlap(np.asarray(prediction), bounds))
                continue
            # Adapt FusionSORT's weighted fusion of motion, appearance and
            # height-IoU to the ambiguity group formed by our 3D tracker.
            score = .10 * height_iou(prediction, bounds)
            weight = .10
            if use_flow:
                score += .55 * overlap(np.asarray(prediction), bounds)
                weight += .55
            if use_appearance:
                similarity = float(np.clip(old_features[i] @ new_features[j], 0., 1.))
                score += .35 * similarity
                weight += .35
            scores.append(score / weight)

        quality = min(box.quality for box in (*previous.values(), *current.values()))
        return quality, use_flow, use_appearance, np.asarray(scores)

    def adjust(self, costs, tracks, measurements):
        if not costs.size:
            return
        # Track-conditioned updates must wait until direct detections are assigned.
        direct = np.array(["update_only" not in box for box in measurements])
        eligible = np.where((costs < INVALID_COST) & direct, costs, np.inf)
        competing = np.isfinite(eligible) & (
            (eligible <= eligible.min(axis=1)[:, None] + MOTION_MARGIN) |
            (eligible <= eligible.min(axis=0)[None, :] + MOTION_MARGIN)
        )
        for pairs in ambiguity_groups(competing):
            self.stats.candidate_groups += 1
            self.stats.candidate_pairs += len(pairs)
            prior = {i: tracks[i].visual for i, _ in pairs}
            current = {j: measurements[j].get("visual", {}) for _, j in pairs}
            common = set.intersection(*(set(views) for views in (*prior.values(), *current.values())))
            best = None
            for channel in sorted(common):
                fit = self._view(channel, {i: views[channel] for i, views in prior.items()},
                                 {j: views[channel] for j, views in current.items()}, pairs)
                if fit is not None and (best is None or fit[0] > best[0]):
                    best = fit
            if best is None:
                continue
            quality, flow, appearance, scores = best
            self.stats.compared_groups += 1
            if np.ptp(scores) < 1.e-6:
                continue
            # A tied visual score is neutral. Use relative differences so the
            # presence of camera evidence alone cannot tip the assignment.
            for (i, j), shift in zip(pairs, scores - scores.mean()):
                costs[i, j] -= 2. * quality * shift
            self.stats.adjusted_groups += 1
            self.stats.scored_pairs += len(pairs)
            self.stats.flow_pairs += len(pairs) if flow else 0
            self.stats.appearance_pairs += len(pairs) if appearance else 0
