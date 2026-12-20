"""Use a small budget of native-resolution views to check unresolved pedestrians."""
from dataclasses import dataclass
from hashlib import sha256
from math import dist
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from . import fusion_crowd, fusion_detail_links, fusion_gaps
    from .camera_confirmation import MIN_IOU, overlap
    from .camera_cuboid_projection import image_box
    from .driving_inference_cache import InferenceCache
    from .fusion_association import match_view
    from .fusion_scores import category
    from .fusion_tracker import transform_box
    from .fusion_visibility import SweepVisibility
else:
    import fusion_crowd
    import fusion_detail_links
    import fusion_gaps
    from camera_confirmation import MIN_IOU, overlap
    from camera_cuboid_projection import image_box
    from driving_inference_cache import InferenceCache
    from fusion_association import match_view
    from fusion_scores import category
    from fusion_tracker import transform_box
    from fusion_visibility import SweepVisibility


SIDE = 640
MAX_TILES = 2
MAX_HEIGHT = 175
SEPARATION_M = .75


@dataclass(frozen=True, order=True)
class Tile:
    camera: str
    x: int
    y: int

    def bounds(self):
        return [self.x, self.y, self.x + SIDE, self.y + SIDE]


class CropPredictor:
    """Cache raw image detections, never decisions tied to a particular calibration."""

    def __init__(self, cache, weights, *, progress=None):
        vision = Path(__file__).resolve().parents[1] / "modules/vision/python"
        if str(vision) not in sys.path:
            sys.path.insert(0, str(vision))
        import studio_models
        if weights != studio_models.MODEL_REGISTRY["yolox_s"]["artifacts"][0]["sha256"]:
            raise ValueError("Pedestrian detail requires the same YOLOX-s weights as the full image")
        self.key = dict(model="yolox_s", weights_sha256=weights, opencv=cv2.__version__,
                        decoder=sha256((vision / "studio_models.py").read_bytes()).hexdigest())
        self.cache = InferenceCache(cache)
        self.factory = studio_models.YoloXDetector
        self.model = None
        self.tiles = self.hits = 0
        self.milliseconds = 0.
        self.progress = progress

    def __call__(self, view, tile):
        path = Path(view["image"])
        bounds = tile.bounds()
        width, height = view["image_size"]
        if (view["camera_id"] != tile.camera or tile.x < 0 or tile.y < 0 or
                bounds[2] > width or bounds[3] > height):
            raise ValueError("Pedestrian tile does not belong to this camera image")

        def infer():
            image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None or image.shape[1::-1] != (width, height):
                raise ValueError(f"Camera image size differs from calibration: {path.name}")
            if self.model is None:
                self.model = self.factory()
            return self.model.predict(image[tile.y:bounds[3], tile.x:bounds[2]])[0]

        started = perf_counter()
        key = dict(self.key, bounds=bounds, image_size=[width, height])
        detections, hit = self.cache.get("camera-tile", path, key, infer)
        self.milliseconds += (perf_counter() - started) * 1000.
        self.tiles += 1
        self.hits += int(hit)
        if self.progress is not None and self.tiles % 10 == 1:
            self.progress(self.tiles)
        return detections

    def stats(self):
        return dict(tiles=self.tiles, cache_hits=self.hits, processing_ms=self.milliseconds)


def provenance():
    return dict(detail_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), detail_tiles=MAX_TILES,
                crowd_sha256=sha256(Path(fusion_crowd.__file__).read_bytes()).hexdigest(),
                detail_links_sha256=sha256(Path(fusion_detail_links.__file__).read_bytes()).hexdigest())


def distinct(box, others):
    return all(dist(box["center"][:2], other["center"][:2]) >= SEPARATION_M for other in others)


def pending(current, paired, fused, ego):
    """One vote per physical location, even when both sweeps see the same object."""
    fixed = [b for b in fused if category(b) == "pedestrian" and b["confidence"] >= .35]
    candidates = []
    for box, previous in sorted([(b, False) for b in current] + [(b, True) for b in paired],
                                key=lambda entry: -entry[0]["confidence"]):
        if (category(box) == "pedestrian" and dist(box["center"][:2], ego) <= 30.
                and distinct(box, fixed) and distinct(box, candidates)):
            candidates.append(dict(box, class_name="pedestrian", previous_sweep=previous))
    return candidates


def plan(candidates, views, budget=MAX_TILES):
    """Greedily cover distinct unconfirmed LiDAR positions in accepted cameras."""
    offers = {}
    for view in views:
        width, height = view["image_size"]
        if width < SIDE or height < SIDE:
            continue
        y = min(height - SIDE, max(0, round(height * 2 / 9)))
        existing = [d["bbox_xyxy"] for d in view["detections"] if category(d) == "pedestrian"]
        for i, box in enumerate(candidates):
            rect = image_box(box, view)
            if rect is None:
                continue
            l, t, r, b = rect
            if not (4 <= l < r <= width - 4 and y + 4 <= t < b <= y + SIDE - 4
                    and r - l >= 6 and 16 <= b - t <= MAX_HEIGHT):
                continue
            if any(overlap(rect, other) >= MIN_IOU for other in existing):
                continue
            # Use overlapping, reproducible windows so calibration variants can
            # share pixels without sharing the decision to accept a match.
            steps = max(1, int(np.ceil((width - SIDE) / (SIDE * .75))))
            x = min((round(j * (width - SIDE) / steps) for j in range(steps + 1)),
                    key=lambda pos: abs(pos + SIDE / 2 - (l + r) / 2))
            if l < x + 4 or r > x + SIDE - 4:
                continue
            tile = Tile(view["camera_id"], x, y)
            offers.setdefault(tile, {})[i] = box["confidence"] * min(1., (b - t) / 60.)
    chosen = []
    while offers and len(chosen) < budget:
        best = min(offers, key=lambda tile: (-sum(offers[tile].values()), tile))
        covered = offers.pop(best)
        chosen.append(best)
        for tile in list(offers):
            for key in covered:
                offers[tile].pop(key, None)
            if not offers[tile]:
                del offers[tile]
    return chosen


def restore(tile, detections, image_size):
    """Translate tile-local predictions into unclipped full-image pixel coordinates."""
    for obj in detections:
        if category(obj) != "pedestrian" or not .35 <= obj["confidence"] <= 1.:
            continue
        l, t, r, b = obj["bbox_xyxy"]
        if not (4 <= l < r <= SIDE - 4 and 4 <= t < b <= SIDE - 4
                and 16 <= b - t <= MAX_HEIGHT and 6 <= r - l < .85 * (b - t)):
            continue
        bounds = [l + tile.x, t + tile.y, r + tile.x, b + tile.y]
        yield dict(obj, bbox_xyxy=bounds, image_size=list(image_size), tile=tile.bounds())


def additional(view, objects):
    """Original detections always win. Suppress partial duplicates at tile seams."""
    existing = [np.asarray(o["bbox_xyxy"]) for o in view["detections"] if category(o) == "pedestrian"]
    result = []
    for obj in sorted(objects, key=lambda o: -o["confidence"]):
        bounds = np.asarray(obj["bbox_xyxy"])
        if any(overlap(other, bounds) >= MIN_IOU for other in existing):
            continue
        existing.append(bounds)
        result.append(obj)
    return result


def check(candidates, views, predict, budget=MAX_TILES):
    """Check LiDAR proposals with separate 2D assignments, leaving full-view events untouched."""
    cameras = {view["camera_id"]: view for view in views}
    objects = {}
    for tile in plan(candidates, views, budget):
        view = cameras[tile.camera]
        results = predict(view, tile)
        objects.setdefault(tile.camera, []).extend(restore(tile, results, view["image_size"]))

    groups = [[i] for i in range(len(candidates))]
    matches = {}
    for key, results in objects.items():
        view = cameras[key]
        extras = additional(view, results)
        if not extras:
            continue
        tiles = {tuple(d["bbox_xyxy"]): d["tile"] for d in extras}
        rects = [image_box(box, view) for box in candidates]
        hits = match_view(candidates, dict(view, detections=extras), rects, groups)
        for index, hit in hits.items():
            hit["tile"] = tiles[tuple(hit["bounds"])]
            matches.setdefault(index, []).append(hit)
    return matches


def confirmed(candidates, views, predict, budget=MAX_TILES):
    hits = check(candidates, views, predict, budget)
    added = []
    for i, evidence in hits.items():
        best = max(hit["score"] * hit["iou"] for hit in evidence)
        if best < .18:
            continue
        box = candidates[i]
        added.append(dict(box, id=f"detail-{len(added)}", camera_recovered=True, camera_evidence=evidence,
                          detail_score=best, confidence=min(.49, .35 + .3 * (best - .18))))
    return added


def endpoint_observations(frame, models, fixed, ego, taken, read_points):
    """Reuse full-image detections at track boundaries without reporting a second detection."""
    world = np.asarray(frame["world_from_lidar"])
    visibility = None
    for box in fixed:
        if (dist(box["center"][:2], ego) > 30. or
                not any(hit["score"] * hit["iou"] >= .18 for hit in box.get("camera_evidence", []))):
            continue
        observed = transform_box(dict(box, class_name="pedestrian"), world)
        xy = observed["center"][:2]
        if (not any(dist(xy, model.position[:2]) <= .60 for model in models) or
                any(other["class_name"] == "pedestrian" and dist(xy, other["center"][:2]) < .65 for other in taken)):
            continue
        if visibility is None:
            visibility = SweepVisibility(read_points(frame), world)
        rays = visibility.check(observed)
        if rays.surface >= 2 and max(rays.blocked, rays.through) <= 2 * rays.surface:
            yield dict(observed, detail_returns=rays.surface)


class DetailReview:
    """Check observations after association. Additional pixels cannot displace a confirmed ID."""

    def __init__(self, predict):
        self.predict = predict
        self.samples = []
        self.fixed = []
        self.tiles = 0

    def observe(self, fused, current, paired, views, ego, points):
        ready = []
        if views and (boxes := pending(current, paired, fused, ego)):
            # The paired cloud can contain the previous position of a moving
            # object. Only evaluate crops if the current sweep supports it.
            sensor = SweepVisibility(points, np.eye(4))
            for box in boxes:
                rays = sensor.check(box)
                if rays.surface and max(rays.blocked, rays.through) <= 2 * rays.surface:
                    ready.append(dict(box, detail_returns=rays.surface))
        self.samples.append((ready, views))
        self.fixed.append(([b for b in fused if b["confidence"] >= .35 and category(b) == "pedestrian"], ego))

    def finish(self, frames, groups, temporal, *, read_points=None, gaps=None):
        extras = []
        counts = dict(detections=0, matched=0, measured=0)

        def infer(view, tile):
            self.tiles += 1
            return self.predict(view, tile)

        for frame, group, added, (candidates, views) in zip(frames, groups, temporal, self.samples, strict=True):
            world = np.asarray(frame["world_from_lidar"])
            if added:
                candidates = [box for box in candidates if distinct(transform_box(box, world), added)]
            recovered = []
            extras.append(recovered)
            for local in confirmed(candidates, views, infer):
                box = transform_box(local, world)
                box["velocity"] = [0., 0.]
                nearby = [b for b in group if b["class_name"] == "pedestrian" and "surface_review" not in b
                          and dist(box["center"][:2], b["center"][:2]) <= .55]
                if len(nearby) == 1 and "detail_score" not in nearby[0]:
                    track = nearby[0]
                    box["velocity"] = track["velocity"]
                    box["detail_track"] = track["id"]
                    track["detail_score"] = box["detail_score"]
                    track["detail_returns"] = box["detail_returns"]
                    track["camera_evidence"] = box["camera_evidence"]
                    counts["matched"] += 1
                    if track["coasting"]:
                        track.update(center=box["center"], size=box["size"], orientation_xyzw=box["orientation_xyzw"],
                                     coasting=False, previous_sweep=box["previous_sweep"], camera_recovered=True)
                        for field in ("frustum", "lidar_returns", "sparse_probability", "temporal_support"):
                            track.pop(field, None)
                        track.pop("interpolated", None)
                        track.pop("gap_support", None)
                        counts["measured"] += 1
                recovered.append(box)
            counts["detections"] += len(recovered)
        counts["reconnected"] = fusion_detail_links.reconnect(frames, groups, extras)
        counts["matched"] += counts["reconnected"]
        if counts["reconnected"] and read_points is not None:
            updates = fusion_gaps.bridge(frames, groups, [v for _, v in self.samples], read_points,
                                         detail_only=True)
            if gaps is not None:
                for key, value in updates.items():
                    gaps[key] += value
        counts["tiles"] = self.tiles
        if read_points is not None:
            pairs = self.neighbors(frames, groups, temporal, extras, read_points)
            counts["neighbors"] = pairs

            def full_view(i, models):
                fixed, ego = self.fixed[i]
                return endpoint_observations(frames[i], models, fixed, ego, groups[i] + extras[i], read_points)

            counts["extended"] = fusion_detail_links.extend(frames, groups, extras, full_view=full_view)
            for source, pair in ((counts, False), (pairs, True)):
                source["matched"] = sum("detail_track" in b for row in extras for b in row
                                        if ("pair_separation_m" in b) == pair)
        return extras, counts

    def neighbors(self, frames, groups, temporal, extras, read_points):
        """After all crop links, allow an independently measured second person in a shared frustum."""
        counts = dict(detections=0, matched=0, measured=0)
        for frame, group, added, extra, (_, views), (fixed, ego) in zip(
                frames, groups, temporal, extras, self.samples, self.fixed, strict=True):
            if not views or not fixed:
                continue
            world = np.asarray(frame["world_from_lidar"])
            inverse = np.linalg.inv(world)
            existing = fixed + [transform_box(b, inverse) for b in added + extra if category(b) == "pedestrian"]
            for local in fusion_crowd.recover(frame, views, existing, ego, read_points):
                box = transform_box(local, world)
                box["velocity"] = [0., 0.]
                # Never create or reassign IDs. A close pair must have a unique nearby track.
                nearby = [b for b in group if b["class_name"] == "pedestrian" and "surface_review" not in b
                          and dist(b["center"][:2], box["center"][:2]) < .37]
                if len(nearby) == 1 and "detail_score" not in nearby[0]:
                    track = nearby[0]
                    box.update(velocity=track["velocity"], detail_track=track["id"])
                    counts["matched"] += 1
                    if track["coasting"]:
                        for key in ("center", "size", "orientation_xyzw", "camera_evidence", "pair_separation_m",
                                    "detail_score", "detail_returns", "frustum", "lidar_returns"):
                            track[key] = box[key]
                        track.update(coasting=False, previous_sweep=False, camera_recovered=True)
                        for key in ("gap_support", "interpolated", "temporal_support", "sparse_probability"):
                            track.pop(key, None)
                        counts["measured"] += 1
                    else:
                        track.update(detail_score=box["detail_score"], detail_returns=box["detail_returns"],
                                     pair_separation_m=box["pair_separation_m"], camera_evidence=box["camera_evidence"])
                counts["detections"] += 1
                extra.append(box)
        return counts
