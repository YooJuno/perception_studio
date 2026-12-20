"""Decide whether a sparse, camera-guided 3D proposal has sufficient scene and local support."""
import math
from pathlib import Path

import numpy as np
from scipy.special import expit

if __package__:
    from .camera_confirmation import overlap
    from .camera_cuboid_projection import image_box
    from .perception_data import nusc
    from .processing_queue import read_json
else:
    from camera_confirmation import overlap
    from camera_cuboid_projection import image_box
    from perception_data import nusc
    from processing_queue import read_json


WEIGHTS = Path(__file__).with_name("fusion_routing.json")
FEATURES = ("bias", "pedestrian", "detector", "iou", "range", "view_quality", "returns", "aspect_error",
            "height_error", "last_proximity", "last_score", "vertical_span", "vertical_offset", "low",
            "high", "cluster_fraction", "nearer_fraction", "depth_span")
MINIMUM = .80


def load_router(path=WEIGHTS, *, provenance=None):
    model = read_json(path)
    weights = np.asarray(model["coefficients"], dtype=float)
    if (model["features"] != list(FEATURES) or weights.shape != (len(FEATURES),)
            or not np.isfinite(weights).all() or set(model["scenes"]) != set(nusc.MINI_TRAIN)):
        raise ValueError("Incompatible sparse recovery model")
    if provenance is not None:
        for key in ("yolox_sha256", "score_model_sha256"):
            if not model.get(key) or provenance.get(key) != model[key]:
                raise ValueError("Sparse recovery requires the camera and fusion models used in training")
    return weights


def world_xy(box, world):
    return world[:2, :3] @ box["center"] + world[:2, 3]


def features(box, views, world, ego_xy, previous):
    # Use just the actual supporting view. Never pool in dropped or late cameras.
    for hit in box["camera_evidence"]:
        projected = image_box(box, views[hit["camera"]])
        hit["iou"] = overlap(projected, hit["bounds"]) if projected is not None else 0.
    best = max(box["camera_evidence"], key=lambda h: h["score"] * h["iou"])
    quality = sorted((d["confidence"] for d in views[best["camera"]]["detections"]), reverse=True)[:5]
    prior = float(np.mean(quality))
    x, y, right, bottom = best["bounds"]
    aspect = (right - x) / (bottom - y)
    ped = box["class_name"] == "pedestrian"
    distance = np.linalg.norm(np.subtract(box["center"][:2], ego_xy))
    current = world_xy(box, world)
    near = [(np.linalg.norm(current - point), score) for kind, point, score in previous
            if kind == box["class_name"]]
    last_distance = min((d for d, _ in near), default=math.inf)
    last_score = max((score for d, score in near if d < 1.2), default=0.)
    support = best["support"]
    return [1., float(ped), (best["score"] - .5) * 4, (best["iou"] - .5) * 5,
            (distance - 18.) / 8., (prior - .65) * 5, math.log(box["lidar_returns"] / (4 if ped else 8)),
            abs(math.log(aspect / (.34 if ped else 1.5))) * 3, abs(box["size"][2] / (1.65 if ped else 1.6) - 1.) * 5,
            math.exp(-last_distance * .8) * 2, last_score, support["vertical_span"] * 3,
            support["vertical_offset"] * 5, support["low"] * 2, support["high"] * 2, support["fraction"] * 2,
            support["nearer_fraction"] * 2, support["depth_span"] * (4 if ped else 1)]


class SparseRouter:
    """One causal observation history per scene and fault variant. Only unused 2D detections enter."""
    def __init__(self, weights):
        self.weights = weights
        self.scene = self.stamp = None
        self.observations = []
        self.considered = self.accepted = 0

    def describe(self, frame, fixed, candidates, views, ego_xy):
        scene, stamp = frame["scene"], frame["timestamp_ns"]
        if self.scene != scene or self.stamp is None or not 0 < stamp - self.stamp <= 800_000_000:
            self.observations = []
        world = np.asarray(frame["world_from_lidar"])
        rows = [features(b, views, world, ego_xy, self.observations) for b in candidates]
        self.observations = [(b["class_name"], world_xy(b, world), b["confidence"]) for b in fixed + candidates]
        self.scene, self.stamp = scene, stamp
        return rows

    def route(self, frame, fixed, candidates, views, ego_xy):
        rows = self.describe(frame, fixed, candidates, views, ego_xy)
        self.considered += len(rows)
        added = []
        for box, row in zip(candidates, rows, strict=True):
            probability = float(expit(self.weights @ row))
            if probability < MINIMUM or not any(hit["iou"] >= .3 for hit in box["camera_evidence"]):
                continue
            # Confidence stays below the default unconfirmed-track publication threshold.
            added.append(dict(box, id=f"sparse-{len(added)}", confidence=.5 * probability,
                              sparse_probability=probability))
        self.accepted += len(added)
        return added
