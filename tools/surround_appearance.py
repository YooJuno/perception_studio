"""Causal image cues for competing LiDAR-assisted motion matches."""

from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .surround_relink import signature
else:
    from surround_relink import signature


PEDESTRIAN_CAMERA_SCORE = .50
PEDESTRIAN_CAMERA_IOU = .30


def describe(objects, cameras, executor=None, *, read_camera=None):
    # Decode each useful view once. Only descriptors survive the current frame.
    by_camera = {}
    for index, obj in enumerate(objects):
        for view in obj["views"]:
            by_camera.setdefault(view["camera"], []).append((index, view["box"]))
    features = [[] for _ in objects]

    def extract(channel):
        boxes = by_camera[channel]
        if read_camera is None:
            file = Path(cameras[channel]["image"])
            image = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        else:
            image = read_camera(cameras[channel])
        if image is None or list(image.shape[1::-1]) != list(cameras[channel]["image_size"]):
            raise ValueError("Invalid image for appearance association")
        return [(i, signature(image, box)) for i, box in boxes]

    # Consume results in camera order even if JPEG decoding finishes out of order.
    batches = executor.map(extract, by_camera) if executor else map(extract, by_camera)
    for batch in batches:
        for i, feature in batch:
            if feature is not None:
                features[i].append(feature)
    return [dict(obj, appearance=tuple(feat)) for obj, feat in zip(objects, features)]


def pedestrian_signatures(boxes, cameras, read_camera):
    """Use current, detection-backed pedestrian crops from admitted camera views."""
    observations = [dict(views=[dict(camera=hit["camera"], box=hit["bounds"])
                                for hit in box["camera_evidence"] if hit["camera"] in cameras
                                and hit["score"] >= PEDESTRIAN_CAMERA_SCORE and hit["iou"] >= PEDESTRIAN_CAMERA_IOU]
                         if box["class_name"] == "pedestrian" else []) for box in boxes]
    return [obj["appearance"] for obj in describe(observations, cameras, read_camera=read_camera)]


def association_cost(prior, current, *, weight=8.):
    # Squared Hellinger distance between L1-normalized HSV histograms.
    # Use a neutral cost for unavailable crops to avoid preferring truncated boxes.
    if not prior or not current:
        return 0.0
    similarity = max(float(a @ b) for a in prior for b in current)
    return weight * (0.7 - min(similarity, 1.0))
