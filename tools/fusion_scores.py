"""Learn a proposal-level confidence model on nuScenes Mini training scenes only."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

if __package__:
    from .camera_confirmation import associate
    from .camera_cuboid_projection import image_box
    from .fusion_association import match_view, proposal_groups
    from .fusion_inputs import native_boxes
    from .nuscenes_download import install_lock
    from .perception_data import nusc
    from .processing_queue import read_json, write_json
    from .surround_metrics import match_centers
    from .surround_observations import detect_frames
else:
    from camera_confirmation import associate
    from camera_cuboid_projection import image_box
    from fusion_association import match_view, proposal_groups
    from fusion_inputs import native_boxes
    from nuscenes_download import install_lock
    from perception_data import nusc
    from processing_queue import read_json, write_json
    from surround_metrics import match_centers
    from surround_observations import detect_frames

WEIGHTS = Path(__file__).with_name("fusion_scores.json")
FEATURES = ("bias", "lidar_logit", "log_range", "pedestrian", "log_volume", "visible",
            "camera_iou", "camera_score", "camera_agreement", "log_pixels")


def category(box):
    return "pedestrian" if box["class_name"] == "person" else box["class_name"]


def model_features(boxes, cameras, groups=None, *, views=None):
    """Accumulate one-to-one camera evidence, without assigning an unseen box a negative vote."""
    labels = [{**box, "class_name": category(box)} for box in boxes]
    areas = np.zeros(len(boxes))
    evidence = np.zeros((len(boxes), 3))
    for camera in cameras:
        projected = [image_box(box, camera) for box in labels]
        for i, rect in enumerate(projected):
            if rect is not None:
                areas[i] = max(areas[i], np.prod(rect[2:] - rect[:2]))
        matches = (match_view(labels, camera, projected, groups) if groups is not None
                   else associate(labels, camera, camera["detections"], projected))
        for i, hit in matches.items():
            if views is not None:
                views[i].append(hit)
            agreement = hit["iou"] * hit["score"]
            if agreement > evidence[i, 2]:
                evidence[i] = hit["iou"], hit["score"], agreement
    for group in groups or ():
        areas[group[0]] = max(areas[i] for i in group)
    features = []
    for box, area, support in zip(labels, areas, evidence, strict=True):
        score = np.clip(box["confidence"], 1.e-5, 1 - 1.e-5)
        features.append([1., np.log(score / (1. - score)), np.log1p(np.linalg.norm(box["center"][:2])),
                         float(box["class_name"] == "pedestrian"), np.log(np.prod(box["size"])),
                         float(area > 0), *support, np.log1p(area)])
    return np.asarray(features).reshape(-1, len(FEATURES))


def rescore(boxes, cameras, weights, ego_xy=(0., 0.), *, global_assignment=False, include_evidence=False):
    groups = proposal_groups(boxes) if global_assignment else None
    views = [[] for _ in boxes] if include_evidence else None
    features = model_features(boxes, cameras, groups, views=views)
    # Keep the LiDAR fallback outside the fusion area and for unobserved groups.
    duplicates = {i for group in groups or () if features[group[0], 6] > 0 and
                  category(boxes[group[0]]) in ("car", "pedestrian") and
                  np.linalg.norm(np.subtract(boxes[group[0]]["center"][:2], ego_xy)) <= 30.
                  for i in group[1:]}
    scores = expit(features @ weights)
    fused, confirmed = [], []
    for i, (box, feature, score) in enumerate(zip(boxes, features, scores, strict=True)):
        if i in duplicates:
            continue
        if feature[6] > 0 and box["confidence"] >= .35:
            confirmed.append(box)
        if (category(box) not in ("car", "pedestrian") or not feature[5]
                or np.linalg.norm(np.subtract(box["center"][:2], ego_xy)) > 30.):
            score = box["confidence"]
        if views is not None:
            box = dict(box, camera_evidence=views[i],
                       camera_recovered=bool(views[i] and box["confidence"] < .35 <= score))
        fused.append({**box, "confidence": float(score)})
    return fused, confirmed


def load_weights():
    model = read_json(WEIGHTS)
    weights = np.asarray(model["coefficients"], dtype=float)
    if (model["features"] != list(FEATURES) or weights.shape != (len(FEATURES),)
            or not np.isfinite(weights).all()):
        raise ValueError("Incompatible fusion score model")
    return weights


def train(args):
    if __package__:
        from .sensor_fault_ab import read_scene
    else:
        from sensor_fault_ab import read_scene
    manifest = args.recording / "frames.jsonl"
    content = manifest.read_bytes()
    features, labels = [], []
    cv2.setNumThreads(4)
    args.cache.mkdir(parents=True, exist_ok=True)
    for scene in nusc.MINI_TRAIN:
        frames, truth = read_scene(manifest, content, scene)
        native = native_boxes(args.cache, frames, args.runner, args.python_root, args.detector_config)
        with install_lock(args.cache / ".lock", wait=True):
            detector = detect_frames(args.cache, frames)
        for frame, boxes, targets in zip(frames, native["boxes"], truth, strict=True):
            world = np.asarray(frame["world_from_lidar"])
            ego = np.asarray(frame["world_from_ego"])[:2, 3]
            candidates, points = [], []
            for box in sorted(boxes, key=lambda item: -item["confidence"]):
                xy = world[:2, :3] @ box["center"] + world[:2, 3]
                if box["class_name"] in ("car", "person") and np.linalg.norm(xy - ego) <= 30:
                    candidates.append(box)
                    points.append(dict(kind=box["class_name"], xy=xy))
            matches = match_centers(targets, points)[2]
            positive = {j for _, j in matches}
            for i, row in enumerate(model_features(candidates, frame["cameras"])):
                if row[5]:
                    features.append(row)
                    labels.append(int(i in positive))
    x, y = np.asarray(features), np.asarray(labels)
    if not len(x) or len(set(labels)) != 2:
        raise ValueError("Training needs matched and unmatched visible LiDAR proposals")

    def loss(w):
        logits = x @ w
        penalty = w.copy()
        penalty[0] = 0
        return (np.logaddexp(0, logits).sum() - y @ logits + .5 * penalty @ penalty,
                x.T @ (expit(logits) - y) + penalty)

    result = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 500})
    if not result.success:
        raise RuntimeError(result.message)
    write_json(args.output, dict(features=FEATURES, coefficients=result.x.tolist(), scenes=nusc.MINI_TRAIN,
                                 proposals=len(y), positives=int(y.sum()), yolox_sha256=detector,
                                 detector="Autoware CenterPoint tiny v4.1", range_m=30.))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    for name in ("cache", "runner", "python-root", "detector-config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    train(parser.parse_args())
