"""Compare three pedestrian detectors on the same recorded nuScenes keyframes before tracking."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

if __package__:
    from . import driving_perception as driving
    from .driving_inference_cache import InferenceCache
    from .driving_rfdetr import RfDetrPedestrians
    from .fusion_recovery import recover
    from .fusion_routing import SparseRouter, load_router
    from .fusion_scores import load_weights, rescore
    from .fusion_tracker import transform_box
    from .pedestrian_mask_detection import crop_requests, new_pedestrians
    from .sensor_fault_ab import read_scene
else:
    import driving_perception as driving
    from driving_inference_cache import InferenceCache
    from driving_rfdetr import RfDetrPedestrians
    from fusion_recovery import recover
    from fusion_routing import SparseRouter, load_router
    from fusion_scores import load_weights, rescore
    from fusion_tracker import transform_box
    from pedestrian_mask_detection import crop_requests, new_pedestrians
    from sensor_fault_ab import read_scene


RANGE_M = 30.
DISTANCES = (.5, 1., 2.)
METHODS = ("yolox_fusion", "rfdetr_box_fusion", "rfdetr_mask_lidar")
SOURCES = ("benchmark_pedestrian_detection.py", "driving_rfdetr.py", "pedestrian_mask_detection.py",
           "fusion_recovery.py", "fusion_scores.py", "fusion_routing.py", "fusion_routing.json", "fusion_scores.json")


def source_hashes():
    directory = Path(__file__).resolve().parent
    return {name: sha256((directory / name).read_bytes()).hexdigest() for name in SOURCES}


def fusion(boxes, views, weights, router, frame, points):
    ego = np.linalg.solve(frame["world_from_lidar"], frame["world_from_ego"])[:2, 3]
    candidates = [dict(box, id=f"lidar-{i}", camera_evidence=[], camera_recovered=False)
                  for i, box in enumerate(boxes)]
    rescored, _ = rescore(candidates, views, weights, ego, global_assignment=True, include_evidence=True)
    return recover(frame, rescored, views, ego, points=points, router=router)


def scored_boxes(boxes, frame):
    world = frame["world_from_lidar"]
    ego = frame["world_from_ego"][:2, 3]
    keep = [transform_box(box, world) for box in boxes if box["confidence"] >= driving.LIDAR_SCORE]
    return [box for box in keep if np.linalg.norm(np.subtract(box["center"][:2], ego)) <= RANGE_M]


def pairs_for_distance(targets, boxes, threshold):
    if not targets or not boxes:
        return []
    distances = cdist([target["xy"] for target in targets], [box["center"][:2] for box in boxes])
    # First maximize the count of valid matches, then minimize their total center error.
    bonus = min(distances.shape) + 1.
    scores = np.where(distances <= threshold, bonus - distances / threshold, 0.)
    return [(i, j, float(distances[i, j])) for i, j in zip(*linear_sum_assignment(scores, maximize=True))
            if scores[i, j] > 0.]


class Metrics:
    def __init__(self):
        self.truth = self.predictions = 0
        self.errors = {str(distance): [] for distance in DISTANCES}

    def add(self, targets, boxes):
        self.truth += len(targets)
        self.predictions += len(boxes)
        one_meter = {}
        for limit in DISTANCES:
            pairs = pairs_for_distance(targets, boxes, limit)
            self.errors[str(limit)].extend(error for _, _, error in pairs)
            if limit == 1:
                one_meter = {targets[i]["id"]: (j, error) for i, j, error in pairs}
        return one_meter

    def summary(self):
        result = {}
        for threshold, errors in self.errors.items():
            hits = len(errors)
            result[threshold] = dict(tp=hits, fp=self.predictions - hits, fn=self.truth - hits,
                                     precision=hits / self.predictions if self.predictions else None,
                                     recall=hits / self.truth if self.truth else None,
                                     median_error_m=float(np.median(errors)) if hits else None)
        return result


def submission_boxes(boxes, token):
    return [dict(sample_token=token, translation=box["center"], size=[box["size"][1], box["size"][0], box["size"][2]],
                 rotation=[box["orientation_xyzw"][3], *box["orientation_xyzw"][:3]], velocity=[0., 0.],
                 detection_name=box["class_name"], detection_score=box["confidence"], attribute_name="")
            for box in boxes]


def benchmark(args):
    cv2.setNumThreads(1)
    data = args.recording.read_bytes()
    sources = source_hashes()
    if args.output.exists():
        raise FileExistsError(f"Choose a new detection comparison directory: {args.output}")
    model = RfDetrPedestrians(args.weights, threads=args.threads)
    cache = InferenceCache(args.inference_cache)
    yolo, yolo_key = driving.camera_detector("yolox_s", adaptive=True)
    sys.path.insert(0, str(args.python_root))
    lidar = driving.RecordingLidar(args.detector_config, args.python_root, args.native_dir, 1, "tiny",
                                   driving.ADAPTIVE_SCORE, cache)
    scores = load_weights()
    metrics = {method: Metrics() for method in METHODS}
    scene_results, examples, false_additions = {}, [], []
    submissions = {method: {} for method in METHODS}
    cold, crop_cold, hits = [], [], defaultdict(int)
    fusion_ms = {method: [] for method in METHODS}
    try:
        with ThreadPoolExecutor(max_workers=args.camera_workers) as pool:
            for scene in args.scene:
                raw, truth = read_scene(args.recording, data, scene)
                frames = driving.load_recording(args.recording, scene)
                if [frame["frame"] for frame in frames] != [frame["frame"] for frame in raw]:
                    raise ValueError("Prepared frames and evaluation labels cover different sequences.")
                routers = [SparseRouter(load_router()), SparseRouter(load_router())]
                scene_metrics = {method: Metrics() for method in METHODS}
                for i, (frame, target) in enumerate(zip(frames[:args.limit], truth[:args.limit], strict=True), 1):
                    target = [label for label in target if label["kind"] == "person"]
                    base_views, alt_views, mask_views = [], [], []
                    points = driving.read_points(frame)
                    payload, lidar_hit = lidar.infer(frame, i)
                    hits["lidar"] += lidar_hit
                    boxes = driving.decode_boxes(frame, np.asarray(payload["raw"], dtype=float).reshape(-1, 9))
                    prepared = pool.map(lambda cam: cache.get("camera", cam["image"],
                        dict(yolo_key, image_size=cam["image_size"]), lambda: yolo(cam)), frame["cameras"])
                    for camera, (old, yolo_hit) in zip(frame["cameras"], prepared, strict=True):
                        start = perf_counter()
                        new, mask_hit = cache.get("camera", camera["image"], dict(model.identity, image_size=camera["image_size"]),
                                                  lambda: model(camera))
                        if not mask_hit:
                            cold.append(1000 * (perf_counter() - start))
                        hits["yolox"] += yolo_hit
                        hits["rfdetr"] += mask_hit
                        baseline = [detector for detector in old if detector["class_name"] not in ("person", "pedestrian")]
                        base_views.append(dict(camera, detections=old))
                        alt_views.append(dict(camera, detections=baseline + new))
                        mask_views.append(dict(camera, detections=new))
                    start = perf_counter()
                    a = fusion(boxes, base_views, scores, routers[0], frame, points)
                    fusion_ms[METHODS[0]].append(1000 * (perf_counter() - start))
                    start = perf_counter()
                    b = fusion(boxes, alt_views, scores, routers[1], frame, points)
                    fusion_ms[METHODS[1]].append(1000 * (perf_counter() - start))
                    crops = []
                    for camera, roi, weak in crop_requests(frame, boxes, a, mask_views, args.crop_limit):
                        start = perf_counter()
                        detections, cached = cache.get("camera", camera["image"],
                            dict(model.identity, image_size=camera["image_size"], crop=roi), lambda: model(camera, roi))
                        if not cached:
                            crop_cold.append(1000 * (perf_counter() - start))
                        hits["rfdetr_crop"] += cached
                        crops.append((camera, weak, detections))
                    start = perf_counter()
                    added = new_pedestrians(frame, points, a, mask_views, alternate=b, crops=crops, inspect=True)
                    fusion_ms[METHODS[2]].append(fusion_ms[METHODS[0]][-1] + fusion_ms[METHODS[1]][-1] +
                                                  1000 * (perf_counter() - start))
                    states = {}
                    baseline_boxes = scored_boxes(a, frame)
                    other_classes = [box for box in baseline_boxes if box["class_name"] != "pedestrian"]
                    for method, proposals in zip(METHODS, (baseline_boxes, scored_boxes(b, frame),
                                                           baseline_boxes + scored_boxes(added, frame)), strict=True):
                        accepted = [box for box in proposals if box["class_name"] == "pedestrian"]
                        states[method] = (scene_metrics[method].add(target, accepted), accepted)
                        metrics[method].add(target, accepted)
                        token = frame["sample_token"]
                        submissions[method][token] = submission_boxes(other_classes + accepted, token)
                    matched_baseline = states[METHODS[0]][0]
                    matched_new, fused = states[METHODS[2]]
                    used_boxes = {index for index, _ in matched_new.values()}
                    for index, box in enumerate(fused):
                        if index in used_boxes or not box["id"].startswith("rfdetr-mask-"):
                            continue
                        false_additions.append(dict(scene=scene, position=i, frame=frame["frame"],
                                                   detection=box["id"], camera_support=box["camera_evidence"],
                                                   crop=box.get("mask_crop", False)))
                    for identity in sorted(matched_new.keys() - matched_baseline.keys()):
                        index, error = matched_new[identity]
                        box = fused[index]
                        examples.append(dict(scene=scene, position=i, frame=frame["frame"], target=identity,
                                             error_m=error, added_box=box["id"].startswith("rfdetr-mask-"),
                                             crop=box.get("mask_crop", False),
                                             camera_support=box["camera_evidence"],
                                             found_by_box_swap=identity in states[METHODS[1]][0]))
                    print(f"{scene} {i}/{len(frames[:args.limit])} · {len(added)} mask-supported additions", flush=True)
                scene_results[scene] = {method: measure.summary() for method, measure in scene_metrics.items()}
    finally:
        lidar.close()
    if sha256(args.recording.read_bytes()).digest() != sha256(data).digest():
        raise ValueError("The recording manifest changed during inference.")
    if source_hashes() != sources:
        raise ValueError("The benchmark implementation changed during inference.")
    meta = dict(use_camera=True, use_lidar=True, use_radar=False, use_map=False, use_external=True)
    report = dict(type="PedestrianDetectionBenchmark", schema_version=1, recording_sha256=sha256(data).hexdigest(),
                  frames=len(submissions[METHODS[0]]), range_m=RANGE_M, minimum_score=driving.LIDAR_SCORE,
                  source_sha256=sources,
                  truth="prepared_nuscenes_pedestrian_labels", matching="one_to_one_horizontal_center",
                  lidar=lidar.key, baseline=yolo_key, camera_candidate=model.identity,
                  cache_hits=dict(hits), rfdetr_uncached_cameras=len(cold),
                  rfdetr_uncached_median_ms=float(np.median(cold)) if cold else None,
                  rfdetr_crop_limit=args.crop_limit, rfdetr_uncached_crops=len(crop_cold),
                  rfdetr_uncached_crop_median_ms=float(np.median(crop_cold)) if crop_cold else None,
                  fusion_median_ms={method: float(np.median(times)) for method, times in fusion_ms.items()},
                  scenes=scene_results, metrics={key: value.summary() for key, value in metrics.items()},
                  recovered=examples, false_additions=false_additions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pedestrian-detection-", dir=args.output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        for name, rows in submissions.items():
            driving.atomic_json(stage / f"{name}.json", {"meta": meta, "results": rows})
        driving.atomic_json(stage / "benchmark.json", report)
        stage.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("--scene", action="append", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inference-cache", type=Path)
    parser.add_argument("--python-root", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--detector-config", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--camera-workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--crop-limit", type=int, choices=range(5), default=0, help="RF-DETR crop passes per keyframe.")
    parser.add_argument("--limit", type=int, help="Score the first N frames per scene.")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or len(set(args.scene)) != len(args.scene):
        parser.error("Use a positive limit and distinct scenes.")
    try:
        benchmark(args)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Pedestrian detection comparison: {error}\n")


if __name__ == "__main__":
    main()
