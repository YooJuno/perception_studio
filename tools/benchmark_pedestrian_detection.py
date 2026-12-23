"""Compare pedestrian detectors on the same recorded nuScenes keyframes before tracking."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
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
    from .fusion_comparison import summarize_report
    from .fusion_recovery import recover
    from .fusion_routing import SparseRouter, load_router
    from .fusion_scores import load_weights, rescore
    from .fusion_sweeps import preceding_sweeps
    from .fusion_tracker import transform_box
    from .nuscenes_labels import labeled_box
    from .nuscenes_pedestrian_diagnostics import DetectionSlices, attributes_by_target, scene_attributes
    from .pedestrian_depth_detection import recover_missed_depths
    from .pedestrian_label_recovery import prepare_sweeps
    from .pedestrian_mask_detection import crop_requests, new_pedestrians
    from .pedestrian_sparse_depth import recover_sparse_depths
    from .sensor_fault_ab import read_scene
else:
    import driving_perception as driving
    from driving_inference_cache import InferenceCache
    from driving_rfdetr import RfDetrPedestrians
    from fusion_comparison import summarize_report
    from fusion_recovery import recover
    from fusion_routing import SparseRouter, load_router
    from fusion_scores import load_weights, rescore
    from fusion_sweeps import preceding_sweeps
    from fusion_tracker import transform_box
    from nuscenes_labels import labeled_box
    from nuscenes_pedestrian_diagnostics import DetectionSlices, attributes_by_target, scene_attributes
    from pedestrian_depth_detection import recover_missed_depths
    from pedestrian_label_recovery import prepare_sweeps
    from pedestrian_mask_detection import crop_requests, new_pedestrians
    from pedestrian_sparse_depth import recover_sparse_depths
    from sensor_fault_ab import read_scene


RANGE_M = 30.
DISTANCES = (.5, 1., 2.)
TRANSFUSION_SCORE = .25
METHODS = ("yolox_fusion", "rfdetr_box_fusion", "rfdetr_mask_lidar")
LIDAR_BASELINES = ("centerpoint_lidar", "transfusion_lidar")
DEPTH_METHOD = "rfdetr_depth_lidar"
FOREGROUND_METHOD = "rfdetr_foreground_lidar"
SPARSE_METHOD = "rfdetr_sparse_lidar"
LEGACY_DEPTH_SCORE = .66
DEPTH_REVIEW = {"fusion": (METHODS[2], "RF-DETR masks + LiDAR"),
                "candidate": (DEPTH_METHOD, "RF-DETR masks + LiDAR depth hypotheses")}
SPARSE_REVIEW = {"fusion": (DEPTH_METHOD, "Previous depth hypotheses"),
                 "candidate": (SPARSE_METHOD, "Foreground check + sparse LiDAR")}
LIDAR_REVIEW = {"lidar": (LIDAR_BASELINES[0], "CenterPoint Tiny"),
                "candidate": (LIDAR_BASELINES[1], "Autoware TransFusion LiDAR")}
DEPTH_THRESHOLDS = (.35, .55, .60, .62, .64, .66, .68, .70, .72, .74, .76, .78, .80, .84, .88, .92, 1.)
SPARSE_THRESHOLDS = (.35, .45, .50, .52, .54, .56, .58, .60, .62, .64, .66, .68, .70, .72, .74, .78, .84, .90, 1.)
SOURCES = ("benchmark_pedestrian_detection.py", "driving_rfdetr.py", "pedestrian_mask_detection.py",
           "pedestrian_depth_detection.py", "pedestrian_sparse_depth.py", "nuscenes_pedestrian_diagnostics.py",
           "fusion_recovery.py",
           "fusion_scores.py", "fusion_routing.py", "fusion_routing.json", "fusion_scores.json",
           "fusion_sweeps.py", "pedestrian_label_recovery.py", "driving_frustum.py", "fusion_visibility.py")


def source_hashes():
    directory = Path(__file__).resolve().parent
    return {name: sha256((directory / name).read_bytes()).hexdigest() for name in SOURCES}


def fusion(boxes, views, weights, router, frame, points):
    ego = np.linalg.solve(frame["world_from_lidar"], frame["world_from_ego"])[:2, 3]
    candidates = [dict(box, id=f"lidar-{i}", camera_evidence=[], camera_recovered=False)
                  for i, box in enumerate(boxes)]
    rescored, _ = rescore(candidates, views, weights, ego, global_assignment=True, include_evidence=True)
    return recover(frame, rescored, views, ego, points=points, router=router)


def scored_boxes(boxes, frame, threshold=driving.LIDAR_SCORE):
    world = frame["world_from_lidar"]
    ego = frame["world_from_ego"][:2, 3]
    keep = [transform_box(box, world) for box in boxes if box["confidence"] >= threshold]
    return [box for box in keep if np.linalg.norm(np.subtract(box["center"][:2], ego)) <= RANGE_M]


def pairs_for_distance(targets, boxes, threshold):
    if not targets or not boxes:
        return []
    distances = cdist([target["xy"] for target in targets], [box["center"][:2] for box in boxes])
    # First maximize the count of valid matches, then minimize their total center error.
    bonus = min(distances.shape) + 1.
    scores = np.where(distances < threshold, bonus - distances / threshold, 0.)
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


def depth_operating_point(args, sources):
    if args.depth_calibration is None:
        return None
    report = json.loads(args.depth_calibration.read_text(encoding="utf-8"))
    if (report["type"] != "PedestrianDetectionBenchmark" or report["source_sha256"] != sources or
            report["rfdetr_crop_limit"] != args.crop_limit or report.get("depth_sweeps") != args.depth_sweeps or
            report.get("frame_limit") is not None or
            set(args.scene) & report["scenes"].keys()):
        raise ValueError("Depth calibration needs the same benchmark and disjoint complete scenes.")
    budget = report["metrics"][METHODS[2]]["1.0"]["fp"]
    eligible = [(float(threshold), row["1.0"]) for threshold, row in report["depth_threshold_curve"].items()
                if row["1.0"]["fp"] <= budget]
    score, selected = max(eligible, key=lambda item: (item[1]["tp"], -item[1]["fp"], item[0]))
    return dict(minimum_score=score, scenes=list(report["scenes"]), baseline_fp_budget=budget,
                calibration_tp=selected["tp"], calibration_fp=selected["fp"],
                calibration_sha256=sha256(args.depth_calibration.read_bytes()).hexdigest())


def sparse_operating_point(args, sources, lidar, camera):
    if args.sparse_calibration is None:
        return None
    payload = args.sparse_calibration.read_bytes()
    report = json.loads(payload)
    model = {key: value for key, value in lidar.items() if key != "python"}
    if (report["type"] != "PedestrianDetectionBenchmark" or report["source_sha256"] != sources or
            report["rfdetr_crop_limit"] != args.crop_limit or report.get("depth_sweeps") != args.depth_sweeps or
            report.get("frame_limit") is not None or set(args.scene) & report["scenes"].keys() or
            report.get("camera_candidate") != camera or
            {key: value for key, value in report["lidar"].items() if key != "python"} != model):
        raise ValueError("Sparse calibration needs the same models and settings on disjoint complete scenes.")
    budget = report["metrics"][FOREGROUND_METHOD]["1.0"]["fp"]
    eligible = [(float(score), row) for score, row in report["sparse_threshold_curve"].items()
                if row["fp"] <= budget]
    threshold, counts = max(eligible, key=lambda item: (item[1]["tp_1_to_3_returns"], item[1]["tp"],
                                                        -item[1]["fp"], item[0]))
    return dict(minimum_score=threshold, scenes=list(report["scenes"]), foreground_fp_budget=budget,
                development_counts=counts, calibration_sha256=sha256(payload).hexdigest())


def submission_boxes(boxes, token):
    return [dict(sample_token=token, translation=box["center"], size=[box["size"][1], box["size"][0], box["size"][2]],
                 rotation=[box["orientation_xyzw"][3], *box["orientation_xyzw"][:3]], velocity=[0., 0.],
                 detection_name=box["class_name"], detection_score=box["confidence"], attribute_name="")
            for box in boxes]


def review_frame(frame, target, annotations, states, methods):
    lidar_from_world = np.linalg.inv(frame["world_from_lidar"])
    labels = [dict(labeled_box(annotations[row["id"]], lidar_from_world), class_name="pedestrian") for row in target]
    result = dict(scene=frame["scene"], sample_token=frame["sample_token"], timestamp_ns=frame["timestamp_ns"],
                  timestamp_domain=frame["timestamp_domain"], world_from_lidar=frame["world_from_lidar"].ravel().tolist(),
                  dataset=labels)
    for mode, (method, _) in methods.items():
        matches, world = states[method]
        by_box = {index: (identity, error) for identity, (index, error) in matches.items()}
        boxes = []
        for index, prediction in enumerate(world):
            local = transform_box(prediction, lidar_from_world)
            evidence = {hit["camera"]: hit for hit in local.get("camera_evidence", ())}
            box = {key: local[key] for key in ("class_name", "center", "size", "orientation_xyzw", "confidence")}
            box.update(id=f"pedestrian-{index}", false_positive=index not in by_box,
                       camera_recovered=local.get("camera_recovered", False), camera_evidence=list(evidence.values()))
            if index in by_box:
                box["matched_label_id"], box["center_error_m"] = by_box[index]
            boxes.append(box)
        result[mode] = dict(boxes=boxes, missed_ids=[label["id"] for label in labels if label["id"] not in matches])
    return result


def review_document(rows, methods, release, threshold):
    sources = dict(dataset="Prepared nuScenes pedestrian labels", **{mode: name for mode, (_, name) in methods.items()})
    summary = summarize_report(rows, methods, ("pedestrian",))
    summary["scope"] = "Pedestrians within 30 m · 1 m one-to-one center matching"
    return dict(type="CameraLidarDetectionComparison", schema_version=1, dataset="nuscenes", release=release,
                coordinates="lidar_flu", units="meters", match_distance_m=1., score_threshold=threshold,
                sources=sources, frames=rows, summary=summary)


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
    methods = METHODS + (LIDAR_BASELINES if args.include_transfusion else ()) + ((DEPTH_METHOD,) if args.depth_hypotheses else ())
    calibration = depth_operating_point(args, sources)
    depth_minimum = calibration["minimum_score"] if calibration else driving.LIDAR_SCORE
    sparse_calibration = sparse_operating_point(args, sources, lidar.key, model.identity)
    if args.sparse_depth:
        methods += (FOREGROUND_METHOD, SPARSE_METHOD)
        depth_minimum = LEGACY_DEPTH_SCORE
    sparse_minimum = sparse_calibration["minimum_score"] if sparse_calibration else driving.LIDAR_SCORE
    transfusion = driving.RecordingLidar(args.detector_config, args.python_root, args.native_dir, 1, "transfusion",
                                         driving.ADAPTIVE_SCORE, cache) if args.include_transfusion else None
    metrics = {method: Metrics() for method in methods}
    slices = {method: DetectionSlices() for method in methods}
    depth_curve = {threshold: Metrics() for threshold in DEPTH_THRESHOLDS} if args.depth_hypotheses else {}
    sparse_curve = {threshold: defaultdict(int) for threshold in SPARSE_THRESHOLDS} if args.sparse_depth else {}
    scene_results, examples, false_additions = {}, [], []
    slices_by_scene = {}
    depth_review, lidar_review, sparse_review = {}, {}, {}
    submissions = {method: {} for method in methods}
    cold, crop_cold, hits = [], [], defaultdict(int)
    fusion_ms = {method: [] for method in methods}
    providers = defaultdict(set)
    try:
        with ThreadPoolExecutor(max_workers=args.camera_workers) as pool:
            for scene in args.scene:
                raw, truth = read_scene(args.recording, data, scene)
                frames = driving.load_recording(args.recording, scene)
                if [frame["frame"] for frame in frames] != [frame["frame"] for frame in raw]:
                    raise ValueError("Prepared frames and evaluation labels cover different sequences.")
                annotations = scene_attributes(args.recording, scene, frames) if args.depth_hypotheses else {}
                histories = preceding_sweeps(args.recording, frames, count=args.depth_sweeps,
                                             max_age_ns=220_000_000) if args.depth_sweeps else None
                routers = [SparseRouter(load_router()), SparseRouter(load_router())]
                scene_metrics = {method: Metrics() for method in methods}
                scene_slices = {method: DetectionSlices() for method in methods} if args.sparse_depth else {}
                for i, (frame, target) in enumerate(zip(frames[:args.limit], truth[:args.limit], strict=True), 1):
                    target = [label for label in target if label["kind"] == "person"]
                    base_views, alt_views, mask_views = [], [], []
                    points = driving.read_points(frame)
                    payload, lidar_hit = lidar.infer(frame, i)
                    hits["lidar"] += lidar_hit
                    providers["centerpoint"].add(payload["provider"])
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
                    mask_boxes = baseline_boxes + scored_boxes(added, frame)
                    other_classes = [box for box in baseline_boxes if box["class_name"] != "pedestrian"]
                    variants = dict(zip(METHODS, (baseline_boxes, scored_boxes(b, frame), mask_boxes), strict=True))
                    attributes = None
                    if args.depth_hypotheses:
                        low = [box for box in scored_boxes(boxes, frame, driving.ADAPTIVE_SCORE)
                               if box["class_name"] == "pedestrian"]
                        associations = {target[index]["id"] for index, _, _ in pairs_for_distance(target, low, 1.)}
                        attributes = attributes_by_target(frame, target, annotations[frame["sample_token"]], associations)
                        started = perf_counter()
                        history = histories[i - 1] if histories is not None else ()
                        sweeps = prepare_sweeps(frame, history) if len(history) >= 2 else ()
                        recovered = recover_missed_depths(frame, points, a + added, boxes, mask_views,
                                                          sweeps=sweeps, inspect=True)
                        fusion_ms[DEPTH_METHOD].append(fusion_ms[METHODS[2]][-1] + 1000 * (perf_counter() - started))
                        variants[DEPTH_METHOD] = mask_boxes + scored_boxes(recovered, frame, depth_minimum)
                        mask_people = [box for box in mask_boxes if box["class_name"] == "pedestrian"]
                        depth_world = scored_boxes(recovered, frame)
                        for threshold, measure in depth_curve.items():
                            measure.add(target, mask_people + [box for box in depth_world if box["confidence"] >= threshold])
                        if args.sparse_depth:
                            foreground = [box for box in recovered if box["confidence"] >= depth_minimum and
                                          not box["occluded_depth"]]
                            start = perf_counter()
                            fixed = [box for box in a + added if box["confidence"] >= driving.LIDAR_SCORE] + foreground
                            sparse = recover_sparse_depths(frame, points, fixed, mask_views, sweeps, inspect=True)
                            foreground_world = scored_boxes(foreground, frame, depth_minimum)
                            sparse_world = scored_boxes(sparse, frame)
                            variants[FOREGROUND_METHOD] = mask_boxes + foreground_world
                            variants[SPARSE_METHOD] = variants[FOREGROUND_METHOD] + [
                                box for box in sparse_world if box["confidence"] >= sparse_minimum]
                            fusion_ms[FOREGROUND_METHOD].append(fusion_ms[DEPTH_METHOD][-1])
                            fusion_ms[SPARSE_METHOD].append(fusion_ms[DEPTH_METHOD][-1] + 1000 * (perf_counter() - start))
                            protected = mask_people + foreground_world
                            for threshold, counts in sparse_curve.items():
                                selected = protected + [box for box in sparse_world if box["confidence"] >= threshold]
                                pairs = pairs_for_distance(target, selected, 1.)
                                counts["tp"] += len(pairs)
                                counts["fp"] += len(selected) - len(pairs)
                                counts["tp_1_to_3_returns"] += sum(
                                    attributes[target[index]["id"]]["lidar_returns"] == "1–3" for index, _, _ in pairs)
                    if transfusion is not None:
                        fusion_ms["centerpoint_lidar"].append(payload["model_ms"])
                        variants["centerpoint_lidar"] = scored_boxes(boxes, frame)
                        other, cached = transfusion.infer(frame, i)
                        hits["transfusion"] += cached
                        providers["transfusion"].add(other["provider"])
                        fusion_ms["transfusion_lidar"].append(other["model_ms"])
                        native = driving.decode_boxes(frame, np.asarray(other["raw"], dtype=float).reshape(-1, 9))
                        variants["transfusion_lidar"] = scored_boxes(native, frame, TRANSFUSION_SCORE)
                    for method, proposals in variants.items():
                        accepted = [box for box in proposals if box["class_name"] == "pedestrian"]
                        states[method] = (scene_metrics[method].add(target, accepted), accepted)
                        metrics[method].add(target, accepted)
                        if attributes is not None:
                            slices[method].add(attributes, states[method][0])
                            if args.sparse_depth:
                                scene_slices[method].add(attributes, states[method][0])
                        token = frame["sample_token"]
                        submissions[method][token] = submission_boxes(
                            proposals if method in LIDAR_BASELINES else other_classes + accepted, token)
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
                    if args.depth_hypotheses:
                        annotations_for_frame = annotations[frame["sample_token"]]
                        depth_review[frame["frame"]] = review_frame(frame, target, annotations_for_frame, states,
                                                                     DEPTH_REVIEW)
                        if transfusion is not None:
                            lidar_review[frame["frame"]] = review_frame(frame, target, annotations_for_frame, states,
                                                                         LIDAR_REVIEW)
                        depth_matches, depth_boxes = states[DEPTH_METHOD]
                        used = {position for position, _ in depth_matches.values()}
                        for index, box in enumerate(depth_boxes):
                            if index not in used and box.get("depth_hypothesis"):
                                false_additions.append(dict(scene=scene, position=i, frame=frame["frame"],
                                    method=DEPTH_METHOD, detection=box["id"], score=box["confidence"],
                                    depth_review=box["depth_review"],
                                    camera_support=box["camera_evidence"]))
                        for identity in sorted(depth_matches.keys() - matched_new.keys()):
                            index, error = depth_matches[identity]
                            box = depth_boxes[index]
                            if box.get("depth_hypothesis"):
                                examples.append(dict(scene=scene, position=i, frame=frame["frame"], target=identity,
                                    method=DEPTH_METHOD, error_m=error, score=box["confidence"],
                                    depth_review=box["depth_review"],
                                    attributes=attributes[identity], camera_support=box["camera_evidence"]))
                        if args.sparse_depth:
                            sparse_review[frame["frame"]] = review_frame(frame, target, annotations_for_frame, states,
                                                                          SPARSE_REVIEW)
                            sparse_matches, sparse_boxes = states[SPARSE_METHOD]
                            used = {index for index, _ in sparse_matches.values()}
                            for index, box in enumerate(sparse_boxes):
                                if index not in used and box.get("depth_route") == "sparse":
                                    false_additions.append(dict(scene=scene, position=i, frame=frame["frame"],
                                        method=SPARSE_METHOD, score=box["confidence"], depth_review=box["depth_review"],
                                        camera_support=box["camera_evidence"]))
                            for identity, (index, error) in sparse_matches.items():
                                box = sparse_boxes[index]
                                if box.get("depth_route") == "sparse" and identity not in matched_new:
                                    examples.append(dict(scene=scene, position=i, frame=frame["frame"], target=identity,
                                        method=SPARSE_METHOD, error_m=error, score=box["confidence"],
                                        depth_review=box["depth_review"], attributes=attributes[identity],
                                        camera_support=box["camera_evidence"]))
                    print(f"{scene} {i}/{len(frames[:args.limit])} · {len(added)} mask-supported additions", flush=True)
                scene_results[scene] = {method: measure.summary() for method, measure in scene_metrics.items()}
                if args.sparse_depth:
                    slices_by_scene[scene] = {method: measure.summary() for method, measure in scene_slices.items()}
    finally:
        lidar.close()
        if transfusion is not None:
            transfusion.close()
    if sha256(args.recording.read_bytes()).digest() != sha256(data).digest():
        raise ValueError("The recording manifest changed during inference.")
    if source_hashes() != sources:
        raise ValueError("The benchmark implementation changed during inference.")
    meta = dict(use_camera=True, use_lidar=True, use_radar=False, use_map=False, use_external=True)
    report = dict(type="PedestrianDetectionBenchmark", schema_version=1, recording_sha256=sha256(data).hexdigest(),
                  frames=len(submissions[METHODS[0]]), range_m=RANGE_M, minimum_score=driving.LIDAR_SCORE,
                  source_sha256=sources, frame_limit=args.limit,
                  truth="prepared_nuscenes_pedestrian_labels", matching="one_to_one_horizontal_center",
                  lidar=lidar.key, baseline=yolo_key, camera_candidate=model.identity,
                  cache_hits=dict(hits), rfdetr_uncached_cameras=len(cold),
                  rfdetr_uncached_median_ms=float(np.median(cold)) if cold else None,
                  rfdetr_crop_limit=args.crop_limit, rfdetr_uncached_crops=len(crop_cold),
                  rfdetr_uncached_crop_median_ms=float(np.median(crop_cold)) if crop_cold else None,
                  fusion_median_ms={method: float(np.median(times)) for method, times in fusion_ms.items()},
                  scenes=scene_results, metrics={key: value.summary() for key, value in metrics.items()},
                  recovered=examples, false_additions=false_additions)
    if args.depth_hypotheses:
        report.update(depth_minimum_score=depth_minimum, depth_calibration=calibration, depth_sweeps=args.depth_sweeps,
                      depth_threshold_curve={str(threshold): measure.summary() for threshold, measure in depth_curve.items()},
                      target_slices={method: measure.summary() for method, measure in slices.items()})
    if transfusion is not None:
        report.update(transfusion=transfusion.key, transfusion_minimum_score=TRANSFUSION_SCORE,
                      lidar_providers={name: sorted(values) for name, values in providers.items()})
    if args.sparse_depth:
        report.update(sparse_minimum_score=sparse_minimum, sparse_calibration=sparse_calibration,
                      sparse_threshold_curve=sparse_curve, target_slices_by_scene=slices_by_scene)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pedestrian-detection-", dir=args.output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        for name, rows in submissions.items():
            driving.atomic_json(stage / f"{name}.json",
                                {"meta": dict(meta, use_camera=name not in LIDAR_BASELINES), "results": rows})
        if depth_review:
            release = json.loads((args.recording.parent / "import.json").read_text(encoding="utf-8"))["source"]["release"]
            driving.atomic_json(stage / "depth-review.json", review_document(depth_review, DEPTH_REVIEW, release,
                                                                            driving.LIDAR_SCORE))
            if lidar_review:
                driving.atomic_json(stage / "lidar-review.json", review_document(lidar_review, LIDAR_REVIEW, release,
                                                                                TRANSFUSION_SCORE))
            if sparse_review:
                driving.atomic_json(stage / "sparse-review.json", review_document(sparse_review, SPARSE_REVIEW, release,
                                                                                  driving.LIDAR_SCORE))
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
    parser.add_argument("--depth-hypotheses", action="store_true", help="Test recovery without a raw CenterPoint proposal.")
    parser.add_argument("--depth-sweeps", type=int, choices=range(4), default=0,
                        help="Number of recent LiDAR sweeps to consider for depth recovery.")
    parser.add_argument("--depth-calibration", type=Path, help="Benchmark on disjoint development scenes for the false-positive budget.")
    parser.add_argument("--sparse-depth", action="store_true",
                        help="Check foreground ownership and refine boxes with one to three measured returns.")
    parser.add_argument("--sparse-calibration", type=Path, help="Sparse thresholds from disjoint complete scenes.")
    parser.add_argument("--include-transfusion", action="store_true", help="Compare CenterPoint and Autoware TransFusion LiDAR.")
    parser.add_argument("--limit", type=int, help="Score the first N frames per scene.")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or len(set(args.scene)) != len(args.scene):
        parser.error("Use a positive limit and distinct scenes.")
    if (args.depth_calibration or args.depth_sweeps) and not args.depth_hypotheses:
        parser.error("Enable depth hypotheses to use previous sweeps or a calibration report.")
    if args.sparse_depth and (args.depth_sweeps < 2 or args.depth_calibration):
        parser.error("Sparse depth compares to the fixed previous operating point and requires 2–3 previous sweeps.")
    if args.sparse_calibration and not args.sparse_depth:
        parser.error("Enable sparse depth to use a sparse calibration report.")
    try:
        benchmark(args)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Pedestrian detection comparison: {error}\n")


if __name__ == "__main__":
    main()
