"""Compare fresh, causal fusion variants on identical sensor frames."""

import argparse
from collections import Counter, defaultdict
from math import dist
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .camera_cuboid_projection import image_box, project_image_box
    from .driving_classes import reference_class
    from .driving_evaluation import gather, observation_metadata, read_json, recording_frames, reference_directory
    from .driving_perception import CameraImageError, atomic_json, calibrated_views, read_calibrated_camera, read_points
    from .perception_data import box_corners
    from .static_scene import points_inside_boxes
    from .surround_metrics import match_centers
else:
    from camera_cuboid_projection import image_box, project_image_box
    from driving_classes import reference_class
    from driving_evaluation import gather, observation_metadata, read_json, recording_frames, reference_directory
    from driving_perception import CameraImageError, atomic_json, calibrated_views, read_calibrated_camera, read_points
    from perception_data import box_corners
    from static_scene import points_inside_boxes
    from surround_metrics import match_centers


MODELS = ("none", "yolox_s")
SWEEP_MODELS = ("yolox_s", "temporal_yolox_s")
MASK_MODELS = ("yolox_s", "rfdetr_causal")
PAIR_TITLES = {MODELS: ("LiDAR only", "Camera + LiDAR"),
               SWEEP_MODELS: ("Single-scan fusion", "Fusion + pedestrian sweeps"),
               MASK_MODELS: ("Single-scan fusion", "Fusion + RF-DETR masks")}
PAIR_OUTCOMES = {MODELS: ("lidar_only", "fusion_only"), SWEEP_MODELS: ("single_only", "sweeps_only"),
                 MASK_MODELS: ("single_only", "masks_only")}
RADIUS_M = 30.


class FrameMatches(NamedTuple):
    matches: dict
    switches: dict
    predictions: dict


def verify_pair(baseline, fusion):
    receipts = [read_json(run / "report.json") for run in (baseline, fusion)]
    pair = tuple(r["camera_model"] for r in receipts)
    if pair not in PAIR_TITLES:
        raise ValueError("Choose LiDAR-only → fusion or single-scan fusion → a pedestrian recovery model.")
    for receipt in receipts:
        if receipt.get("live_inference") is not True or any(receipt.get(key) != 0
                for key in ("lidar_cache_hits", "camera_cache_hits", "pair_cache_hits")):
            raise ValueError("Use fresh causal runs for both models.")
        if receipt.get("mask_cache_hits", 0) != 0:
            raise ValueError("Use freshly inferred RF-DETR masks for this comparison.")
    for key in ("lidar", "lidar_weights_sha256", "provider", "minimum_lidar_score", "recovery_lidar_score",
                "camera_offset_limit_ms"):
        if receipts[0][key] != receipts[1][key]:
            raise ValueError(f"The comparison changes {key} as well as camera fusion.")
    if pair == SWEEP_MODELS and (receipts[0]["camera"] != receipts[1]["camera"] or
                                 receipts[0].get("causal_pedestrian_sweeps", False) or
                                 receipts[1].get("causal_pedestrian_sweeps") is not True):
        raise ValueError("The sweep comparison needs identical camera weights and a causal sweep candidate.")
    if pair == MASK_MODELS and (receipts[0]["camera"] != receipts[1]["camera"] or
                                not receipts[1].get("pedestrian_mask_model")):
        raise ValueError("The mask comparison needs identical baseline camera weights and the RF-DETR receipt.")
    return receipts


def overlap_fraction(bounds, depth, rectangles, depths):
    closer = rectangles[depths < depth - .5]
    if not len(closer):
        return 0.
    intersection = np.maximum(0., np.minimum(bounds[2:], closer[:, 2:]) - np.maximum(bounds[:2], closer[:, :2]))
    return float(np.max(np.prod(intersection, axis=1)) / np.prod(bounds[2:] - bounds[:2]))


def visible_projections(boxes, cameras, targets):
    geometry = [(obj["id"], obj["center"], box_corners(obj)) for obj in boxes]
    views = {}
    for camera in cameras:
        projected = []
        transform = np.asarray(camera["T_camera_source"])
        for identity, center, corners in geometry:
            bounds = project_image_box(corners, camera)
            if bounds is not None:
                depth = float(transform[2, :3] @ center + transform[2, 3])
                projected.append((identity, bounds, depth))
        if not projected:
            continue
        rectangles = np.asarray([bounds for _, bounds, _ in projected])
        depths = np.asarray([depth for _, _, depth in projected])
        for identity, bounds, depth in projected:
            if identity not in targets:
                continue
            area = float(np.prod(bounds[2:] - bounds[:2]) / np.prod(camera["image_size"]))
            if identity in views and area <= views[identity]["projected_area"]:
                continue
            views[identity] = dict(camera=camera["camera_id"], projected_area=area, bounds=bounds.tolist(),
                                   nearer_overlap=overlap_fraction(bounds, depth, rectangles, depths))
    return views


def strata(distance, lidar_points, nearer_overlap):
    if lidar_points is None:
        density = "Unknown"
    elif lidar_points == 0:
        density = "0 returns"
    elif lidar_points <= 3:
        density = "1–3 returns"
    elif lidar_points <= 10:
        density = "4–10 returns"
    else:
        density = "11+ returns"
    if nearer_overlap is None:
        overlap = "No eligible projection"
    elif nearer_overlap >= .5:
        overlap = "50%+ overlap"
    elif nearer_overlap >= .1:
        overlap = "10–<50% overlap"
    else:
        overlap = "<10% overlap"
    return {"total": "Within 30 m", "distance": "0–<15 m" if distance < 15. else "15–30 m",
            "lidar_returns": density, "camera_box_overlap": overlap}


def frame_matches(targets, predictions, prior, last, *, switched_from=None):
    _, _, pairs = match_centers(targets, predictions, prior)
    matches = {targets[i]["id"]: predictions[j]["id"] for i, j in pairs}
    switches = {key: last[key] for key, identity in matches.items() if key in last and last[key] != identity}
    if switched_from is not None:
        switched_from.update(switches)
    if targets and predictions:
        prior.clear()
        prior.update(matches)
    last.update(matches)
    return matches, len(switches)


def differing_false_positives(baseline, candidate, baseline_only, candidate_only):
    """Associate remaining false positives with same-class center matching between runs."""
    _, _, paired = match_centers(baseline, candidate)
    for predictions, used, outcome, track in (
            (baseline, {i for i, _ in paired}, baseline_only, "baseline_track"),
            (candidate, {j for _, j in paired}, candidate_only, "candidate_track")):
        for i, prediction in enumerate(predictions):
            if i not in used:
                tracks = dict(baseline_track=None, candidate_track=None)
                tracks[track] = prediction["id"]
                yield dict(event="false_positive", kind=prediction["kind"], outcome=outcome, reference_id="",
                           lidar_points=None, coasting=prediction.get("coasting", False), **tracks), prediction["xy"]


def unscored_label_cases(sensor, labels):
    world = np.asarray(sensor["world_from_lidar"])
    return [(box, world[:2, :3] @ box["center"] + world[:2, 3])
            for box in labels if reference_class(sensor["dataset"], box["class_name"]) is None]


def nearby_unscored_label(xy, labels):
    # Close centers flag a possible taxonomy mismatch without changing the strict score.
    closest_distance = .5
    nearby = {}
    for label, center in labels:
        distance = dist(xy, center)
        if distance <= closest_distance:
            nearby = dict(unscored_label=dict(id=label["id"], class_name=label["class_name"], distance_m=distance))
            closest_distance = distance
    return nearby


def reference_returns(sensor, manifest, targets, labels, metadata):
    """Score sparse reference observations even when the dataset omits return counts."""
    counts = {target["id"]: metadata.get((sensor["frame"], target["id"]), {}).get("lidar_points") for target in targets}
    sources = {identity: "dataset" for identity, count in counts.items() if count is not None}
    missing = [box for box in labels if box["id"] in counts and counts[box["id"]] is None]
    cloud = sensor.get("cloud") or sensor.get("lidar")
    if not missing or not cloud:
        return counts, sources
    try:
        points = read_points(dict(sensor, cloud=manifest.parent / cloud))
    except (OSError, ValueError, KeyError):
        return counts, sources
    index = cKDTree(points)
    for box in missing:
        radius = np.linalg.norm(box["size"]) * .5
        sample = points[index.query_ball_point(box["center"], radius)]
        geometry = dict(center_m=box["center"], size_m=box["size"], orientation_xyzw=box["orientation_xyzw"])
        counts[box["id"]] = int(np.count_nonzero(points_inside_boxes(sample, [geometry], 0.)))
        sources[box["id"]] = "scan"
    return counts, sources


def comparison_cases(pair, location, targets, evidence, ego, scored, unscored):
    baseline, candidate = scored
    baseline_only, candidate_only = PAIR_OUTCOMES[pair]
    matches_a, switches_a, predictions_a = baseline
    matches_b, switches_b, predictions_b = candidate
    if pair != MODELS:
        matched_a, matched_b = set(matches_a.values()), set(matches_b.values())
        extra_a = [obj for key, obj in predictions_a.items() if key not in matched_a]
        extra_b = [obj for key, obj in predictions_b.items() if key not in matched_b]
        for change, xy in differing_false_positives(extra_a, extra_b, baseline_only, candidate_only):
            yield dict(change, **location, distance_m=dist(ego, xy), **nearby_unscored_label(xy, unscored))
    for target in targets:
        identity = target["id"]
        track_a, track_b = matches_a.get(identity), matches_b.get(identity)
        data = dict(**location, reference_id=identity, kind=target["kind"], distance_m=dist(ego, target["xy"]),
                    **evidence[identity])
        if (track_a is None) != (track_b is None):
            tracks = dict(lidar_track=track_a, fusion_track=track_b) if pair == MODELS else dict(
                baseline_track=track_a, candidate_track=track_b)
            predictions, track, outcome = ((predictions_b, track_b, candidate_only) if track_a is None else
                                           (predictions_a, track_a, baseline_only))
            yield dict(data, outcome=outcome, coasting=predictions[track].get("coasting", False), **tracks)
        if pair != MODELS:
            before_a, before_b = switches_a.get(identity), switches_b.get(identity)
            if (before_a is None) != (before_b is None):
                yield dict(data, event="id_switch", outcome=candidate_only if before_a is None else baseline_only,
                           baseline_track=track_a, candidate_track=track_b,
                           baseline_previous_track=before_a, candidate_previous_track=before_b)


def compare(data, frames, labels, manifest, pair=MODELS):
    metadata = observation_metadata(labels / "tracklets.jsonl")
    raw_by_index = dict(frames)
    positions = {index: position for position, (index, _) in enumerate(frames, start=1)}
    previous = {model: {} for model in pair}
    last = {model: {} for model in pair}
    measured_previous = {model: {} for model in pair}
    measured_last = {model: {} for model in pair}
    metrics = {model: Counter(matched=0, missed=0, false_positives=0, id_switches=0) for model in pair}
    measured_metrics = {model: Counter(matched=0, missed=0, false_positives=0, id_switches=0,
                                       sparse_pedestrian_observations=0, sparse_pedestrian_misses=0) for model in pair}
    baseline_only, candidate_only = PAIR_OUTCOMES[pair]
    breakdown = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    changes, measured_changes = [], []
    returns_coverage = Counter(dataset=0, scan=0, unknown=0)
    for row in data["frames"]:
        index = row["index"]
        sensor = raw_by_index[index]
        token = sensor["frame"]
        targets = [obj for obj in row["gt"] if dist(row["ego"], obj["xy"]) <= RADIUS_M]
        label_boxes = read_json(labels / token / "scene.json")["boxes"]
        returns, sources = reference_returns(sensor, manifest, targets, label_boxes, metadata)
        returns_coverage.update(sources.values())
        returns_coverage["unknown"] += len(targets) - len(sources)
        sparse_targets = {obj["id"] for obj in targets if obj["kind"] == "pedestrian" and
                          1 <= (returns[obj["id"]] or 0) <= 3}
        location = dict(frame_index=index, scene_frame=positions[index], frame=token, timestamp_ns=row["timestamp_ns"])
        displayed, current = [], []
        for model in pair:
            predictions = [obj for obj in row[model] if dist(row["ego"], obj["xy"]) <= RADIUS_M]
            switched_from = {}
            matches, switches = frame_matches(targets, predictions, previous[model], last[model],
                                             switched_from=switched_from)
            displayed.append(FrameMatches(matches, switched_from, {obj["id"]: obj for obj in predictions}))
            metrics[model].update(matched=len(matches), missed=len(targets) - len(matches),
                                  false_positives=len(predictions) - len(matches), id_switches=switches)
            measured = [obj for obj in predictions if not obj.get("coasting", False)]
            measured_from = {}
            seen, measured_switches = frame_matches(targets, measured, measured_previous[model], measured_last[model],
                                                     switched_from=measured_from)
            current.append(FrameMatches(seen, measured_from, {obj["id"]: obj for obj in measured}))
            measured_metrics[model].update(matched=len(seen), missed=len(targets) - len(seen),
                                           false_positives=len(measured) - len(seen), id_switches=measured_switches,
                                           sparse_pedestrian_observations=len(sparse_targets),
                                           sparse_pedestrian_misses=len(sparse_targets - seen.keys()))
        cameras = calibrated_views(sensor, manifest, sensor["timestamp_domain"], live=True)
        projected = visible_projections(label_boxes, cameras, {target["id"] for target in targets})
        evidence = {identity: dict(lidar_points=count, lidar_points_source=sources.get(identity),
                                   **projected.get(identity, {})) for identity, count in returns.items()}
        unscored = unscored_label_cases(sensor, label_boxes) if label_boxes and pair != MODELS else []
        changes.extend(comparison_cases(pair, location, targets, evidence, row["ego"], displayed, unscored))
        if pair != MODELS:
            measured_changes.extend(comparison_cases(pair, location, targets, evidence, row["ego"], current, unscored))
        for target in targets:
            identity = target["id"]
            baseline = displayed[0].matches.get(identity)
            fusion = displayed[1].matches.get(identity)
            if baseline is None:
                outcome = candidate_only if fusion is not None else "both_missed"
            else:
                outcome = "both_detected" if fusion is not None else baseline_only
            view = projected.get(identity, {})
            overlap = view.get("nearer_overlap")
            distance = dist(row["ego"], target["xy"])
            for dimension, bucket in strata(distance, returns[identity], overlap).items():
                for population in ("all", target["kind"]):
                    breakdown[population][dimension][bucket][outcome] += 1
    report = dict(metrics=metrics, measured_metrics=measured_metrics, breakdown=breakdown, changes=changes,
                  reference_lidar_count_sources=returns_coverage)
    if pair != MODELS:
        report["measured_changes"] = measured_changes
    return report


def render_case(case, frames, manifest, runs, destination):
    frame = frames[case["frame_index"]]
    cameras = calibrated_views(frame, manifest, frame["timestamp_domain"], live=True)
    camera = next(v for v in cameras if v["camera_id"] == case["camera"])
    try:
        image = read_calibrated_camera(camera)
    except CameraImageError:
        return False
    height, width = image.shape[:2]
    left, top, right, bottom = case["bounds"]
    center_x, center_y = (left + right) * .5, (top + bottom) * .5
    crop_width = min(width, max(240., (right - left) * 4, (bottom - top) * 5))
    crop_height = min(height, crop_width * .625)
    x0 = int(np.clip(center_x - crop_width * .5, 0, width - crop_width))
    y0 = int(np.clip(center_y - crop_height * .5, 0, height - crop_height))
    crop = image[y0:y0 + int(crop_height), x0:x0 + int(crop_width)]
    panel_width, panel_height = 640, 400
    header = 48
    base = cv2.resize(crop, (panel_width, panel_height), interpolation=cv2.INTER_LINEAR)
    reference_color, model_color = (70, 210, 255), (255, 188, 107)

    def outline(panel, bounds, color, weight):
        scale_x, scale_y = panel_width / crop.shape[1], panel_height / crop.shape[0]
        a = (round((bounds[0] - x0) * scale_x), round((bounds[1] - y0) * scale_y))
        b = (round((bounds[2] - x0) * scale_x), round((bounds[3] - y0) * scale_y))
        cv2.rectangle(panel, a, b, color, weight, cv2.LINE_AA)

    panels = []
    pair = tuple(runs)
    tracks = ((case["lidar_track"], case["fusion_track"]) if pair == MODELS
              else (case["baseline_track"], case["candidate_track"]))
    for model, title, track in zip(pair, PAIR_TITLES[pair], tracks, strict=True):
        panel = np.full((panel_height + header + 37, panel_width, 3), (30, 24, 21), dtype=np.uint8)
        content = panel[header:header + panel_height]
        content[:] = base
        outline(content, case["bounds"], reference_color, 5)
        status = "No matched box"
        if track is not None:
            decoded = read_json(runs[model] / "frames" / f"{case['frame_index']}.json")
            predicted = next(o for o in decoded["objects"] if int(o["id"]) == track)
            bounds = image_box(predicted, camera)
            if bounds is None:
                return False
            outline(content, bounds, model_color, 2)
            status = f"Track #{track}"
        cv2.putText(panel, title, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, .75, (244, 239, 229), 2, cv2.LINE_AA)
        capture = f"Frame {case['scene_frame']} | {case['camera']}"
        capture_width = cv2.getTextSize(capture, cv2.FONT_HERSHEY_SIMPLEX, .49, 1)[0][0]
        cv2.putText(panel, capture, (panel_width - capture_width - 16, 31), cv2.FONT_HERSHEY_SIMPLEX, .49,
                    (200, 196, 184), 1, cv2.LINE_AA)
        cv2.putText(panel, status, (16, header + panel_height + 24), cv2.FONT_HERSHEY_SIMPLEX, .54,
                    model_color if track is not None else (220, 214, 207), 1, cv2.LINE_AA)
        cv2.putText(panel, "Official 3D annotation", (panel_width - 222, header + panel_height + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, reference_color, 1, cv2.LINE_AA)
        panels.append(panel)
    gutter = np.full((panels[0].shape[0], 6, 3), (60, 52, 46), dtype=np.uint8)
    if not cv2.imwrite(str(destination), np.hstack((panels[0], gutter, panels[1]))):
        raise OSError(f"Could not write comparison image: {destination}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--baseline", "--lidar", required=True, type=Path)
    parser.add_argument("--candidate", "--fusion", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        manifest = args.manifest.resolve(strict=True)
        baseline, candidate = (args.baseline.resolve(strict=True), args.candidate.resolve(strict=True))
        lidar, fusion = verify_pair(baseline, candidate)
        pair = lidar["camera_model"], fusion["camera_model"]
        runs = dict(zip(pair, (baseline, candidate), strict=True))
        data = gather(manifest, args.scene, runs.values())
        frames, digest = recording_frames(manifest, args.scene)
        labels = reference_directory(manifest, args.scene, data["dataset"], digest)
        report = compare(data, frames, labels, manifest, pair)
        if pair != MODELS:
            for changes in (report["changes"], report["measured_changes"]):
                changes.sort(key=lambda item: (item["kind"] != "pedestrian",
                             not (item["lidar_points"] is not None and 1 <= item["lidar_points"] <= 3), item["scene_frame"]))
        camera_views = Counter(read_json(candidate / "frames" / f"{index}.json")["camera_views"] for index, _ in frames)
        report.update(type="DrivingFusionComparison", schema_version=1, scene=args.scene, dataset=data["dataset"],
                      manifest_sha256=digest, reference_sha256=data["reference_sha256"],
                      reference_frames=data["reference_frames"], lidar_weights_sha256=lidar["lidar_weights_sha256"],
                      radius_m=RADIUS_M, matching_gate_m=data["gate_m"], camera=fusion["camera"], models=data["models"],
                      baseline_model=pair[0], candidate_model=pair[1],
                      camera_views_per_frame=camera_views,
                      overlap_proxy="Largest overlap fraction with one nearer official cuboid in the largest eligible camera projection")
        args.output.mkdir(parents=True)
        report["examples"] = {}
        captures = dict(frames)
        for kind in reversed(PAIR_OUTCOMES[pair]):
            candidates = [item for item in report["changes"] if item["outcome"] == kind
                          and item.get("event", "detection") == "detection" and "camera" in item]
            candidates.sort(key=lambda item: (item["kind"] == "pedestrian",
                            item["lidar_points"] is not None and 1 <= item["lidar_points"] <= 3, item["projected_area"]),
                            reverse=True)
            for candidate in candidates:
                output = args.output / f"{kind}.png"
                if render_case(candidate, captures, manifest, runs, output):
                    report["examples"][kind] = dict(candidate, image=output.name)
                    break
        atomic_json(args.output / "report.json", report)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Driving fusion comparison: {error}\n")


if __name__ == "__main__":
    main()
