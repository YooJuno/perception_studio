"""Compare cached driving perception runs on their common official 3D references."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .driving_models import PIPELINES
    from .driving_classes import CLASSES, reference_class
    from .surround_metrics import evaluate, match_centers
else:
    from driving_models import PIPELINES
    from driving_classes import CLASSES, reference_class
    from surround_metrics import evaluate, match_centers


MODELS = {key: pipeline.label for key, pipeline in PIPELINES.items()}
RANGES_M = (15, 30, 50)
DETECTION_SCORE = .35
COUNTS = ("idf1", "switches", "matched", "missed", "false_positives", "median_position_m",
          "identity_tp", "identity_fp", "identity_fn")
FRUSTUM_MODELS = ("yolox_frustum", "yolox_mask_frustum")
VEHICLE_LINK_MODELS = ("adaptive_mini", "adaptive_vehicle_mini")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def observation_metadata(source):
    annotations = {}
    if source.is_file():
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                track = json.loads(line)
                if track.get("source") != "ground_truth":
                    raise ValueError("Expected original dataset tracks.")
                for observation in track["observations"]:
                    info = observation.get("dataset_annotation", {})
                    if info:
                        annotations.setdefault((observation["frame"], track["track_id"]), {}).update(info)
    return annotations


def observation_support(source):
    return {key: info["lidar_points"] + info.get("radar_points", 0)
            for key, info in observation_metadata(source).items() if "lidar_points" in info}


def reference_labels(path, frame, counts, world_pose, digest):
    if not path.is_file():
        return None
    content = path.read_bytes()
    label = json.loads(content)
    if label.get("source") != "ground_truth" or label.get("provenance", {}).get("annotation_origin") != "dataset":
        return None
    if (label["type"] != "SceneSnapshot" or label["frame_id"] != "lidar_flu" or label["units"] != "meters"
            or label["scene_id"] != frame["frame"] or label["timestamp_ns"] != frame["timestamp_ns"]
            or label["timestamp_domain"] != frame["timestamp_domain"]
            or ("T_world_frame" in label and not np.allclose(label["T_world_frame"], world_pose, atol=1e-5, rtol=0))):
        raise ValueError(f"Reference boxes belong to another frame: {path}")
    digest.update(content)
    refs = []
    for box in label["boxes"]:
        kind = reference_class(frame["dataset"], box["class_name"])
        if kind is None or counts.get((frame["frame"], box["id"]), 1) == 0:
            continue
        center = world_pose[:2, :3] @ box["center"] + world_pose[:2, 3]
        if not np.isfinite(center).all():
            raise ValueError(f"Non-finite reference center: {path}")
        refs.append(dict(id=box["id"], kind=kind, xy=center.tolist(), parked=False))
    if len({box["id"] for box in refs}) != len(refs):
        raise ValueError(f"Duplicate official object ID: {path}")
    return refs


def observation_source(box):
    """Attribute the current output once, even when a prediction copies prior metadata."""
    if box["coasting"]:
        return "prediction"
    if box.get("temporal_track"):
        return "weak_update"
    if box.get("frustum"):
        return "frustum"
    return "paired" if box.get("camera_evidence") else "lidar"


def false_positive_sources(extras):
    sources = Counter(box.get("observation_source", "unknown") for box in extras)
    return dict(tracks=len({box["id"] for box in extras}), counts=dict(sources))


def load_predictions(root, row, index, world_pose, digest, *, include_detections=False):
    data = root / "frames" / f"{index}.json"
    content = data.read_bytes()
    predictions = json.loads(content)
    if (predictions["type"] != "DrivingPerceptionFrame" or predictions["schema_version"] != 1
            or predictions["scene"] != row["scene"] or predictions["frame"] != row["frame"]
            or predictions["frame_index"] != index or predictions["timestamp_ns"] != row["timestamp_ns"]):
        raise ValueError(f"Prediction file does not match the exact sensor frame: {data}")
    digest.update(content)
    objects = []
    for box in predictions["objects"]:
        center = world_pose[:2, :3] @ box["center"] + world_pose[:2, 3]
        if box["class_name"] not in CLASSES or not np.isfinite(center).all():
            raise ValueError(f"Invalid predicted object geometry: {data}")
        track = dict(id=int(box["id"]), kind=box["class_name"], xy=center.tolist(), views=[], coasting=box["coasting"],
                     observation_source=observation_source(box))
        if "confidence" in box:
            confidence = box["confidence"]
            if type(confidence) not in (float, int) or not 0 <= confidence <= 1:
                raise ValueError(f"Invalid track confidence: {data}")
            track["confidence"] = confidence
        if "position_covariance_world" in box:
            covariance = np.asarray(box["position_covariance_world"], dtype=float)
            if covariance.shape != (3,) or not np.isfinite(covariance).all():
                raise ValueError(f"Invalid predicted position covariance: {data}")
            track["position_covariance"] = covariance.tolist()
        objects.append(track)
    if len({box["id"] for box in objects}) != len(objects):
        raise ValueError(f"Duplicate predicted object ID: {data}")
    elapsed = predictions["processing_ms"]
    if type(elapsed) not in (int, float) or not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"Missing measured processing time: {data}")
    if not include_detections:
        return objects, elapsed
    detections = None
    if "lidar_detections" in predictions:
        detections = []
        for box in predictions["lidar_detections"]:
            center = world_pose[:2, :3] @ box["center"] + world_pose[:2, 3]
            confidence = box["confidence"]
            if (box["class_name"] not in CLASSES or not np.isfinite(center).all()
                    or type(confidence) not in (int, float) or not 0 <= confidence <= 1):
                raise ValueError(f"Invalid LiDAR detection: {data}")
            rejected = box.get("geometry_rejected", False)
            if type(rejected) is not bool:
                raise ValueError(f"Invalid LiDAR geometry check: {data}")
            detections.append(dict(kind=box["class_name"], xy=center.tolist(), confidence=confidence,
                                   geometry_rejected=rejected))
    return objects, elapsed, detections


def recording_frames(manifest, scene):
    content = manifest.read_bytes()
    input_hash = sha256(content).hexdigest()
    rows = (json.loads(line) for line in content.splitlines() if line.strip())
    frames = [(i, row) for i, row in enumerate(rows) if row["scene"] == scene]
    if not frames:
        raise ValueError("The selected scene is missing from the sensor manifest.")
    return frames, input_hash


def completed_run(folder, frames, scene, input_hash):
    raw = (folder / "report.json").read_bytes()
    receipt = json.loads(raw)
    if (receipt["type"] != "DrivingPerception" or receipt["schema_version"] != 1 or receipt["camera_model"] not in MODELS
            or receipt["scene"] != scene or receipt["manifest_sha256"] != input_hash or receipt["frames"] != len(frames)
            or receipt["dataset"] != frames[0][1]["dataset"]):
        raise ValueError(f"Select a completed model from the same recording: {folder}")
    return receipt, sha256(raw)


def reference_directory(manifest, scene, dataset, input_hash):
    if Path(scene).name != scene or scene in (".", ".."):
        raise ValueError("Expected a single scene identifier for reference labels.")
    label_root = manifest.parent
    profile = manifest.parent / "calibration.json"
    if profile.is_file():
        receipt = read_json(profile)
        base = Path(receipt["base_manifest"]).resolve(strict=True)
        if (receipt["type"] != "DrivingCalibration" or receipt["schema_version"] != 1 or receipt["scene"] != scene
                or receipt["dataset"] != dataset or receipt["manifest_sha256"] != input_hash
                or sha256(base.read_bytes()).hexdigest() != receipt["base_sha256"]):
            raise ValueError("The calibration profile does not belong to this recording and label set.")
        label_root = base.parent
    return label_root / "labels" / scene


def gather(manifest, scene, folders):
    frames, input_hash = recording_frames(manifest, scene)
    models = {}
    vision_stats = {}
    run_digests = {}
    for folder in folders:
        receipt, digest = completed_run(folder, frames, scene, input_hash)
        model = receipt["camera_model"]
        if model in models:
            raise ValueError(f"Select different completed models from the same recording: {folder}")
        models[model] = folder, receipt["provider"], receipt.get("lidar_cache_hits", 0), receipt.get("camera_cache_hits", 0)
        run_digests[model] = digest
        stats = receipt.get("vision_tracking")
        if isinstance(stats, dict):
            counters = ("candidate_groups", "adjusted_groups")
            if all(type(stats.get(key)) is int and stats[key] >= 0 for key in counters):
                vision_stats[model] = {key: stats[key] for key in counters}
    if not models:
        raise ValueError("Run at least one perception model before evaluating.")
    labels = reference_directory(manifest, scene, frames[0][1]["dataset"], input_hash)
    support = observation_support(labels / "tracklets.jsonl")
    scored = []
    timings = {model: [] for model in models}
    digest = sha256()
    for index, row in frames:
        token = row["frame"]
        if Path(token).name != token or token in (".", ".."):
            raise ValueError("Expected a single frame identifier for reference labels.")
        pose = np.asarray(row["world_from_lidar"])
        ego = np.asarray(row["world_from_ego"])[:2, 3].tolist()
        refs = reference_labels(labels / token / "scene.json", row, support, pose, digest)
        values = dict(index=index, scene=scene, timestamp_ns=row["timestamp_ns"], ego=ego, gt=refs,
                      lidar_detections={})
        for model, (folder, _, _, _) in models.items():
            if PIPELINES[model].camera == "none":
                values[model], elapsed, detections = load_predictions(
                    folder, row, index, pose, run_digests[model], include_detections=True)
                if detections is not None:
                    values["lidar_detections"][model] = detections
            else:
                values[model], elapsed = load_predictions(folder, row, index, pose, run_digests[model])
            timings[model].append(elapsed)
        if refs is not None:
            scored.append(values)
    if not scored:
        raise ValueError("This recording has no original 3D reference labels to score.")
    details = {model: dict(label=MODELS[model], directory=str(folder), provider=provider,
                           lidar_cache_hits=lidar_hits, camera_cache_hits=camera_hits,
                           sha256=run_digests[model].hexdigest(),
                           p50_ms=float(np.percentile(timings[model], 50)), p95_ms=float(np.percentile(timings[model], 95)))
               for model, (folder, provider, lidar_hits, camera_hits) in models.items()}
    for model, stats in vision_stats.items():
        details[model]["vision_tracking"] = stats
    return dict(type="DrivingEvaluation", schema_version=1, scene=scene, dataset=frames[0][1]["dataset"],
                manifest_sha256=input_hash, recording_frames=len(frames), reference_frames=len(scored),
                reference_sha256=digest.hexdigest(), models=details, gate_m=2.0, frames=scored)


def model_regressions(rows, baseline, modified):
    changes = []
    for position, row in enumerate(rows):
        a, b = baseline[position], modified[position]
        frame = row["index"]
        for target in b["missed"].keys() - a["missed"].keys():
            changes.append(dict(frame_index=frame, kind="missed", reference_id=target,
                                baseline_track_id=a["matches"].get(target)))
        for target in b["switched"].keys() - a["switched"].keys():
            changes.append(dict(frame_index=frame, kind="switch", reference_id=target, track_id=b["switched"][target]))
        # Tracking IDs belong to an individual run. Match persistent false
        # positives by class and center before calling a false positive new.
        _, _, matches = match_centers(a["extras"], b["extras"])
        persistent = {j for _, j in matches}
        for j, extra in enumerate(b["extras"]):
            if j not in persistent:
                changes.append(dict(frame_index=frame, kind="false_positive", track_id=extra["id"]))
    return sorted(changes, key=lambda case: (case["frame_index"], case["kind"],
                                             case.get("reference_id", ""), case.get("track_id", 0)))


def center_ap(rows, model, radius):
    """Single-class all-points AP using a 2 m horizontal center gate."""
    total = 0
    ranked = []
    for row in rows:
        ego = np.array(row["ego"][:2])
        gt = [np.asarray(o["xy"]) for o in row["gt"] if np.linalg.norm(o["xy"] - ego) <= radius]
        total += len(gt)
        predictions = [o for o in row[model] if np.linalg.norm(o["xy"] - ego) <= radius]
        if any("confidence" not in o for o in predictions):
            return None
        for obj in sorted(predictions, key=lambda o: -o["confidence"]):
            distances = np.linalg.norm(np.asarray(gt) - obj["xy"], axis=1) if gt else []
            matched = bool(gt) and min(distances) <= 2.
            if matched:
                gt.pop(int(np.argmin(distances)))
            ranked.append((obj["confidence"], matched))
    if not total:
        return None
    if not ranked:
        return 0.
    # Equal scores share a threshold. Integrate the upper precision envelope.
    confidence, hits = np.asarray(sorted(ranked, reverse=True)).T
    end = np.r_[np.diff(confidence) != 0., True]
    cumulative = hits.cumsum()[end]
    precision = cumulative / np.arange(1, len(hits) + 1)[end]
    return float(np.diff(cumulative, prepend=0.) @ np.maximum.accumulate(precision[::-1])[::-1] / total)


def lidar_detection_scores(rows, model, radius, *, categories=CLASSES, verify_geometry=True):
    classes = {}
    for category in categories:
        selected = []
        matched = missed = extras = 0
        for row in rows:
            ego = np.asarray(row["ego"])
            targets = [obj for obj in row["gt"]
                       if obj["kind"] == category and np.linalg.norm(obj["xy"] - ego) <= radius]
            boxes = [obj for obj in row["lidar_detections"][model]
                     if obj["kind"] == category and np.linalg.norm(obj["xy"] - ego) <= radius
                     and (not verify_geometry or not obj.get("geometry_rejected"))]
            selected.append(dict(ego=ego, gt=targets, detected=boxes))
            operating = [box for box in boxes if box["confidence"] >= DETECTION_SCORE]
            count = len(match_centers(targets, operating)[2])
            matched += count
            missed += len(targets) - count
            extras += len(operating) - count
        classes[category] = dict(center_ap=center_ap(selected, "detected", radius), matched=matched,
                                 missed=missed, false_positives=extras)
    return classes


def scores(data):
    rows = data.pop("frames")
    data["scores"] = {}
    comparisons = {name: pair for name, pair in (("temporal_regressions", ("yolox_s", "mobius_temporal")),
                                                  ("frustum_regressions", FRUSTUM_MODELS),
                                                  ("vehicle_regressions", VEHICLE_LINK_MODELS))
                   if all(model in data["models"] for model in pair)}
    for name in comparisons:
        data[name] = {}
    vision_pairs = {}
    for candidate in data["models"]:
        mode = PIPELINES[candidate].vision
        if mode != "motion_3d":
            base = candidate.removesuffix("_" + mode)
            if base in data["models"] and base != candidate:
                vision_pairs[candidate] = base
    if vision_pairs:
        data["vision_regressions"] = {candidate: {} for candidate in vision_pairs}
    compared = {model for pair in comparisons.values() for model in pair}
    compared.update(vision_pairs)
    compared.update(vision_pairs.values())
    standalone = [model for model in data["models"] if PIPELINES[model].camera == "none"
                  and all(model in row.get("lidar_detections", {}) for row in rows)]
    checked = [model for model in standalone if any(
        box.get("geometry_rejected") for row in rows for box in row["lidar_detections"][model])]
    for radius in RANGES_M:
        if standalone:
            data.setdefault("lidar_detection_scores", {})[str(radius)] = {
                model: lidar_detection_scores(rows, model, radius) for model in standalone}
        if checked:
            data.setdefault("lidar_before_geometry", {})[str(radius)] = {
                model: lidar_detection_scores(rows, model, radius, categories=("pedestrian",),
                                             verify_geometry=False)["pedestrian"]
                for model in checked}
        summaries = {}
        objects_by_model = {}
        for model in data["models"]:
            counts = {}
            objects = objects_by_model.setdefault(model, {}) if model in compared else {}
            overall = evaluate(rows, model, radius, frame_counts=counts, frame_objects=objects, include_hota=True)
            extras = [box for frame in objects.values() for box in frame["extras"]]
            by_class = {}
            for category in CLASSES:
                selected = [{**row, "gt": [obj for obj in row["gt"] if obj["kind"] == category],
                             model: [obj for obj in row[model] if obj["kind"] == category]} for row in rows]
                results = evaluate(selected, model, radius)
                by_class[category] = {key: results[key] for key in COUNTS}
                by_class[category]["center_ap"] = center_ap(selected, model, radius)
                by_class[category]["false_positive_sources"] = false_positive_sources(
                    [box for box in extras if box["kind"] == category])
            ap = [entry["center_ap"] for entry in by_class.values() if entry["matched"] + entry["missed"] > 0]
            review = [dict(frame_index=row["index"], **counts[position]) for position, row in enumerate(rows)]
            review.sort(key=lambda item: (-(item["missed"] + item["false_positives"]), item["frame_index"]))
            summaries[model] = {**{key: overall[key] for key in COUNTS}, "classes": by_class,
                                "false_positive_sources": false_positive_sources(extras),
                                "hota": overall["hota"],
                                "center_map": float(np.mean(ap)) if ap and None not in ap else None,
                                "cases": review, "id_switches": [dict(before=rows[item["before"]]["index"],
                                    after=rows[item["index"]]["index"], old_id=item["old_id"], new_id=item["id"])
                                    for item in overall["events"] if item["switched"]]}
            if "uncertainty" in overall:
                uncertainty = overall["uncertainty"]
                summaries[model]["uncertainty"] = {**uncertainty, "events": [
                    dict(frame_index=rows[event["index"]]["index"], track_id=event["id"],
                         coasting=event["coasting"], error_m=event["error_m"], normalized_squared_error=event["nees"])
                    for event in uncertainty["events"]]}
        data["scores"][str(radius)] = summaries
        for name, (base, candidate) in comparisons.items():
            data[name][str(radius)] = model_regressions(rows, objects_by_model[base], objects_by_model[candidate])
        for candidate, base in vision_pairs.items():
            a, b = objects_by_model[base], objects_by_model[candidate]
            data["vision_regressions"][candidate][str(radius)] = dict(
                new=model_regressions(rows, a, b),
                resolved=model_regressions(rows, b, a),
            )
    return data


def write_json(file, data):
    file.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--score-worker":
        file = Path(sys.argv[2])
        write_json(file, scores(read_json(file)))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if __package__:
            from .tracking_evaluation import TRACK_EVAL, scoring_python
        else:
            from tracking_evaluation import TRACK_EVAL, scoring_python
        data = gather(args.recording.resolve(), args.scene, [path.resolve() for path in args.run])
        data["trackeval"] = TRACK_EVAL
        python = scoring_python(args.runtime_root / ("trackeval-" + TRACK_EVAL))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temporary:
            output = Path(temporary) / "result"
            output.mkdir()
            file = output / "report.json"
            write_json(file, data)
            subprocess.run([python, "-EsBu", Path(__file__).resolve(), "--score-worker", file], check=True)
            output.rename(args.output)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Driving evaluation: {error}\n")


if __name__ == "__main__":
    main()
