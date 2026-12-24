"""Prepare and compare recorded nuScenes detections in the Camera + LiDAR viewer."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256 as sha256_digest
from itertools import chain
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .nuscenes_labels import labeled_box
    from .perception_data import CAMERAS, nusc, nusc_frames, rigid_transform, validate_scene
    from .research_results import detection_scene, records
else:
    from nuscenes_labels import labeled_box
    from perception_data import CAMERAS, nusc, nusc_frames, rigid_transform, validate_scene
    from research_results import detection_scene, records


# Default detection taxonomy and distances from the nuScenes detection devkit.
CATEGORY = {
    "movable_object.barrier": "barrier", "movable_object.trafficcone": "traffic_cone",
    "vehicle.bicycle": "bicycle", "vehicle.bus.bendy": "bus", "vehicle.bus.rigid": "bus",
    "vehicle.car": "car", "vehicle.construction": "construction_vehicle", "vehicle.motorcycle": "motorcycle",
    "vehicle.trailer": "trailer", "vehicle.truck": "truck",
    **{f"human.pedestrian.{kind}": "pedestrian" for kind in ("adult", "child", "construction_worker", "police_officer")},
}
CLASS_RANGE_M = {"car": 50, "truck": 50, "bus": 50, "trailer": 50, "construction_vehicle": 50,
                 "pedestrian": 40, "motorcycle": 40, "bicycle": 40, "traffic_cone": 30, "barrier": 30}
MATCH_DISTANCE_M = 2.0
LCF3D_REPOSITORY = "https://github.com/CarloSgaravatti/LCF3D"
LCF3D_REVISION = "a288fdf1d60366b5f4fe4a8d4e93fd1be48b6080"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, document):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def sha256(path):
    digest = sha256_digest()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sensor_path(manifest, path, *, strict=True):
    return (manifest.parent / path).resolve(strict=strict)


def checked_capture(manifest, dataset_root, release, scenes, *, use_prepared_geometry=False):
    rows = list(records(manifest))
    known_scenes = list(dict.fromkeys(row["scene"] for row in rows))
    selected = set(scenes or known_scenes)
    if not selected or not selected.issubset(known_scenes):
        raise ValueError("Choose scenes present in the prepared recording")
    expected = nusc._index(nusc_frames(dataset_root, release,
                                       [name for name in known_scenes if name in selected], None),
                           "sample_token", "official nuScenes keyframes")
    chosen = nusc._index((row for row in rows if row["scene"] in selected), "sample_token", "prepared recording")
    nusc._index(chosen.values(), "frame", "prepared LiDAR frames")
    output = []
    for token, row in chosen.items():
        source = expected[token]
        frame_id = row["frame"]
        keys = ("dataset", "scene", "frame", "timestamp_ns", "timestamp_domain")
        lidar_pose = rigid_transform(row["world_from_lidar"])
        if (any(type(row[key]) is not type(source[key]) or row[key] != source[key] for key in keys)
                or sensor_path(manifest, row["lidar"]) != Path(source["lidar"]).resolve(strict=True)
                or (not use_prepared_geometry and not np.allclose(lidar_pose, source["world_from_lidar"], atol=1e-6, rtol=0))):
            raise ValueError(f"LiDAR capture differs from the official metadata: {frame_id}")
        scan_size = Path(source["lidar"]).stat().st_size
        if scan_size == 0 or scan_size % nusc.SCAN_POINT_BYTES:
            raise ValueError(f"Invalid LiDAR point records: {frame_id}")
        cameras = nusc._index(row["cameras"], "camera_id", f"prepared cameras for {frame_id}")
        if set(cameras) != set(CAMERAS):
            raise ValueError(f"Six calibrated cameras are needed: {frame_id}")
        streams = []
        for official in source["cameras"]:
            camera = cameras[official["camera_id"]]
            matrix = np.asarray(camera["K"], dtype=float)
            transform = rigid_transform(camera["T_camera_source"])
            ids = ("calibrated", "calibration_id", "sample_data_token", "timestamp_ns", "timestamp_domain", "image_size")
            if (any(type(camera[key]) is not type(official[key]) or camera[key] != official[key] for key in ids)
                    or sensor_path(manifest, camera["image"]) != Path(official["image"]).resolve(strict=True)
                    or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or min(matrix[0, 0], matrix[1, 1]) <= 0 or not np.allclose(matrix[2], (0, 0, 1), atol=1e-12, rtol=0)
                    or (not use_prepared_geometry and (not np.allclose(matrix, official["K"], atol=1e-6, rtol=0)
                        or not np.allclose(transform, official["T_camera_source"], atol=1e-6, rtol=0)))):
                raise ValueError(f"Camera capture or calibration differs from the official metadata: {frame_id} {camera['camera_id']}")
            streams.append({**official, "K": matrix, "T_camera_source": transform})
        if use_prepared_geometry:
            source = {**source, "cameras": streams, "world_from_lidar": lidar_pose,
                      "world_from_ego": rigid_transform(row["world_from_ego"])}
        output.append(source)
    return output


def in_class_range(frame, box, ranges=CLASS_RANGE_M):
    lidar_pose = np.asarray(frame["world_from_lidar"])
    ego_center = np.asarray(frame["world_from_ego"])[:2, 3]
    center = lidar_pose[:2, :3] @ box["center"] + lidar_pose[:2, 3]
    return math.dist(center, ego_center) < ranges[box["class_name"]]


def official_boxes(frame, annotations):
    lidar_from_world = np.linalg.inv(rigid_transform(frame["world_from_lidar"]))
    boxes = []
    for annotation in annotations:
        name = CATEGORY.get(annotation.category_name)
        if not name or annotation.num_lidar_pts + annotation.num_radar_pts == 0:
            continue
        box = labeled_box(annotation, lidar_from_world)
        box["class_name"] = name
        if in_class_range(frame, box):
            boxes.append(box)
    return boxes


def read_submission(path, camera):
    submission = read_json(path)
    meta = submission["meta"]
    if (meta.get("use_lidar") is not True or meta.get("use_camera") is not camera
            or not isinstance(submission["results"], dict)):
        raise ValueError(f"nuScenes modalities in {path.name} do not match the requested detector source")
    return submission


class SubmissionInput:
    def __init__(self, stream):
        self.stream = stream
        self.digest = sha256_digest()

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def read_nuscenes_submission(path, sample_tokens):
    try:
        import ijson
    except ImportError as error:
        raise ValueError("Install ijson in the Perception Studio Python environment to open nuScenes predictions") from error

    results = {}
    sections = set()
    meta = None
    with path.open("rb") as stream:
        source = SubmissionInput(stream)
        if stream.peek(3).startswith(b"\xef\xbb\xbf"):
            source.read(3)
        try:
            events = ijson.parse(source, use_float=True)
            for prefix, event, value in events:
                if prefix == "" and event == "map_key" and value in ("meta", "results"):
                    first = next(events)
                    if value in sections or first[1] != "start_map":
                        raise ValueError(f"Expected one {value} object in {path.name}")
                    sections.add(value)
                    if value == "meta":
                        meta = next(ijson.items(chain((first,), events), "meta"))
                elif prefix == "results" and event == "map_key" and value in sample_tokens:
                    first = next(events)
                    if value in results or first[1] != "start_array":
                        raise ValueError(f"Expected one prediction array for sample {value}")
                    results[value] = next(ijson.items(chain((first,), events), first[0]))
        except (ijson.JSONError, StopIteration) as error:
            raise ValueError(f"Invalid nuScenes prediction JSON: {path.name}") from error

    if sections != {"meta", "results"}:
        raise ValueError(f"Expected meta and results objects in {path.name}")
    missing = sample_tokens - results.keys()
    if missing:
        raise ValueError(f"{path.name} is missing {len(missing)} recorded samples, including {min(missing)}")
    provenance = {"submission": {"format": "nuScenes detection JSON", "file": path.name,
                                 "sha256": source.digest.hexdigest(), "meta": meta}}
    return {"meta": meta, "results": results}, provenance


DETECTOR_MODALITIES = {"lidar": (True, False), "fusion": (True, True), "camera": (False, True)}
DETECTOR_SOURCES = (*DETECTOR_MODALITIES, "candidate")


def detector_mode(meta):
    if (not isinstance(meta, dict) or meta.get("use_radar", False) is not False
            or meta.get("use_map", False) is not False):
        return None
    return next((mode for mode, (lidar, camera) in DETECTOR_MODALITIES.items()
                 if meta.get("use_lidar") is lidar and meta.get("use_camera") is camera), None)


def read_recording_submission(path, sample_tokens):
    submission, provenance = read_nuscenes_submission(path, sample_tokens)
    meta = submission["meta"]
    mode = detector_mode(meta)
    if mode is None:
        raise ValueError("Choose nuScenes predictions that use camera, LiDAR, or both (no radar or map input)")
    return mode, {"results": submission["results"]}, provenance


def read_recording_submissions(paths, sample_tokens):
    if len(paths) == 2 and paths[0].samefile(paths[1]):
        raise ValueError("Choose two different nuScenes prediction files")
    submissions = {}
    sources = {}
    origins = {}
    for path in paths:
        mode, submission, provenance = read_recording_submission(path, sample_tokens)
        if any(origin["sha256"] == provenance["submission"]["sha256"] for origin in origins.values()):
            raise ValueError("Choose two different nuScenes prediction contents")
        if mode in submissions:
            mode = "candidate"
        submissions[mode] = submission
        sources[mode] = path.stem
        origins[mode] = provenance["submission"]
    if len(sources) == 2 and len(set(sources.values())) == 1:
        sources = {mode: path.parent.name for mode, path in zip(submissions, paths)}
        if len(set(sources.values())) == 1:
            sources = {mode: ("Reference" if index == 0 else "Candidate") + ": " + name
                       for index, (mode, name) in enumerate(sources.items())}
    provenance = {"submission": next(iter(origins.values()))} if len(origins) == 1 else {"submissions": origins}
    return submissions, sources, provenance


def submission_identities(modes, provenance):
    if not isinstance(provenance, dict):
        raise ValueError("The report needs the provenance of each imported prediction source")
    origins = provenance.get("submissions")
    if origins is None and len(modes) == 1 and "submission" in provenance:
        origins = {modes[0]: provenance["submission"]}
    if not isinstance(origins, dict) or origins.keys() != set(modes) or not origins:
        raise ValueError("The report needs the provenance of each imported prediction source")
    identities = {mode: {"sha256": origin["sha256"], "meta": origin["meta"]} for mode, origin in origins.items()}
    if any(detector_mode(identity["meta"]) is None
           or (mode != "candidate" and detector_mode(identity["meta"]) != mode)
           for mode, identity in identities.items()):
        raise ValueError("The reported modalities do not match each imported prediction source")
    if "candidate" in identities:
        primary = [mode for mode in identities if mode != "candidate"]
        if len(primary) != 1 or detector_mode(identities["candidate"]["meta"]) != primary[0]:
            raise ValueError("A comparison candidate must use the same sensor mode as its reference")
    return identities


def attach_official_evaluation(directories, modes, provenance, plan):
    expected_split = {"v1.0-mini": "mini_val", "v1.0-trainval": "val"}[plan["release"]]
    sample_count = len(plan["samples"])
    scope = {"release": plan["release"], "split": expected_split, "samples": sample_count,
             "prepared_manifest_sha256": plan["prepared_sha256"]}
    identities = submission_identities(modes, provenance)
    detectors = {}
    for directory in directories:
        record = read_json(directory / "provenance.json")
        dataset = record["dataset"]
        evaluator = record["evaluator"]
        if (record.get("type") != "NuScenesOfficialDetectionMetrics" or record.get("schema_version") != 1
                or evaluator["package"] != "nuscenes-devkit" or evaluator["config"] != "detection_cvpr_2019"
                or dataset["version"] != plan["release"] or dataset["split"] != expected_split
                or dataset["samples"] != sample_count or dataset["prepared_manifest_sha256"] != plan["prepared_sha256"]):
            raise ValueError("Official evaluation must cover this full recording and nuScenes validation split")
        source = record["submission"]
        identity = {"sha256": source["sha256"], "meta": source["meta"]}
        mode = next((key for key, origin in identities.items() if origin == identity), None)
        if mode is None:
            raise ValueError("This evaluation does not match a prediction source in the report")
        if mode in detectors:
            raise ValueError("Choose one official evaluation per imported prediction source")
        metrics_bytes = (directory / "metrics_summary.json").read_bytes()
        digest = sha256_digest(metrics_bytes).hexdigest()
        if record["artifacts"]["metrics_summary.json"] != digest:
            raise ValueError("The official metrics summary differs from its recorded hash")
        metrics = json.loads(metrics_bytes)
        scores = {name: metrics[name] for name in ("mean_ap", "nd_score")}
        if any(type(score) not in (float, int) or not 0 <= score <= 1 for score in scores.values()):
            raise ValueError("Expected official mAP and NDS in the interval from 0 to 1")
        detectors[mode] = {**scores, "evaluator": evaluator, "metrics_sha256": digest, "submission": identity}

    previous = provenance.get("official_evaluation")
    if previous is not None:
        if (not isinstance(previous, dict) or previous.get("split") != expected_split
                or type(previous.get("samples")) is not int or previous["samples"] != sample_count
                or not isinstance(previous.get("detectors"), dict)
                or any(previous.get(key, value) != value for key, value in scope.items())):
            raise ValueError("Earlier official scores do not match this recording and validation split")
        for mode, score in previous["detectors"].items():
            if (mode not in identities or not isinstance(score, dict)
                    or score.get("submission", identities[mode]) != identities[mode]):
                raise ValueError("An earlier official score does not match its imported prediction source")
            evaluator = score.get("evaluator", {})
            digest = score.get("metrics_sha256")
            if (not isinstance(evaluator, dict) or evaluator.get("package") != "nuscenes-devkit"
                    or evaluator.get("config") != "detection_cvpr_2019"
                    or not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                    or any(type(score.get(key)) not in (float, int) or not 0 <= score[key] <= 1
                           for key in ("mean_ap", "nd_score"))):
                raise ValueError("An earlier official score is invalid")
            # Earlier comparison reports established this association when attaching the metrics.
            detectors.setdefault(mode, {**score, "submission": identities[mode]})
    provenance["official_evaluation"] = {**scope, "detectors": detectors}


def read_lcf3d_run(directory, release):
    provenance_path = directory / "provenance.json"
    provenance = read_json(provenance_path)
    dataset = provenance["dataset"]
    if (provenance.get("schema_version") != 1 or provenance.get("upstream_repository") != LCF3D_REPOSITORY
            or provenance.get("upstream_revision") != LCF3D_REVISION or dataset["version"] != release
            or dataset["split"] != "mini_val"):
        raise ValueError("The LCF3D run must use the pinned original implementation and the selected Mini validation release")
    hashes = provenance["artifacts"]
    for name in ("lidar.json", "fusion.json", "lidar_metrics.json", "metrics.json"):
        if hashes.get(name) != sha256(directory / name):
            raise ValueError(f"{name} differs from the artifact recorded by the original LCF3D run")
    lidar = read_submission(directory / "lidar.json", False)
    fusion = read_submission(directory / "fusion.json", True)
    if set(lidar["results"]) != set(fusion["results"]) or len(fusion["results"]) != dataset["samples"]:
        raise ValueError("The LiDAR and fusion outputs do not cover the same recorded samples")
    provenance["provenance_file_sha256"] = sha256(provenance_path)
    provenance["original_metrics"] = {"lidar": read_json(directory / "lidar_metrics.json"),
                                      "fusion": read_json(directory / "metrics.json")}
    return {"lidar": lidar, "fusion": fusion}, provenance


def predictions(frame, submission, source_name):
    sample = frame["sample_token"]
    if sample not in submission["results"]:
        raise ValueError(f"{source_name} has no output for sample {sample}")
    return detection_scene(frame, submission, source_name)["boxes"]


def saved_lidar_boxes(frame, directories):
    files = [root / frame["scene"] / frame["frame"] / "scene.json" for root in directories]
    files = [path for path in files if path.is_file()]
    if len(files) != 1:
        raise ValueError(f"Choose exactly one saved LiDAR result for {frame['frame']}")
    document = validate_scene(read_json(files[0]))
    if (document["scene_id"] != frame["frame"] or document["frame_id"] != "lidar_flu"
            or document["source"] != "prediction" or document["timestamp_ns"] != frame["timestamp_ns"]
            or document["timestamp_domain"] != frame["timestamp_domain"]
            or ("T_world_frame" in document and not np.allclose(rigid_transform(document["T_world_frame"]),
                                                                frame["world_from_lidar"], atol=1e-6, rtol=0))):
        raise ValueError(f"Saved detection does not match LiDAR time and pose: {frame['frame']}")
    return [{**box, "class_name": "pedestrian" if box["class_name"] == "person" else box["class_name"]}
            for box in document["boxes"]]


def compare(frame, detected, reference, score, ranges=CLASS_RANGE_M):
    rotation = np.asarray(frame["world_from_lidar"])[:2, :3]
    candidates = []
    for box in detected:
        confidence = box["confidence"]
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError("Expected detection confidence in the interval from 0 to 1")
        if box["class_name"] not in ranges:
            raise ValueError(f"Unknown detection class: {box['class_name']}")
        if confidence >= score and in_class_range(frame, box, ranges):
            candidates.append({k: v for k, v in box.items() if k not in ("matched_label_id", "center_error_m")})
    candidates.sort(key=lambda box: -box["confidence"])
    remaining = {box["id"]: (box, rotation @ box["center"]) for box in reference}
    for candidate in candidates:
        center = rotation @ candidate["center"]
        distance, key = min(((math.dist(center, target), identity)
                             for identity, (box, target) in remaining.items()
                             if box["class_name"] == candidate["class_name"]), default=(math.inf, None))
        candidate["false_positive"] = distance >= MATCH_DISTANCE_M
        if not candidate["false_positive"]:
            candidate["matched_label_id"] = key
            candidate["center_error_m"] = distance
            del remaining[key]
    return {"boxes": candidates, "missed_ids": list(remaining)}


def summarize_group(rows, modes, category=None):
    totals = {mode: Counter(matched=0, false_positives=0, missed=0) for mode in modes}
    changes = Counter(recovered=0, newly_missed=0)
    paired = "lidar" in totals and "fusion" in totals
    references = 0
    for row in rows:
        labels = {box["id"] for box in row["dataset"] if category is None or box["class_name"] == category}
        references += len(labels)
        missing = {}
        for mode, total in totals.items():
            result = row[mode]
            missed = labels.intersection(result["missed_ids"])
            false = sum(box["false_positive"] for box in result["boxes"]
                        if category is None or box["class_name"] == category)
            total.update(matched=len(labels) - len(missed), false_positives=false, missed=len(missed))
            missing[mode] = missed
        if paired:
            lidar, fusion = missing["lidar"], missing["fusion"]
            changes.update(recovered=len(lidar - fusion), newly_missed=len(fusion - lidar))
    summary = {"reference_boxes": references, "detection_counts": {mode: dict(total) for mode, total in totals.items()}}
    if paired:
        summary["paired_changes"] = dict(changes)
    return summary


def summarize_report(rows, modes, classes=CLASS_RANGE_M):
    scenes = defaultdict(list)
    for row in rows.values():
        scenes[row["scene"]].append(row)
    summary = summarize_group(rows.values(), modes)
    summary.update(frames=len(rows), frames_by_scene={scene: len(items) for scene, items in scenes.items()})
    summary["by_scene"] = [{"label": scene, **summarize_group(items, modes)} for scene, items in scenes.items()]
    by_class = [{"label": category, **summarize_group(rows.values(), modes, category)} for category in classes]
    summary["by_class"] = sorted(
        (row for row in by_class if row["reference_boxes"] or
         any(count["false_positives"] for count in row["detection_counts"].values())),
        key=lambda row: (-row["reference_boxes"], row["label"]))
    return summary


def comparison_input(args):
    recording = args.recording.resolve(strict=True)
    manifest = recording / "frames.jsonl" if recording.is_dir() else recording
    if args.dataset_root:
        root = args.dataset_root.resolve(strict=True)
        release = args.release or "v1.0-mini"
    else:
        metadata = read_json(manifest.parent / "import.json")
        if metadata.get("type") != "NuScenesImport":
            raise ValueError("Choose a prepared nuScenes recording or supply its original dataset root")
        source = metadata["source"]
        root = Path(source["dataset"]).resolve(strict=True)
        release = source["release"]
        if args.release and args.release != release:
            raise ValueError("The requested release differs from the prepared recording")
    if release not in ("v1.0-mini", "v1.0-trainval"):
        raise ValueError("Detection comparison requires a nuScenes release with official annotations")
    frames = checked_capture(manifest, root, release, args.scene)
    plan = {"type": "NuScenesFusionInput", "schema_version": 1, "dataset_root": str(root), "release": release,
            "prepared_sha256": sha256(manifest), "cameras_per_frame": len(CAMERAS),
            "samples": [{"sample_token": frame["sample_token"], "lidar_token": frame["frame"], "scene": frame["scene"],
                         "timestamp_ns": frame["timestamp_ns"]} for frame in frames]}
    return frames, plan


def read_existing_comparison(path, frames, release, *, dataset="nuscenes"):
    report = read_json(path)
    if (not isinstance(report, dict) or report.get("type") != "CameraLidarDetectionComparison"
            or type(report.get("schema_version")) is not int or report["schema_version"] != 1
            or report.get("dataset") != dataset or report.get("release") != release
            or report.get("coordinates") != "lidar_flu" or report.get("units") != "meters"):
        raise ValueError(f"Choose a {dataset} comparison report for this dataset release")
    rows = report["frames"]
    summary = report["summary"]
    if (not isinstance(rows, dict) or rows.keys() != {frame["frame"] for frame in frames}
            or not isinstance(summary, dict) or type(summary.get("frames")) is not int or summary["frames"] != len(frames)):
        raise ValueError("The comparison report must cover every selected recording frame")
    sources = report["sources"]
    modes = tuple(mode for mode in DETECTOR_SOURCES if mode in sources)
    for frame in frames:
        row = rows[frame["frame"]]
        keys = ("sample_token", "scene", "timestamp_ns", "timestamp_domain")
        pose = np.asarray(row["world_from_lidar"])
        if (any(type(row[key]) is not type(frame[key]) or row[key] != frame[key] for key in keys)
                or pose.shape != (16,) or pose.dtype.kind not in "fiu"
                or not np.allclose(pose, np.asarray(frame["world_from_lidar"]).ravel(), atol=1e-6, rtol=0)
                or any(not isinstance(row.get(mode), dict) for mode in modes)):
            raise ValueError(f"The comparison frame does not match the recording: {frame['frame']}")
    return report, modes


def retain_official_evaluation(path, frames, plan, modes, provenance):
    previous, previous_modes = read_existing_comparison(path, frames, plan["release"])
    previous_provenance = previous.get("provenance", {})
    if not isinstance(previous_provenance, dict):
        raise ValueError("The earlier report needs valid prediction provenance")
    if "official_evaluation" not in previous_provenance:
        return
    earlier = submission_identities(previous_modes, previous_provenance)
    current = submission_identities(modes, provenance)
    if any(current.get(mode) != identity for mode, identity in earlier.items()):
        raise ValueError("Keep the same prediction files when retaining their official scores")
    # Validate legacy associations against the earlier sources before copying any scores.
    attach_official_evaluation([], previous_modes, previous_provenance, plan)
    provenance["official_evaluation"] = previous_provenance["official_evaluation"]
    attach_official_evaluation([], modes, provenance, plan)


def build_report(args):
    frames, plan = comparison_input(args)
    release = plan["release"]
    if args.existing_report:
        report, modes = read_existing_comparison(args.existing_report, frames, release)
        attach_official_evaluation(args.official_evaluation, modes, report.get("provenance"), plan)
        return report, plan

    tables = Path(plan["dataset_root"]) / release
    categories = nusc._index(nusc._records(tables / "category.json"), "token", "category")
    samples = {row["sample_token"] for row in frames}
    labels = nusc._load_annotations(tables, samples, categories)

    sources = {"dataset": "nuScenes official annotations"}
    provenance = {}
    saved = args.lidar_labels or []
    raw = {}
    if args.lcf3d_run:
        raw, provenance = read_lcf3d_run(args.lcf3d_run, release)
        sources.update(lidar="LCF3D LiDAR branch", fusion="LCF3D camera and LiDAR")
    elif args.submission:
        raw, names, provenance = read_recording_submissions(args.submission, samples)
        sources.update(names)
    elif saved:
        sources["lidar"] = "Saved LiDAR detector results"

    rows = {}
    for frame in frames:
        sample = frame["sample_token"]
        annotations = official_boxes(frame, labels.get(sample, ()))
        row = {"scene": frame["scene"], "sample_token": sample, "timestamp_ns": frame["timestamp_ns"],
               "timestamp_domain": frame["timestamp_domain"],
               "world_from_lidar": np.asarray(frame["world_from_lidar"]).ravel().tolist(), "dataset": annotations}
        for mode, submission in raw.items():
            row[mode] = compare(frame, predictions(frame, submission, sources[mode]), annotations, args.score)
        if saved:
            row["lidar"] = compare(frame, saved_lidar_boxes(frame, saved), annotations, args.score)
        rows[frame["frame"]] = row

    modes = tuple(mode for mode in DETECTOR_SOURCES if mode in sources)
    report = {"type": "CameraLidarDetectionComparison", "schema_version": 1, "dataset": "nuscenes",
              "release": release, "coordinates": "lidar_flu", "units": "meters", "match_distance_m": MATCH_DISTANCE_M,
              "score_threshold": args.score, "sources": sources, "provenance": provenance, "frames": rows,
              "summary": summarize_report(rows, modes),
              "match_policy": "Greedy same-class matching by descending prediction confidence with a strict 2 m horizontal "
                              "center distance. Both sides use class ranges. Reference boxes require LiDAR or radar returns. "
                              "Counts are per-frame diagnostics; the official evaluator applies additional ignore rules."}
    if args.retain_scores_from:
        retain_official_evaluation(args.retain_scores_from, frames, plan, modes, provenance)
    if args.official_evaluation:
        attach_official_evaluation(args.official_evaluation, modes, provenance, plan)
    return report, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Prepared nuScenes folder or frames.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Create a new result directory")
    parser.add_argument("--dataset-root", type=Path, help="Use an explicit original nuScenes dataset root")
    parser.add_argument("--release", choices=("v1.0-mini", "v1.0-trainval"))
    parser.add_argument("--scene", action="append", help="Limit to selected prepared scene names")
    parser.add_argument("--score", type=float, default=0.10, help="Minimum score for per-frame diagnostics")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--lcf3d-run", type=Path, help="Directory published by the original LCF3D runner")
    source.add_argument("--submission", type=Path, action="append",
                        help="Standard nuScenes detection JSON; repeat once to compare models or camera/LiDAR sensor modes")
    source.add_argument("--existing-report", type=Path, help="Copy a comparison report and attach verified metrics")
    source.add_argument("--lidar-labels", type=Path, action="append", help="Saved Studio LiDAR prediction labels directory; repeat for disjoint scenes")
    parser.add_argument("--retain-scores-from", type=Path,
                        help="Earlier report for the same recording and predictions; keep its scores when adding a second submission")
    parser.add_argument("--official-evaluation", type=Path, action="append",
                        help="Verified official score directory for a standard submission in the report; repeat for the other detector")
    args = parser.parse_args()
    try:
        if not 0 <= args.score <= 1:
            raise ValueError("Choose a confidence between 0 and 1")
        if args.submission and len(args.submission) > 2:
            raise ValueError("Choose at most two nuScenes prediction files")
        if args.retain_scores_from and len(args.submission or ()) != 2:
            raise ValueError("Retaining scores requires two submissions that include the earlier prediction source")
        if args.existing_report and not args.official_evaluation:
            raise ValueError("Provide at least one official evaluation to attach to the existing report")
        if args.official_evaluation and len(args.official_evaluation) > (2 if args.existing_report else len(args.submission or ())):
            raise ValueError("Choose at most one official evaluation for each standard submission")
        output = args.output.resolve()
        if output.exists():
            raise FileExistsError(f"Choose a new comparison directory: {output}")
        report, plan = build_report(args)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".fusion-comparison-", dir=output.parent) as temporary:
            stage = Path(temporary) / "result"
            stage.mkdir()
            write_json(stage / "report.json", report)
            write_json(stage / "inference_input.json", plan)
            stage.rename(output)
        print(json.dumps({"report": str(output / "report.json"), **report["summary"]}, allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Camera + LiDAR comparison: {error}\n")


if __name__ == "__main__":
    main()
