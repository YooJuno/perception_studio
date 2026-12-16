"""Run the Studio's native LiDAR models and review them on a prepared AV2 recording."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import re
import shutil
import signal
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

if __package__:
    from .perception_data import rigid_transform, teacher_scene, validate_scene, write_recording
    from .fusion_comparison import (
        MATCH_DISTANCE_M, compare, in_class_range, read_existing_comparison, read_json, records,
        sha256, summarize_report, write_json,
    )
else:
    from perception_data import rigid_transform, teacher_scene, validate_scene, write_recording
    from fusion_comparison import (
        MATCH_DISTANCE_M, compare, in_class_range, read_existing_comparison, read_json, records,
        sha256, summarize_report, write_json,
    )

from benchmark_perception import run_backend


MODELS = {
    "tiny": "CenterPoint tiny (fast)", "short_range": "AWML ShortRange", "base": "CenterPoint base",
    "transfusion": "TransFusion LiDAR", "sigma": "CenterPoint Sigma", "short_range_v4": "Autoware ShortRange v4.1",
}
CLASSES = {
    "REGULAR_VEHICLE": "car", "PEDESTRIAN": "pedestrian", "BICYCLE": "bicycle",
    "BUS": "bus", "SCHOOL_BUS": "bus", "ARTICULATED_BUS": "bus",
    "BOX_TRUCK": "truck", "TRUCK": "truck", "TRUCK_CAB": "truck",
}
RANGES_M = {category: 50. for category in CLASSES.values()}
SOURCES = ("lidar", "candidate")
DETECTION_FILES = ("detections.tsv", "timings.tsv")


def read_inputs(manifest):
    receipt = read_json(manifest.parent / "import.json")
    log = receipt.get("log_id", "")
    if (receipt.get("type") != "Argoverse2Import" or receipt.get("schema_version") != 1 or
            not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", log) or
            sha256(manifest) != receipt.get("frames_sha256")):
        raise ValueError("Open an intact Argoverse 2 Sensor recording.")
    frames = list(records(manifest))
    last_time = 0
    for frame in frames:
        stamp = frame["timestamp_ns"]
        if (frame["scene"] != log or frame["dataset"] != "argoverse2" or frame["timestamp_domain"] != "av2_city" or
                type(stamp) is not int or stamp <= last_time or frame["frame"] != str(stamp) or
                frame["sample_token"] != frame["frame"] or frame["lidar"] != frame["cloud"]):
            raise ValueError("The AV2 scan order, identity or timestamp differs from the imported recording.")
        last_time = stamp
    if not frames or len(frames) != receipt["frames"]:
        raise ValueError("The AV2 recording is missing prepared scans.")
    return log, frames, receipt["frames_sha256"]


def reference_frames(folder, log, frames):
    returns = {}
    for track in records(folder / "tracklets.jsonl"):
        if track["scene"] != log or track["source"] != "ground_truth":
            raise ValueError("The AV2 point counts must belong to the official tracks for this recording.")
        for box in track["observations"]:
            key = (box["frame"], track["track_id"])
            count = box["dataset_annotation"]["lidar_points"]
            if key in returns or type(count) is not int or count < 0:
                raise ValueError("Invalid AV2 annotation point count.")
            returns[key] = count
    result = {}
    for frame in frames:
        token = frame["frame"]
        document = validate_scene(read_json(folder / token / "scene.json"))
        if (document["source"] != "ground_truth" or document["frame_id"] != "lidar_flu" or
                document["scene_id"] != token or document["timestamp_ns"] != frame["timestamp_ns"] or
                document["timestamp_domain"] != frame["timestamp_domain"] or
                not (abs(rigid_transform(document["T_world_frame"]) -
                         rigid_transform(frame["world_from_lidar"])) <= 1e-6).all()):
            raise ValueError(f"AV2 annotation pose or time differs for scan {token}.")
        boxes = []
        for box in document["boxes"]:
            category = CLASSES.get(box["class_name"])
            if category and returns[token, box["id"]] > 0:
                normalized = {**box, "class_name": category}
                if in_class_range(frame, normalized, RANGES_M):
                    boxes.append(normalized)
        result[token] = boxes
    return result


def native_results(directory, log, tokens):
    rows = defaultdict(list)
    timings = {}
    providers = set()
    with (directory / "timings.tsv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            token, elapsed = row["frame"], float(row["detector_ms"])
            if (row["scene"] != log or token not in tokens or token in timings or
                    not math.isfinite(elapsed) or elapsed <= 0 or int(row["point_count"]) <= 0 or not row["provider"]):
                raise ValueError("The original detector did not process the expected AV2 scans.")
            timings[token] = elapsed
            providers.add(row["provider"])
    if timings.keys() != tokens:
        raise ValueError("The original detector did not finish all AV2 scans.")
    with (directory / "detections.tsv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["scene"] != log or row["frame"] not in tokens:
                raise ValueError("The detector returned a different AV2 scan.")
            rows[row["frame"]].append(row)
    return rows, {"providers": sorted(providers), "median_processing_ms": median(timings.values())}


def native_receipt(directory):
    return {file: sha256(directory / file) for file in DETECTION_FILES}


def verify_saved_detections(path, frames, manifest_hash):
    report, modes = read_existing_comparison(path, frames, "sensor-val", dataset="argoverse2")
    provenance = report["provenance"]
    if modes not in (("lidar",), SOURCES) or provenance["prepared_sha256"] != manifest_hash:
        raise ValueError("Choose the original LiDAR detections for this AV2 recording.")
    native = provenance["native_detectors"]
    models = [native[mode]["model"] for mode in modes]
    if len(set(models)) != len(models) or any(model not in MODELS for model in models):
        raise ValueError("The saved AV2 report has invalid detector identities.")
    return models, native


def copy_saved_detections(source, directory, expected):
    directory.mkdir()
    for file in DETECTION_FILES:
        shutil.copyfile(source / file, directory / file)
    hashes = native_receipt(directory)
    if hashes != expected or hashes != native_receipt(source):
        raise ValueError("The saved AV2 detector outputs changed. Run the models again to refresh them.")
    return hashes


def run(manifest, output, runner, python_root, models, threshold, reuse_report=None):
    if not 0.10 <= threshold <= 1.0:
        raise ValueError("Choose a confidence between 0.10 and 1.")
    log, frames, manifest_hash = read_inputs(manifest)
    saved = {}
    if reuse_report:
        models, saved = verify_saved_detections(reuse_report, frames, manifest_hash)
    if not 1 <= len(models) <= len(SOURCES) or len(set(models)) != len(models):
        raise ValueError("Choose one or two different LiDAR models.")
    print("Argoverse 2 checking official 3D labels…", flush=True)
    reference = reference_frames(manifest.parent / "labels" / log, log, frames)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".av2-detection-", dir=output.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        scans = stage / "scans.tsv"
        write_recording(stage, frames, detector_path_base=manifest.parent)
        (stage / "frames.jsonl").unlink()
        if reuse_report and (reuse_report.parent / "scans.tsv").read_bytes() != scans.read_bytes():
            raise ValueError("Saved AV2 detections use different scans or calibration.")
        settings = SimpleNamespace(runner=runner, studio_runner=True, python_root=python_root,
                                   score=threshold, track=[])
        report_rows = {
            f["frame"]: {"scene": log, "sample_token": f["sample_token"], "timestamp_ns": f["timestamp_ns"],
                         "timestamp_domain": f["timestamp_domain"],
                         "world_from_lidar": rigid_transform(f["world_from_lidar"]).ravel().tolist(),
                         "dataset": reference[f["frame"]]}
            for f in frames
        }
        native = {}
        for mode, model in zip(SOURCES, models):
            directory = stage / model
            if reuse_report:
                print(f"Argoverse 2 re-scoring {MODELS[model]}…", flush=True)
                source = reuse_report.parent / model
                expected = saved[mode].get("output_sha256")
                hashes = copy_saved_detections(source, directory, expected if expected is not None else native_receipt(source))
            else:
                print(f"Argoverse 2 running {MODELS[model]}…", flush=True)
                run_backend(settings, "objects", model, directory, scans)
                hashes = native_receipt(directory)
            detections, timing = native_results(directory, log, reference.keys())
            native[mode] = {"model": model, "output_sha256": hashes, **timing}
            for frame in frames:
                token = frame["frame"]
                scene = teacher_scene(frame, detections[token], model)
                boxes = [{**b, "class_name": "pedestrian" if b["class_name"] == "person" else b["class_name"]}
                         for b in scene["boxes"]]
                report_rows[token][mode] = compare(frame, boxes, reference[token], threshold, RANGES_M)
        modes = SOURCES[:len(models)]
        summary = summarize_report(report_rows, modes, RANGES_M)
        summary["scope"] = (f"AV2 frame diagnostics · 5 classes within 50 m · 2 m center match · "
                            f"minimum score {threshold:.2f}")
        report = {
            "type": "CameraLidarDetectionComparison", "schema_version": 1, "dataset": "argoverse2",
            "release": "sensor-val", "coordinates": "lidar_flu", "units": "meters",
            "match_distance_m": MATCH_DISTANCE_M, "score_threshold": threshold, "show_detector_names": True,
            "sources": {"dataset": "AV2 cuboids · comparison scope", **dict(zip(modes, (MODELS[m] for m in models)))},
            "provenance": {"prepared_sha256": manifest_hash, "native_detectors": native, "class_mapping": CLASSES},
            "frames": report_rows, "summary": summary,
            "match_policy": "Studio frame review. Five shared classes within 50 m of the vehicle. "
                            "Reference cuboids require LiDAR returns. Greedy same-class matching within 2 m "
                            "of the horizontal box center, highest confidence first.",
        }
        write_json(stage / "report.json", report)
        stage.rename(output)
    print(f"Argoverse 2 comparison ready for {len(frames)} scans.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--python-root", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", action="append", choices=MODELS)
    source.add_argument("--reuse-report", type=Path)
    parser.add_argument("--score", type=float, default=.35)
    args = parser.parse_args()
    if not args.reuse_report and (args.runner is None or args.python_root is None):
        parser.error("Native inference needs --runner and --python-root.")

    def cancel(_number, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        run(args.recording.resolve(strict=True), args.output.resolve(), args.runner, args.python_root,
            args.model, args.score, args.reuse_report.resolve(strict=True) if args.reuse_report else None)
    except KeyboardInterrupt:
        parser.exit(130, "Argoverse 2 detection cancelled.\n")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Argoverse 2 detection: {error}\n")


if __name__ == "__main__":
    main()
