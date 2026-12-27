"""Run the native detector on one imported nuScenes scene and create review labels."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import signal
from types import SimpleNamespace

if __package__:
    from .nuscenes_import import RELEASES
    from .perception_data import nusc, project
else:
    from nuscenes_import import RELEASES
    from perception_data import nusc, project

from benchmark_perception import DEFAULT_TRACKING, DETECTORS, run_backend
from nuscenes_benchmark_metrics import CANDIDATE_MIN, evaluate_objects


def read_import_source(recording, *, required_tables=None):
    source = json.loads((recording / "import.json").read_text(encoding="utf-8"))
    if source.get("type") != "NuScenesImport":
        raise ValueError("Open a recording from Import nuScenes folder")
    source = source["source"]
    release = source["release"]
    if release not in RELEASES:
        raise ValueError(f"Unsupported nuScenes release: {release}")
    root = Path(source["dataset"]).resolve(strict=True)
    verified = set()
    for name, size, mtime in source["tables"]:
        if not re.fullmatch(r"[a-z_]+", name):
            raise ValueError("Invalid metadata table in the import")
        if required_tables is not None and name not in required_tables:
            continue
        status = (root / release / f"{name}.json").stat()
        if (status.st_size, status.st_mtime_ns) != (size, mtime):
            raise ValueError("The source metadata changed. Import the dataset again before detecting.")
        verified.add(name)
    if required_tables is not None and verified != set(required_tables):
        raise ValueError("The import does not identify every required scan and pose table")
    return root, release


def read_scene(recording, scene, *, required_tables=None):
    manifest = recording / "frames.jsonl"
    root, release = read_import_source(recording, required_tables=required_tables)
    frames = []
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            frame = json.loads(line)
            if frame["scene"] != scene:
                continue
            if (frame["dataset"] != "nuscenes" or frame["timestamp_domain"] != "nuscenes_unix"
                    or not nusc.FRAME_TOKEN.fullmatch(frame["frame"])
                    or not nusc.FRAME_TOKEN.fullmatch(frame["sample_token"])
                    or type(frame["timestamp_ns"]) is not int or frame["timestamp_ns"] <= 0
                    or (frames and frame["timestamp_ns"] <= frames[-1]["timestamp_ns"])):
                raise ValueError(f"Invalid nuScenes keyframe: {frame['frame']}")
            frame["cloud"] = str((recording / frame["cloud"]).resolve(strict=True))
            if frame["cloud"] != str((recording / frame["lidar"]).resolve(strict=True)):
                raise ValueError(f"LiDAR and detector clouds differ for {frame['frame']}")
            frames.append(frame)
    if not frames:
        raise ValueError(f"No keyframes for {scene} in {manifest}")
    return root, release, frames


def prepare_scans(root, release, scene, selected, keyframes_only, manifest):
    metadata = root / release
    samples = {scene: [frame["sample_token"] for frame in selected]}
    dataset = None
    if release != "v1.0-test":
        frames, categories = nusc._make_frames(root, metadata, samples, keyframes_only)
        dataset = nusc.BenchmarkDataset(root, release, "selected-scene", frames,
                                       tuple(frame for frame in frames if frame.keyframe), categories)
        scans = [(frame.scene, frame.frame, frame.timestamp_ns, int(frame.keyframe), frame.cloud,
                  *nusc._rotation_matrix(frame.sensor_rotation), *frame.sensor_translation) for frame in frames]
    else:
        rows, calibration = nusc._lidar_rows(metadata, samples, keyframes_only)
        poses = {token: nusc._pose(row, f"calibration {token}") for token, row in calibration.items()}
        scans = []
        for name, row in rows:
            token = row["token"]
            if not nusc.FRAME_TOKEN.fullmatch(token) or type(row["timestamp"]) is not int or row["timestamp"] <= 0:
                raise ValueError(f"Invalid LIDAR_TOP sample: {token}")
            cloud = nusc._blob(root, row["filename"])
            if not cloud.stat().st_size or cloud.stat().st_size % nusc.SCAN_POINT_BYTES:
                raise ValueError(f"Invalid nuScenes point records: {cloud}")
            rotation, translation = poses[row["calibrated_sensor_token"]]
            scans.append((name, token, row["timestamp"] * 1000, int(row["is_key_frame"]), cloud,
                          *nusc._rotation_matrix(rotation), *translation))
    keyframes = [(token, timestamp, str(cloud.resolve())) for _, token, timestamp, key, cloud, *_ in scans if key]
    if keyframes != [(frame["frame"], frame["timestamp_ns"], frame["cloud"]) for frame in selected]:
        raise ValueError("The prepared keyframes differ from the original LiDAR data")
    if len({scan[1] for scan in scans}) != len(scans):
        raise ValueError("The scene contains repeated LiDAR tokens")
    with manifest.open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(nusc.MANIFEST_COLUMNS)
        writer.writerows(scans)
    return len(scans), dataset


def review_cases(output, frames):
    counts = defaultdict(Counter)
    with (output / "object-errors.tsv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            counts[row["frame"]].update(missed=int(row["fn"]), false_positives=int(row["fp"]))
    cases = [{"frame": frame["frame"], **counts[frame["frame"]]} for frame in frames
             if sum(counts[frame["frame"]].values())]
    return sorted(cases, key=lambda case: -(case["missed"] + case["false_positives"]))


def native_hashes(directory):
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file()}


def scan_hashes(manifest):
    with manifest.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    return {row["cloud"]: hashlib.sha256(Path(row["cloud"]).read_bytes()).hexdigest() for row in rows}


def reuse_native(source, destination, manifest, scene, model, score, sweeps):
    report = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    if (report.get("type") != "NuScenesNativeDetection" or report.get("version") != 1
            or any(report.get(k) != v for k, v in {"scene": scene, "model": model, "score": score, "sweeps": sweeps}.items())
            or (source / "scans.tsv").read_bytes() != manifest.read_bytes()
            or scan_hashes(manifest) != report.get("scan_sha256")
            or native_hashes(source / "native") != report.get("native_sha256")):
        raise ValueError("The saved native inference differs from the selected scans, model or settings")
    shutil.copytree(source / "native", destination)
    if native_hashes(destination) != report["native_sha256"]:
        raise ValueError("The saved native results changed while copying")


def detect(recording, scene, model, score, sweeps, output, runner, python_root=None, *,
           native_only=False, native_source=None):
    if native_only and native_source is not None:
        raise ValueError("Choose native inference or camera-label refresh")
    if model not in DETECTORS or not CANDIDATE_MIN <= score <= 1:
        raise ValueError(f"Choose a detector and a score between {CANDIDATE_MIN} and 1")
    if not re.fullmatch(r"scene-[0-9]{4}", scene):
        raise ValueError("Choose a nuScenes scene")
    recording = recording.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    completed = output / "result"
    if completed.exists():
        raise FileExistsError(f"A completed detection run already exists at {completed}")
    staging = output / ".staging"
    staging.mkdir()
    try:
        print("Checking the imported LiDAR keyframes…", flush=True)
        root, release, frames = read_scene(recording, scene)
        manifest = staging / "scans.tsv"
        scan_count, dataset = prepare_scans(root, release, scene, frames, not sweeps, manifest)
        tracking = [DEFAULT_TRACKING] if sweeps else []
        arguments = SimpleNamespace(runner=runner, studio_runner=True, python_root=python_root,
                                    score=score, track=tracking)
        native = staging / "native"
        if native_source is None:
            run_backend(arguments, "objects", model, native, manifest)
        else:
            print("Reusing verified LiDAR inference…", flush=True)
            reuse_native(native_source, native, manifest, scene, model, score, sweeps)

        if native_only:
            result = {"type": "NuScenesNativeDetection", "version": 1,
                      "manifest": str(recording / "frames.jsonl"), "release": release,
                      "scene": scene, "model": model, "score": score, "sweeps": sweeps,
                      "scans": scan_count, "native_sha256": native_hashes(native), "scan_sha256": scan_hashes(manifest)}
            (staging / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            staging.rename(completed)
            return result

        print("Projecting the detection boxes onto the calibrated cameras…", flush=True)
        projection_input = staging / "projection"
        projection_input.mkdir()
        with (projection_input / "frames.jsonl").open("x", encoding="utf-8") as stream:
            for frame in frames:
                stream.write(json.dumps(frame, allow_nan=False) + "\n")
        labels = project(projection_input, native, staging / "labels", model, 50_000_000, score, False,
                         run_manifest=manifest, exclude_ego_vehicles=True, filter_snapshot=True)
        shutil.rmtree(projection_input)
        metrics = None
        cases = []
        if dataset is not None:
            print("Comparing with the official 3D annotations…", flush=True)
            metrics = evaluate_objects(dataset, native, score)
            if not sweeps:
                # The native runner also emits its default tracker on keyframes.
                # A 2 Hz scan sequence does not represent full-rate track quality.
                for key in ("tracking", "tracking_policy", "identity_policy"):
                    del metrics[key]
            cases = review_cases(native, frames)
        result = {"type": "NuScenesSceneDetection", "version": 1, "manifest": str(recording / "frames.jsonl"),
                  "release": release, "scene": scene, "model": model, "score": score, "sweeps": sweeps,
                  "scans": scan_count, "labels": labels, "metrics": metrics, "cases": cases}
        (staging / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staging.rename(completed)
        return result
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Recording prepared by the Studio's nuScenes importer")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--model", choices=DETECTORS, default="tiny")
    parser.add_argument("--score", type=float, default=.35)
    parser.add_argument("--sweeps", action="store_true", help="Process all linked LiDAR sweeps and run the tracker")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--python-root", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native-only", action="store_true", help="Save reusable original LiDAR inference")
    modes.add_argument("--native-source", type=Path, help="Reproject a verified native-only run without repeating inference")
    args = parser.parse_args()

    def cancel(_number, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        detect(args.recording, args.scene, args.model, args.score, args.sweeps, args.output,
               args.runner, args.python_root, native_only=args.native_only, native_source=args.native_source)
    except KeyboardInterrupt:
        parser.exit(130, "Detection cancelled.\n")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"nuScenes detection: {error}\n")


if __name__ == "__main__":
    main()
