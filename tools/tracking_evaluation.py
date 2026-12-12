"""Replay a prepared Boreas scene and compare native tracks with its published IDs."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .industrial.python.runtime_environment import prepare_runtime
    from .tracking_review_data import CLASSES, geometry, native_tracks, review_report, reviewed_tracks, score_inputs, write_tracklets
else:
    from industrial.python.runtime_environment import prepare_runtime
    from tracking_review_data import CLASSES, geometry, native_tracks, review_report, reviewed_tracks, score_inputs, write_tracklets

DATASET = "boreas-objects-v1"
PROFILES = {"studio": (3, .8), "early": (2, .8), "long-gap": (3, 1.5)}
TRACK_EVAL = "1.3.0"
SHAPELY = "2.1.2"


def interpreter(directory):
    return directory / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def scoring_python(directory):
    def available(root):
        python = interpreter(root)
        return python.is_file() and subprocess.run(
            [str(python), "-c", "from importlib.metadata import version; import trackeval, shapely; "
             f"assert version('trackeval') == '{TRACK_EVAL}' and shapely.__version__ == '{SHAPELY}'"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

    if not available(directory):
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".trackeval-", dir=directory.parent) as temporary:
            staged = Path(temporary) / "runtime"
            print("Installing the TrackEval runtime…", flush=True)
            installer = prepare_runtime(staged, lambda command: subprocess.run(command).returncode)
            subprocess.run([*installer, "--disable-pip-version-check", "install", "--no-input",
                            f"trackeval=={TRACK_EVAL}", f"shapely=={SHAPELY}"], check=True)
            try:
                staged.rename(directory)
            except OSError:
                if not available(directory):
                    raise ValueError(f"Could not use the TrackEval runtime at {directory}")
    return interpreter(directory)


def load_frames(manifest, scene):
    with manifest.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    frames = [row for row in rows if row["scene"] == scene]
    if (not frames or any(row["dataset"] != DATASET or row["timestamp_domain"] != "boreas_unix"
                          or not row["frame"].isascii() or not row["frame"].isdigit()
                          or int(row["frame"]) * 1000 != row["timestamp_ns"] for row in frames)):
        raise ValueError("Select a prepared Boreas Objects scene with original scan timestamps")
    stamps = [row["timestamp_ns"] for row in frames]
    if stamps != sorted(set(stamps)):
        raise ValueError("Boreas capture times must be unique and ordered")
    return frames


def labels_by_frame(directory, frames, digest=None):
    if __package__:
        from .tracking_metrics import Box
    else:
        from tracking_metrics import Box
    truth = {}
    for frame in frames:
        token = frame["frame"]
        source = directory / "labels" / frame["scene"] / token / "scene.json"
        if not source.is_file():
            continue
        snapshot = json.loads(source.read_text(encoding="utf-8"))
        if (snapshot.get("type") != "SceneSnapshot" or snapshot.get("schema_version") != 1
                or snapshot.get("source") != "ground_truth" or snapshot.get("frame_id") != "lidar_flu"
                or snapshot.get("units") != "meters" or snapshot.get("scene_id") != token
                or snapshot.get("timestamp_ns") != frame["timestamp_ns"]
                or snapshot.get("timestamp_domain") != frame["timestamp_domain"]
                or snapshot.get("provenance", {}).get("annotation_origin") != "dataset"
                or snapshot.get("provenance", {}).get("dataset_id") != DATASET):
            raise ValueError(f"Reference annotations do not match the original Boreas frame {token}")
        if digest is not None:
            digest.update(json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        categories, ids = defaultdict(list), set()
        for row in snapshot["boxes"]:
            category, identity = row["class_name"], row["id"]
            if not isinstance(identity, str) or not identity or identity in ids:
                raise ValueError(f"Invalid or repeated dataset object ID at {token}")
            ids.add(identity)
            if category not in CLASSES:
                continue
            x, y, z, w = row["orientation_xyzw"]
            if not math.isclose(math.hypot(x, y, z, w), 1., abs_tol=1e-5) or abs(x) + abs(y) > 1e-5:
                raise ValueError(f"Expected a LiDAR yaw box in the Boreas annotations at {token}")
            box = geometry(row["center"], row["size"], 2 * math.atan2(z, w))
            if math.hypot(*box[:2]) <= CLASSES[category]:
                categories[category].append(Box(identity, box))
        truth[token] = categories
    if not truth or not any(any(frame.values()) for frame in truth.values()):
        raise ValueError("The prepared scene has no matching published Boreas boxes")
    return truth


def replay(executable, manifest, directory, frames, truth, sensor_height, threshold):
    import numpy as np

    manifest_columns = ("scene", "frame", "timestamp_ns", "keyframe", "cloud",
                        "r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22", "tx", "ty", "tz")
    native = directory / "native"
    scans = directory / "scans"
    scans.mkdir()
    path = directory / "scans.tsv"
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, delimiter="\t", lineterminator="\n")
        writer.writerow(manifest_columns)
        for frame in frames:
            token = frame["frame"]
            points = np.fromfile(manifest.parent / frame["lidar"], dtype="<f4").reshape(-1, 4)
            if not points.size or not np.isfinite(points).all():
                raise ValueError(f"Invalid Boreas point cloud at {token}")
            packed = np.zeros((len(points), 5), dtype="<f4")
            packed[:, :4] = points
            filename = scans / f"{token}.bin"
            packed.tofile(filename)
            writer.writerow((frame["scene"], token, frame["timestamp_ns"], int(token in truth), filename,
                             1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, sensor_height))
    cmd = [str(executable), "lidar", "--benchmark-backend", "--manifest", str(path), "--output", str(native),
           "--detector", "tiny", "--score", str(threshold)]
    for name, (hits, gap) in PROFILES.items():
        cmd.extend(("--track", f"{name}:{hits}:{gap}"))
    subprocess.run(cmd, check=True)
    shutil.rmtree(scans)
    return native


def score_profiles(scored_frames, truth, predictions, *, with_events=True):
    if __package__:
        from .tracking_metrics import score_tracking
    else:
        from tracking_metrics import score_tracking
    metrics, switches = [], []
    for profile, observations in predictions.items():
        for category in CLASSES:
            target = [truth[row["frame"]][category] for row in scored_frames]
            estimate = [observations[row["frame"], category] for row in scored_frames]
            summary, events = score_tracking(scored_frames, target, estimate)
            metrics.append({"name": profile, "class_name": category, **summary})
            if with_events:
                switches.extend({"profile": profile, "class_name": category, **event} for event in events)
    switches.sort(key=lambda row: (row["timestamp_ns"], row["profile"], row["ground_truth_id"]))
    return metrics, switches


def evaluate(args):
    manifest = (args.recording / "frames.jsonl" if args.recording.is_dir() else args.recording).resolve()
    frames = load_frames(manifest, args.scene)
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if args.review_report:
        original = review_report(args.review_report, args.scene, len(frames))
        tracks = native_tracks(args.review_report.parent / "native", args.scene, frames,
                               original["sensor_height_m"], original["score_threshold"])
        write_tracklets(output, tracks)
        print(output, flush=True)
        return

    from importlib.metadata import version
    if version("trackeval") != TRACK_EVAL:
        raise ValueError(f"TrackEval {TRACK_EVAL} is required for this evaluation protocol")
    baseline = review_report(args.baseline, args.scene, len(frames)) if args.revision else None
    height = baseline["sensor_height_m"] if baseline else args.sensor_height
    score = baseline["score_threshold"] if baseline else args.score
    if not math.isfinite(height) or height <= 0 or not 0 < score <= 1:
        raise ValueError("Use a positive sensor height and a confidence threshold between 0 and 1")
    digest = hashlib.sha256()
    truth = labels_by_frame(manifest.parent, frames, digest)
    reference_digest = digest.hexdigest()
    scored_frames = [frame for frame in frames if frame["frame"] in truth]
    if baseline and (baseline.get("labeled_scans") != len(scored_frames) or baseline.get("iou_threshold") != .5
                     or baseline.get("evaluation_ranges_m") != CLASSES or baseline.get("trackeval") != TRACK_EVAL):
        raise ValueError("The revision must use the original labeled scans and TrackEval protocol")
    if baseline and "annotation_sha256" in baseline:
        if baseline["annotation_sha256"] != reference_digest:
            raise ValueError("The original evaluation used different reference labels")
    elif baseline:
        # Older reports predate the label digest. Recompute the saved baseline with the current labels.
        original = native_tracks(args.baseline.parent / "native", args.scene, frames, height, score)
        metrics, _ = score_profiles(scored_frames, truth, score_inputs(original, truth), with_events=False)
        saved = {(item["name"], item["class_name"]): item for item in baseline["profiles"]}
        mismatch = "The current reference labels and native tracks do not reproduce the original metrics"
        if len(metrics) != len(saved):
            raise ValueError(mismatch)
        for row in metrics:
            earlier = saved.get((row["name"], row["class_name"]))
            fields = row.keys() - {"name", "class_name"}
            if earlier is None or any(not math.isclose(row[key], earlier[key], rel_tol=1e-10, abs_tol=1e-10)
                                      for key in fields):
                raise ValueError(mismatch)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tracking-", dir=output.parent) as temporary:
        scratch = Path(temporary)
        if baseline:
            tracks = reviewed_tracks(args.revision, args.baseline.parent / "review-tracklets.jsonl", frames,
                                     baseline["profiles"])
        else:
            native = args.predictions if args.predictions else replay(
                args.app, manifest, scratch, frames, truth, height, score)
            tracks = native_tracks(native, args.scene, frames, height, score)
        predictions = score_inputs(tracks, truth)
        metrics, events = score_profiles(scored_frames, truth, predictions)
        report = {"type": "BoreasTrackingEvaluation", "schema_version": 1, "scene": args.scene,
                  "timestamp_domain": "boreas_unix", "trackeval": TRACK_EVAL,
                  "recording": str(manifest), "replay_scans": len(frames), "labeled_scans": len(scored_frames),
                  "duration_s": (frames[-1]["timestamp_ns"] - frames[0]["timestamp_ns"]) / 1e9,
                  "sensor_height_m": height, "score_threshold": score, "iou_threshold": .5,
                  "evaluation_ranges_m": CLASSES, "annotation_sha256": reference_digest,
                  "profiles": metrics, "events": events}
        result = scratch / "result"
        result.mkdir()
        if baseline:
            report["source_revision"] = str(args.revision.resolve())
            report["baseline_report"] = str(args.baseline.resolve())
        elif args.app:
            native.rename(result / "native")
            report["detector"] = "centerpoint-tiny-v4.1"
            report["profile_settings"] = {
                key: {"confirmation_frames": hits, "hold_seconds": hold} for key, (hits, hold) in PROFILES.items()
            }
        else:
            (result / "native").mkdir()
            for filename in ("tracks.tsv", "tracking-timings.tsv", "detections.tsv", "timings.tsv"):
                if (native / filename).is_file():
                    shutil.copyfile(native / filename, result / "native" / filename)
        if not baseline:
            write_tracklets(result / "review-tracklets.jsonl", tracks)
        (result / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        result.rename(output)
    print(output / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--sensor-height", type=float, default=1.9)
    parser.add_argument("--score", type=float, default=.5)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--app", type=Path)
    source.add_argument("--predictions", type=Path, help="Directory of complete native benchmark TSVs")
    source.add_argument("--review-report", type=Path, help="Export editable tracklets from an earlier evaluation")
    source.add_argument("--revision", type=Path, help="Score a Studio track revision")
    parser.add_argument("--baseline", type=Path, help="Original tracking report for a track revision")
    args = parser.parse_args()
    if bool(args.revision) != bool(args.baseline):
        parser.error("Use --revision with its --baseline tracking report")

    def cancelled(signum, _):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, cancelled)
    try:
        if args.runtime:
            python = scoring_python(args.runtime.resolve())
            command = [str(python), "-u", str(Path(__file__).resolve()), str(args.recording),
                       "--scene", args.scene, "--output", str(args.output), "--sensor-height", str(args.sensor_height),
                       "--score", str(args.score)]
            for option in ("app", "predictions", "review_report", "revision", "baseline"):
                value = getattr(args, option)
                if value:
                    command.extend(("--" + option.replace("_", "-"), str(value)))
            raise SystemExit(subprocess.call(command))
        evaluate(args)
    except (ImportError, OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Tracking evaluation: {error}\n")


if __name__ == "__main__":
    main()
