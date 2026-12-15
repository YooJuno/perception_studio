"""Review full-rate nuScenes tracks on camera keyframes and score saved revisions."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .nuscenes_detection import prepare_scans, read_scene
    from .perception_data import _rotation_quaternion, nusc
    from .processing_queue import digest, write_json as publish_json
    from .tracking_review_data import geometry, reviewed_tracks, write_tracklets
else:
    from nuscenes_detection import prepare_scans, read_scene
    from perception_data import _rotation_quaternion, nusc
    from processing_queue import digest, write_json as publish_json
    from tracking_review_data import geometry, reviewed_tracks, write_tracklets

import nuscenes_benchmark_metrics as metrics


PROFILE = "studio"
TRACK_COLUMNS = ("scene", "frame", "profile", "id", *metrics.BOX_COLUMNS, "confirmed", "predicted")


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def validate_run(recording, run, temporary):
    report = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if (report.get("type") != "NuScenesSceneDetection" or report.get("version") != 1 or report.get("sweeps") is not True
            or Path(report["manifest"]).resolve(strict=True) != (recording / "frames.jsonl").resolve(strict=True)):
        raise ValueError("Choose a full-rate detector run for this imported recording")
    scene = report["scene"]
    root, release, frames = read_scene(recording, scene)
    manifest = temporary / "scans.tsv"
    count, dataset = prepare_scans(root, release, scene, frames, False, manifest)
    if (release != report["release"] or count != report["scans"] or len(frames) != report["labels"]["frames"]
            or manifest.read_text(encoding="utf-8") != (run / "scans.tsv").read_text(encoding="utf-8")):
        raise ValueError("The detector inputs differ from the recorded LiDAR scans or calibration")
    return report, frames, dataset


def tracks_for_review(run, frames, report, *, strict=False):
    expected = {frame["frame"]: frame for frame in frames}
    calibrations = {}
    for row in metrics._read_rows(run / "scans.tsv", nusc.MANIFEST_COLUMNS):
        if row["frame"] in expected:
            rotation = np.array([float(row[f"r{i}{j}"]) for i in range(3) for j in range(3)]).reshape(3, 3)
            calibrations[row["frame"]] = rotation, float(row["tz"])
    tracks = defaultdict(list)
    seen = set()
    for row in metrics._read_rows(run / "native/tracks.tsv", TRACK_COLUMNS):
        token = row["frame"]
        if token not in expected or row["profile"] != PROFILE:
            if strict:
                raise ValueError("Native track row belongs to a different sweep run or tracker profile")
            continue
        identity = row["id"]
        key = token, identity
        score = float(row["score"])
        category = int(row["class_id"])
        if (row["scene"] != report["scene"] or not identity or key in seen or not 0 <= score <= 1
                or not 0 <= category < len(metrics.NATIVE_CLASSES) or row["confirmed"] not in {"0", "1"}
                or row["predicted"] not in {"0", "1"}):
            raise ValueError(f"Invalid track observation at {token}")
        seen.add(key)
        if row["confirmed"] != "1" or score < report["score"]:
            continue
        rotation, height = calibrations[token]
        # The native runner keeps x/y at the LiDAR origin and adds mount height only.
        center = [float(row["x"]), float(row["y"]), float(row["z"]) - height]
        size = [float(row[name]) for name in ("length", "width", "height")]
        yaw = float(row["yaw"])
        geometry(center, size, yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        orientation = rotation.T @ np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
        frame = expected[token]
        tracks[identity].append({"frame": token, "timestamp_ns": frame["timestamp_ns"],
            "timestamp_domain": frame["timestamp_domain"], "class_name": metrics.NATIVE_CLASSES[category],
            "confidence": score, "evidence": "predicted_gap" if row["predicted"] == "1" else "observed",
            "box_lidar": {"center_m": (rotation.T @ center).tolist(), "size_m": size,
                          "orientation_xyzw": _rotation_quaternion(orientation)}})
    return [{"scene": report["scene"], "profile": PROFILE, "track_id": identity, "observations": observations}
            for identity, observations in tracks.items()]


def track_associations(dataset, raw, truth, threshold):
    previous = defaultdict(dict)
    for frame in dataset.keyframes:
        for category in metrics.CLASS_RANGES:
            candidates = [box for box in raw[frame.frame, PROFILE, category] if box.score >= threshold]
            targets = truth[frame.frame, category]
            context = frame.scene, category
            matches = metrics._track_matches(candidates, targets, previous[context], metrics._track_distances(candidates, targets))
            found = {targets[j].identity: candidates[i] for i, j, _ in matches}
            previous[context] = {identity: candidate.identity for identity, candidate in found.items()}
            yield frame, category, targets, found


def switch_cases(dataset, raw, truth, threshold):
    last = {}
    missed = set()
    cases = []
    for frame, category, targets, found in track_associations(dataset, raw, truth, threshold):
        for target in targets:
            instance = frame.scene, target.identity
            candidate = found.get(target.identity)
            old = last.get(instance)
            if candidate is None:
                if old:
                    missed.add(instance)
                continue
            current_id = candidate.identity
            if old and (old[1] != current_id or instance in missed):
                cases.append({"frame": frame.frame, "previous_frame": old[0], "class": category,
                              "previous_id": old[1], "id": current_id, "switch": old[1] != current_id,
                              "reacquired": instance in missed})
            missed.discard(instance)
            last[instance] = frame.frame, current_id
    return cases


def coverage(dataset, raw, truth, threshold, baseline):
    point_bins = ("1–5", "6–20", "21+")
    image_bins = ("v0-40", "v40-60", "v60-80", "v80-100", "Unspecified")
    results = ("observed", "predicted_only", "missed")
    totals = Counter()
    lidar = defaultdict(Counter)
    images = defaultdict(Counter)
    cases = []
    annotations = {frame.frame: {row.instance_token: row for row in frame.annotations} for frame in dataset.keyframes}
    without_returns = sum(row.num_lidar_pts == 0 and metrics._within_range(frame, row.translation[:2], category)
                          for frame in dataset.keyframes for row in frame.annotations
                          if (category := metrics.ANNOTATION_CLASSES.get(row.category_name)))
    for frame, category, targets, found in track_associations(dataset, raw, truth, threshold):
        for target in targets:
            annotation = annotations[frame.frame][target.identity]
            prediction = found.get(target.identity)
            state = "missed" if prediction is None else "predicted_only" if prediction.coasting else "observed"
            image = annotation.visibility or "Unspecified"
            count = annotation.num_lidar_pts
            bucket = point_bins[0] if count <= 5 else point_bins[1] if count <= 20 else point_bins[2]
            totals[state] += 1
            lidar[bucket][state] += 1
            images[image][state] += 1
            if state != "observed":
                cases.append({"frame": frame.frame, "class": category, "instance": target.identity,
                              "lidar_points": count, "image_visibility": image, "result": state,
                              "tracker_id": prediction.identity if prediction else None})
    if totals["missed"] != baseline["fn"] or totals["observed"] + totals["predicted_only"] != baseline["tp"]:
        raise ValueError("Coverage counts differ from the saved tracking evaluation")

    def counts(counter):
        return {state: counter[state] for state in results}

    return {"totals": counts(totals), "zero_return_unscored": int(without_returns),
            "lidar": [{"label": key, **counts(lidar[key])} for key in point_bins],
            "images": [{"label": key, **counts(images[key])} for key in image_bins],
            "cases": sorted(cases, key=lambda row: -row["lidar_points"])}


def audit_coverage(recording, run, output):
    with TemporaryDirectory(prefix=".track-coverage-") as scratch:
        report, _, dataset = validate_run(recording, run, Path(scratch))
        if dataset is None:
            raise ValueError("Choose a release with official nuScenes tracking annotations")
        native = run / "native/tracks.tsv"
        sha = digest(native)
        _, raw = metrics._read_candidates(dataset, run / "native")
        result = coverage(dataset, raw, metrics._ground_truth(dataset), report["score"],
                          report["metrics"]["tracking"][PROFILE])
        if digest(native) != sha:
            raise ValueError("The saved tracks changed during coverage evaluation")
        publish_json(output, {"type": "NuScenesTrackCoverage", "schema_version": 1, "scene": report["scene"],
                              "manifest": report["manifest"], "track_sha256": sha, **result})


def prepare(recording, run):
    output = run / "track-review"
    if (output / "review.json").is_file() and (output / "tracklets.jsonl").is_file():
        state = json.loads((output / "review.json").read_text(encoding="utf-8"))
        if state.get("type") != "NuScenesTrackReview" or Path(state["manifest"]).resolve() != recording / "frames.jsonl":
            raise ValueError("The cached track review is from a different recording")
        return output
    with TemporaryDirectory(prefix=".track-review-", dir=run) as scratch:
        scratch = Path(scratch)
        report, frames, dataset = validate_run(recording, run, scratch)
        tracks = tracks_for_review(run, frames, report)
        if not tracks:
            raise ValueError("The full-rate run has no confirmed tracks at camera keyframes")
        stage = scratch / "review"
        stage.mkdir()
        baseline = None
        cases = []
        if dataset is not None:
            _, raw = metrics._read_candidates(dataset, run / "native")
            baseline = report["metrics"]["tracking"][PROFILE]
            cases = switch_cases(dataset, raw, metrics._ground_truth(dataset), report["score"])
            if sum(case["switch"] for case in cases) != baseline["id_switches"]:
                raise ValueError("Tracking changes differ from the original evaluation")
        write_tracklets(stage / "tracklets.jsonl", {PROFILE: tracks})
        write_json(stage / "review.json", {"type": "NuScenesTrackReview", "manifest": report["manifest"],
                   "scene": report["scene"], "profile": PROFILE, "tracks": len(tracks), "baseline": baseline, "cases": cases})
        try:
            stage.rename(output)
        except OSError:
            if not (output / "review.json").is_file() or not (output / "tracklets.jsonl").is_file():
                raise
    return output


def revised_candidates(dataset, rows, raw, threshold):
    frames = {frame.frame: frame for frame in dataset.keyframes}
    rotated = {frame.frame: np.asarray(nusc._rotation_matrix(frame.sensor_rotation)).reshape(3, 3)
               for frame in dataset.keyframes}
    original = {key: {box.identity: (position, box) for position, box in enumerate(boxes) if box.score >= threshold}
                for key, boxes in raw.items()}
    tracks = defaultdict(list)
    decided = set()
    for track in rows:
        for observation in track["observations"]:
            token, category = observation["frame"], observation["class_name"]
            evidence, state = observation["evidence"], observation["state"]
            if category not in metrics.CLASS_RANGES:
                raise ValueError(f"Unsupported revised track class at {token}: {category}")
            if state != "unreviewed":
                decided.add(token)
            if state == "rejected" or (evidence == "interpolated" and state != "accepted"):
                continue
            frame = frames[token]
            box = observation["box_lidar"]
            center = box["center_m"]
            geometry(center, box["size_m"], 0.)
            aligned = rotated[token] @ center
            aligned[2] += frame.sensor_translation[2]
            location = metrics._ego_box_center(frame, *aligned)
            key = token, PROFILE, category
            coasting = evidence == "predicted_gap"
            position, original_box = original.get(key, {}).get(observation.get("source_track_id"), (math.inf, None))
            if original_box and math.dist(location, original_box.location) < 1e-6:
                location = original_box.location
            if metrics._within_range(frame, location, category):
                candidate = metrics.Candidate(location, threshold, track["track_id"], coasting)
                tracks[key].append((position, candidate))
    ordered = defaultdict(list, {key: [candidate for _, candidate in sorted(boxes, key=lambda entry: entry[0])]
                                 for key, boxes in tracks.items()})
    return ordered, decided


def edited_frames(before, after, threshold):
    def changed(old, new):
        old = {box.identity: box for box in old if box.score >= threshold}
        new = {box.identity: box for box in new}
        return old.keys() != new.keys() or any(old[key].coasting != new[key].coasting
            or math.dist(old[key].location, new[key].location) > 1e-6 for key in old)

    return {key[0] for key in before.keys() | after.keys() if changed(before.get(key, ()), after.get(key, ()))}


def compare(recording, run, revision):
    review = prepare(recording, run)
    revision = revision.resolve(strict=True)
    if revision.parent.parent != review / "reviews":
        raise ValueError("Choose a track revision saved in this detector run")
    document = json.loads(revision.read_text(encoding="utf-8"))
    if Path(document["recording"]).resolve(strict=True) != recording / "frames.jsonl":
        raise ValueError("The saved track revision belongs to another recording")
    with TemporaryDirectory(prefix=".track-score-", dir=revision.parent) as scratch:
        scratch = Path(scratch)
        report, frames, dataset = validate_run(recording, run, scratch)
        if dataset is None:
            raise ValueError("Official tracking annotations are unavailable for this release")
        threshold = report["score"]
        _, raw = metrics._read_candidates(dataset, run / "native")
        truth = metrics._ground_truth(dataset)
        source = review / "tracklets.jsonl"
        revised = reviewed_tracks(revision, source, frames, [{"name": PROFILE}])[PROFILE]
        candidates, decided = revised_candidates(dataset, revised, raw, threshold)
        shutil.copyfile(run / "native/tracking-timings.tsv", scratch / "tracking-timings.tsv")
        updated = metrics._score_tracks(dataset, scratch, candidates, truth, threshold)[PROFILE]
        result = {"type": "NuScenesTrackReviewComparison", "scene": report["scene"], "revision": str(revision),
                  "baseline": report["metrics"]["tracking"][PROFILE], "revised": updated,
                  "edited_frames": len(edited_frames(raw, candidates, threshold)), "reviewed_frames": len(decided)}
        write_json(scratch / "comparison.json", result)
        for file in ("tracking-errors.tsv", "tracking-events.tsv", "comparison.json"):
            (scratch / file).replace(revision.parent / file)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--revision", type=Path)
    operation.add_argument("--coverage", type=Path, help="Save tracking coverage by official sensor evidence")
    args = parser.parse_args()
    try:
        recording = args.recording.resolve(strict=True)
        run = args.run.resolve(strict=True)
        if args.coverage:
            audit_coverage(recording, run, args.coverage.resolve())
        elif args.revision:
            print(json.dumps(compare(recording, run, args.revision)))
        else:
            print(prepare(recording, run))
    except (ValueError, RuntimeError, OSError, TypeError, KeyError) as error:
        parser.exit(1, f"nuScenes track review: {error}\n")


if __name__ == "__main__":
    main()
