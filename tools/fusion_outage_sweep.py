"""Compare causal tracker presets across repeatable single-scan LiDAR outages."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory

import cv2

if __package__:
    from . import fusion_identity, fusion_replay as replay, fusion_routing, fusion_tracker, fusion_vehicle_links
    from .processing_queue import digest, stable_hash, write_json
else:
    import fusion_identity
    import fusion_replay as replay
    import fusion_routing
    import fusion_tracker
    import fusion_vehicle_links
    from processing_queue import digest, stable_hash, write_json


PRESETS = ("baseline", "motion", "mini", "mini-vehicle")
OUTCOMES = ("same_id", "new_id", "missing")


def window_arg(value):
    try:
        first, count = map(int, value.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use FIRST:COUNT for a one-based LiDAR outage window.") from error
    if first < 2 or count < 1:
        raise argparse.ArgumentTypeError("An outage needs a preceding frame and a positive count.")
    return first, count


def common_recovery(reports):
    objects = {name: {obj["target"]: obj for obj in report["objects"]} for name, report in reports.items()}
    shared = set.intersection(*(set(items) for items in objects.values()))
    outcomes = {}
    for name, items in objects.items():
        outcomes[name] = {}
        for mode in ("normal", "lidar_dropout"):
            counts = Counter(items[target][mode]["outcome"] for target in shared)
            outcomes[name][mode] = {key: counts[key] for key in OUTCOMES}
    return dict(shared_objects=len(shared), excluded={name: len(items) - len(shared) for name, items in objects.items()},
                counts=outcomes)


def coast_counts(frames, truth, rows, first, count):
    counts = Counter(matched=0, unmatched=0)
    for i in range(first - 1, first + count - 1):
        row = rows[i]
        if row["lidar_status"] != "missing" or row["detected"] or any(not box["coasting"] for box in row["tracks"]):
            raise ValueError("The recorded outage includes a LiDAR observation.")
        estimates = replay.local_objects(row["tracks"], frames[i])
        _, _, pairs = replay.match_centers(truth[i], estimates)
        counts.update(matched=len(pairs), unmatched=len(estimates) - len(pairs))
    return dict(counts)


def compare_scene(frames, truth, streams, weights, routing, windows, policies):
    nominal = {}
    for name, policy in policies.items():
        nominal[name] = replay.replay(frames, truth, streams, weights, ("all", 1, 1, .8, 180), "normal",
                                      policy, recovery=True, routing=routing)
    results = []
    for first, count in windows:
        trials = {}
        print(f"{frames[0]['scene']} · LiDAR missing on frames {first}–{first + count - 1}", flush=True)
        for name, policy in policies.items():
            fault, totals = replay.replay(frames, truth, streams, weights, ("all", first, count, .8, 180),
                                          "lidar_dropout", policy, recovery=True, routing=routing)
            recovered = replay.track_reacquisition(frames, truth, nominal[name][0], fault, first, count)
            coasts = coast_counts(frames, truth, fault, first, count)
            trials[name] = dict(totals=totals, reacquisition=recovered, coasts=coasts)
        results.append(dict(first_frame=first, frame_count=count,
                            recovery=common_recovery({name: trial["reacquisition"] for name, trial in trials.items()}),
                            trackers=trials))
    return dict(frames=len(frames), normal={name: totals for name, (_, totals) in nominal.items()}, windows=results)


def policy_input(role, preset, config):
    if config is None:
        name = preset or ("mini" if role == "baseline" else "mini-vehicle")
        policy = replay.tracker_settings(argparse.Namespace(tracker_preset=name))[1]
        return name, policy, {"preset": name}
    path = config.resolve(strict=True)
    content = path.read_bytes()
    policy = fusion_tracker.TrackerPolicy(**json.loads(content))
    return f"custom-{role}", policy, dict(file=str(path), sha256=sha256(content).hexdigest())


def study(args):
    if len(set(args.scene)) != len(args.scene) or len(set(args.window)) != len(args.window):
        raise ValueError("Scenes and outage windows must be distinct.")
    baseline, baseline_policy, baseline_source = policy_input("baseline", args.baseline, args.baseline_config)
    candidate, candidate_policy, candidate_source = policy_input("candidate", args.candidate, args.candidate_config)
    if baseline_policy == candidate_policy:
        raise ValueError("Choose two different tracker policies.")
    policies = {baseline: baseline_policy, candidate: candidate_policy}
    output = args.output.resolve()
    if output.exists():
        raise ValueError("Choose a new output file.")
    manifest = args.manifest.resolve(strict=True)
    content = manifest.read_bytes()
    recordings = {scene: replay.read_scene(manifest, content, scene) for scene in args.scene}
    # The same windows must fit every selected scene, including the full recovery period.
    for scene, (frames, _) in recordings.items():
        for first, count in args.window:
            restored = first + count - 1
            if (not frames or restored >= len(frames) or
                    frames[-1]["timestamp_ns"] - frames[restored]["timestamp_ns"] < replay.REACQUISITION_NS):
                raise ValueError(f"{scene} needs two seconds after LiDAR returns for {first}:{count}.")

    cv2.setNumThreads(4)
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    aggregate = {name: {mode: Counter(dict.fromkeys(OUTCOMES, 0)) for mode in ("normal", "lidar_dropout")}
                 for name in policies}
    coast_totals = {name: Counter(matched=0, unmatched=0) for name in policies}
    provenance = dict(tracker_sha256=digest(Path(fusion_tracker.__file__)), replay_sha256=digest(Path(replay.__file__)),
                      score_model_sha256=digest(replay.WEIGHTS), routing_sha256=digest(fusion_routing.WEIGHTS))
    if any(policy.vehicle_appearance for policy in policies.values()):
        provenance.update(fusion_vehicle_links.provenance())
    scenes = {}
    weights = replay.load_weights()
    routing = None
    use_appearance = any(policy.appearance_recovery for policy in policies.values())
    appearance = None
    for scene, (frames, truth) in recordings.items():
        native = replay.native_boxes(cache, frames, args.runner, args.python_root, args.detector_config)
        with replay.install_lock(cache / ".lock", wait=True):
            camera_weights = replay.detect_frames(cache, frames)
            if use_appearance and appearance is None:
                appearance = fusion_identity.load_model(cache)
                provenance["appearance_sha256"] = fusion_identity.SHA256
        if provenance.setdefault("yolox_sha256", camera_weights) != camera_weights:
            raise ValueError("The camera model changed between scenes.")
        if routing is None:
            routing = fusion_routing.load_router(provenance=provenance)
        crops = fusion_identity.prepare_appearance(frames, appearance) if appearance is not None else 0
        result = compare_scene(frames, truth, {"lidar": native["boxes"]}, weights, routing, args.window, policies)
        result["native_sha256"] = native["version"]
        if appearance is not None:
            result["appearance_crops"] = crops
        result["detections_sha256"] = dict(lidar=stable_hash(native["boxes"]),
                                            cameras=stable_hash([[cam["detections"] for cam in frame["cameras"]]
                                                                 for frame in frames]))
        result["reference_sha256"] = stable_hash([[dict(target, xy=target["xy"].tolist()) for target in row]
                                                   for row in truth])
        scenes[scene] = result
        for trial in result["windows"]:
            for name, modes in trial["recovery"]["counts"].items():
                for mode, counts in modes.items():
                    aggregate[name][mode].update(counts)
                coast_totals[name].update(trial["trackers"][name]["coasts"])
    if manifest.read_bytes() != content:
        raise ValueError("Recording changed during replay.")
    document = dict(type="NuScenesLiDAROutageSweep", version=1, manifest=str(manifest),
                    manifest_sha256=sha256(content).hexdigest(), baseline=baseline, candidate=candidate,
                    policy_inputs={baseline: baseline_source, candidate: candidate_source},
                    policies={name: asdict(policy) for name, policy in policies.items()}, provenance=provenance,
                    window_count=len(args.window) * len(scenes), scenes=scenes,
                    recovery_counts=aggregate, coast_counts=coast_totals)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        complete = Path(staging) / "summary.json"
        write_json(complete, document)
        os.link(complete, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--scene", action="append", required=True)
    parser.add_argument("--window", action="append", required=True, type=window_arg, metavar="FIRST:COUNT")
    for role in ("baseline", "candidate"):
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--" + role, choices=PRESETS)
        group.add_argument("--" + role + "-config", type=Path)
    for name in ("output", "cache", "runner", "python-root", "detector-config"):
        parser.add_argument("--" + name, type=Path, required=True)

    def cancel(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        study(parser.parse_args())
    except KeyboardInterrupt:
        parser.exit(130, "Outage sweep cancelled.\n")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.exit(1, f"Outage sweep: {error}\n")


if __name__ == "__main__":
    main()
