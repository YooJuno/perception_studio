"""Evaluate 3D tracking policies on nuScenes Mini train without using validation labels."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import signal
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import qmc

if __package__:
    from . import fusion_replay as replay
    from .fusion_scores import load_weights, WEIGHTS
    from .fusion_tracker import FusionTracker, TrackerPolicy, transform_box
    from .perception_data import nusc
    from .processing_queue import digest, now, read_json, stable_hash, write_json
else:
    import fusion_replay as replay
    from fusion_scores import load_weights, WEIGHTS
    from fusion_tracker import FusionTracker, TrackerPolicy, transform_box
    from perception_data import nusc
    from processing_queue import digest, now, read_json, stable_hash, write_json


SCENARIOS = {
    "normal": ("CAM_FRONT", 14, 4, 2., 180),
    "dropout": ("all", 14, 4, 2., 180),
    "yaw": ("all", 9, 8, .8, 180),
    "delay": ("CAM_FRONT", 23, 6, 2., 180),
}


def policies(count):
    yield TrackerPolicy()
    if count < 2:
        return
    yield TrackerPolicy(heading_cost=2., lateral_sigma=.5)
    sampler = qmc.Sobol(7, scramble=True, seed=17)
    for values in sampler.random_base2(max(0, (count - 3).bit_length()))[:count-2]:
        birth, coast, retain, heading, lateral, pixels, weak = values
        yield TrackerPolicy(*map(float, (.35 + .55 * birth, .25 + 1.25 * coast, 1.6 + 3.4 * retain,
                                        6 * heading, 0. if lateral < .15 else 2 * lateral,
                                        .75 + 2.25 * pixels, .1 + .2 * weak)))


class IdentityScore:
    """One global assignment per scene. Count all same-class, in-gate ID pair observations."""
    def __init__(self):
        self.matches = Counter()
        self.objects = self.predictions = self.switches = self.hits = 0
        self.previous = {}
        self.last = {}

    def add(self, truth, tracks):
        self.objects += len(truth)
        self.predictions += len(tracks)
        _, similarities, matches = replay.match_centers(truth, tracks, self.previous)
        for i, j in zip(*np.nonzero(similarities >= .5)):
            self.matches[truth[i]["id"], tracks[j]["id"]] += 1
        self.hits += len(matches)
        self.previous = {truth[i]["id"]: tracks[j]["id"] for i, j in matches}
        self.switches += sum(self.last.get(key, track) != track for key, track in self.previous.items())
        self.last.update(self.previous)
        self.last = {target["id"]: self.last[target["id"]] for target in truth if target["id"] in self.last}

    def counts(self):
        targets, tracks = {}, {}
        for a, b in self.matches:
            targets.setdefault(a, len(targets))
            tracks.setdefault(b, len(tracks))
        costs = np.zeros((len(targets), len(tracks)), dtype=int)
        for (a, b), hits in self.matches.items():
            costs[targets[a], tracks[b]] = hits
        ii, jj = linear_sum_assignment(costs, maximize=True)
        return Counter(identity_hits=int(costs[ii, jj].sum()), hits=self.hits, objects=self.objects,
                       tracks=self.predictions, switches=self.switches)


def measures(counts):
    total = counts["objects"] + counts["tracks"]
    return dict(counts, idf1=2 * counts["identity_hits"] / max(1, total),
                recall=counts["hits"] / max(1, counts["objects"]),
                precision=counts["hits"] / max(1, counts["tracks"]))


def prepare(frames, boxes, weights, mode):
    """Freeze detector outputs once per failure scenario. The tracker never receives truth."""
    timeline, inputs = replay.timeline(frames, mode, SCENARIOS[mode], False)
    events = []
    for stamp, lidar, i, j in timeline:
        frame = frames[i]
        cameras = inputs[i][0]
        world = np.asarray(frame["world_from_lidar"])
        if not lidar:
            events.append((stamp, i, cameras[j], world))
            continue
        ego = np.linalg.solve(world, frame["world_from_ego"])[:2, 3]
        scored, _ = replay.proposals(mode, boxes[i], cameras, weights, None, False, ego)
        events.append((stamp, i, None, [transform_box(box, world) for box in scored if box["confidence"] >= .1]))
    return events


def score_scene(frames, truth, events, policy):
    tracker = FusionTracker(policy)
    score = IdentityScore()
    for stamp, i, camera, observations in events:
        if camera is not None:
            tracker.camera(camera, observations)
            continue
        strong = [b for b in observations if b["confidence"] >= .35]
        weak = [b for b in observations if policy.weak_score <= b["confidence"] < .35]
        tracks = tracker.lidar(stamp, strong, weak)
        score.add(truth[i], replay.local_objects(tracks, frames[i]))
    return score.counts()


def early_stop():
    raise InterruptedError("Stopped at the requested time")


def tune(args):
    manifest = args.recording / "frames.jsonl"
    content = manifest.read_bytes()
    weights = load_weights()
    if set(read_json(WEIGHTS)["scenes"]) != set(nusc.MINI_TRAIN):
        raise ValueError("Tuning requires the Mini training-only fusion model")
    scenes = {}
    versions = {}
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    deadline = args.until.timestamp() if args.until else float("inf")

    def check():
        if time.time() >= deadline or (directory / "STOP").exists():
            early_stop()

    with replay.install_lock(directory / ".lock"):
        for scene in nusc.MINI_TRAIN:
            check()
            write_json(directory / "preparation.json", dict(updated=now(), scene=scene,
                       ready=len(scenes), total=len(nusc.MINI_TRAIN)))
            print(f"Preparing {scene}", flush=True)
            frames, truth = replay.read_scene(manifest, content, scene)
            native = replay.native_boxes(args.cache, frames, args.runner, args.python_root, args.detector_config)
            with replay.install_lock(args.cache / ".lock", wait=True):
                yolo = replay.detect_frames(args.cache, frames)
            versions[scene] = dict(native=native["version"], yolo=yolo,
                                   truth=stable_hash([[dict(t, xy=np.asarray(t["xy"]).tolist()) for t in targets]
                                                      for targets in truth]),
                                   images=stable_hash([[cam["detections"] for cam in f["cameras"]] for f in frames]))
            scenarios = {}
            for name in SCENARIOS:
                check()
                scenarios[name] = prepare(frames, native["boxes"], weights, name)
            scenes[scene] = frames, truth, scenarios
        write_json(directory / "preparation.json", dict(updated=now(), ready=len(scenes), total=len(scenes)))
        if manifest.read_bytes() != content:
            raise ValueError("Source recording changed during preparation")
        modules = ("fusion_tuning", "fusion_replay", "fusion_tracker", "fusion_scores",
                   "fusion_association", "surround_metrics")
        identity = dict(manifest=digest(manifest), weights=digest(WEIGHTS), versions=versions, scenarios=SCENARIOS,
                        implementation={m: digest(Path(__file__).with_name(m + ".py")) for m in modules})
        signature = stable_hash(identity)
        origin = directory / "inputs.json"
        if origin.exists() and read_json(origin)["signature"] != signature:
            raise ValueError("Input, scene or implementation changed. Use a new tuning folder.")
        write_json(origin, dict(signature=signature, inputs=identity))
        results = []
        for index, policy in enumerate(policies(args.trials)):
            check()
            report = directory / f"trial-{index:04d}.json"
            config = asdict(policy)
            if report.exists():
                trial = read_json(report)
                if trial["policy"] != config or trial["signature"] != signature:
                    raise ValueError("Incompatible trial history")
            else:
                totals, detail = {}, {}
                started = time.monotonic()
                for mode in SCENARIOS:
                    counts = Counter()
                    detail[mode] = {}
                    for scene, (frames, truth, events) in scenes.items():
                        check()
                        part = score_scene(frames, truth, events[mode], policy)
                        counts.update(part)
                        detail[mode][scene] = measures(part)
                    totals[mode] = measures(counts)
                trial = dict(index=index, signature=signature, policy=config, totals=totals, scene_scores=detail,
                             seconds=time.monotonic() - started, completed=now())
                write_json(report, trial)
            baseline = results[0]["totals"] if results else trial["totals"]
            data = trial["totals"]
            # Reject candidates that obtain fewer switches by simply dropping hard tracks.
            eligible = all(data[k]["recall"] >= baseline[k]["recall"] - .005 and
                           data[k]["precision"] >= baseline[k]["precision"] - .005 and
                           data[k]["switches"] <= baseline[k]["switches"] for k in SCENARIOS)
            value = sum(row["idf1"] for row in data.values()) / len(SCENARIOS)
            results.append(dict(index=index, policy=config, eligible=eligible, score=value, totals=data))
            best = max((row for row in results if row["eligible"]), key=lambda row: row["score"])
            write_json(directory / "candidate.json", best["policy"])
            write_json(directory / "progress.json", dict(updated=now(), completed=len(results), target=args.trials,
                       baseline=results[0], best=best, latest=results[-1], signature=signature))
            print(f"Trial {index} · mean IDF1 {value:.4f} · best {best['index']} ({best['score']:.4f})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    for name in ("cache", "runner", "python-root", "detector-config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--until", type=datetime.fromisoformat, help="Absolute deadline with UTC offset")
    args = parser.parse_args()
    if not 1 <= args.trials <= 4096 or (args.until and args.until.tzinfo is None):
        parser.error("Choose 1–4096 trials and include a UTC offset in --until")
    signal.signal(signal.SIGTERM, lambda *_: early_stop())
    try:
        tune(args)
    except (KeyboardInterrupt, InterruptedError):
        print("Stopped. Finished trials are saved.")
