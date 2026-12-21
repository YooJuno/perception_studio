"""Measure ID continuity on K-Radar vehicle annotations, independently of detection."""
import argparse
from collections import Counter
from dataclasses import asdict
import math
from pathlib import Path

import numpy as np

if __package__:
    from .driving_perception import SceneTracker, atomic_json
    from .fusion_tracker import FusionTracker, mini_policy
    from .kradar_sequence import load_sequence
    from .processing_queue import digest
else:
    from driving_perception import SceneTracker, atomic_json
    from fusion_tracker import FusionTracker, mini_policy
    from kradar_sequence import load_sequence
    from processing_queue import digest


VEHICLES = {"Sedan": "car", "Bus or Truck": "truck"}


def replay(frames, gap, period, *, adaptive_policy=None):
    """Reference IDs are kept outside the filter. Never feed predictions back as observations."""
    tracker = SceneTracker(frames[0].timestamp_ns) if adaptive_policy is None else FusionTracker(adaptive_policy)
    history = []
    for index, frame in enumerate(frames):
        if index % period >= period - gap:
            objects = []
        else:
            objects = [item for item in frame.labels if item[2] in VEHICLES]
        boxes = []
        for j, (_, _, category, values) in enumerate(objects):
            yaw = math.radians(values[3]) / 2
            boxes.append(dict(id=f"observation-{j}", class_name=VEHICLES[category], confidence=.9,
                              center=values[:3], size=2. * values[4:], camera_recovered=False,
                              camera_evidence=[], orientation_xyzw=[0., 0., math.sin(yaw), math.cos(yaw)]))
        if adaptive_policy is None:
            tracker.update(dict(timestamp_ns=frame.timestamp_ns, world_from_lidar=frame.world_from_lidar,
                                world_from_ego=frame.world_from_lidar), boxes)
            history.append({objects[track.observation_id][0]: track.id for track in tracker.tracker.live
                            if track.seen == track.last})
        else:
            tracker.scan(frame.timestamp_ns, boxes, frame.world_from_lidar)
            observed = {box["id"]: obj[0] for box, obj in zip(boxes, objects, strict=True)}
            history.append({observed[track.box["id"]]: track.identity for track in tracker.live
                            if track.last_lidar == frame.timestamp_ns})
    return history


def links(frames):
    """Break chains on missing, ambiguous, class-changing or implausibly fast references."""
    chains = []
    excluded = Counter()
    last = {}
    for i, frame in enumerate(frames):
        parents = Counter(old for _, old, _, _ in frame.labels)
        current = {}
        for ident, old, kind, values in frame.labels:
            if kind not in VEHICLES:
                continue
            center = (frame.world_from_lidar @ np.r_[values[:3], 1.])[:2]
            chain = (i, ident)
            if old == -1:
                pass
            elif old not in last:
                excluded["missing"] += 1
            elif parents[old] != 1:
                excluded["ambiguous"] += 1
            elif last[old][0] != kind:
                excluded["class_change"] += 1
            else:
                dt = (frame.timestamp_ns - frames[i-1].timestamp_ns) * 1.e-9
                if dt > .25 or np.linalg.norm(center - last[old][1]) > .5 + 45 * dt:
                    excluded["jump"] += 1
                else:
                    chain = last[old][2]
            current[ident] = (kind, center, chain)
        chains.append({entry[2]: ident for ident, entry in current.items()})
        last = current
    return chains, dict(excluded)


def score_links(frames, chains, baseline, masked, gap, period):
    totals = dict(all_links=0, all_normal_changes=0, links=0, normal_changes=0,
                  masked_changes=0, recovery_links=0, new_changes=0, resolved=0)
    events = []
    previous = 0
    for i, frame in enumerate(frames[1:], 1):
        # A masked frame can contain short-lived ID switches. Retain a full
        # unmasked score separately from the paired A/B endpoints.
        for chain in chains[i-1].keys() & chains[i].keys():
            totals["all_links"] += 1
            before = baseline[i-1][chains[i-1][chain]]
            totals["all_normal_changes"] += int(before != baseline[i][chains[i][chain]])
        if i % period >= period - gap:
            continue
        recovery = i > previous + 1
        for chain, now in chains[i].items():
            if chain not in chains[previous]:
                continue
            old = chains[previous][chain]
            a = [baseline[previous][old], baseline[i][now]]
            b = [masked[previous][old], masked[i][now]]
            normal, fault = a[0] != a[1], b[0] != b[1]
            totals["links"] += 1
            totals["recovery_links"] += int(recovery)
            totals["normal_changes"] += int(normal)
            totals["masked_changes"] += int(fault)
            totals["new_changes"] += int(fault and not normal)
            totals["resolved"] += int(normal and not fault)
            if normal or fault:
                events.append(dict(index=i, previous_index=previous, lidar=frame.lidar, camera=frame.camera,
                                   label=now, normal_ids=a, masked_ids=b, recovery=recovery,
                                   added=fault and not normal))
        previous = i
    return dict(totals=totals, changes=events)


def compare(frames, gap=3, period=24, *, adaptive=False, elevation=False):
    if not 0 < gap < period - 1 or len(frames) <= period:
        raise ValueError("Choose 1 <= gap < period - 1 and provide more than one period of frames")
    chains, excluded = links(frames)
    baseline = replay(frames, 0, period)
    masked = replay(frames, gap, period)
    offsets = [(f.camera_ns-f.timestamp_ns)/1.e6 for f in frames]
    result = dict(schema_version=1, input="K-Radar v1 vehicle annotations and odometry only",
                  frames=len(frames), gap=gap, period=period, camera_offset_ms=[min(offsets), max(offsets)],
                  radar_to_lidar_m=frames[0].radar_to_lidar_m,
                  excluded=excluded, **score_links(frames, chains, baseline, masked, gap, period))
    profiles = [("adaptive", False)] if adaptive or elevation else []
    if elevation:
        profiles.append(("adaptive_elevation", True))
    for name, vehicle_elevation in profiles:
        policy = mini_policy(vehicle_elevation=vehicle_elevation)
        baseline = replay(frames, 0, period, adaptive_policy=policy)
        masked = replay(frames, gap, period, adaptive_policy=policy)
        result[name] = dict(policy=asdict(policy), **score_links(frames, chains, baseline, masked, gap, period))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("odometry", type=Path)
    parser.add_argument("--gap", type=int, default=3)
    parser.add_argument("--period", type=int, default=24)
    parser.add_argument("--compare-adaptive", action="store_true", help="Score Adaptive 3D using the same cuboids")
    parser.add_argument("--compare-elevation", action="store_true",
                        help="Also score Adaptive 3D with recent measured vehicle elevation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.metadata.resolve(), args.odometry.resolve()):
        parser.error("Choose a separate output file")
    sources = {"metadata_sha256": digest(args.metadata), "odometry_sha256": digest(args.odometry)}
    result = compare(load_sequence(args.metadata, args.odometry), args.gap, args.period,
                     adaptive=args.compare_adaptive, elevation=args.compare_elevation)
    if sources != {"metadata_sha256": digest(args.metadata), "odometry_sha256": digest(args.odometry)}:
        parser.error("K-Radar inputs changed during evaluation")
    result["sources"] = sources
    atomic_json(args.output, result)
    print(result["input"], result["frames"], result["totals"], result["excluded"])
    if "adaptive" in result:
        print("Adaptive 3D", result["adaptive"]["totals"])
    if args.compare_elevation:
        print("Adaptive 3D + vehicle elevation", result["adaptive_elevation"]["totals"])


if __name__ == "__main__":
    main()
