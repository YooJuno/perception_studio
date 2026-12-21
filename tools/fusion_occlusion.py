"""Score natural camera visibility loss from measured 3D tracks on the same labeled objects."""
from collections import Counter, defaultdict
import json

if __package__:
    from .fusion_replay import local_objects, match_centers
    from .surround_metrics import occlusion_segments
else:
    from fusion_replay import local_objects, match_centers
    from surround_metrics import occlusion_segments


BINS = {"v0-40": "1", "v40-60": "2", "v60-80": "3", "v80-100": "4"}
CLASSES = ("car", "person")
OUTCOMES = ("same_id", "new_id", "missing")
TRANSFERS = ("departed_id_reused", "returning_id_from_other")


def annotation_visibility(content, frames):
    by_frame = {frame["frame"]: frame for frame in frames}
    scene = frames[0]["scene"]
    visibility = {}
    for line in content.splitlines():
        track = json.loads(line)
        if track.get("scene") != scene or track.get("source") != "ground_truth":
            raise ValueError("Visibility tracklets do not match the recorded scene")
        for observation in track["observations"]:
            frame = by_frame.get(observation["frame"])
            if frame is None:
                continue
            annotation = observation.get("dataset_annotation", {})
            if (frame["timestamp_ns"] != observation["timestamp_ns"] or
                    ("sample_token" in annotation and annotation["sample_token"] != frame["sample_token"])):
                raise ValueError("A visibility observation does not match its recorded keyframe")
            visibility[frame["frame"], track["track_id"]] = BINS.get(annotation.get("visibility"))
    return visibility


def measured_matches(frames, truth, rows):
    result = []
    for frame, targets, row in zip(frames, truth, rows, strict=True):
        tracks = local_objects([box for box in row["tracks"] if not box["coasting"]], frame)
        _, _, pairs = match_centers(targets, tracks)
        result.append({targets[i]["id"]: tracks[j]["id"] for i, j in pairs})
    return result


def first_other_match(frames, owners, identity, target, indices):
    for index in indices:
        other = owners[index].get(identity)
        if other is not None and other != target:
            return dict(track_id=identity, target=other, frame=index + 1, capture=frames[index]["frame"])
    return None


def recovery(frames, truth, runs, visibility):
    sequences = defaultdict(list)
    for i, (frame, targets) in enumerate(zip(frames, truth, strict=True)):
        for target in targets:
            key = target["kind"], target["id"]
            sequences[key].append((i, visibility.get((frame["frame"], target["id"])), None))
    annotated = sum(level is not None for rows in sequences.values() for _, level, _ in rows)
    if not annotated:
        return dict(status="no_visibility")

    measurements = {name: measured_matches(frames, truth, rows) for name, rows in runs.items()}
    owners = {name: [{identity: target for target, identity in matches.items()} for matches in frames_matches]
              for name, frames_matches in measurements.items()}
    windows = Counter(dict.fromkeys(CLASSES, 0))
    skipped = Counter(dict.fromkeys(CLASSES, 0))
    counts = {name: {kind: Counter(dict.fromkeys(OUTCOMES, 0)) for kind in CLASSES} for name in runs}
    transfers = {name: {kind: Counter(dict.fromkeys(TRANSFERS, 0)) for kind in CLASSES} for name in runs}
    cases = []
    for (kind, target), rows in sequences.items():
        for (start, _), (end, _), low in occlusion_segments(rows):
            windows[kind] += 1
            before = {name: frames_matches[start].get(target) for name, frames_matches in measurements.items()}
            if any(identity is None for identity in before.values()):
                skipped[kind] += 1
                continue
            outcomes = {}
            for name, frames_matches in measurements.items():
                after = frames_matches[end].get(target)
                outcome = "missing" if after is None else "same_id" if after == before[name] else "new_id"
                counts[name][kind][outcome] += 1
                departed = first_other_match(frames, owners[name], before[name], target, range(start + 1, end + 1))
                returning = (first_other_match(frames, owners[name], after, target, range(end - 1, start - 1, -1))
                             if outcome == "new_id" else None)
                transfers[name][kind]["departed_id_reused"] += departed is not None
                transfers[name][kind]["returning_id_from_other"] += returning is not None
                outcomes[name] = dict(before=before[name], after=after, outcome=outcome,
                                      departed_id_reused=departed, returning_id_from_other=returning)
            cases.append(dict(category=kind, target=target, first_frame=start + 1, restored_frame=end + 1,
                              before_capture=frames[start]["frame"], restored_capture=frames[end]["frame"],
                              low_visibility_frames=low, outcomes=outcomes))
    cases.sort(key=lambda case: (case["restored_frame"], case["target"]))
    return dict(status="scored", annotated_observations=annotated, windows=windows, skipped=skipped,
                counts=counts, transfers=transfers, cases=cases)
