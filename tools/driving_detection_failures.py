"""Find object-level errors in available results from a single Scene recording."""

import argparse
from hashlib import sha256
import json
from math import dist
from pathlib import Path

import numpy as np

if __package__:
    from .driving_evaluation import load_predictions, observation_support, recording_frames, reference_labels
    from .surround_metrics import match_centers
else:
    from driving_evaluation import load_predictions, observation_support, recording_frames, reference_labels
    from surround_metrics import match_centers


def group_incidents(entries, positions):
    """Group repeated errors for one object in consecutive frames of this scene."""
    incidents = []
    last_occurrence = {}
    for index, entry in enumerate(entries):
        position = positions[entry["frame_index"]]
        object_id = entry["track_id"] if entry["kind"] == "false_positive" else entry["reference_id"]
        key = entry["kind"], entry["class"], object_id
        prior = last_occurrence.get(key)
        if prior is not None and prior[0] + 1 == position:
            case_indices = prior[1]
        else:
            case_indices = []
            incidents.append({"case_indices": case_indices})
        case_indices.append(index)
        last_occurrence[key] = position, case_indices
    return incidents


def find_failures(manifest, reference_manifest, scene, run, radius=30.):
    frames, _ = recording_frames(manifest, scene)
    labels = reference_manifest.parent / "labels" / scene
    support = observation_support(labels / "tracklets.jsonl")
    available = {path.name for path in (run / "frames").glob("*.json")}
    entries = []
    checked = 0
    digest = sha256()
    previous_ids = {}
    last_ids = {}
    matches_by_frame = {}
    positions = {index: position for position, (index, _) in enumerate(frames)}
    for index, frame in frames:
        if f"{index}.json" not in available:
            previous_ids.clear()
            last_ids.clear()
            continue
        pose = np.asarray(frame["world_from_lidar"])
        ego = frame["world_from_ego"]
        origin = (ego[0][3], ego[1][3])
        token = frame["frame"]
        if Path(token).name != token or token in (".", ".."):
            raise ValueError("Expected a single frame identifier for reference labels.")
        refs = reference_labels(labels / token / "scene.json", frame, support, pose, digest)
        if refs is None:
            continue
        predictions, _ = load_predictions(run, frame, index, pose, digest)
        refs = [obj for obj in refs if dist(origin, obj["xy"]) <= radius]
        predictions = [obj for obj in predictions if dist(origin, obj["xy"]) <= radius]
        _, _, matches = match_centers(refs, predictions, previous_ids)
        matches_by_frame[index] = {refs[i]["id"]: str(predictions[j]["id"]) for i, j in matches}
        checked += 1
        matched_refs = {i for i, _ in matches}
        matched_preds = {j for _, j in matches}
        if refs and predictions:
            previous_ids = {}
        for i, ref in enumerate(refs):
            if i not in matched_refs:
                entries.append({"frame_index": index, "class": ref["kind"], "kind": "missed",
                                "reference_id": ref["id"]})
        for j, prediction in enumerate(predictions):
            if j not in matched_preds:
                entries.append({"frame_index": index, "class": prediction["kind"], "kind": "false_positive",
                                "track_id": str(prediction["id"])})
        for i, j in matches:
            ref, prediction = refs[i], predictions[j]
            identity = prediction["id"]
            earlier = last_ids.get(ref["id"])
            if earlier is not None and earlier != identity:
                entries.append({"frame_index": index, "class": ref["kind"], "kind": "id_change",
                                "reference_id": ref["id"], "track_id": str(identity), "prior_id": str(earlier)})
            previous_ids[ref["id"]] = identity
            last_ids[ref["id"]] = identity
    for entry in entries:
        reference_id = entry.get("reference_id")
        if reference_id is None:
            continue
        position = positions[entry["frame_index"]]
        for offset, key in ((-1, "previous_frame_track_id"), (1, "next_frame_track_id")):
            neighbor = position + offset
            if 0 <= neighbor < len(frames):
                track_id = matches_by_frame.get(frames[neighbor][0], {}).get(reference_id)
                if track_id is not None:
                    entry[key] = track_id
    return {"scene": scene, "checked_frames": checked, "radius_m": radius, "cases": entries,
            "incidents": group_incidents(entries, positions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if Path(args.scene).name != args.scene or args.scene in (".", ".."):
            raise ValueError("Invalid scene identifier.")
        report = find_failures(args.manifest, args.reference_manifest, args.scene, args.run)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, allow_nan=False, separators=(",", ":"))
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Detection failures: {error}\n")


if __name__ == "__main__":
    main()
