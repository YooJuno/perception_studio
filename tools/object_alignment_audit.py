"""Score fixed vehicle ICP proposals against independent nuScenes annotations."""

from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np

if __package__:
    from .perception_data import rotation_xyzw, rigid_transform
    from .processing_queue import digest
else:
    from perception_data import rotation_xyzw, rigid_transform
    from processing_queue import digest


def pose(center, orientation):
    result = np.eye(4)
    result[:3, :3] = rotation_xyzw(orientation)
    result[:3, 3] = center
    return rigid_transform(result)


def error(candidate, reference):
    delta = reference[:3, :3].T @ candidate[:3, :3]
    heading = abs(math.degrees(math.atan2(delta[1, 0], delta[0, 0])))
    return {"center_m": float(np.linalg.norm(candidate[:3, 3] - reference[:3, 3])),
            "heading_deg": heading, "axis_deg": min(heading, 180. - heading)}


def match(row, boxes):
    # Use only the original detection for association, before applying any correction.
    center = np.asarray(row["box_lidar"]["center_m"])[:2]
    options = [box for box in boxes if box["class_name"].split(".")[:2] == ["vehicle", row["class_name"]]
               and np.linalg.norm(center - np.asarray(box["center"])[:2]) <= 2.]
    return options[0] if len(options) == 1 else None


def identity(track):
    return track["scene"], track["profile"], track["track_id"]


def score(index, fitted, frames, references):
    crops = {identity(track): track for track in index["tracks"]}
    if len(crops) != len(index["tracks"]):
        raise ValueError("Duplicate vehicle identity in object index")
    raw = {frame["frame"]: frame for frame in frames}
    assignments, claims = {}, Counter()
    for track in fitted["tracks"]:
        key = identity(track)
        if key in assignments:
            raise ValueError("Duplicate vehicle alignment result")
        measured = [row for row in crops[key]["observations"] if row["status"] == "measured"]
        if [row["frame"] for row in measured] != [item["frame"] for item in track["scans"]] + [track["held_out"]]:
            raise ValueError("Measured frames differ from the ICP split")
        matched = {}
        for row in measured:
            token = row["frame"]
            if (raw[token]["source_scan_sha256"] != row["source_scan_sha256"] or
                    raw[token]["timestamp_ns"] != row["timestamp_ns"] or raw[token]["scene"] != key[0]):
                raise ValueError("Vehicle crop differs from audited nuScenes scan")
            if token == track["held_out"]:
                continue
            box = match(row, references[token])
            if box:
                claims[token, box["id"]] += 1
            matched[token] = row, box
        assignments[key] = matched

    icp = score_method(fitted["tracks"], assignments, claims, "anchor_from_crop")
    icp["stationary"] = score_method(fitted["tracks"], assignments, claims, "stationary_from_crop")
    icp["oriented"] = score_method(fitted["tracks"], assignments, claims, "oriented_from_crop")
    return icp


def score_method(tracks, assignments, claims, transform):
    results, skipped = [], Counter()
    for track in tracks:
        matched = assignments[identity(track)]
        _, anchor = matched[track["anchor"]]
        for proposal in track["scans"]:
            if transform not in proposal:
                continue
            token = proposal["frame"]
            row, reference = matched[token]
            if row["state"] != "unreviewed" or (transform == "anchor_from_crop" and track["anchor"] == token):
                raise ValueError("A locked or reference frame was adjusted")
            if anchor is None or reference is None:
                skipped["no_unique_match"] += 1
                continue
            if claims[token, reference["id"]] != 1 or claims[track["anchor"], anchor["id"]] != 1:
                skipped["duplicate_assignment"] += 1
                continue
            if reference["id"] != anchor["id"]:
                skipped["different_instance"] += 1
                continue
            box = row["box_lidar"]
            original = pose(box["center_m"], box["orientation_xyzw"])
            truth = pose(reference["center"], reference["orientation_xyzw"])
            # The proposal transforms points into the common box. Pose uses the inverse.
            adjusted = original @ np.linalg.inv(rigid_transform(proposal[transform]))
            results.append({"track_id": track["track_id"], "profile": track["profile"], "scene": track["scene"], "frame": token,
                            "instance": reference["id"], "motion": reference.get("motion", "unknown_box"),
                            "reference_box": {"center_m": reference["center"], "size_m": reference.get("size"),
                                              "orientation_xyzw": reference["orientation_xyzw"]},
                            "original": error(original, truth),
                            "adjusted": error(adjusted, truth), "lidar_from_adjusted_box": adjusted.tolist()})
    summary = {"scored": len(results), "skipped": dict(skipped), "proposals": len(results) + sum(skipped.values())}
    summary["reference_motion"] = dict(Counter(row["motion"] for row in results))
    if results:
        for metric in ("center_m", "heading_deg", "axis_deg"):
            summary[metric] = {name: mean(row[name][metric] for row in results) for name in ("original", "adjusted")}
            summary[metric]["improved"] = sum(row["adjusted"][metric] < row["original"][metric] for row in results)
        summary["opposite_heading"] = {name: sum(row[name]["heading_deg"] > 150. for row in results)
                                       for name in ("original", "adjusted")}
    return {"summary": summary, "observations": results,
            "association": "One same-class box within 2 m in LiDAR XY, unique claim, same instance as anchor"}


def evaluate(runner, folder, frames, references, source_hash, by_sample):
    path = folder / "objects/index.json"
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("Object index is too large")
    checksum = digest(path)
    index = json.loads(path.read_text(encoding="utf-8"))
    if index["source_manifest_sha256"] != source_hash:
        raise ValueError("Object index is from a different recording")
    source = {row["frame"]: row for row in by_sample.values()}
    for track in index["tracks"]:
        for row in track["observations"]:
            if row["status"] != "measured":
                continue
            frame = source[row["frame"]]
            if (row["timestamp_domain"] != frame["timestamp_domain"] or
                    not np.allclose(rigid_transform(row["world_from_lidar"]), rigid_transform(frame["world_from_lidar"]),
                                    atol=1e-6, rtol=0)):
                raise ValueError("Saved vehicle scan pose differs from the original recording")
    binary = Path(runner).resolve(strict=True)
    binary_hash = digest(binary)
    run = subprocess.run([str(binary), "--check-object-alignment", str(folder)], capture_output=True, text=True)
    if run.returncode:
        raise ValueError(f"Vehicle ICP failed: {run.stderr[-800:]}")
    if digest(path) != checksum or digest(binary) != binary_hash:
        raise ValueError("Vehicle inputs or runner changed during alignment")
    fitted = json.loads(run.stdout)
    if (fitted.get("type"), fitted.get("schema_version")) != ("VehicleAlignment", 1):
        raise ValueError("Invalid vehicle alignment output")
    result = score(index, fitted, frames, references)
    result.update(object_index_sha256=checksum, runner_sha256=binary_hash, tracks=fitted["tracks"])
    return result
