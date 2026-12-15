"""Audit nuScenes static-map filtering against official 3D box attributes."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import signal
from statistics import mean, median
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .nuscenes_labels import checked_frames, labeled_box, nusc, rigid_transform
    from .research_results import records
    from .static_scene import points_inside_boxes
else:
    from nuscenes_labels import checked_frames, labeled_box, nusc, rigid_transform
    from research_results import records
    from static_scene import points_inside_boxes


MOVING_ATTRIBUTES = frozenset(("vehicle.moving", "pedestrian.moving"))
STATIONARY_ATTRIBUTES = frozenset(("vehicle.parked", "vehicle.stopped", "pedestrian.standing",
                                  "pedestrian.sitting_lying_down"))
GROUPS = ("moving_box", "stationary_box", "unknown_box", "overlapping_boxes", "outside_boxes")
RAW_POINT_BYTES = nusc.SCAN_POINT_BYTES
MAX_SCAN_BYTES = 32 * 1024 * 1024
MAX_MANIFEST_BYTES = 32 * 1024 * 1024
MAX_FRAMES = 1000
MISSED_INSTANCE_LIMIT = 10
REFERENCE_TABLES = ("attribute.json", "sample_annotation.json", "instance.json", "category.json",
                    "visibility.json", "scene.json", "sample.json", "sample_data.json", "sensor.json",
                    "calibrated_sensor.json", "ego_pose.json")
VERSIONS = ("v1.0-mini", "v1.0-trainval")
INSTANCE_FIELDS = ("scene", "instance_token", "category", "motion_state", "box_observations",
                   "scored_box_observations", "reference_points", "removed_points", "retained_points",
                   "point_policy_rate")


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            checksum.update(block)
    return checksum.hexdigest()


def scan_bytes(path):
    if path.suffix.lower() != ".bin":
        raise ValueError(f"Expected a raw nuScenes LiDAR scan: {path}")
    with path.open("rb") as stream:
        blob = stream.read(MAX_SCAN_BYTES + 1)
    if not blob or len(blob) > MAX_SCAN_BYTES or len(blob) % RAW_POINT_BYTES:
        raise ValueError(f"Invalid length for a raw nuScenes LiDAR scan: {path}")
    return blob


def removed_mask(original, retained):
    """Find removed source rows, requiring an ordered, byte-identical subsequence."""
    if len(retained) > len(original):
        raise ValueError("Filtered scan has more points than the source scan")
    if original == retained:
        return np.zeros(len(original) // RAW_POINT_BYTES, dtype=bool)
    original_rows = np.frombuffer(original, dtype=f"V{RAW_POINT_BYTES}").tolist()
    retained_rows = iter(np.frombuffer(retained, dtype=f"V{RAW_POINT_BYTES}").tolist())
    current = next(retained_rows, None)
    removed = np.ones(len(original_rows), dtype=bool)
    for index, row in enumerate(original_rows):
        if row == current:
            removed[index] = False
            current = next(retained_rows, None)
        if current is None:
            break
    if current is not None:
        raise ValueError("Filtered points are not an ordered subset of the source scan")
    return removed


def reference_group(attributes):
    attributes = frozenset(attributes)
    if attributes and attributes <= MOVING_ATTRIBUTES:
        return "moving_box"
    if attributes and attributes <= STATIONARY_ATTRIBUTES:
        return "stationary_box"
    return "unknown_box"


def count_scan(xyz, removed, boxes_by_attribute):
    """Partition points by their unique reference box and count per-box support."""
    owners = np.zeros(len(xyz), dtype=np.int32)
    groups = [0]
    for index, (box, name) in enumerate(boxes_by_attribute, 1):
        inside = points_inside_boxes(xyz, [box], 0.)
        owners[inside] = np.where(owners[inside] == 0, index, -1)
        groups.append(GROUPS.index(name) + 1)
    group = np.asarray(groups, dtype=np.uint8)[np.maximum(0, owners)]
    group[owners < 0] = 4
    breakdown = {}
    for index, name in zip((1, 2, 3, 4, 0), GROUPS):
        selected = group == index
        total = int(selected.sum())
        dropped = int(np.count_nonzero(selected & removed))
        breakdown[f"{name}_points"] = total
        breakdown[f"removed_{name}_points"] = dropped
    breakdown["source_points"] = len(xyz)
    breakdown["removed_points"] = int(removed.sum())
    breakdown["retained_points"] = len(xyz) - breakdown["removed_points"]
    unique = owners > 0
    per_box = np.bincount(owners[unique], minlength=len(groups))[1:]
    dropped_per_box = np.bincount(owners[unique & removed], minlength=len(groups))[1:]
    return breakdown, list(zip(map(int, per_box), map(int, dropped_per_box)))


def add_rates(row):
    moving = row["moving_box_points"]
    stationary = row["stationary_box_points"]
    row["moving_box_removal_rate"] = row["removed_moving_box_points"] / moving if moving else None
    row["stationary_box_retention_rate"] = 1. - row["removed_stationary_box_points"] / stationary if stationary else None
    row["reference_coverage"] = (moving + stationary) / row["source_points"]


def update_instance(instances, scene, instance_token, category, group, points, removed, *, scan=None):
    if group not in GROUPS[:2]:
        return
    state = group.removesuffix("_box")
    key = scene, instance_token, state
    if key not in instances:
        instances[key] = {"scene": scene, "instance_token": instance_token, "category": category, "motion_state": state,
                          "box_observations": 0, "scored_box_observations": 0, "reference_points": 0, "removed_points": 0}
    row = instances[key]
    row["box_observations"] += 1
    row["scored_box_observations"] += int(points > 0)
    row["reference_points"] += points
    row["removed_points"] += removed
    if state == "moving" and scan is not None and removed < points:
        kept = points - removed
        best = row.get("missed_scan")
        if best is None or (-kept, scan["timestamp_ns"], scan["frame"]) < (
                -best["retained_points"], best["timestamp_ns"], best["frame"]):
            row["missed_scan"] = {key: scan[key] for key in ("frame", "sample_token", "timestamp_ns", "timestamp_domain")}
            row["missed_scan"].update(reference_points=points, removed_points=removed, retained_points=kept)


def instance_summary(instances):
    rows = []
    missed = {"untouched": [], "partial": []}
    for key in sorted(instances):
        row = instances[key].copy()
        scan = row.pop("missed_scan", None)
        points = row["reference_points"]
        row["retained_points"] = points - row["removed_points"]
        good = row["removed_points"] if row["motion_state"] == "moving" else row["retained_points"]
        row["point_policy_rate"] = good / points if points else None
        rows.append(row)
        if scan is not None:
            status = "partial" if row["removed_points"] else "untouched"
            case = {key: row[key] for key in ("scene", "instance_token", "category", "reference_points",
                                             "removed_points", "retained_points")}
            missed[status].append({**case, "status": status, "scan": scan})
    summary = {"rows_file": "instances.csv",
               "policy": "Each scene, official instance and motion state is one row. Averages give equal weight to instances with exclusive-box returns. A state without exclusive returns does not contribute to any rate."}
    for state, metric in (("moving", "removal"), ("stationary", "retention")):
        selected = [row for row in rows if row["motion_state"] == state]
        rates = [row["point_policy_rate"] for row in selected if row["point_policy_rate"] is not None]
        summary[state] = {
            "reference_instances": len(selected), "measured_instances": len(rates),
            f"mean_instance_{metric}_rate": mean(rates) if rates else None,
            f"median_instance_{metric}_rate": median(rates) if rates else None,
            f"full_{metric}_instances": sum(rate == 1 for rate in rates),
            f"zero_{metric}_instances": sum(rate == 0 for rate in rates),
        }
    summary["missed_moving"] = {
        "limit_per_status": MISSED_INSTANCE_LIMIT,
        "untouched_instances": len(missed["untouched"]),
        "partial_instances": len(missed["partial"]),
        "policy": ("Moving instances with retained exclusive-box points. Grouped by zero or partial removal, "
                   "then ranked by retained points, scene, and instance token. The scan has the most retained "
                   "points for that instance, using the earliest timestamp and frame token for ties."),
        "cases": [row for group in missed.values()
                  for row in sorted(group, key=lambda row: (-row["retained_points"], row["scene"], row["instance_token"]))
                  [:MISSED_INSTANCE_LIMIT]],
    }
    return summary, rows


def load_reference(metadata, samples):
    categories = nusc._index(nusc._records(metadata / "category.json"), "token", "category")
    attributes = nusc._index(nusc._records(metadata / "attribute.json"), "token", "attribute")
    annotations = nusc._load_annotations(metadata, samples, categories)
    groups = {}
    for row in nusc._records(metadata / "sample_annotation.json"):
        if row["sample_token"] not in samples:
            continue
        key = row["sample_token"], row["instance_token"]
        if key in groups:
            raise ValueError("Duplicate official annotation for a sample and instance")
        groups[key] = reference_group(attributes[token]["name"] for token in row["attribute_tokens"])
    return annotations, groups


def reference_version(dataset, source_manifest, version):
    imported_metadata = source_manifest.parent / "import.json"
    if imported_metadata.is_file():
        imported = json.loads(imported_metadata.read_text(encoding="utf-8"))
        if imported.get("type") == "NuScenesImport":
            release = imported["source"]["release"]
            if release not in VERSIONS:
                raise ValueError("The source nuScenes release does not provide public 3D box labels")
            if version is not None and version != release:
                raise ValueError("Selected nuScenes version differs from the source import")
            return release
    if version is not None:
        return version
    installed = [release for release in VERSIONS if (dataset / release / "attribute.json").is_file()]
    if len(installed) == 1:
        return installed[0]
    raise ValueError("Choose the source nuScenes release with --version")


def audit(dataset, filtered, version=None, alignment_runner=None):
    dataset, filtered = dataset.resolve(strict=True), filtered.resolve(strict=True)
    summary_path = filtered / "summary.json"
    run = json.loads(summary_path.read_text(encoding="utf-8"))
    if (run.get("type"), run.get("schema_version")) != ("StaticScene", 1):
        raise ValueError("Choose a saved StaticScene result folder")
    source_manifest = Path(run["source_recording"]).resolve(strict=True)
    if source_manifest.name != "frames.jsonl":
        raise ValueError("The saved filter must refer to a prepared nuScenes frames.jsonl")
    filtered_manifest = filtered / "frames.jsonl"
    if any(path.stat().st_size > MAX_MANIFEST_BYTES for path in (source_manifest, filtered_manifest)):
        raise ValueError("Audit manifests must each be at most 32 MiB")
    if not isinstance(run["frames"], int) or not 1 <= run["frames"] <= MAX_FRAMES:
        raise ValueError(f"Audit between 1 and {MAX_FRAMES} filtered keyframes per result")
    version = reference_version(dataset, source_manifest, version)
    metadata = dataset / version
    source = checked_frames(dataset, source_manifest.parent, metadata)
    by_sample = {token: row for token, row in source.items() if run["scene"] is None or row["scene"] == run["scene"]}
    clean_frames = list(records(filtered_manifest))
    if len(clean_frames) != run["frames"] or [row["sample_token"] for row in clean_frames] != list(by_sample):
        raise ValueError("Filtered manifest does not match the source scene and keyframe order")
    annotations, groups = load_reference(metadata, set(by_sample))
    references = {}
    rows = []
    instances = {}
    for clean in clean_frames:
        original = by_sample[clean["sample_token"]]
        if any(clean[field] != original[field] for field in ("scene", "frame", "timestamp_ns", "timestamp_domain", "dataset")):
            raise ValueError("Filtered scan identity or timestamp differs from the source manifest")
        world_from_lidar = rigid_transform(original["world_from_lidar"])
        if not np.allclose(rigid_transform(clean["world_from_lidar"]), world_from_lidar, atol=1e-6, rtol=0):
            raise ValueError("Filtered scan pose differs from the official source pose")
        raw_path = (source_manifest.parent / original["lidar"]).resolve(strict=True)
        clean_path = (filtered / clean["lidar"]).resolve(strict=True)
        if clean_path != raw_path and not clean_path.is_relative_to(filtered):
            raise ValueError("Filtered scan is outside its result folder")
        raw = scan_bytes(raw_path)
        kept = raw if clean_path == raw_path else scan_bytes(clean_path)
        try:
            removed = removed_mask(raw, kept)
        except ValueError as error:
            raise ValueError(f"{original['frame']}: {error}") from error
        xyz = np.frombuffer(raw, dtype="<f4").reshape(-1, 5)[:, :3]
        if not np.isfinite(xyz).all():
            raise ValueError(f"Nonfinite LiDAR coordinates in {raw_path}")
        lidar_from_world = np.linalg.inv(world_from_lidar)
        frame_annotations = annotations.get(original["sample_token"], ())
        boxes = []
        if alignment_runner:
            references[original["frame"]] = []
        for annotation in frame_annotations:
            box = labeled_box(annotation, lidar_from_world)
            if alignment_runner and annotation.category_name.startswith("vehicle."):
                references[original["frame"]].append({**box, "motion": groups[original["sample_token"], annotation.instance_token]})
            geometry = {"center_m": box["center"], "size_m": box["size"], "orientation_xyzw": box["orientation_xyzw"]}
            boxes.append((geometry, groups[original["sample_token"], annotation.instance_token]))
        counts, per_box = count_scan(xyz, removed, boxes)
        identity = {field: original[field] for field in ("scene", "frame", "sample_token", "timestamp_ns", "timestamp_domain")}
        for annotation, (_, group), (points, dropped) in zip(frame_annotations, boxes, per_box):
            update_instance(instances, original["scene"], annotation.instance_token, annotation.category_name,
                            group, points, dropped, scan=identity)
        add_rates(counts)
        rows.append({**identity,
                     "source_scan_sha256": sha256(raw).hexdigest(), "filtered_scan_sha256": sha256(kept).hexdigest(),
                     "reference_boxes": len(boxes), **counts})
    count_names = [name for name in rows[0] if name.endswith("_points")]
    totals = {name: sum(row[name] for row in rows) for name in count_names}
    totals.update(frames=len(rows), changed_scans=sum(row["removed_points"] > 0 for row in rows),
                  moving_reference_frames=sum(row["moving_box_points"] > 0 for row in rows),
                  stationary_reference_frames=sum(row["stationary_box_points"] > 0 for row in rows))
    if any(totals[field] != run[field] for field in ("frames", "changed_scans", "removed_points")):
        raise ValueError("Paired raw scan counts differ from the saved filtering summary")
    add_rates(totals)
    instance_statistics, instance_rows = instance_summary(instances)
    filter_inputs = {"source_recording": str(source_manifest), "source_recording_sha256": digest(source_manifest),
                     "filtered_recording": str(filtered_manifest), "filtered_recording_sha256": digest(filtered_manifest),
                     "filter_summary_sha256": digest(summary_path), "filter_tracklets": run.get("tracklets"),
                     "filter_settings": {name: run.get(name) for name in ("profile", "approved_only",
                                         "stationary_speed_m_s", "moving_speed_m_s", "padding_m")}}
    if "motion_estimation" in run:
        motion = run["motion_estimation"]
        if motion["input_sha256"]["source_recording"] != filter_inputs["source_recording_sha256"]:
            raise ValueError("The source recording differs from the full-rate motion provenance")
        filter_inputs["filter_settings"].update(motion_source=motion["source"],
                                                motion_detector_score_threshold=motion["detector_score_threshold"])
        filter_inputs["motion_estimation"] = motion
    report = {
        "type": "StaticMapAnnotationAudit", "schema_version": 1, "dataset_only": True, "dataset_version": version,
        "scene": run["scene"], "summary": totals, "frames": rows, "instance_summary": instance_statistics,
        "reference": {
            "kind": "nuScenes official keyframe 3D box membership with explicit motion attributes",
            "moving_attributes": sorted(MOVING_ATTRIBUTES), "stationary_attributes": sorted(STATIONARY_ATTRIBUTES),
            "scope": "Box membership is a proxy for a point's motion. Overlapping boxes, unknown attributes and points outside boxes have counts but no correctness score.",
            "tables_sha256": {name: digest(metadata / name) for name in REFERENCE_TABLES},
        },
        "inputs": filter_inputs,
    }
    if alignment_runner:
        if __package__:
            from . import object_alignment_audit
        else:
            import object_alignment_audit
        report["vehicle_alignment"] = object_alignment_audit.evaluate(
            alignment_runner, filtered, rows, references, filter_inputs["source_recording_sha256"], by_sample)
    return report, instance_rows


def write_audit(report, instance_rows, output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new audit output folder: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".static-map-audit-", dir=output.parent) as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        if "vehicle_alignment" in report:
            details = report["vehicle_alignment"]
            file = staged / "vehicle-alignment.json"
            file.write_text(json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            vehicle = {"summary": details["summary"], "file": file.name, "sha256": digest(file),
                       "object_index_sha256": details["object_index_sha256"], "runner_sha256": details["runner_sha256"],
                       "association": details["association"]}
            for method in ("stationary", "oriented"):
                vehicle[method] = {"summary": details[method]["summary"]}
            report = {**report, "vehicle_alignment": vehicle}
        (staged / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (staged / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report["frames"][0]))
            writer.writeheader()
            writer.writerows(report["frames"])
        with (staged / "instances.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=INSTANCE_FIELDS)
            writer.writeheader()
            writer.writerows(instance_rows)
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Official nuScenes root with raw scans and metadata")
    parser.add_argument("filtered", type=Path, help="Folder produced by static_scene.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alignment-runner", type=Path, help="Score vehicle ICP with the Perception Studio executable")
    parser.add_argument("--version", choices=VERSIONS, help="Defaults to the prepared import release or the only installed release")
    args = parser.parse_args()
    def cancelled(signum, _):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, cancelled)
    try:
        if args.output.exists():
            raise FileExistsError(f"Choose a new audit output folder: {args.output}")
        report, instance_rows = audit(args.dataset, args.filtered, args.version, args.alignment_runner)
        write_audit(report, instance_rows, args.output)
    except (KeyError, TypeError, ValueError, OSError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Static map annotation audit: {error}\n")
    print(json.dumps({"report": str(args.output.resolve() / "report.json"), **report["summary"]}, allow_nan=False))


if __name__ == "__main__":
    main()
