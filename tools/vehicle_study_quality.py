"""Score saved, paired vehicle edits against fresh nuScenes keyframe associations."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from . import object_alignment_audit as alignment
    from .static_map_annotation_audit import audit, digest
else:
    import object_alignment_audit as alignment
    from static_map_annotation_audit import audit, digest


METHODS = {"icp": "anchor_from_crop", "oriented": "oriented_from_crop", "stationary": "stationary_from_crop"}
STARTS = ("original", "proposed")


def key(row):
    return (*alignment.identity(row), row["frame"])


def box_pose(box):
    q = np.asarray(box["orientation_xyzw"], dtype=float)
    center = np.asarray(box["center_m"], dtype=float)
    if (center.shape != (3,) or not np.isfinite(center).all() or q.shape != (4,)
            or not np.isclose(np.linalg.norm(q), 1., atol=1e-5, rtol=0)):
        raise ValueError("Invalid vehicle pose")
    return alignment.pose(center, q.tolist())


def verify_attempt(attempt, change, start):
    initial = attempt["initial_box"]
    if (attempt["method"] != change["method"] or attempt["source_scan_sha256"] != change["source_scan_sha256"]
            or initial["size_m"] != change["before"]["size_m"]
            or not np.allclose(box_pose(initial), start, atol=1e-6, rtol=0)):
        raise ValueError("Study input no longer matches the selected vehicle frame")
    edits, seconds = attempt["edits"], attempt["seconds"]
    if (type(attempt["skipped"]) is not bool or type(edits) is not int or edits < 0
            or not math.isfinite(seconds) or seconds < 0):
        raise ValueError("Invalid vehicle review measurement")
    final = attempt["final_box"]
    if attempt["skipped"]:
        if final is not None:
            raise ValueError("A skipped frame cannot have a final pose")
        return None
    pose = box_pose(final)
    offset = start[:3, :3].T @ (pose[:3, 3] - start[:3, 3])
    # The UI edits translation in box coordinates and yaw about LiDAR Z only.
    delta = pose[:3, :3] @ start[:3, :3].T
    if (final["size_m"] != initial["size_m"] or np.abs(offset).max() > 1.000001
            or not np.allclose(delta[2], [0, 0, 1], atol=1e-6, rtol=0)):
        raise ValueError("Edited pose exceeds study controls")
    return pose


def summarize(pairs):
    result = {"pairs": len(pairs)}
    if not pairs:
        return result
    for start in STARTS:
        items = [p[start] for p in pairs]
        totals = dict(edits=sum(x["edits"] for x in items), seconds=sum(x["seconds"] for x in items))
        if all(x["camera_channels"] is not None for x in items):
            totals["camera_frames"] = sum(bool(x["camera_channels"]) for x in items)
        for stage in ("initial", "final"):
            values = [x[stage] for x in items]
            totals[stage] = {k: mean(v[k] for v in values) for k in ("center_m", "axis_deg", "heading_deg")}
            totals[stage]["opposite_heading"] = sum(v["heading_deg"] > 150 for v in values)
        result[start] = totals
    return result


def score(study, changes, alignment_report):
    selected = {key(c): (i, c) for i, c in enumerate(changes)}
    n = len(selected)
    attempts = study["attempts"]
    if not n or len(changes) != n or len(attempts) != 2 * n:
        raise ValueError("Expected two attempts for each distinct frame")
    fitted = {(*alignment.identity(t), scan["frame"]): scan for t in alignment_report["tracks"]
              for scan in t["scans"]}
    refs = {}
    for method in METHODS:
        data = alignment_report if method == "icp" else alignment_report[method]
        refs[method] = {key(row): row for row in data["observations"]}
    pairs, excluded, seen = [], Counter(), set()
    for first, second in zip(attempts[:n], attempts[n:], strict=True):
        k = key(first)
        if (k not in selected or k in seen or k != key(second) or (first["pass"], second["pass"]) != (1, 2)
                or {first["start"], second["start"]} != set(STARTS)):
            raise ValueError("Mismatched or duplicate vehicle trial")
        seen.add(k)
        index, change = selected[k]
        method = change["method"]
        transform = METHODS[method]
        if k not in fitted or transform not in fitted[k] or not np.allclose(
                fitted[k][transform], change["corrected_from_crop"], atol=1e-6, rtol=0):
            raise ValueError("The original vehicle alignment could not be reproduced")
        original = box_pose(change["before"])
        proposed = original @ np.linalg.inv(alignment.rigid_transform(change["corrected_from_crop"]))
        starts = dict(original=original, proposed=proposed)
        finals = {a["start"]: verify_attempt(a, change, starts[a["start"]]) for a in (first, second)}
        paired = not (first["skipped"] or second["skipped"])
        if any(a["paired"] is not paired for a in (first, second)):
            raise ValueError("Invalid paired flag")
        if not paired:
            excluded["skipped"] += 1
            continue
        ref = refs[method].get(k)
        if ref is None:
            excluded["no_verified_association"] += 1
            continue
        truth = box_pose(ref["reference_box"])
        if not np.allclose(proposed, ref["lidar_from_adjusted_box"], atol=1e-6, rtol=0):
            raise ValueError("Study start differs from the audited LiDAR proposal")
        item = {name: first[name] for name in ("scene", "profile", "track_id", "frame", "method")}
        item.update(instance=ref["instance"], motion=ref["motion"], change_index=index,
                    reference_box=ref["reference_box"])
        for a in (first, second):
            start = a["start"]
            item[start] = dict(initial=alignment.error(starts[start], truth), final=alignment.error(finals[start], truth),
                               initial_box=a["initial_box"], final_box=a["final_box"],
                               camera_channels=a.get("camera_channels"), seconds=a["seconds"], edits=a["edits"])
        pairs.append(item)
    if study["summary"]["pairs"] != n - excluded["skipped"]:
        raise ValueError("Pair count differs from the saved effort report")
    return dict(summary=summarize(pairs), excluded=dict(excluded), requested=n, observations=pairs,
                by_method={m: summarize([p for p in pairs if p["method"] == m]) for m in METHODS})


def evaluate(path, runner, dataset=None, draft_sha256=None):
    if path.is_symlink() or path.name != "effort.json" or path.parent.parent.name != "studies":
        raise ValueError("Select effort.json under the current draft's studies folder")
    path = path.resolve(strict=True)
    draft_path = path.parents[2] / "tracks.json"
    folder = path.parents[4]
    if path.parents[3].name != "alignment-reviews" or path.stat().st_size > 128 * 1024**2:
        raise ValueError("Expected a saved comparison inside an alignment review")
    if draft_path.is_symlink() or draft_path.stat().st_size > 128 * 1024**2:
        raise ValueError("Invalid alignment draft")
    hashes = {p: digest(p) for p in (path, draft_path, folder / "objects/index.json")}
    if draft_sha256 is not None and draft_sha256 != hashes[draft_path]:
        raise ValueError("Current draft changed after it was opened")
    study = json.loads(path.read_bytes())
    draft = json.loads(draft_path.read_bytes())
    meta = draft["vehicle_alignment"]
    if ((study["type"], study["schema_version"]) != ("VehicleReviewStudy", 1)
            or study["draft_sha256"] != hashes[draft_path] or "summary" in meta
            or meta["index_sha256"] != hashes[folder / "objects/index.json"]):
        raise ValueError("Comparison, draft and vehicle index must refer to the same source")
    if dataset is None:
        source = Path(draft["recording"]).parent / "import.json"
        if source.exists():
            dataset = Path(json.loads(source.read_bytes())["source"]["dataset"])
        if not dataset or not dataset.is_dir():
            raise ValueError("Choose the original nuScenes dataset folder to score this study")
    report, _ = audit(dataset, folder, alignment_runner=runner)
    details = report["vehicle_alignment"]
    if details["object_index_sha256"] != meta["index_sha256"] or any(digest(p) != h for p, h in hashes.items()):
        raise ValueError("Study inputs changed during scoring")
    result = score(study, meta["changes"], details)
    return dict(type="VehicleStudyQuality", schema_version=1, effort_sha256=hashes[path],
                draft_sha256=hashes[draft_path], object_index_sha256=meta["index_sha256"],
                runner_sha256=details["runner_sha256"], dataset_version=report["dataset_version"],
                reference_sha256=report["reference"]["tables_sha256"], association=details["association"], **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("effort", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--draft-sha256")
    args = parser.parse_args()
    result = evaluate(args.effort, args.runner, args.dataset, args.draft_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        (stage / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(args.output)
