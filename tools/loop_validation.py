"""Check proposed loop closures against independently recorded reference poses."""

import argparse
from collections import Counter
import json
from math import acos, degrees
from pathlib import Path

import numpy as np

if __package__:
    from .perception_data import kitti_pose_tracks, rigid_transform, world_lidar_at_scan
    from .research_results import records
else:
    from perception_data import kitti_pose_tracks, rigid_transform, world_lidar_at_scan
    from research_results import records


class ReferenceRecordings:
    def __init__(self):
        self.recordings = {}

    def resolve(self, endpoint):
        path = Path(endpoint["recording"]).resolve()
        if path not in self.recordings:
            frames = {}
            for row in records(path):
                key = row["scene"], row["frame"]
                if key in frames:
                    raise ValueError(f"Repeated frame in reference recording: {path}")
                frames[key] = row
            self.recordings[path] = frames, kitti_pose_tracks(frames.values())
        frames, tracks = self.recordings[path]
        row = frames.get((endpoint["scene"], endpoint["frame_id"]))
        if (row is None or row["timestamp_ns"] != endpoint["timestamp_ns"] or
                row["timestamp_domain"] != endpoint["timestamp_domain"]):
            raise ValueError("A loop endpoint does not match its reference recording and timestamp")
        world = row.get("reference_world_frame")
        if world is not None and (not isinstance(world, str) or not world.strip()):
            raise ValueError("A declared reference world frame needs a nonempty string ID")
        return path, world_lidar_at_scan(row, tracks, 250_000_000), world


def reference_check(candidate, references, max_distance, max_translation, max_rotation):
    anchor, query = candidate["anchor"], candidate["query"]
    estimate = rigid_transform(candidate["T_anchor_lidar_from_query_lidar"])
    anchor_path, anchor_pose, anchor_world = references.resolve(anchor)
    query_path, query_pose, query_world = references.resolve(query)
    same_capture = (anchor_path == query_path and anchor["scene"] == query["scene"] and
                    anchor["timestamp_domain"] == query["timestamp_domain"])
    if anchor_world != query_world or (not same_capture and anchor_world is None):
        return {"status": "unavailable", "reason": "independent_world_frames"}
    if anchor_pose is None or query_pose is None:
        return {"status": "unavailable", "reason": "missing_scan_time_reference"}

    truth = np.linalg.solve(anchor_pose, query_pose)
    difference = np.linalg.solve(truth, estimate)
    distance = float(np.linalg.norm(truth[:3, 3]))
    translation = float(np.linalg.norm(difference[:3, 3]))
    cosine = float(np.clip((np.trace(difference[:3, :3]) - 1) / 2, -1, 1))
    rotation = degrees(acos(cosine))
    failures = []
    if distance > max_distance:
        failures.append("reference_separation")
    if translation > max_translation:
        failures.append("translation_error")
    if rotation > max_rotation:
        failures.append("rotation_error")
    return {"status": "inconsistent" if failures else "consistent",
            "reference_distance_m": distance, "translation_error_m": translation,
            "rotation_error_deg": rotation, "failed_checks": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("closures", type=Path, help="Candidate closures JSONL from loop_closures.py")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-reference-distance-m", type=float, default=12.)
    parser.add_argument("--max-translation-error-m", type=float, default=2.)
    parser.add_argument("--max-rotation-error-deg", type=float, default=5.)
    args = parser.parse_args()
    try:
        limits = args.max_reference_distance_m, args.max_translation_error_m, args.max_rotation_error_deg
        if not np.isfinite(limits).all() or min(limits) <= 0 or limits[2] > 180:
            raise ValueError("Provide positive finite validation limits and a rotation limit of at most 180 degrees")
        references = ReferenceRecordings()
        candidates = [{**candidate, "reference_check": reference_check(candidate, references, *limits)}
                      for candidate in records(args.closures)]
        counts = dict(Counter(row["reference_check"]["status"] for row in candidates))
        report = {"schema_version": 1, "type": "LoopClosureReview", "counts": counts,
                  "limits": {"reference_distance_m": limits[0], "translation_error_m": limits[1],
                             "rotation_error_deg": limits[2]},
                  "candidates": candidates}
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, allow_nan=False)
        print(json.dumps({"candidates": len(candidates), **counts}))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Loop validation: {error}\n")


if __name__ == "__main__":
    main()
