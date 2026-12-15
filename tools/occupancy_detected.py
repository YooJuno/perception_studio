"""Select comparable full-rate Studio runs and convert observed LiDAR track boxes to world coordinates."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .nuscenes_detection import prepare_scans
    from .nuscenes_labels import checked_frames
    from .nuscenes_track_review import tracks_for_review
    from .perception_data import _rotation_quaternion, rigid_transform, rotation_xyzw
    from .processing_queue import digest, read_json
else:
    from nuscenes_detection import prepare_scans
    from nuscenes_labels import checked_frames
    from nuscenes_track_review import tracks_for_review
    from perception_data import _rotation_quaternion, rigid_transform, rotation_xyzw
    from processing_queue import digest, read_json


@dataclass
class Observation:
    instance_token: tuple
    category_name: str
    translation: np.ndarray
    rotation: tuple
    size: tuple


def observed_boxes(tracks, frames):
    by_token = {frame["frame"]: frame for frame in frames}
    boxes = defaultdict(list)
    for track in tracks:
        for row in track["observations"]:
            if row["evidence"] != "observed":
                continue
            frame = by_token[row["frame"]]
            if (row["timestamp_ns"] != frame["timestamp_ns"] or track["scene"] != frame["scene"]
                    or row["timestamp_domain"] != frame["timestamp_domain"]):
                raise ValueError("The detected track does not match the current LiDAR timestamp or scene.")
            lidar = rigid_transform(frame["world_from_lidar"])
            box = row["box_lidar"]
            center = lidar[:3, :3] @ np.asarray(box["center_m"]) + lidar[:3, 3]
            rotation = _rotation_quaternion(lidar[:3, :3] @ rotation_xyzw(box["orientation_xyzw"]))
            length, width, height = box["size_m"]
            name = row["class_name"]
            category = "human.pedestrian.detected" if name in ("person", "pedestrian") else "vehicle." + name
            key = (track["scene"], track["track_id"], name)
            boxes[frame["sample_token"]].append(Observation(key, category, center,
                (rotation[3], *rotation[:3]), (width, length, height)))
    return boxes


def candidates(root, scene):
    matches = {}
    for summary in sorted((root / scene).glob("*/result/summary.json"), reverse=True):
        run = summary.parent
        if not (run / "native/tracks.tsv").is_file() or not (run / "scans.tsv").is_file():
            continue
        try:
            report = read_json(summary)
            if (report["type"] != "NuScenesSceneDetection" or report["version"] != 1
                    or report["release"] != "v1.0-mini" or report["scene"] != scene
                    or report["sweeps"] is not True or not isinstance(report["model"], str)
                    or not 0 <= report["score"] <= 1):
                continue
            matches.setdefault((report["model"], report["score"]), (run, report))
        except (OSError, KeyError, ValueError, TypeError):
            continue
    return matches


def load(dataset, recording, root, scenes):
    frames = checked_frames(dataset, recording, dataset / "v1.0-mini")
    options = {scene: candidates(root, scene) for scene in scenes}
    common = set.intersection(*(set(rows) for rows in options.values()))
    if not common:
        raise ValueError("Run full-rate detection for scene-0103 and scene-0916 with the same model and score.")
    key = max(common, key=lambda k: (min(rows[k][0].parent.name for rows in options.values()), k))
    details = {"model": key[0], "score": key[1], "runs": {}}
    results = {}
    for scene in scenes:
        run, report = options[scene][key]
        subset = [frame for frame in frames.values() if frame["scene"] == scene]
        with TemporaryDirectory() as temporary:
            scans = Path(temporary) / "scans.tsv"
            count, _ = prepare_scans(dataset, "v1.0-mini", scene, subset, False, scans)
            if count != report["scans"] or scans.read_bytes() != (run / "scans.tsv").read_bytes():
                raise ValueError(f"Saved detection inputs changed for {scene}. Run full-rate detection again.")
        source = run / "native/tracks.tsv"
        checksum = digest(source)
        boxes = observed_boxes(tracks_for_review(run, subset, report), subset)
        if digest(source) != checksum or not boxes:
            raise ValueError(f"Missing or changed measured tracks for {scene}.")
        details["runs"][scene] = {"run": run.parent.name, "sha256": checksum,
                                  "observations": sum(map(len, boxes.values()))}
        results.update(boxes)
    return results, details
