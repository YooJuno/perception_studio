"""Attach official nuScenes keyframe boxes and scene-scoped tracks to a Studio recording."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .perception_data import _rotation_quaternion, nusc, nusc_transform, rigid_transform, save_scene
    from .research_results import records
else:
    from perception_data import _rotation_quaternion, nusc, nusc_transform, rigid_transform, save_scene
    from research_results import records


def checked_frames(dataset, recording, metadata):
    path = recording / "frames.jsonl"
    rows = list(records(path))
    frames = nusc._index(rows, "sample_token", str(path))
    nusc._index(rows, "frame", str(path))
    samples_by_scene = defaultdict(list)
    scenes = nusc._index(nusc._records(metadata / "scene.json"), "name", "scene")
    samples = nusc._index((row for row in nusc._records(metadata / "sample.json") if row["token"] in frames),
                          "token", "sample")
    for frame in rows:
        sample = frame["sample_token"]
        scene = frame["scene"]
        if (frame["dataset"] != "nuscenes" or frame["timestamp_domain"] != "nuscenes_unix"
                or not nusc.FRAME_TOKEN.fullmatch(frame["frame"]) or not re.fullmatch(r"scene-\d{4}", scene)
                or samples[sample]["scene_token"] != scenes[scene]["token"]):
            raise ValueError(f"The prepared frame does not match a nuScenes sample in {scene}: {sample}")
        samples_by_scene[scene].append(sample)
    scans, mounts = nusc._lidar_rows(metadata, samples_by_scene, keyframes_only=True)
    pose_tokens = {scan["ego_pose_token"] for _, scan in scans}
    poses = nusc._index((row for row in nusc._records(metadata / "ego_pose.json") if row["token"] in pose_tokens),
                        "token", "ego_pose")
    for _, scan in scans:
        frame = frames[scan["sample_token"]]
        world_from_lidar = nusc_transform(poses[scan["ego_pose_token"]]) @ nusc_transform(mounts[scan["calibrated_sensor_token"]])
        scan_file = (recording / frame["lidar"]).resolve()
        if (frame["frame"] != scan["token"] or frame["timestamp_ns"] != scan["timestamp"] * 1000
                or scan_file != nusc._blob(dataset, scan["filename"]).resolve()
                or not np.allclose(rigid_transform(frame["world_from_lidar"]), world_from_lidar, atol=1e-6, rtol=0)):
            raise ValueError(f"LiDAR capture or pose differs from the official metadata: {frame['frame']}")
    if not frames:
        raise ValueError("The prepared recording contains no frames")
    return frames


def labeled_box(annotation, lidar_from_world):
    rotation = np.asarray(nusc._rotation_matrix(annotation.rotation)).reshape(3, 3)
    width, length, height = annotation.size
    return {"id": annotation.instance_token, "class_name": annotation.category_name,
            "center": (lidar_from_world[:3, :3] @ annotation.translation + lidar_from_world[:3, 3]).tolist(),
            "size": [length, width, height],
            "orientation_xyzw": _rotation_quaternion(lidar_from_world[:3, :3] @ rotation)}


def export_labels(dataset, recording, version, output):
    dataset, recording, output = (path.resolve() for path in (dataset, recording, output))
    if output.exists():
        raise FileExistsError(f"Choose a new labels directory: {output}")
    metadata = dataset / version
    frames = checked_frames(dataset, recording, metadata)
    categories = nusc._index(nusc._records(metadata / "category.json"), "token", "category")
    annotations = nusc._load_annotations(metadata, set(frames), categories)
    provenance = {"producer": "nuScenes 3D annotations", "dataset_id": f"nuScenes/{version}",
                  "annotation_origin": "dataset"}
    tracks = defaultdict(list)
    kinds = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".nuscenes-labels-", dir=output.parent) as workspace:
        stage = Path(workspace) / "labels"
        empty = 0
        for sample, frame in frames.items():
            world_from_lidar = rigid_transform(frame["world_from_lidar"])
            lidar_from_world = np.linalg.inv(world_from_lidar)
            boxes = []
            for annotation in annotations.get(sample, ()):
                box = labeled_box(annotation, lidar_from_world)
                boxes.append(box)
                kinds.add(box["class_name"])
                tracks[frame["scene"], box["id"]].append({
                    "frame": frame["frame"], "timestamp_ns": frame["timestamp_ns"],
                    "timestamp_domain": frame["timestamp_domain"], "class_name": box["class_name"],
                    "evidence": "observed", "box_lidar": {"center_m": box["center"], "size_m": box["size"],
                                                         "orientation_xyzw": box["orientation_xyzw"]},
                    "dataset_annotation": {"sample_token": sample, "visibility": annotation.visibility,
                                           "lidar_points": annotation.num_lidar_pts, "radar_points": annotation.num_radar_pts}})
            empty += not boxes
            save_scene(stage / frame["scene"] / frame["frame"] / "scene.json", {
                "schema_version": 1, "type": "SceneSnapshot", "scene_id": frame["frame"],
                "timestamp_ns": frame["timestamp_ns"], "timestamp_domain": frame["timestamp_domain"],
                "frame_id": "lidar_flu", "units": "meters", "source": "ground_truth", "provenance": provenance,
                "T_world_frame": world_from_lidar.tolist(), "boxes": boxes,
            })
        by_scene = defaultdict(list)
        for (scene, identity), observations in sorted(tracks.items()):
            by_scene[scene].append({"scene": scene, "profile": "nuScenes annotations", "track_id": identity,
                                    "source": "ground_truth", "observations": sorted(observations, key=lambda row: row["timestamp_ns"])})
        for scene, scene_tracks in by_scene.items():
            with (stage / scene / "tracklets.jsonl").open("x", encoding="utf-8") as index:
                for track in scene_tracks:
                    index.write(json.dumps(track, allow_nan=False) + "\n")
        report = {"dataset": version, "frames": len(frames), "scenes": len({frame["scene"] for frame in frames.values()}),
                  "empty_keyframes": empty, "boxes": sum(map(len, tracks.values())), "tracks": len(tracks),
                  "categories": sorted(kinds)}
        (stage / "source.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return {**report, "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--version", choices=("v1.0-mini", "v1.0-trainval"), default="v1.0-mini")
    parser.add_argument("--output", type=Path, help="Default: the labels folder next to frames.jsonl")
    args = parser.parse_args()
    try:
        print(json.dumps(export_labels(args.dataset, args.recording, args.version,
                                       args.output or args.recording / "labels")))
    except (KeyError, TypeError, ValueError, OSError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"nuScenes labels: {error}\n")


if __name__ == "__main__":
    main()
