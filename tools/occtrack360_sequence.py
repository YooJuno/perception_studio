"""Prepare published OccTrack360 voxel labels for Studio's sequence viewer."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np
import yaml

if __package__:
    from .kitti360_calibration import rectified_camera_from_velodyne
    from .nuscenes_download import install_lock
    from .parking_data import acquire
else:
    from kitti360_calibration import rectified_camera_from_velodyne
    from nuscenes_download import install_lock
    from parking_data import acquire

ROOT = Path(__file__).resolve().parents[1]
DRIVES = (6, 9)
GRID = (256, 256, 32)
ORIGIN = (0., -25.6, -2.)
VOXEL_M = .2
CAMERA_MASKS = ("mask_camera", "Left_infov", "Right_infov", "Perspective_infov")
CAMERA_STREAMS = ("front", "left", "right")
RECORD = np.dtype([("x", "u1"), ("y", "u1"), ("z", "u1"), ("class_id", "<u2"), ("track_id", "<u4"), ("flags", "u1")])
TRACKED_CLASSES = {10, 11, 13, 15, 16, 18, 20, 30, 31, 32, *range(252, 260)}


def timestamp_stamp(value):
    clock, fraction = value.split(".")
    seconds = datetime.fromisoformat(clock) - datetime(1970, 1, 1)
    return int(seconds.total_seconds()) * 1_000_000_000 + int(fraction.ljust(9, "0"))


def capture_indices(path, scene):
    indices = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            fields = line.split()
            if len(fields) != 3 or fields[0] != scene:
                continue
            _, original, renamed = fields
            frame = int(Path(renamed).stem)
            if frame in indices:
                raise ValueError(f"Duplicate OccTrack360 capture mapping for scan {frame}")
            indices[frame] = int(Path(original).stem)
    return indices


def catalog_path(drive, sensors=False):
    suffix = "-sensors" if sensors else ""
    return ROOT / f"config/occtrack360-drive{drive}{suffix}.json"


def drive_cache(home, drive):
    return home / f"datasets/occtrack360/drive-{drive:04}"


def acquire_sequence(home, drive, catalog):
    folder = drive_cache(home,drive)
    folder.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{catalog['dataset']}/resolve/{catalog['revision']}/"
    artifacts = {}
    for entry in [*catalog["metadata"], *catalog["frames"]]:
        member = entry["member"]
        url = member if member.startswith("https://") else base + quote(member, safe="/")
        artifacts[entry["file"]] = (url, None, entry["bytes"], entry["sha256"])
    with install_lock(folder / ".lock"):
        print(f"OccTrack360 files 0/{len(artifacts)}", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            for done, _ in enumerate(pool.map(lambda name: acquire(folder, name, artifacts=artifacts), artifacts), 1):
                if done % 4 == 0 or done == len(artifacts):
                    print(f"OccTrack360 files {done}/{len(artifacts)}", flush=True)
    return folder


def pack_frame(path, classes):
    with np.load(path, allow_pickle=False) as data:
        labels = data["semantics"]
        instances = data["instances"]
        if (labels.shape != GRID or instances.shape != GRID or labels.dtype.kind not in "iu" or
                instances.dtype.kind not in "iu" or (instances < 0).any() or instances.max() > 0xffffffff):
            raise ValueError(f"Invalid OccTrack360 volume {path.name}")
        x, y, z = np.nonzero(labels)
        indices = x, y, z
        semantic = labels[indices]
        tracks = instances[indices]
        if np.setdiff1d(semantic, list(classes)).size:
            raise ValueError(f"Unsupported OccTrack360 semantic ID in {path.name}")
        packed = np.empty(len(x), dtype=RECORD)
        packed["x"], packed["y"], packed["z"] = x, y, z
        packed["class_id"], packed["track_id"] = semantic, tracks
        packed["flags"] = 0
        for bit, field in enumerate(CAMERA_MASKS):
            mask = data[field]
            if mask.shape != GRID or mask.dtype.kind != "b":
                raise ValueError(f"Invalid camera mask {field} in {path.name}")
            packed["flags"] |= mask[indices].astype(np.uint8) << bit
    return packed


def verified_velodyne_pose(path, capture, camera_poses, camera_from_velodyne):
    with np.load(path, allow_pickle=False) as data:
        published = data["ego2global"]
    reference = camera_poses[capture]
    if published.shape != (4,4) or not np.allclose(published,reference,rtol=0.,atol=1e-5):
        raise ValueError(f"OccTrack360 and KITTI-360 poses disagree for capture {capture}")
    return reference @ camera_from_velodyne


def observed_world_center(voxels, pose):
    indices = np.c_[voxels["x"],voxels["y"],voxels["z"]]
    center = (.5*(indices.min(axis=0).astype(float)+indices.max(axis=0))+.5)*VOXEL_M+ORIGIN
    return (pose[:3,:3] @ center+pose[:3,3]).tolist()


def run(home, output, drive=6):
    catalog = json.loads(catalog_path(drive).read_bytes())
    cameras = json.loads(catalog_path(drive,sensors=True).read_bytes())["frames"]
    folder = acquire_sequence(home,drive,catalog)
    class_data = yaml.safe_load((folder / "classes.yaml").read_bytes())
    classes = {int(key): dict(name=name, rgb=class_data["color_map"][key][::-1])
               for key, name in class_data["labels"].items()}
    matched = capture_indices(folder / "kitti_360_match.txt",catalog["scene"])
    camera_from_velodyne = rectified_camera_from_velodyne(folder)
    camera_poses = {int(row[0]):row[1:].reshape(4,4) for row in np.loadtxt(folder / "cam0_to_world.txt")}
    timestamps = (folder / "timestamps.txt").read_text(encoding="utf-8").splitlines()
    captures = [matched[row["frame"]] for row in catalog["frames"]]
    stamps = [timestamp_stamp(timestamps[capture]) for capture in captures]
    if sorted(set(stamps)) != stamps:
        raise ValueError("The published OccTrack360 scan times must increase")
    output.parent.mkdir(parents=True, exist_ok=True)
    tracks, frames = {}, []
    with TemporaryDirectory(prefix=".occtrack360-", dir=output.parent) as temporary:
        stage = Path(temporary)
        for position, (row, stamp, capture) in enumerate(zip(catalog["frames"], stamps, captures, strict=True)):
            print(f"OccTrack360 frames {position+1}/{len(stamps)}", flush=True)
            input_path = folder / row["file"]
            packed = pack_frame(input_path, classes)
            pose = verified_velodyne_pose(input_path,capture,camera_poses,camera_from_velodyne)
            filename = f"{row['frame']:06}.voxels"
            packed.tofile(stage / filename)
            frames.append(dict(recorded_frame=row["frame"], capture_frame=capture, time_s=(stamp-stamps[0])/1e9,
                               voxels=len(packed), file=filename, source_sha256=row["sha256"],
                               camera_available=any(name in cameras.get(str(row["frame"]),{}) for name in CAMERA_STREAMS),
                               world_from_velodyne=pose.reshape(-1).tolist()))
            dynamic = packed[(packed["track_id"] > 0) & np.isin(packed["class_id"], sorted(TRACKED_CLASSES))]
            for track in np.unique(dynamic["track_id"]):
                observed = dynamic[dynamic["track_id"] == track]
                entry = tracks.setdefault(int(track), {"classes": Counter(), "observations": {}})
                entry["classes"].update(observed["class_id"].tolist())
                entry["observations"][position] = observed_world_center(observed,pose)
        index = [dict(id=track, class_id=entry["classes"].most_common(1)[0][0], frames=list(entry["observations"]),
                      world_positions_m=list(entry["observations"].values()))
                 for track, entry in tracks.items()]
        index.sort(key=lambda row: (-len(row["frames"]), row["id"]))
        report = dict(type="OccTrack360", schema_version=2, drive=drive, scene=catalog["scene"], revision=catalog["revision"],
                      origin_m=ORIGIN, voxel_m=VOXEL_M, shape=GRID, record_bytes=RECORD.itemsize,
                      clock="KITTI-360 Velodyne recording time", classes=classes, tracks=index, frames=frames)
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        stage.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drive",type=int,choices=DRIVES,default=6)
    args = parser.parse_args()
    try:
        print(run(args.home,args.output,args.drive))
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.exit(1, f"OccTrack360: {error}\n")
