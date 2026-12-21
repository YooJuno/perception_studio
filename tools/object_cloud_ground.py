"""Run Studio's original LineFit adapter on prepared nuScenes scans."""

import csv
from types import SimpleNamespace

import numpy as np

if __package__:
    from .perception_data import nusc, rigid_transform
else:
    from perception_data import nusc, rigid_transform

from benchmark_perception import run_backend


METHOD = "linefit"
VEHICLE_FLOOR_BAND_M = .15


def classify_ground(frames, runner, workspace, *, method=METHOD):
    runner = runner.resolve(strict=True)
    manifest = workspace / "object-ground-scans.tsv"
    with manifest.open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(nusc.MANIFEST_COLUMNS)
        for frame in sorted(frames.values(), key=lambda row: (row["scene"], row["timestamp_ns"])):
            if (frame["dataset"] != "nuscenes" or frame["timestamp_domain"] != "nuscenes_unix" or
                    "detector_from_lidar" not in frame):
                raise ValueError("Ground removal for objects needs calibrated nuScenes LiDAR frames")
            token = frame["frame"]
            if not nusc.FRAME_TOKEN.fullmatch(token) or type(frame["timestamp_ns"]) is not int:
                raise ValueError("Ground removal needs original nuScenes LiDAR keyframe identities")
            calibration = rigid_transform(frame["detector_from_lidar"])
            # The native benchmark rotates at the sensor origin and adds mount height to Z.
            writer.writerow((frame["scene"], token, frame["timestamp_ns"], 1, frame["lidar"],
                             *calibration[:3, :3].flat, *calibration[:3, 3]))
    directory = workspace / "object-ground"
    run_backend(SimpleNamespace(runner=runner, studio_runner=True, python_root=None, track=()),
                "ground", method, directory, manifest)
    return directory / "masks"


def read_ground_mask(directory, token, point_count):
    # The native benchmark stores one byte per raw LiDAR return, including unscored duplicates.
    if not nusc.FRAME_TOKEN.fullmatch(token):
        raise ValueError("Invalid LiDAR keyframe identity for ground removal")
    file = directory / f"{token}.bin"
    with file.open("rb") as stream:
        data = stream.read(point_count + 1)
    mask = np.frombuffer(data, dtype=np.uint8)
    if len(mask) != point_count or np.any(mask > 2):
        raise ValueError(f"Invalid ground mask for LiDAR keyframe {token}")
    return file, mask


def remove_ground_from_crop(local, indices, ground_mask, box_height):
    remove = (ground_mask[indices] == 1) & (local[:, 2] + .5 * box_height <= VEHICLE_FLOOR_BAND_M)
    count = int(np.count_nonzero(remove))
    if count == 0 or count == len(indices):
        return local, indices, 0
    return local[~remove], indices[~remove], count
