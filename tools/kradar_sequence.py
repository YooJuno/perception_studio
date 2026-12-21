"""Read K-Radar v1 sensor pairs, original labels and matching AVELab odometry."""
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

if __package__:
    from .kradar_recording import keyframe
else:
    from kradar_recording import keyframe


@dataclass
class Keyframe:
    lidar: str
    camera: str
    timestamp_ns: int
    camera_ns: int
    world_from_lidar: np.ndarray
    labels: list
    radar_to_lidar_m: tuple[float, float, float] | None = None


def sensor_times(archive, prefix, channel, suffix):
    result = {}
    for line in lines(archive, prefix + f"time_info/{channel}.txt"):
        match = re.fullmatch(rf"{channel}_(\d+)\.{suffix},\s*(\d+\.\d{{1,9}})", line.strip())
        if not match or match[1] in result:
            raise ValueError(f"Invalid or duplicate {channel} timestamp")
        result[match[1]] = int(Decimal(match[2]) * 1_000_000_000)
    return result


def lines(archive, name):
    info = archive.getinfo(name)
    if info.file_size > 2_000_000:
        raise ValueError(f"Oversized K-Radar metadata file: {name}")
    return archive.read(info).decode("utf8").splitlines()


def label(row):
    fields = [field.strip() for field in row.split(",")]
    if len(fields) != 11 or fields[0] != "*":
        raise ValueError("Expected original K-Radar v1 labels with previous-frame indices")
    current, previous = map(int, fields[1:3])
    values = np.array(fields[4:], dtype=float)
    if current < 0 or previous < -1 or not np.isfinite(values).all() or min(values[4:]) <= 0:
        raise ValueError("Invalid K-Radar annotation")
    return current, previous, fields[3], values


def radar_to_lidar(archive, root, names):
    path = root + "info_calib/calib_radar_lidar.txt"
    if path not in names:
        return None
    rows = lines(archive, path)
    if len(rows) != 2 or [part.strip() for part in rows[0].split(",")] != ["frame difference", "x", "y"]:
        raise ValueError("Invalid K-Radar radar/LiDAR calibration header")
    difference, x, y = (part.strip() for part in rows[1].split(","))
    int(difference)  # Acquisition times are checked against the sensor files.
    x, y = float(x), float(y)
    if not np.isfinite([x, y]).all():
        raise ValueError("Invalid K-Radar radar/LiDAR translation")
    # The v1 loader adds this translation to LiDAR points for the radar frame.
    return -x, -y, -.7


def load_sequence(metadata: Path, odometry: Path):
    # Pose rows follow info_label order, not the OS2 file number.
    poses = np.loadtxt(odometry, ndmin=2)
    with ZipFile(metadata) as archive:
        names = archive.namelist()
        labels = sorted(p for p in names if re.fullmatch(r"(?:[^/]+/)*info_label/\d+_\d+\.txt", p))
        if not labels or len(set(names)) != len(names) or poses.shape != (len(labels), 12):
            raise ValueError("Need exactly one pose per unique K-Radar annotation file")
        root = labels[0].rsplit("info_label/", 1)[0]
        if any(not p.startswith(root + "info_label/") for p in labels):
            raise ValueError("Use one K-Radar sequence at a time")
        lidar_times = sensor_times(archive, root, "os2-64", "pcd")
        camera_times = sensor_times(archive, root, "cam-front", "png")
        offset = radar_to_lidar(archive, root, names)
        frames = []
        for name, pose in zip(labels, poses, strict=True):
            header, *rows = lines(archive, name)
            lidar, camera, ns = keyframe(header)
            if (lidar_times.get(lidar) != ns or camera not in camera_times or
                    not name.endswith("_" + lidar + ".txt") or (frames and ns <= frames[-1].timestamp_ns)):
                raise ValueError(f"Sensor pair or timestamp mismatch in {name}")
            world = np.eye(4)
            world[:3] = pose.reshape(3, 4)
            r = world[:3, :3]
            if (not np.isfinite(world).all() or np.linalg.det(r) <= 0 or
                    not np.allclose(r.T @ r, np.eye(3), atol=1.e-4)):
                raise ValueError(f"Invalid odometry at {name}")
            objects = [label(row) for row in rows if row.strip()]
            if len({obj[0] for obj in objects}) != len(objects):
                raise ValueError(f"Duplicate local ID in {name}")
            if offset is not None:
                for _, _, _, values in objects:
                    values[:3] += offset
            frames.append(Keyframe(lidar, camera, ns, camera_times[camera], world, objects, offset))
    return frames
