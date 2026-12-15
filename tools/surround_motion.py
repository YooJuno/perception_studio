"""Offline comparison of rear-axle bicycle and four-wheel kinematic odometry."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np

if __package__:
    from .processing_queue import digest as checksum_file
    from .nuscenes_download import download, install_lock
    from .perception_data import nusc_frames
else:
    from processing_queue import digest as checksum_file
    from nuscenes_download import download, install_lock
    from perception_data import nusc_frames

SOURCE = "https://huggingface.co/datasets/mitanshu17/Nuscenes/resolve/bc7230b501e153e68a8babc88ee078c2900a38cc/can_bus.zip"
DIGEST = "e22b6a9d56449959a585fb37152665b07d6e38d7850b2a5d90540478cc46450b"


def archive(root):
    path = root / "can_bus.zip"
    if not path.exists():
        path = root / "can_bus.partial"
        download(path, SOURCE, label="nuScenes CAN bus", max_bytes=780966162)
    if checksum_file(path) != DIGEST:
        if path.suffix == ".partial":
            path.unlink()
        raise ValueError("CAN bus archive checksum mismatch")
    if path.suffix == ".partial":
        path = path.replace(root / "can_bus.zip")
    return ZipFile(path)


def twists(speeds, steering, wheelbase, track):
    """FL, FR, RL, RR in m/s. Positive road wheel angle turns left."""
    curvature = np.tan(steering) / wheelbase
    rear = speeds[:, 2:].mean(axis=1)
    bicycle = np.column_stack((rear, rear * curvature))
    x = np.array([wheelbase, wheelbase, 0.0, 0.0])
    y = np.array([1.0, -1.0, 1.0, -1.0]) * track / 2
    angle = np.arctan2(curvature[:, None] * x, 1.0 - curvature[:, None] * y)
    # Least squares rolling-speed constraints at all four distinct wheel centers.
    design = np.stack((np.cos(angle), x * np.sin(angle) - y * np.cos(angle)), axis=-1)
    # Front wheel lateral no-slip constraints prevent a small left/right RPM bias
    # from being interpreted as a sustained turn on a straight road.
    lateral = np.stack((-np.sin(angle), x * np.cos(angle) + y * np.sin(angle)), axis=-1)
    system = np.concatenate((design, lateral[:, :2]), axis=1)
    target = np.column_stack((speeds, np.zeros((len(speeds), 2))))
    four = (np.linalg.pinv(system) @ target[..., None])[..., 0]
    return bicycle, four


def integrate(dt, twist):
    delta = twist[:, 1] * dt
    yaw = np.cumsum(delta)
    mid = yaw - delta / 2
    arc = twist[:, 0] * dt * np.sinc(delta / (2 * np.pi))
    return np.vstack(
        (np.zeros(3), np.column_stack((np.cumsum(arc * np.cos(mid)), np.cumsum(arc * np.sin(mid)), yaw)))
    )


def read_samples(source, name):
    gears = json.loads(source.read(f"can_bus/{name}_vehicle_monitor.json"))
    if not gears or any(g["gear_position"] != 7 for g in gears):
        raise ValueError("Only verified drive-gear samples supported")
    return json.loads(source.read(f"can_bus/{name}_zoe_veh_info.json"))


def measurements(samples):
    # Wheel speeds and steering feedback corrected for the steering offset share one CAN timestamp.
    t = np.array([r["utime"] for r in samples], dtype=np.int64)
    rpm = np.array([[r[w + "_wheel_speed"] for w in ("FL", "FR", "RL", "RR")] for r in samples])
    steering = np.radians([r["steer_corrected"] for r in samples])
    if len(t) < 2 or not np.isfinite(rpm).all() or not np.isfinite(steering).all() or np.any(np.diff(t) < 0):
        raise ValueError("Invalid CAN measurements")
    t, unique = np.unique(t, return_index=True)
    if len(t) < 2:
        raise ValueError("No distinct CAN timestamps")
    return t, rpm[unique], steering[unique]


def estimate(measures, stamps, params):
    t, rpm, steering = measures
    if len(stamps) < 2 or stamps[0] < t[0] or stamps[-1] > t[-1]:
        raise ValueError("Requested time outside CAN coverage")
    times = np.union1d(t[(t >= stamps[0]) & (t <= stamps[-1])], stamps)
    if np.any(np.diff(stamps) <= 0):
        raise ValueError("Non-increasing pose times")
    overlaps = (t[1:] > stamps[0]) & (t[:-1] < stamps[-1])
    if np.any(np.diff(t)[overlaps] > 200000):
        raise ValueError("CAN gap exceeds 200 ms")
    mid = times[:-1] + np.diff(times) * 0.5
    speed = np.stack([np.interp(mid, t, w) for w in rpm.T], axis=1) * params["radius"] * np.pi / 30
    angle = np.interp(mid, t, steering) / params["ratio"]
    return {
        key: integrate(np.diff(times) * 1e-6, model)[np.searchsorted(times, stamps)]
        for key, model in zip(("bicycle", "four"), twists(speed, angle, params["wheelbase"], params["track"]))
    }


def compare(rows, samples, params):
    measures = measurements(samples)
    t = measures[0]
    times = np.array([f["timestamp_ns"] // 1000 for f in rows])
    use = (times >= t[0]) & (times <= t[-1])
    if use.sum() < 2:
        raise ValueError("No overlapping pose and wheel data")
    stamps = times[use]
    estimates = estimate(measures, stamps, params)
    poses = np.array([r["world_from_ego"] for r in rows])[use]
    local = np.linalg.inv(poses[0]) @ poses
    gt = np.column_stack((local[:, :2, 3], np.unwrap(np.arctan2(local[:, 1, 0], local[:, 0, 0]))))
    scene = dict(
        scene=rows[0]["scene"],
        reference=gt.tolist(),
        samples=len(stamps),
        duration=float(stamps[-1] - stamps[0]) * 1e-6,
        distance=float(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1).sum()),
    )
    for key, pose in estimates.items():
        errors = np.linalg.norm(gt[:, :2] - pose[:, :2], axis=1)
        scene[key] = dict(
            poses=pose.tolist(),
            rmse=float(np.sqrt(np.mean(errors**2))),
            end=float(errors[-1]),
            yaw_deg=float(np.degrees(np.abs(np.angle(np.exp(1j * (pose[-1, 2] - gt[-1, 2])))))),
        )
    return scene


def validate_parameters(params):
    if not all(
        lo <= params[key] <= hi
        for key, lo, hi in [
            ("wheelbase", 1.0, 5.0),
            ("track", 0.8, 3.0),
            ("radius", 0.15, 0.6),
            ("ratio", 8.0, 32.0),
        ]
    ):
        raise ValueError("Invalid vehicle dimensions or steering ratio")


def run(home, output, params):
    validate_parameters(params)
    root = home / "vehicle-motion"
    root.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for f in nusc_frames(home / "datasets/nuscenes-mini/raw", "v1.0-mini", None, None):
        groups[f["scene"]].append(f)
    scenes, skipped = [], []
    with install_lock(root / ".lock"), archive(root) as source:
        for name, frames in groups.items():
            try:
                samples = read_samples(source, name)
                scenes.append(compare(frames, samples, params))
            except (KeyError, ValueError) as err:
                skipped.append(dict(scene=name, reason=str(err)))
    if not scenes:
        raise ValueError("No usable CAN scenes")
    report = dict(
        type="VehicleMotion",
        schema_version=1,
        archive_sha256=DIGEST,
        parameters=params,
        frames=scenes,
        skipped=skipped,
    )
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        (stage / "report.json").write_text(json.dumps(report, allow_nan=False))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geometry", type=float, nargs=4, default=[2.59, 1.51, 0.30, 15.0])
    args = parser.parse_args()
    run(args.home, args.output, dict(zip(("wheelbase", "track", "radius", "ratio"), args.geometry)))
