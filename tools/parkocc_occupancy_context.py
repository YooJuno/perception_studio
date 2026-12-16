"""Align adjacent ParkOcc LiDAR sweeps into the labelled scan's coordinate frame."""

from hashlib import sha256
import json

import numpy as np

if __package__:
    from .nuscenes_download import install_lock
    from .parking_parkocc import ROOT, acquire_members, lidar_points
    from .parkocc_registered_map import recorded_poses
else:
    from nuscenes_download import install_lock
    from parking_parkocc import ROOT, acquire_members, lidar_points
    from parkocc_registered_map import recorded_poses


def adjacent_scans(home, manifest, reference, reference_ns, pose_hash, outside_vehicle):
    catalog = json.loads((ROOT / "config/parkocc-coverage-neighbors25.json").read_bytes())
    indices = [frame for frame in range(reference-2, reference+3) if frame in catalog["frame_indices"]]
    files = [f"lidar-{index:04d}.bin" for index in indices]
    pose_bytes = (manifest.parent / "poses.yaml").read_bytes()
    if sha256(pose_bytes).hexdigest() != pose_hash:
        raise ValueError("The reference poses do not match the recorded ParkOcc sample")
    stamps, transforms = zip(*recorded_poses(pose_bytes, [reference, *indices]), strict=True)
    ordered = [stamp for _, stamp in sorted(zip([reference, *indices], stamps, strict=True))]
    if (reference_ns != stamps[0] or len(set(stamps)) != len(stamps) or
            ordered != sorted(ordered) or any(abs(stamp-reference_ns) > 750_000_000 for stamp in stamps[1:])):
        raise ValueError("Adjacent ParkOcc sweeps must share the reference clock and be within 0.75 s")

    folder = home / "avm-alignment/examples/parkocc-25/neighbor-scans"
    folder.mkdir(parents=True, exist_ok=True)
    with install_lock(folder / ".lock"):
        acquire_members(folder, catalog | {"files": [item for item in catalog["files"] if item["file"] in files]})
    context = []
    inverse = np.linalg.inv(transforms[0])
    for index, stamp, pose, filename in zip(indices, stamps[1:], transforms[1:], files, strict=True):
        from_scan = inverse @ pose
        xyz = lidar_points(folder / filename)
        endpoints = xyz[outside_vehicle(xyz)] @ from_scan[:3, :3].T + from_scan[:3, 3]
        context.append((dict(frame=index, timestamp_ns=stamp), from_scan[:3, 3], endpoints))
    return context
