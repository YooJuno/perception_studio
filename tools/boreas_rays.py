"""Motion-compensated visibility queries for prepared Boreas scans."""

import json
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

if __package__:
    from . import background_recovery as b
    from .boreas_multisession import CLOCK, WINDOWS, WORLD_FRAME
else:
    import background_recovery as b
    from boreas_multisession import CLOCK, WINDOWS, WORLD_FRAME


def laser_poses(data, count, stamps, poses):
    if len(data) != 24 + 4 * count or not count:
        raise ValueError("Laser times do not match the point count")
    magic, start, stamp = struct.unpack_from("<8sqq", data)
    if magic != b"SCANTIME" or stamp != stamps[1]:
        raise ValueError("Incorrect Boreas laser time header")
    offsets, ids = np.unique(np.frombuffer(data, "<u4", offset=24), return_inverse=True)
    times = offsets.astype(np.int64) + (start - stamp)
    knots = stamps - stamp
    if (
        not knots[0] < times[0] < 0 < times[-1] < knots[-1]
        or max(np.diff(knots)) > 200_000_000
        or offsets[0] != 0
    ):
        raise ValueError("Laser timestamps require adjacent poses on both sides")
    rotations = Slerp(knots, Rotation.from_matrix(poses[:, :3, :3]))(times).as_matrix()
    positions = np.column_stack([np.interp(times, knots, poses[:, axis, 3]) for axis in range(3)])
    return ids.reshape(-1), rotations, positions


class TimedGrid:
    """Store first returns in firing coordinates, along with each ray's platform pose."""

    def __init__(self, xyz, center, ids, rotations, positions):
        self.center = center
        self.rotations = rotations
        self.positions = positions
        self.world = np.einsum("nij,nj->ni", rotations[ids], xyz) + positions[ids]
        bins, depth = b.RayGrid.angular(xyz)
        self.depth = np.full(b.AZIMUTH_BINS * b.ELEVATION_BINS, np.inf, dtype=np.float32)
        np.minimum.at(self.depth, bins, depth)
        self.front = np.full(len(self.depth), -1, dtype=np.int32)
        first = depth == self.depth[bins]
        self.front[bins[first]] = np.flatnonzero(first)
        self.ids = ids.astype(np.int32)
        # Seed a projection by azimuth, then use the firing time of the actual return.
        cols = bins % b.AZIMUTH_BINS
        occupied, index = np.unique(cols, return_index=True)
        self.seed = np.rint(
            np.interp(np.arange(b.AZIMUTH_BINS), occupied, ids[index], period=b.AZIMUTH_BINS)
        ).astype(int)

    def project(self, points):
        local = (points - self.center[:3, 3]) @ self.center[:3, :3]
        az = np.rad2deg(np.arctan2(local[:, 1], local[:, 0]))
        ids = self.seed[np.floor((az + 180) / b.ANGULAR_STEP_DEG).astype(int) % b.AZIMUTH_BINS]
        bins, depth = self.at_time(points, ids)
        observed = self.front[bins]
        selected = np.flatnonzero(observed >= 0)
        # Only count rays that still occupy the same angular cell at the measurement instant.
        refined, depth[selected] = self.at_time(points[selected], self.ids[observed[selected]])
        depth[selected[refined != bins[selected]]] = np.inf
        return bins, depth

    def at_time(self, points, ids):
        return b.RayGrid.angular(np.einsum("nji,nj->ni", self.rotations[ids], points - self.positions[ids]))

    def hidden(self, points):
        bins, depth = self.project(points)
        front = self.depth[bins]
        mask = (front >= 2.5) & (depth <= b.RANGE_M) & (depth > front + b.GATE_MARGIN_M)
        return points[mask], self.front[bins[mask]]

    def free(self, points):
        bins, depth = self.project(points)
        front = self.depth[bins]
        return np.isfinite(front) & (front > depth + b.FREE_MARGIN_M)


class Route:
    def __init__(self, directory, key):
        self.root = Path(directory) / key
        self.scene, start, end = WINDOWS[key]
        manifest = self.root / "frames.jsonl"
        self.digest = b.digest(manifest)
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        self.stamps = np.array([r["timestamp_ns"] for r in rows], dtype=np.int64)
        self.poses = np.array([r["world_from_lidar"] for r in rows], dtype=float)
        if (
            len(rows) < 13
            or self.stamps[0] != start * 1000
            or self.stamps[-1] != end * 1000
            or np.any(np.diff(self.stamps) <= 0)
            or self.poses.shape != (len(rows), 4, 4)
            or not np.isfinite(self.poses).all()
            or not np.allclose(self.poses[:, 3], [0, 0, 0, 1])
        ):
            raise ValueError("Expected the full, ordered Boreas route and ENU poses")
        rotations = self.poses[:, :3, :3]
        if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3)) or not np.allclose(
            np.linalg.det(rotations), 1
        ):
            raise ValueError("Invalid Boreas rotation")
        self.paths = []
        for r, stamp in zip(rows, self.stamps):
            token = str(stamp // 1000)
            if (
                r["scene"] != self.scene
                or r["reference_world_frame"] != WORLD_FRAME
                or r["timestamp_domain"] != CLOCK
                or r["frame"] != token
                or stamp % 1000
                or r["lidar"] != f"scans/{token}.npy"
                or r["ego_timestamp_ns"] != stamp
                or r["ego_timestamp_domain"] != CLOCK
            ):
                raise ValueError("Mismatched Boreas session, clock or frame")
            self.paths.append(self.root / r["lidar"])
        self.origins = self.poses[:, :3, 3]
        self.distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.origins, axis=0), axis=1))]

    def scan(self, index):
        if not 0 < index < len(self.paths) - 1:
            raise ValueError("A scan needs neighboring poses for deskew")
        path = self.paths[index]
        cloud = np.load(path, allow_pickle=False)
        if cloud.ndim != 2 or cloud.shape[1] != 4 or not np.isfinite(cloud).all():
            raise ValueError("Invalid Boreas scan")
        times = path.with_suffix(".times")
        bounds = slice(index - 1, index + 2)
        timing = laser_poses(times.read_bytes(), len(cloud), self.stamps[bounds], self.poses[bounds])
        grid = TimedGrid(cloud[:, :3].astype(np.float32), self.poses[index], *timing)
        grid.identity = dict(
            scan=path.stem, scene=self.scene, sha256=b.digest(path), times_sha256=b.digest(times)
        )
        return grid
