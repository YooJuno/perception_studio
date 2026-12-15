"""Check observed background recovery behind moving returns on registered KTH scans."""

import argparse
from functools import lru_cache
from pathlib import Path
import re
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if __package__:
    from .dynamic_map_benchmark import DUFOMAP_REVISION, UFOMAP_REVISION, container, points, preview, scans
    from .object_clouds import write_pcd
    from .processing_queue import digest, read_json, write_json
else:
    from dynamic_map_benchmark import DUFOMAP_REVISION, UFOMAP_REVISION, container, points, preview, scans
    from object_clouds import write_pcd
    from processing_queue import digest, read_json, write_json


RANGE_M = 40.
ANGULAR_STEP_DEG = .25
GATE_MARGIN_M = .65
FREE_MARGIN_M = .45
MATCH_M = .25
GRID_M = .16
AZIMUTH_BINS = round(360 / ANGULAR_STEP_DEG)
ELEVATION_BINS = round(180 / ANGULAR_STEP_DEG)
METHODS = ("anchor", "history", "repeat", "dufomap")


class RayGrid:
    def __init__(self, points, viewpoint, dynamic=None):
        self.origin = viewpoint[:3]
        self.rotation = Rotation.from_quat(viewpoint[[4, 5, 6, 3]]).as_matrix()
        bins, depth = self.project(points)
        self.depth = np.full(AZIMUTH_BINS * ELEVATION_BINS, np.inf, dtype=np.float32)
        np.minimum.at(self.depth, bins, depth)
        self.moving = np.zeros(len(self.depth), dtype=bool)
        if dynamic is not None:
            moving_front = dynamic & (depth <= self.depth[bins] + .04)
            static_front = ~dynamic & (depth <= self.depth[bins] + .04)
            self.moving[bins[moving_front]] = True
            self.moving[bins[static_front]] = False

    def project(self, points):
        delta = (points - self.origin) @ self.rotation
        return self.angular(delta)

    @staticmethod
    def angular(delta):
        azimuth = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
        elevation = np.rad2deg(np.arctan2(delta[:, 2], np.hypot(delta[:, 0], delta[:, 1])))
        columns = np.floor((azimuth + 180.) / ANGULAR_STEP_DEG).astype(int) % AZIMUTH_BINS
        rows = np.clip(np.floor((elevation + 90.) / ANGULAR_STEP_DEG).astype(int), 0, ELEVATION_BINS - 1)
        return rows * AZIMUTH_BINS + columns, np.linalg.norm(delta, axis=1)

    def shadows(self, points):
        bins, depth = self.project(points)
        return (depth <= RANGE_M) & self.moving[bins] & (depth > self.depth[bins] + GATE_MARGIN_M)

    def free(self, points):
        bins, depth = self.project(points)
        endpoints = self.depth[bins]
        return np.isfinite(endpoints) & (endpoints > depth + FREE_MARGIN_M)


class Recording:
    def __init__(self, directory):
        self.paths = scans(directory)
        self.reference_path = directory / "gt_cloud.pcd"
        self.reference, fields = points(self.reference_path)
        if fields["FIELDS"] != ["x", "y", "z", "intensity"]:
            raise ValueError("Use the KTH point-aligned static and moving reference")
        self.parts = []
        first = 0
        for path in self.paths:
            data, fields = points(path)
            pose = np.asarray(fields.get("VIEWPOINT", []), dtype=float)
            if pose.shape != (7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > .002:
                raise ValueError(f"Invalid LiDAR position in {path.name}")
            last = first + len(data)
            ground_truth = self.reference[first:last]
            if len(ground_truth) != len(data) or not np.array_equal(ground_truth[:, :3], data[:, :3]):
                raise ValueError(f"KTH reference XYZ does not match {path.name}")
            if not np.all((ground_truth[:, 3] == 0) | (ground_truth[:, 3] == 1)) or not np.isfinite(data[:, :3]).all():
                raise ValueError(f"Non-finite coordinates or invalid KTH motion label in {path.name}")
            self.parts.append((data[:, :3], pose, ground_truth[:, 3]))
            first = last
        if first != len(self.reference):
            raise ValueError("KTH reference scan count differs")

    @lru_cache(maxsize=8)
    def identity(self, index):
        return {"scan": self.paths[index].stem, "sha256": digest(self.paths[index])}


def distinct_voxels(chunks):
    """Return measured representatives and the number of source scans in each voxel."""
    keys, representatives = [], []
    for chunk in chunks:
        xyz = np.floor(chunk / GRID_M).astype(np.int32)
        voxels, first = np.unique(xyz, axis=0, return_index=True)
        keys.append(voxels)
        representatives.append(chunk[first])
    _, first, support = np.unique(np.concatenate(keys), axis=0, return_index=True, return_counts=True)
    return np.concatenate(representatives)[first], support


def near(query, reference):
    if not len(reference):
        return np.zeros(len(query), dtype=bool)
    return np.isfinite(cKDTree(reference).query(query, k=1, distance_upper_bound=MATCH_M, workers=2)[0])


def evaluate(restored, reference, otherwise_seen, holdout):
    confirmed = near(restored, reference)
    free_count = sum((grid.free(restored).astype(np.uint8) for grid in holdout), np.zeros(len(restored), dtype=np.uint8))
    rejected = ~confirmed & (free_count >= 2)
    target = ~otherwise_seen
    recovered = near(reference[target], restored)
    layers = {"confirmed": restored[confirmed], "contradicted": restored[rejected],
              "unverified": restored[~confirmed & ~rejected], "missed": reference[target][~recovered]}
    return {"candidates": len(restored), "confirmed": len(layers["confirmed"]), "contradicted": len(layers["contradicted"]),
            "unverified": len(layers["unverified"]), "recovered": int(recovered.sum())}, layers


def cleaned(history, identity, folder):
    (folder / "pcd").mkdir(parents=True)
    for path in history:
        shutil.copy2(path, folder / "pcd" / path.name)
    container(["sh", "-ec", 'sed "s/^num_threads = 0/num_threads = 8/" /opt/dufomap.toml > /work/dufomap.toml; '
               "exec /usr/local/bin/dufomap_run /work /work/dufomap.toml"], folder, identity)
    return points(folder / "dufomap_output.pcd")[0][:, :3].copy()


def reconstruct(recording, index, previous, holdout, filtered, output):
    anchor, viewpoint, labels = recording.parts[index]
    shadow = RayGrid(anchor, viewpoint, labels == 1)
    chunks = [raw[shadow.shadows(raw)] for raw, _, _ in (recording.parts[i] for i in previous)]
    raw_map, support = distinct_voxels(chunks)
    clean_map, _ = distinct_voxels([filtered[shadow.shadows(filtered)]])

    anchor_static = anchor[(labels == 0) & (np.linalg.norm(anchor - viewpoint[:3], axis=1) <= RANGE_M)]
    target_scans, test_rays = [], []
    for other in holdout:
        raw, pose, truth = recording.parts[other]
        static = raw[truth == 0]
        target_scans.append(static[shadow.shadows(static)])
        test_rays.append(RayGrid(raw, pose))
    reference, _ = distinct_voxels(target_scans)
    foreground = anchor[(labels == 1) & (np.linalg.norm(anchor - viewpoint[:3], axis=1) <= RANGE_M)]
    maps = dict(zip(METHODS, (np.empty((0, 3)), raw_map, raw_map[support >= 2], clean_map), strict=True))
    return write_case(output, recording.identity(index), [recording.identity(i) for i in previous],
                      [recording.identity(i) for i in holdout], viewpoint[:3], anchor_static,
                      foreground, maps, reference, test_rays)


def write_case(output, anchor, history, holdout, origin, anchor_static, foreground, maps, reference, test_rays):
    seen = near(reference, anchor_static)
    target = reference[~seen]
    if not len(target):
        return None

    folder = output / anchor["scan"]
    folder.mkdir()
    result = {"anchor": anchor, "history": history, "holdout": holdout, "target_voxels": len(target),
              "shadow_reference_voxels": len(reference), "methods": {}}
    for method, restored in maps.items():
        additions = restored[~near(restored, anchor_static)]
        # Preserve every candidate, including those with no later evidence.
        path = folder / f"{method}-additions.pcd"
        if len(additions):
            write_pcd(path, np.column_stack((additions, np.zeros(len(additions)))))
        metrics, layers = evaluate(additions, reference, seen, test_rays)
        result["methods"][method] = {**metrics, "additions": path.name if len(additions) else None,
            "layers": {key: preview(folder / f"{method}-{key}.pcd", cloud) if len(cloud) else None
                       for key, cloud in layers.items()}}
    result["layers"] = {"target": preview(folder / "target.pcd", target),
                        "foreground": preview(folder / "foreground.pcd", foreground) if len(foreground) else None,
                        "anchor": preview(folder / "anchor.pcd", anchor_static)}
    result["sensor_origin_m"] = origin.tolist()
    return result


def run(source, output, runtime):
    installed = read_json(runtime)
    image = installed.get("image", "")
    if (installed.get("dufomap_revision") != DUFOMAP_REVISION or installed.get("ufomap_revision") != UFOMAP_REVISION
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", image)):
        raise ValueError("Prepare the isolated DUFOMap runtime before checking recovery")
    recording = Recording(source)
    if output.exists():
        raise FileExistsError("Choose a new background report folder")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".background-", dir=output.parent) as staging:
        staged = Path(staging) / "report"
        staged.mkdir()
        results, excluded = [], []
        for i in range(12, len(recording.paths) - 10, 15):
            previous = range(i - 10, i)
            holdout = [i + offset for offset in (2, 4, 6, 8, 10)]
            key = recording.paths[i].stem
            print(f"Checking {key} from ten earlier scans against five later scans", flush=True)
            with TemporaryDirectory(prefix=".dufomap-", dir=staging) as workspace:
                history = [recording.paths[j] for j in previous]
                filtered = cleaned(history, image, Path(workspace))
                result = reconstruct(recording, i, previous, holdout, filtered, staged)
            if result is None:
                excluded.append(key)
            else:
                results.append(result)
        if not results:
            raise ValueError("No sampled scan contained a moving occluder with independently observed static background")
        target = sum(row["target_voxels"] for row in results)
        totals = {method: {metric: sum(item["methods"][method][metric] for item in results)
                           for metric in ("candidates", "confirmed", "contradicted", "unverified", "recovered")}
                  for method in METHODS}
        write_json(staged / "background.json", {"schema_version": 1, "type": "KthBackgroundRecovery",
                   "dataset": source.name, "dufomap_revision": DUFOMAP_REVISION, "container_image": image,
                   "reference_sha256": digest(recording.reference_path), "target_voxels": target,
                   "angular_resolution_deg": ANGULAR_STEP_DEG, "matching_distance_m": MATCH_M, "voxel_m": GRID_M,
                   "exclusive_shadow_margin_m": GATE_MARGIN_M, "free_margin_m": FREE_MARGIN_M, "range_m": RANGE_M,
                   "excluded_no_target": excluded, "totals": totals, "cases": results})
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()

    def cancel(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        run(args.sequence.resolve(), args.output.resolve(), args.runtime.resolve())
    except KeyboardInterrupt:
        parser.exit(130, "Background recovery stopped.\n")
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Background recovery: {error}\n")
