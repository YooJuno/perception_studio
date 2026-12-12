"""Run the pinned authors' MapClosures pipeline on one prepared LiDAR scene."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import signal
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np

if __package__:
    from .kiss_matcher_alignment import MAX_SCAN_BYTES, SCAN_FIELDS, manifest_path, write_report
    from .object_clouds import write_pcd
    from .perception_data import kitti_pose_tracks, rigid_transform, world_lidar_at_scan
else:
    from kiss_matcher_alignment import MAX_SCAN_BYTES, SCAN_FIELDS, manifest_path, write_report
    from object_clouds import write_pcd
    from perception_data import kitti_pose_tracks, rigid_transform, world_lidar_at_scan


WHEEL_PLATFORM = "cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
MAP_CLOSURES = {
    "name": "MapClosures", "version": "2.2.0", "revision": "95920fa549326a9a04a5b1efc4441e5071a5b835",
    "repository": "https://github.com/PRBonn/MapClosures", "license": "MIT",
    "wheel_file": f"map_closures-2.2.0-{WHEEL_PLATFORM}",
    "wheel_sha256": "2bc4a6dd3ab2474c9df186217759a746249f02cfac51791f137638ff547d6b37",
}
KISS_ICP = {
    "name": "KISS-ICP", "version": "1.3.0", "revision": "b16835283aee62f7d5e2bdf6c1c3bb2930de74ff",
    "repository": "https://github.com/PRBonn/kiss-icp", "license": "MIT",
    "wheel_file": f"kiss_icp-1.3.0-{WHEEL_PLATFORM}",
    "wheel_sha256": "762d319c26870af2ba190edf61e22390244305b27ba958fdb3b84a73a9916a5b",
}
SCAN_LAYOUTS = {**SCAN_FIELDS, "kitti-odometry": 4}


@contextmanager
def original_runtime(wheel, odometry_wheel):
    if sys.implementation.cache_tag != "cpython-312" or sys.platform != "linux" or platform.machine() != "x86_64":
        raise ValueError("The pinned wheels need CPython 3.12 on Linux x86-64")
    packages = (("map_closures", wheel, MAP_CLOSURES), ("kiss_icp", odometry_wheel, KISS_ICP))
    if any(name in sys.modules for name, _, _ in packages):
        raise ValueError("Load the pinned wheels in a fresh process")
    with TemporaryDirectory(prefix="studio-mapclosures-") as directory:
        for _, path, release in packages:
            with path.open("rb") as stream:
                data = stream.read(64 * 1024 * 1024 + 1)
            if sha256(data).hexdigest() != release["wheel_sha256"]:
                raise ValueError(f"Choose the verified release wheel {release['wheel_file']}")
            with ZipFile(BytesIO(data)) as archive:
                archive.extractall(directory)
        sys.path.insert(0, directory)
        # KISS-ICP settings accept environment overrides. The research run uses its release defaults.
        overrides = {key: value for key, value in os.environ.items() if key.lower().startswith("kiss_icp_")}
        try:
            for key in overrides:
                del os.environ[key]
            for name, _, release in packages:
                package = import_module(name)
                extension = import_module(f"{name}.pybind.{name}_pybind")
                if (package.__version__ != release["version"] or not Path(package.__file__).is_relative_to(directory)
                        or not Path(extension.__file__).is_relative_to(directory)):
                    raise ValueError(f"{release['name']} did not load the verified wheel")
            pipeline = import_module("map_closures.pipeline")
            binding = import_module("kiss_icp.pybind.kiss_icp_pybind")

            def correct_kitti_scan(points):
                return np.asarray(binding._correct_kitti_scan(binding._Vector3dVector(points)))

            yield pipeline.MapClosurePipeline, pipeline.StubEvaluation, correct_kitti_scan
        finally:
            os.environ.update(overrides)
            sys.path.remove(directory)


def scene_inputs(manifest, scene):
    contents = manifest.read_bytes()
    references = []
    scans = []
    for ordinal, line in enumerate((line for line in contents.splitlines() if line.strip()), 1):
        frame = json.loads(line)
        if frame["scene"] != scene:
            continue
        timestamp, clock = frame["timestamp_ns"], frame["timestamp_domain"]
        if (type(timestamp) is not int or timestamp < 0 or not isinstance(clock, str) or not clock
                or (scans and (timestamp <= scans[-1]["timestamp_ns"] or clock != scans[-1]["timestamp_domain"]))):
            raise ValueError("The scene needs strictly ordered integer scan timestamps in one clock domain")
        filename = (manifest.parent / (frame.get("lidar") or frame["cloud"])).resolve(strict=True)
        fields = SCAN_LAYOUTS.get(frame.get("dataset"))
        if filename.suffix.lower() != ".bin" or fields is None:
            raise ValueError("Choose prepared nuScenes XYZI+ring, KITTI XYZI or Boreas Objects XYZI scans")
        scans.append({"recording": str(manifest), "scene": scene, "frame_id": frame["frame"], "session_frame": ordinal,
                      "timestamp_ns": timestamp, "timestamp_domain": clock, "dataset": frame["dataset"],
                      "scan": str(filename), "scan_fields": fields})
        references.append(frame)
    if len(scans) < 2:
        raise ValueError("Choose a prepared scene with at least two scans")
    for key in ("frame_id", "scan"):
        if len({scan[key] for scan in scans}) != len(scans):
            raise ValueError(f"The scene has repeated {key} values")
    if len({scan["dataset"] for scan in scans}) != 1:
        raise ValueError("The scene must use one dataset scan format")
    return scans, references, sha256(contents).hexdigest()


class ScanSequence:
    """Provide the authors' XYZ convention and empty per-point timestamps."""

    sequence_id = "recording"

    def __init__(self, scans, correct_kitti_scan=None):
        self.scans = scans
        self.correct_kitti_scan = correct_kitti_scan

    def __len__(self):
        return len(self.scans)

    def __getitem__(self, index):
        scan = self.scans[index]
        with Path(scan["scan"]).open("rb") as stream:
            data = stream.read(MAX_SCAN_BYTES + 1)
        row_bytes = scan["scan_fields"] * 4
        if len(data) < 5 * row_bytes or len(data) > MAX_SCAN_BYTES or len(data) % row_bytes:
            raise ValueError(f"Invalid or oversized LiDAR scan: {scan['scan']}")
        points = np.ascontiguousarray(np.frombuffer(data, dtype="<f4").reshape(-1, scan["scan_fields"])[:, :3],
                                     dtype=np.float64)
        if not np.isfinite(points).all():
            raise ValueError(f"LiDAR scan has nonfinite XYZ coordinates: {scan['scan']}")
        scan.update(scan_sha256=sha256(data).hexdigest(), points=len(points))
        if self.correct_kitti_scan is not None:
            points = self.correct_kitti_scan(points)
        return points, np.empty(0, dtype=np.float64)


def map_reports(pipeline, scans, output):
    maps = output / "maps"
    maps.mkdir()
    local_maps = []
    for map_id, (cloud, span) in enumerate(zip(pipeline.data.local_maps, pipeline.data.local_maps_scan_index_range,
                                                strict=True)):
        first, end = map(int, span)
        if not 0 <= first < end <= len(scans):
            raise ValueError("The upstream local map has an invalid scan span")
        cloud_file = maps / f"{map_id:06d}.pcd"
        write_pcd(cloud_file, np.column_stack((cloud, np.zeros(len(cloud), dtype=np.float32))))
        local_maps.append({"map_id": map_id, "start_scan_index": first, "end_scan_index_exclusive": end,
                           "origin": scans[first], "cloud_file": cloud_file.relative_to(output).as_posix(),
                           "points": len(cloud)})
    return local_maps


def checked_reference_poses(frames, local_maps):
    try:
        tracks = kitti_pose_tracks(frames)
    except (KeyError, TypeError, ValueError):
        tracks = {}
    poses = {}
    for entry in local_maps:
        frame = frames[entry["start_scan_index"]]
        try:
            if frame.get("ego_timestamp_domain", frame["timestamp_domain"]) == frame["timestamp_domain"]:
                poses[entry["map_id"]] = world_lidar_at_scan(frame, tracks, 250_000_000)
        except (KeyError, TypeError, ValueError):
            continue
    return poses


def reference_check(anchor_pose, query_pose, estimate):
    if anchor_pose is None or query_pose is None:
        return {"status": "unavailable", "reason": "Both map origins need scan-aligned recorded LiDAR poses"}
    expected = np.linalg.solve(anchor_pose, query_pose)
    delta_rotation = expected[:3, :3].T @ estimate[:3, :3]
    angle = np.arccos(np.clip((np.trace(delta_rotation) - 1.) / 2., -1., 1.))
    return {"status": "measured", "pose_source": "recorded LiDAR poses used after retrieval",
            "reference_distance_m": float(np.linalg.norm(expected[:3, 3])),
            "translation_error_m": float(np.linalg.norm(estimate[:3, 3] - expected[:3, 3])),
            "rotation_error_deg": float(np.degrees(angle)),
            "T_anchor_lidar_from_query_lidar": expected.tolist()}


def candidate_reports(closure_rows, observations, local_maps, reference_poses):
    candidates = []
    for row, (anchor_id, query_id, inliers) in zip(closure_rows, observations, strict=True):
        if tuple(row[:2]) != (anchor_id, query_id) or not 0 <= anchor_id < query_id < len(local_maps):
            raise ValueError("The upstream closure and inlier observation disagree")
        # The authors' alignment sends source/reference coordinates into target/query coordinates.
        estimate = np.linalg.inv(rigid_transform(row[2:].reshape(4, 4)))
        reference = reference_check(reference_poses.get(anchor_id), reference_poses.get(query_id), estimate)
        candidates.append({"anchor_map_id": anchor_id, "query_map_id": query_id,
                           "anchor": local_maps[anchor_id]["origin"], "query": local_maps[query_id]["origin"],
                           "T_anchor_lidar_from_query_lidar": estimate.tolist(), "number_of_inliers": inliers,
                           "reference_check": reference})
    return candidates


def retrieve(recording, scene, wheel, odometry_wheel, output):
    manifest = manifest_path(recording)
    scans, frames, manifest_sha = scene_inputs(manifest, scene)
    with original_runtime(wheel, odometry_wheel) as (Pipeline, StubEvaluation, correct_kitti_scan):
        accepted = []

        class ObserveAccepted(StubEvaluation):
            def append(self, source_id, target_id, inliers):
                accepted.append((int(source_id), int(target_id), int(inliers)))

        output.mkdir(parents=True)
        upstream = output / "upstream"
        kitti_odometry = scans[0]["dataset"] == "kitti-odometry"
        dataset = ScanSequence(scans, correct_kitti_scan if kitti_odometry else None)
        pipeline = Pipeline(dataset, config_path=None, results_dir=upstream, eval=False, vis=False)
        pipeline.results = ObserveAccepted()
        start = perf_counter()
        pipeline.run()
        elapsed = (perf_counter() - start) * 1000.
        settings = {"upstream_defaults": True, "retrieval": pipeline.closure_config.model_dump(),
                    "odometry": pipeline.kiss_config.model_dump(), "local_map_range_m": pipeline.kiss_config.data.max_range,
                    "scan_loader": "original KITTI Odometry XYZ correction" if kitti_odometry
                                   else "original generic XYZ input convention",
                    "point_timestamps": "unavailable for prepared scans", "initial_pose": None,
                    "acceptance": "original strict inlier threshold"}
        local_maps = map_reports(pipeline, scans, output)
        poses = checked_reference_poses(frames, local_maps)
        candidates = candidate_reports(pipeline.data.closures, accepted, local_maps, poses)
    latest = upstream / f"{ScanSequence.sequence_id}_results" / "latest"
    original_files = latest.resolve(strict=True)
    latest.unlink()
    latest.symlink_to(original_files.name, target_is_directory=True)
    scan_list = output / "scans.jsonl"
    scan_bytes = "".join(json.dumps(scan, allow_nan=False) + "\n" for scan in scans).encode()
    scan_list.write_bytes(scan_bytes)
    report = {"type": "MapClosuresResearch", "schema_version": 1, "units": "meters", "dataset_only": True,
              "status": "candidates" if candidates else "no_candidates",
              "algorithm": MAP_CLOSURES, "odometry_algorithm": KISS_ICP, "settings": settings,
              "input": {"recording": str(manifest), "recording_sha256": manifest_sha, "scene": scene,
                        "scan_list_file": scan_list.name, "scan_list_sha256": sha256(scan_bytes).hexdigest()},
              "total_input_scans": len(scans), "total_local_maps": len(local_maps),
              "total_candidates": len(candidates), "elapsed_ms": elapsed,
              "upstream_output": original_files.relative_to(output).as_posix(),
              "local_maps": local_maps, "candidates": candidates}
    write_report(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Prepared recording folder or frames.jsonl")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--wheel", required=True, type=Path, help=MAP_CLOSURES["wheel_file"])
    parser.add_argument("--odometry-wheel", required=True, type=Path, help=KISS_ICP["wheel_file"])
    parser.add_argument("--output", required=True, type=Path, help="New result directory")
    args = parser.parse_args()

    def cancel(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        output = args.output.absolute()
        report = retrieve(args.recording, args.scene, args.wheel, args.odometry_wheel, output)
        print(json.dumps({"report": str(output / "report.json"), "status": report["status"],
                          "total_candidates": report["total_candidates"]}))
    except KeyboardInterrupt:
        parser.exit(130, "MapClosures cancelled.\n")
    except (OSError, ImportError, ValueError, TypeError, KeyError, RuntimeError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"MapClosures: {error}\n")


if __name__ == "__main__":
    main()
