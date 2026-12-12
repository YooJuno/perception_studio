"""Register two prepared LiDAR scans with the pinned original KISS-Matcher wheel."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np

if __package__:
    from .perception_data import kitti_pose_tracks, rigid_transform, world_lidar_at_scan
    from .research_results import records
else:
    from perception_data import kitti_pose_tracks, rigid_transform, world_lidar_at_scan
    from research_results import records


VERSION = "1.0.2"
REVISION = "e3440b63340af7414ebd0fdde04e40f02ff4e7d2"
WHEEL_FILE = "kiss_matcher-1.0.2-cp312-cp312-manylinux_2_28_x86_64.whl"
WHEEL_SHA256 = "b64bdff7cf4825583538321d0fc972221c703113396405f7a85c02d4687c7b30"
SCAN_FIELDS = {"nuscenes": 5, "kitti-raw": 4, "boreas-objects-v1": 4}
MAX_SCAN_BYTES = 32 * 1024 * 1024


@contextmanager
def original_runtime(wheel):
    wheel_bytes = wheel.read_bytes()
    if sha256(wheel_bytes).hexdigest() != WHEEL_SHA256:
        raise ValueError(f"Choose the verified release wheel {WHEEL_FILE}")
    if sys.implementation.cache_tag != "cpython-312" or sys.platform != "linux" or platform.machine() != "x86_64":
        raise ValueError("The pinned wheel needs CPython 3.12 on Linux x86-64")
    if "kiss_matcher" in sys.modules or "_kiss_matcher" in sys.modules:
        raise ValueError("Load the verified KISS-Matcher wheel in a fresh process")
    with TemporaryDirectory(prefix="studio-kiss-matcher-") as directory:
        with ZipFile(BytesIO(wheel_bytes)) as archive:
            archive.extractall(directory)
        sys.path.insert(0, directory)
        try:
            package = import_module("kiss_matcher")
            extension = import_module("_kiss_matcher")
            if (package.__version__ != VERSION or not Path(package.__file__).is_relative_to(directory) or
                    not Path(extension.__file__).is_relative_to(directory)):
                raise ValueError("KISS-Matcher did not load the verified wheel")
            yield package
        finally:
            sys.path.remove(directory)


def find_scan(manifest, frame_id, scene):
    matches = [(index, row) for index, row in enumerate(records(manifest), 1)
               if row["frame"] == frame_id and (scene is None or row["scene"] == scene)]
    if len(matches) != 1:
        raise ValueError(f"Choose a unique frame in the recording: {frame_id}")
    ordinal, frame = matches[0]
    timestamp = frame["timestamp_ns"]
    if type(timestamp) is not int or timestamp < 0 or not frame.get("timestamp_domain"):
        raise ValueError("KISS-Matcher endpoints need integer scan timestamps and a clock domain")
    filename = (manifest.parent / (frame.get("lidar") or frame["cloud"])).resolve(strict=True)
    fields = SCAN_FIELDS.get(frame.get("dataset"))
    if filename.suffix.lower() != ".bin" or fields is None:
        raise ValueError("Choose a prepared nuScenes XYZI+ring, KITTI XYZI or Boreas Objects XYZI scan")
    with filename.open("rb") as stream:
        blob = stream.read(MAX_SCAN_BYTES + 1)
    row_bytes = fields * 4
    if len(blob) < 5 * row_bytes or len(blob) > MAX_SCAN_BYTES or len(blob) % row_bytes:
        raise ValueError(f"Invalid or oversized LiDAR scan: {filename}")
    xyz = np.ascontiguousarray(np.frombuffer(blob, dtype="<f4").reshape(-1, fields)[:, :3])
    if not np.isfinite(xyz).all():
        raise ValueError(f"LiDAR scan has nonfinite XYZ coordinates: {filename}")
    endpoint = {"recording": str(manifest), "scene": frame["scene"], "frame_id": frame_id, "session_frame": ordinal,
                "timestamp_ns": timestamp, "timestamp_domain": frame["timestamp_domain"], "dataset": frame["dataset"],
                "scan": str(filename), "scan_fields": fields, "scan_sha256": sha256(blob).hexdigest(), "points": len(xyz)}
    return frame, endpoint, xyz


def reference_check(manifest, anchor, query, estimate):
    if (manifest is None or anchor["scene"] != query["scene"] or
            anchor["timestamp_domain"] != query["timestamp_domain"]):
        return {"status": "unavailable", "reason": "A shared recording, scene and clock are required for reference scoring"}
    if estimate is None:
        return {"status": "unavailable", "reason": "KISS-Matcher did not return a valid rigid transform"}
    scene, clock = anchor["scene"], anchor["timestamp_domain"]
    try:
        trajectory = kitti_pose_tracks(row for row in records(manifest) if row["scene"] == scene and
                                       row["timestamp_domain"] == clock and row.get("ego_timestamp_domain", clock) == clock)
        poses = [world_lidar_at_scan(frame, trajectory, 250_000_000) for frame in (anchor, query)
                 if frame.get("ego_timestamp_domain", clock) == clock]
        if len(poses) != 2 or any(pose is None for pose in poses):
            return {"status": "unavailable", "reason": "Both endpoints need scan-aligned reference poses"}
        expected = np.linalg.solve(*poses)
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        return {"status": "unavailable", "reason": str(error)}
    relative_rotation = expected[:3, :3].T @ estimate[:3, :3]
    angle = np.arccos(np.clip((np.trace(relative_rotation) - 1.) / 2., -1., 1.))
    return {"status": "measured", "pose_source": "dataset reference poses used after registration",
            "reference_distance_m": float(np.linalg.norm(expected[:3, 3])),
            "translation_error_m": float(np.linalg.norm(estimate[:3, 3] - expected[:3, 3])),
            "rotation_error_deg": float(np.degrees(angle)),
            "T_anchor_lidar_from_query_lidar": expected.tolist()}


def manifest_path(path):
    return (path / "frames.jsonl" if path.is_dir() else path).resolve(strict=True)


def align(recording, anchor_id, query_id, wheel, *, anchor_scene=None, query_recording=None, query_scene=None):
    anchor_manifest = manifest_path(recording)
    query_manifest = manifest_path(query_recording) if query_recording is not None else anchor_manifest
    anchor_frame, anchor, anchor_xyz = find_scan(anchor_manifest, anchor_id, anchor_scene)
    query_frame, query, query_xyz = find_scan(query_manifest, query_id, query_scene)
    if anchor_manifest == query_manifest and (anchor["scene"], anchor_id) == (query["scene"], query_id):
        raise ValueError("Choose two different LiDAR endpoints")
    with original_runtime(wheel) as runtime:
        config = runtime.KISSMatcherConfig()
        matcher = runtime.KISSMatcher(config)
        start = perf_counter()
        solution = matcher.estimate(query_xyz, anchor_xyz)
        elapsed_ms = (perf_counter() - start) * 1000.
        estimate = None
        if solution.valid:
            matrix = np.eye(4)
            matrix[:3, :3] = solution.rotation
            matrix[:3, 3] = solution.translation
            try:
                estimate = rigid_transform(matrix)
            except ValueError:
                pass
        registration = {"upstream_valid": bool(solution.valid), "rotation_inliers": matcher.get_num_rotation_inliers(),
                        "final_inliers": matcher.get_num_final_inliers(), "elapsed_ms": elapsed_ms}
        settings = {"voxel_m": float(config.voxel_size), "initial_pose": None, "upstream_defaults": True}
    reference = reference_check(anchor_manifest if anchor_manifest == query_manifest else None,
                                anchor_frame, query_frame, estimate)
    return {"type": "KissMatcherAlignment", "schema_version": 1, "units": "meters", "dataset_only": True,
            "status": "estimated" if estimate is not None else "unavailable",
            "algorithm": {"name": "KISS-Matcher", "version": VERSION, "revision": REVISION, "license": "MIT",
                          "repository": "https://github.com/MIT-SPARK/KISS-Matcher", "wheel_file": WHEEL_FILE,
                          "wheel_sha256": WHEEL_SHA256, "paper_doi": "10.1109/ICRA55743.2025.11127458"},
            "settings": settings, "anchor": anchor, "query": query, "registration": registration,
            "T_anchor_lidar_from_query_lidar": estimate.tolist() if estimate is not None else None,
            "reference_check": reference}


def write_report(output, report):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
            stream.close()
            output.hardlink_to(temporary)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Prepared recording folder or frames.jsonl")
    parser.add_argument("--anchor-frame", required=True)
    parser.add_argument("--query-frame", required=True)
    parser.add_argument("--anchor-scene")
    parser.add_argument("--query-scene")
    parser.add_argument("--query-recording", type=Path, help="A separate prepared recording for the query scan")
    parser.add_argument("--wheel", required=True, type=Path, help="The verified KISS-Matcher v1.0.2 wheel")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        output = args.output.absolute()
        if output.exists():
            raise FileExistsError(f"Choose a new report path: {output}")
        report = align(args.recording, args.anchor_frame, args.query_frame, args.wheel,
                       anchor_scene=args.anchor_scene, query_recording=args.query_recording, query_scene=args.query_scene)
        write_report(output, report)
        print(json.dumps({"report": str(output), "status": report["status"]}))
    except (OSError, ImportError, ValueError, TypeError, KeyError, RuntimeError) as error:
        parser.exit(1, f"KISS-Matcher alignment: {error}\n")


if __name__ == "__main__":
    main()
