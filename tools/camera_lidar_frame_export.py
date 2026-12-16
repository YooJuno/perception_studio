"""Save one prepared camera/LiDAR capture and its frame-level review evidence."""

import argparse
from pathlib import Path
import shutil
import signal
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .fusion_comparison import DETECTOR_SOURCES, read_json, records, sensor_path, sha256, summarize_report, write_json
    from .perception_data import rigid_transform, validate_scene
else:
    from fusion_comparison import DETECTOR_SOURCES, read_json, records, sensor_path, sha256, summarize_report, write_json
    from perception_data import rigid_transform, validate_scene


def component(value):
    if not value or value in (".", "..") or any(char in value for char in "/\\:\x00"):
        raise ValueError("The capture identity cannot be used as a folder name.")
    return value


def select_capture(manifest, scene, token, channel):
    matches = [row for row in records(manifest) if row["scene"] == scene and row["frame"] == token]
    if len(matches) != 1:
        raise ValueError("Choose one recorded scan in the prepared session.")
    frame = matches[0]
    cameras = [camera for camera in frame["cameras"] if camera["camera_id"] == channel and camera["calibrated"]]
    if len(cameras) != 1:
        raise ValueError("Choose a calibrated camera available for the selected scan.")
    rigid_transform(cameras[0]["T_camera_source"])
    return frame, cameras[0]


def capture_labels(manifest, frame, scan):
    roots = [manifest.parent / "labels"]
    if frame.get("dataset") == "argoverse2" and (scan.parent.parent / "import.json").is_file():
        roots.append(scan.parent.parent / "labels")
    suffix = Path(component(frame["scene"])) / component(frame["frame"]) / "scene.json"
    for root in roots:
        source = root / suffix
        if not source.is_file():
            continue
        scene = validate_scene(read_json(source))
        if (scene["scene_id"] != frame["frame"] or scene["timestamp_ns"] != frame.get("timestamp_ns") or
                scene["timestamp_domain"] != frame.get("timestamp_domain") or scene["frame_id"] != "lidar_flu"):
            raise ValueError("The saved 3D labels do not belong to this LiDAR capture.")
        if "T_world_frame" in scene and not np.allclose(rigid_transform(scene["T_world_frame"]),
                                                       rigid_transform(frame["world_from_lidar"]), atol=1e-6, rtol=0):
            raise ValueError("The saved label pose differs from the LiDAR capture.")
        return source, Path("labels") / suffix
    return None, None


def compare_document(path, frame):
    input_checksum = sha256(path)
    report = read_json(path)
    if sha256(path) != input_checksum:
        raise ValueError("The comparison changed during export.")
    if (report.get("type") != "CameraLidarDetectionComparison" or report.get("schema_version") != 1 or
            report.get("dataset") != frame.get("dataset") or report.get("coordinates") != "lidar_flu" or
            report.get("units") != "meters"):
        raise ValueError("The selected comparison belongs to a different capture format.")
    token = frame["frame"]
    row = report["frames"][token]
    if (any(row[k] != frame.get(k) for k in ("scene", "timestamp_ns", "timestamp_domain")) or
            not np.allclose(np.asarray(row["world_from_lidar"]), rigid_transform(frame["world_from_lidar"]).ravel(),
                            atol=1e-6, rtol=0)):
        raise ValueError("The comparison does not match this LiDAR scan and pose.")
    modes = tuple(mode for mode in DETECTOR_SOURCES if mode in report["sources"])
    classes = {box["class_name"] for box in row["dataset"]}
    classes.update(box["class_name"] for mode in modes for box in row[mode]["boxes"])
    cropped = {k: report[k] for k in ("type", "schema_version", "dataset", "coordinates", "units",
                                     "match_distance_m", "sources") if k in report}
    cropped.update(
        frames={token: row}, summary=summarize_report({token: row}, modes, classes),
        provenance={"source_comparison_sha256": input_checksum}, show_detector_names=report.get("show_detector_names", False),
    )
    for metadata in ("release", "score_threshold", "match_policy"):
        if metadata in report:
            cropped[metadata] = report[metadata]
    return cropped


def select_images(manifest, frame, primary, all_cameras):
    cameras = [(primary, sensor_path(manifest, primary["image"]))]
    if not all_cameras:
        return cameras
    seen = {primary["camera_id"]}
    for camera in frame["cameras"]:
        if camera is primary or not camera["calibrated"]:
            continue
        channel = camera["camera_id"]
        if channel in seen:
            raise ValueError("The capture has a duplicate camera channel.")
        seen.add(channel)
        path = (manifest.parent / camera["image"]).resolve()
        if not path.is_file():
            continue
        rigid_transform(camera["T_camera_source"])
        cameras.append((camera, path))
    return cameras


def camera_receipt(frame, camera):
    lidar_stamp, capture_stamp = frame.get("timestamp_ns"), camera.get("timestamp_ns")
    comparable = (type(lidar_stamp) is int and type(capture_stamp) is int and frame.get("timestamp_domain") and
                  frame["timestamp_domain"] == camera.get("timestamp_domain"))
    return {"camera": camera["camera_id"], "camera_timestamp_ns": capture_stamp,
            "camera_timestamp_domain": camera.get("timestamp_domain"),
            "camera_minus_lidar_ns": capture_stamp - lidar_stamp if comparable else None}


def export_capture(manifest, scene, token, channel, output, comparison=None, *, all_cameras=False):
    manifest = manifest.resolve(strict=True)
    manifest_checksum = sha256(manifest)
    frame, camera = select_capture(manifest, scene, token, channel)
    original_scan = sensor_path(manifest, frame["lidar"])
    cameras = select_images(manifest, frame, camera, all_cameras)
    labels, labels_relative = capture_labels(manifest, frame, original_scan)
    detections = compare_document(comparison, frame) if comparison else None
    if output.exists():
        raise FileExistsError("Choose a new capture export directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".frame-export-", dir=output.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        digests = {}

        def copy(source, destination):
            target = stage / destination
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            digest = sha256(target)
            if digest != sha256(source):
                raise ValueError(f"The source changed while copying {source.name}.")
            digests[target.relative_to(stage).as_posix()] = digest

        scan_file = "scan" + "".join(original_scan.suffixes)
        copy(original_scan, scan_file)
        if labels:
            copy(labels, labels_relative)
        portable = {k: v for k, v in frame.items() if k != "original_lidar_feather"}
        portable["lidar"] = scan_file
        if frame.get("cloud") and sensor_path(manifest, frame["cloud"]) == original_scan:
            portable["cloud"] = scan_file
        else:
            portable.pop("cloud", None)
            portable.pop("detector_from_lidar", None)
        portable["cameras"] = []
        for view, original_image in cameras:
            name = component(view["camera_id"])
            image_file = (f"cameras/{name}" if all_cameras else "image") + original_image.suffix
            copy(original_image, image_file)
            portable["cameras"].append({**view, "image": image_file})
        write_json(stage / "frames.jsonl", portable)
        digests["frames.jsonl"] = sha256(stage / "frames.jsonl")
        if detections:
            write_json(stage / "frame-comparison.json", detections)
            digests["frame-comparison.json"] = sha256(stage / "frame-comparison.json")
        if sha256(manifest) != manifest_checksum:
            raise ValueError("The prepared recording changed during export.")
        report = {
            "type": "CameraLidarFrameExport", "schema_version": 1, "dataset": frame.get("dataset"),
            "scene": scene, "frame": token, "source_manifest_sha256": manifest_checksum,
            "lidar_timestamp_ns": frame.get("timestamp_ns"), "lidar_timestamp_domain": frame.get("timestamp_domain"),
            **camera_receipt(frame, camera), "camera_captures": [camera_receipt(frame, view) for view, _ in cameras],
            "files_sha256": digests,
        }
        write_json(stage / "report.json", report)
        stage.rename(output)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--all-cameras", action="store_true")
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    def cancel(_number, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        export_capture(args.manifest, args.scene, args.frame, args.camera, args.output.resolve(), args.comparison,
                       all_cameras=args.all_cameras)
    except KeyboardInterrupt:
        parser.exit(130, "Frame export cancelled.\n")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Frame export: {error}\n")


if __name__ == "__main__":
    main()
