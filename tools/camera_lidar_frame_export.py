"""Save prepared camera/LiDAR captures and their frame-level review evidence."""

import argparse
import json
from pathlib import Path
import shutil
import signal
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .camera_cuboid_projection import project_image_box
    from .fusion_comparison import DETECTOR_SOURCES, read_json, records, sensor_path, sha256, summarize_report, write_json
    from .perception_data import box_corners, rigid_transform, validate_scene
else:
    from camera_cuboid_projection import project_image_box
    from fusion_comparison import DETECTOR_SOURCES, read_json, records, sensor_path, sha256, summarize_report, write_json
    from perception_data import box_corners, rigid_transform, validate_scene


PROJECTED_LABELS = "projected-labels.jsonl"


def component(value):
    if not value or value in (".", "..") or any(char in value for char in "/\\:\x00"):
        raise ValueError("The capture identity cannot be used as a folder name.")
    return value


def calibrated(camera):
    return camera.get("calibrated", True) is True and all(
        camera.get(key) is not None for key in ("K", "image_size", "T_camera_source"))


def select_capture(manifest, scene, token, channel):
    matches = [row for row in records(manifest) if row["scene"] == scene and row["frame"] == token]
    if len(matches) != 1:
        raise ValueError("Choose one recorded scan in the prepared session.")
    frame = matches[0]
    cameras = [camera for camera in frame["cameras"] if camera["camera_id"] == channel and calibrated(camera)]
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
        return source, Path("labels") / suffix, scene
    return None, None, None


def load_comparison(path):
    input_checksum = sha256(path)
    report = read_json(path)
    if sha256(path) != input_checksum:
        raise ValueError("The comparison changed during export.")
    if (report.get("type") != "CameraLidarDetectionComparison" or report.get("schema_version") != 1 or
            report.get("coordinates") != "lidar_flu" or report.get("units") != "meters"):
        raise ValueError("The selected comparison belongs to a different capture format.")
    return report, input_checksum


def comparison_row(report, frame):
    row = report["frames"][frame["frame"]]
    if (report.get("dataset") != frame.get("dataset") or
            any(row[k] != frame.get(k) for k in ("scene", "timestamp_ns", "timestamp_domain")) or
            not np.allclose(np.asarray(row["world_from_lidar"]), rigid_transform(frame["world_from_lidar"]).ravel(),
                            atol=1e-6, rtol=0)):
        raise ValueError("The comparison does not match this LiDAR scan and pose.")
    return row


def comparison_subset(report, rows, checksum):
    modes = tuple(mode for mode in DETECTOR_SOURCES if mode in report["sources"])
    classes = {box["class_name"] for row in rows.values() for box in row["dataset"]}
    classes.update(box["class_name"] for row in rows.values() for mode in modes for box in row[mode]["boxes"])
    cropped = {k: report[k] for k in ("type", "schema_version", "dataset", "coordinates", "units",
                                     "match_distance_m", "sources") if k in report}
    cropped.update(
        frames=rows, summary=summarize_report(rows, modes, classes),
        provenance={"source_comparison_sha256": checksum}, show_detector_names=report.get("show_detector_names", False),
    )
    for metadata in ("release", "score_threshold", "match_policy"):
        if metadata in report:
            cropped[metadata] = report[metadata]
    return cropped


def compare_document(path, frame):
    report, checksum = load_comparison(path)
    return comparison_subset(report, {frame["frame"]: comparison_row(report, frame)}, checksum)


def select_images(manifest, frame, primary, all_cameras):
    cameras = [(primary, sensor_path(manifest, primary["image"]))]
    if not all_cameras:
        return cameras
    seen = {primary["camera_id"]}
    for camera in frame["cameras"]:
        if camera is primary or not calibrated(camera):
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


def copy_asset(source, destination, stage, digests):
    target = stage / destination
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    digest = sha256(target)
    if digest != sha256(source):
        raise ValueError(f"The source changed while copying {source.name}.")
    digests[target.relative_to(stage).as_posix()] = digest


def write_projected_labels(stage, frame, scene, label_path):
    cameras = [camera for camera in frame["cameras"]
               if camera.get("distortion") is None or np.allclose(camera["distortion"], 0, atol=1e-10, rtol=0)]
    if not cameras:
        return
    cuboids = [(box, box_corners(box)) for box in scene["boxes"]]
    with (stage / PROJECTED_LABELS).open("a", encoding="utf-8") as stream:
        for camera in cameras:
            annotations = []
            for box, corners in cuboids:
                bounds = project_image_box(corners, camera)
                if bounds is not None:
                    annotations.append({"id": box["id"], "class_name": box["class_name"],
                                        "bbox_xyxy": bounds.tolist(), "source_3d": box["source"],
                                        "confidence": box.get("confidence")})
            row = {"type": "CameraImageLabelProjection", "schema_version": 1, "scene": frame["scene"],
                   "frame": frame["frame"], "image": camera["image"], "image_size": camera["image_size"],
                   "review_state": "unreviewed",
                   "lidar_timestamp_ns": frame.get("timestamp_ns"), "lidar_timestamp_domain": frame.get("timestamp_domain"),
                   **camera_receipt(frame, camera), "source_labels": label_path.as_posix(), "boxes": annotations}
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def record_projection_file(stage, digests, receipt):
    path = stage / PROJECTED_LABELS
    if path.is_file():
        digests[PROJECTED_LABELS] = sha256(path)
        receipt["projected_labels"] = PROJECTED_LABELS


def write_capture(manifest, frame, cameras, stage, digests, *, all_cameras, folder=Path()):
    original_scan = sensor_path(manifest, frame.get("lidar") or frame["cloud"])
    scan_file = folder / ("scan" + "".join(original_scan.suffixes))
    copy_asset(original_scan, scan_file, stage, digests)
    labels, labels_relative, annotations = capture_labels(manifest, frame, original_scan)
    if labels:
        copy_asset(labels, labels_relative, stage, digests)
    portable = {k: v for k, v in frame.items() if k != "original_lidar_feather"}
    portable["lidar"] = scan_file.as_posix()
    if frame.get("cloud") and (manifest.parent / frame["cloud"]).resolve() == original_scan:
        portable["cloud"] = portable["lidar"]
    else:
        portable.pop("cloud", None)
        portable.pop("detector_from_lidar", None)
    portable["cameras"] = []
    for view, original_image in cameras:
        name = component(view["camera_id"])
        image_file = folder / ((f"cameras/{name}" if all_cameras else "image") + original_image.suffix)
        copy_asset(original_image, image_file, stage, digests)
        portable["cameras"].append({**view, "image": image_file.as_posix()})
    if annotations is not None:
        write_projected_labels(stage,portable,annotations,labels_relative)
    return portable


def export_capture(manifest, scene, token, channel, output, comparison=None, *, all_cameras=False):
    manifest = manifest.resolve(strict=True)
    manifest_checksum = sha256(manifest)
    frame, camera = select_capture(manifest, scene, token, channel)
    cameras = select_images(manifest, frame, camera, all_cameras)
    detections = compare_document(comparison, frame) if comparison else None
    if output.exists():
        raise FileExistsError("Choose a new capture export directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".frame-export-", dir=output.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        digests = {}

        portable = write_capture(manifest,frame,cameras,stage,digests,all_cameras=all_cameras)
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
        record_projection_file(stage,digests,report)
        write_json(stage / "report.json", report)
        stage.rename(output)
        return report


def select_range(manifest, scene, first, last):
    frames = list(records(manifest))
    starts = [index for index, row in enumerate(frames) if row["scene"] == scene and row["frame"] == first]
    ends = [index for index, row in enumerate(frames) if row["scene"] == scene and row["frame"] == last]
    if len(starts) != 1 or len(ends) != 1 or starts[0] > ends[0]:
        raise ValueError("Choose a valid first and last frame in this recording.")
    selected = frames[starts[0]:ends[0] + 1]
    if any(row["scene"] != scene or row.get("dataset") != selected[0].get("dataset") for row in selected):
        raise ValueError("Choose frames within one scene.")
    if len({row["frame"] for row in selected}) != len(selected):
        raise ValueError("The range contains a repeated frame ID.")
    return selected


def clip_images(manifest, frame, channel, all_cameras):
    available = [view for view in frame["cameras"] if calibrated(view)
                 and (manifest.parent / view["image"]).is_file()]
    preferred = [view for view in available if view["camera_id"] == channel]
    if len(preferred) > 1:
        raise ValueError("The capture has a duplicate camera channel.")
    primary = preferred[0] if preferred else None
    if primary is None and all_cameras and available:
        primary = available[0]
    if primary is None:
        return []
    rigid_transform(primary["T_camera_source"])
    return select_images(manifest, frame, primary, all_cameras)


def export_clip(manifest, scene, first, last, channel, output, comparison=None, *, all_cameras=False):
    manifest = manifest.resolve(strict=True)
    manifest_checksum = sha256(manifest)
    frames = select_range(manifest, scene, first, last)
    report, report_checksum = load_comparison(comparison) if comparison else ({}, None)
    if output.exists():
        raise FileExistsError("Choose a new capture export directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".clip-export-", dir=output.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        digests, comparison_rows = {}, {}
        captures, skipped = [], []
        with (stage / "frames.jsonl").open("x", encoding="utf-8") as stream:
            for index, frame in enumerate(frames, 1):
                if index == 1 or index == len(frames) or index % 20 == 0:
                    print(f"Camera-LiDAR frames {index}/{len(frames)}", flush=True)
                token = frame["frame"]
                if not (manifest.parent / (frame.get("lidar") or frame["cloud"])).is_file():
                    skipped.append({"frame": token, "reason": "LiDAR scan unavailable"})
                    continue
                cameras = clip_images(manifest, frame, channel, all_cameras)
                if not cameras:
                    skipped.append({"frame": token, "reason": "Camera image unavailable"})
                    continue
                portable = write_capture(manifest, frame, cameras, stage, digests, all_cameras=all_cameras,
                                         folder=Path("captures") / component(token))
                stream.write(json.dumps(portable, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                captures.append({"frame": token, "lidar_timestamp_ns": frame.get("timestamp_ns"),
                                 "lidar_timestamp_domain": frame.get("timestamp_domain"),
                                 "camera_captures": [camera_receipt(frame, camera) for camera, _ in cameras]})
                if token in report.get("frames", {}):
                    comparison_rows[token] = comparison_row(report, frame)
        if not captures:
            raise ValueError("The range has no frames with both LiDAR and calibrated camera images.")
        digests["frames.jsonl"] = sha256(stage / "frames.jsonl")
        if comparison_rows:
            write_json(stage / "frame-comparison.json", comparison_subset(report, comparison_rows, report_checksum))
            digests["frame-comparison.json"] = sha256(stage / "frame-comparison.json")
        if sha256(manifest) != manifest_checksum:
            raise ValueError("The prepared recording changed during export.")
        receipt = {"type": "CameraLidarClipExport", "schema_version": 1, "scene": scene, "dataset": frames[0].get("dataset"),
                   "first_frame": first, "last_frame": last, "requested_camera": channel, "all_cameras": all_cameras,
                   "source_manifest_sha256": manifest_checksum, "captures": captures, "skipped": skipped,
                   "comparison_frames": len(comparison_rows), "files_sha256": digests}
        record_projection_file(stage,digests,receipt)
        write_json(stage / "report.json", receipt)
        stage.rename(output)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--last-frame")
    parser.add_argument("--camera", required=True)
    parser.add_argument("--all-cameras", action="store_true")
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    def cancel(_number, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        if args.last_frame:
            export_clip(args.manifest, args.scene, args.frame, args.last_frame, args.camera, args.output.resolve(),
                        args.comparison, all_cameras=args.all_cameras)
        else:
            export_capture(args.manifest, args.scene, args.frame, args.camera, args.output.resolve(), args.comparison,
                           all_cameras=args.all_cameras)
    except KeyboardInterrupt:
        parser.exit(130, "Frame export cancelled.\n")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Frame export: {error}\n")


if __name__ == "__main__":
    main()
