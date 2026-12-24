"""Build real camera/LiDAR recordings and project LiDAR teacher predictions."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
import json
from math import acos, cos, log, pi, radians, sin, tan
from pathlib import Path
import re
import sys
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modules/vision/python"))
sys.path.insert(0, str(ROOT / "modules/lidar/tools"))
import nuscenes_benchmark_data as nusc
from fetch_examples import Budget, HTTPRange, extract_zip, kitti_member, kitti_timestamp_ns, parse_calibration
from studio_sample_tools import _prefetch_stereo_groups, _reuse_stereo_file, _stereo_zip_groups
from studio_scene_io import (
    _rotation_quaternion, box_corners, project_teacher_boxes_to_camera, rigid_transform,
    rotation_xyzw, save_review, save_scene, validate_scene,
)

DETECTOR_CLASSES = ("car", "bus", "truck", "person", "bicycle")
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def transform(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(rotation).reshape(3, 3)
    matrix[:3, 3] = translation
    return matrix


def driving_ego_pose(dataset, world_from_lidar, world_from_ego):
    pose = rigid_transform(world_from_ego)
    if dataset != "boreas-objects-v1" or np.dot(world_from_lidar[:3, 0], pose[:3, 1]) < .95:
        return pose
    # Legacy Boreas recordings carry the Applanix pose, with forward along +Y.
    result = pose.copy()
    result[:3, 0] = pose[:3, 1]
    result[:3, 1] = -pose[:3, 0]
    return result


def rectified_camera(name, model, image, time_ns, domain, intrinsic, size, camera_from_lidar):
    return {
        "camera_id": name, "calibration_id": model, "calibrated": True,
        "image": str(image), "timestamp_ns": time_ns, "timestamp_domain": domain,
        "K": np.asarray(intrinsic).tolist(), "image_size": list(size),
        "T_camera_source": rigid_transform(camera_from_lidar).tolist(),
    }


def fetch_kitti(drive, root, start, count, budget, stride=1):
    if not re.fullmatch(r"\d{4}_\d{2}_\d{2}_drive_\d{4}", drive):
        raise ValueError("Expected a drive such as 2011_09_26_drive_0005")
    day, sequence = drive[:10], drive + "_sync"
    base = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
    drive_path = root / day / sequence
    calibration_files = ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt", "calib_imu_to_velo.txt")
    if not all((root / day / filename).is_file() for filename in calibration_files):
        remote = HTTPRange(f"{base}/{day}_calib.zip", budget)
        with zipfile.ZipFile(remote) as archive:
            for name in calibration_files:
                member = f"{day}/{name}"
                kitti_member(remote, archive, member, root, member)
    remote = HTTPRange(f"{base}/{drive}/{sequence}.zip", budget)
    prefix = f"{day}/{sequence}"
    with zipfile.ZipFile(remote) as archive:
        streams = [(f"image_{channel}", ".png") for channel in ("00", "01", "02", "03")]
        streams.extend((("velodyne_points", ".bin"), ("oxts", ".txt")))
        pending = []
        for stream, suffix in streams:
            timestamp = f"{prefix}/{stream}/timestamps.txt"
            kitti_member(remote, archive, timestamp, root, timestamp)
            for frame in range(start, start + count * stride, stride):
                member = f"{prefix}/{stream}/data/{frame:010d}{suffix}"
                info = archive.getinfo(member)
                if _reuse_stereo_file(remote, info, root, member, ()) is None:
                    pending.append((info, member))
        for group, source in _prefetch_stereo_groups(remote, _stereo_zip_groups(archive, pending)):
            for info, member in group:
                extract_zip(source, info, root, member)
    return drive_path


def oxts_pose(path, latitude_reference):
    latitude, longitude, altitude, roll, pitch, yaw = map(float, path.read_text().split()[:6])
    radius = 6378137 * cos(radians(latitude_reference))
    position = (radius * radians(longitude),
                radius * log(tan(pi / 4 + radians(latitude) / 2)), altitude)
    rx = np.array(((1, 0, 0), (0, cos(roll), -sin(roll)), (0, sin(roll), cos(roll))))
    ry = np.array(((cos(pitch), 0, sin(pitch)), (0, 1, 0), (-sin(pitch), 0, cos(pitch))))
    rz = np.array(((cos(yaw), -sin(yaw), 0), (sin(yaw), cos(yaw), 0), (0, 0, 1)))
    return transform(rz @ ry @ rx, position)


def kitti_frames(drive, output, cap, lidar_height):
    """Use the synchronized, rectified raw drive and official daily calibration."""
    if not re.fullmatch(r"\d{4}_\d{2}_\d{2}_drive_\d{4}_sync", drive.name):
        raise ValueError("Select a KITTI *_drive_XXXX_sync directory")
    day = drive.parent
    velo = parse_calibration(day / "calib_velo_to_cam.txt")
    calib = parse_calibration(day / "calib_cam_to_cam.txt")
    rect0_from_velo = transform(calib["R_rect_00"], (0, 0, 0)) @ transform(velo["R"], velo["T"])
    streams = []
    for channel in ("00", "01", "02", "03"):
        folder = drive / f"image_{channel}"
        if not folder.is_dir():
            continue
        projection = np.asarray(calib[f"P_rect_{channel}"]).reshape(3, 4)
        intrinsics = projection[:, :3]
        rect_from_velo = transform(np.eye(3), np.linalg.solve(intrinsics, projection[:, 3])) @ rect0_from_velo
        times = (folder / "timestamps.txt").read_text().splitlines()
        size = tuple(map(int, calib[f"S_rect_{channel}"]))
        streams.append((channel, folder, times, intrinsics, size, rect_from_velo))
    if len(streams) < 2:
        raise ValueError("KITTI integration needs at least two rectified camera streams")
    detector_from_lidar = transform(np.eye(3), (0, 0, lidar_height))
    domain = "kitti_recording_clock"
    lidar_dir = drive / "velodyne_points"
    times = (lidar_dir / "timestamps.txt").read_text().splitlines()
    paths = sorted((lidar_dir / "data").glob("*.bin"))[:cap]
    oxts_dir = drive / "oxts"
    oxts_times = (oxts_dir / "timestamps.txt").read_text().splitlines() if (oxts_dir / "timestamps.txt").is_file() else []
    first_pose = next(iter(sorted((oxts_dir / "data").glob("*.txt"))), None)
    imu_calibration = day / "calib_imu_to_velo.txt"
    imu_from_lidar = None
    if imu_calibration.is_file():
        imu = parse_calibration(imu_calibration)
        imu_from_lidar = np.linalg.inv(rigid_transform(transform(imu["R"], imu["T"])))
    if oxts_times and first_pose:
        latitude = float(first_pose.read_text().split()[0])
        origin = oxts_pose(first_pose, latitude)[:3, 3]
    cache = output / "detector-input" / drive.name
    cache.mkdir(parents=True)
    for cloud in paths:
        index = int(cloud.stem)
        cameras = []
        for channel, folder, camera_times, intrinsics, size, matrix in streams:
            image = folder / "data" / f"{cloud.stem}.png"
            if not image.is_file():
                raise ValueError(f"Missing aligned camera frame: {image}")
            cameras.append(rectified_camera(f"image_{channel}", f"{day.name}/P_rect_{channel}",
                image, kitti_timestamp_ns(camera_times[index]), domain, intrinsics, size, matrix))
        raw = np.fromfile(cloud, dtype="<f4").reshape(-1, 4)
        if not len(raw):
            raise ValueError(f"Empty LiDAR scan: {cloud}")
        # The existing benchmark reader expects XYZI plus a fifth (ring) slot.
        # It does not consume that slot. Keep the original XYZI unchanged.
        packed = np.zeros((len(raw), 5), dtype="<f4")
        packed[:, :4] = raw
        detector_cloud = cache / cloud.name
        packed.tofile(detector_cloud)
        record = {
            "dataset": "kitti-raw", "scene": drive.name,
            "frame": f"{day.name.replace('_', '')}{drive.name.split('_')[4]}{index:010d}",
            "timestamp_ns": kitti_timestamp_ns(times[index]), "timestamp_domain": domain,
            "lidar": str(cloud), "cloud": str(detector_cloud),
            "detector_from_lidar": detector_from_lidar.tolist(), "cameras": cameras,
        }
        oxts = oxts_dir / "data" / f"{cloud.stem}.txt"
        if index < len(oxts_times) and first_pose and oxts.is_file():
            pose = oxts_pose(oxts, latitude)
            pose[:3, 3] -= origin
            record.update(world_from_ego=pose.tolist(), ego_timestamp_ns=kitti_timestamp_ns(oxts_times[index]))
            if imu_from_lidar is not None:
                record["world_from_lidar"] = (pose @ imu_from_lidar).tolist()
        yield record


def nusc_transform(record):
    rotation = nusc._quaternion(record["rotation"], "sensor or ego rotation")
    return transform(nusc._rotation_matrix(rotation), record["translation"])


def nusc_frames(root, version, scenes, cap, *, include_mount=False):
    metadata = root / version
    available = {row["name"]: row for row in nusc._records(metadata / "scene.json")}
    names = available if scenes is None else dict.fromkeys(scenes)
    wanted = {available[name]["token"]: available[name] for name in names}
    samples = {row["token"]: row for row in nusc._records(metadata / "sample.json")
               if row["scene_token"] in wanted}
    order = {scene["name"]: nusc._sample_chain(scene, samples)[:cap] for scene in wanted.values()}
    selected = {token for chain in order.values() for token in chain}
    sensors = {row["token"]: row["channel"] for row in nusc._records(metadata / "sensor.json")}
    calibrations = {row["token"]: row for row in nusc._records(metadata / "calibrated_sensor.json")}
    streams = defaultdict(dict)
    for row in nusc._records(metadata / "sample_data.json"):
        if row["sample_token"] not in selected or not row["is_key_frame"]:
            continue
        channel = sensors[calibrations[row["calibrated_sensor_token"]]["sensor_token"]]
        if channel in (*CAMERAS, "LIDAR_TOP"):
            group = streams[row["sample_token"]]
            if channel in group:
                raise ValueError(f"Duplicate {channel} keyframe for {row['sample_token']}")
            group[channel] = row
    needed = {row["ego_pose_token"] for group in streams.values() for row in group.values()}
    poses = {row["token"]: nusc_transform(row) for row in nusc._records(metadata / "ego_pose.json")
             if row["token"] in needed}

    domain = "nuscenes_unix"
    for scene, chain in order.items():
        for token in chain:
            group = streams[token]
            lidar = group["LIDAR_TOP"]
            lidar_mount = nusc_transform(calibrations[lidar["calibrated_sensor_token"]])
            world_from_ego = poses[lidar["ego_pose_token"]]
            world_from_lidar = world_from_ego @ lidar_mount
            detector_from_lidar = lidar_mount.copy()
            detector_from_lidar[:2, 3] = 0
            cameras = []
            for name in CAMERAS:
                camera = group[name]
                calibration = calibrations[camera["calibrated_sensor_token"]]
                ego_from_camera = nusc_transform(calibration)
                world_from_camera = poses[camera["ego_pose_token"]] @ ego_from_camera
                image = nusc._blob(root, camera["filename"])
                record = rectified_camera(name, calibration["token"], image,
                    camera["timestamp"] * 1000, domain, calibration["camera_intrinsic"],
                    (camera["width"], camera["height"]), np.linalg.solve(world_from_camera, world_from_lidar))
                record.update(sample_data_token=camera["token"],
                              T_camera_lidar_same_time=np.linalg.solve(ego_from_camera, lidar_mount).tolist())
                cameras.append(record)
            cloud = nusc._blob(root, lidar["filename"])
            yield {
                **({"ego_from_lidar": lidar_mount.tolist()} if include_mount else {}),
                "dataset": "nuscenes", "scene": scene, "frame": lidar["token"], "sample_token": token,
                "timestamp_ns": lidar["timestamp"] * 1000, "timestamp_domain": domain,
                "lidar": str(cloud), "cloud": str(cloud), "world_from_ego": world_from_ego.tolist(),
                "world_from_lidar": world_from_lidar.tolist(), "ego_timestamp_ns": lidar["timestamp"] * 1000,
                "detector_from_lidar": detector_from_lidar.tolist(), "cameras": cameras,
            }


def write_recording(output, records, *, detector_path_base=None):
    """Write session paths as supplied and optionally expand detector scan paths against their final folder."""
    if detector_path_base is not None:
        detector_path_base = detector_path_base.resolve()
    with (output / "frames.jsonl").open("x") as frames, (output / "scans.tsv").open("x", newline="") as manifest:
        writer = csv.writer(manifest, delimiter="\t", lineterminator="\n")
        writer.writerow(nusc.MANIFEST_COLUMNS)
        total = 0
        for record in records:
            matrix = rigid_transform(record["detector_from_lidar"])
            cloud = record["cloud"]
            if detector_path_base is not None:
                cloud = str(detector_path_base / cloud)
            if matrix[2, 3] <= 0 or any(ch in cloud for ch in "\r\n\t"):
                raise ValueError("The detector needs a positive mount height and a single-line scan path")
            writer.writerow((record["scene"], record["frame"], record["timestamp_ns"], 1,
                             cloud, *matrix[:3, :3].flat, *matrix[:3, 3]))
            frames.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
            total += 1
        if not total:
            raise ValueError("The recording contains no matching scans")
    return total


def ego_center_at_lidar_time(frame):
    if (frame.get("ego_timestamp_ns") != frame["timestamp_ns"] or "world_from_ego" not in frame
            or "world_from_lidar" not in frame):
        raise ValueError(f"Ego exclusion needs an ego and LiDAR pose at scan time: {frame['frame']}")
    lidar_from_ego = np.linalg.solve(rigid_transform(frame["world_from_lidar"]),
                                     rigid_transform(frame["world_from_ego"]))
    return lidar_from_ego[:3, 3]


def vehicle_box_contains_ego_xy(category, ego_center_lidar, center, orientation, dimensions):
    if ego_center_lidar is None or category not in ("car", "bus", "truck"):
        return False
    ego_in_box = orientation.T @ (ego_center_lidar - center)
    return np.all(np.abs(ego_in_box[:2]) <= .5 * np.asarray(dimensions[:2], dtype=float))


def teacher_scene(frame, detections, model, ego_center_lidar=None):
    raw_from_detector = np.linalg.inv(rigid_transform(frame["detector_from_lidar"]))
    boxes = []
    for index, row in enumerate(detections):
        label = int(row["class_id"])
        if not 0 <= label < len(DETECTOR_CLASSES):
            raise ValueError(f"Unknown LiDAR teacher class {label}")
        yaw = float(row["yaw"])
        rotation = np.array(((cos(yaw), -sin(yaw), 0), (sin(yaw), cos(yaw), 0), (0, 0, 1)))
        center = np.array([float(row[key]) for key in ("x", "y", "z")])
        center = raw_from_detector[:3, :3] @ center + raw_from_detector[:3, 3]
        orientation = raw_from_detector[:3, :3] @ rotation
        dimensions = [float(row[key]) for key in ("length", "width", "height")]
        category = DETECTOR_CLASSES[label]
        if vehicle_box_contains_ego_xy(category, ego_center_lidar, center, orientation, dimensions):
            continue
        boxes.append({
            "id": f"teacher-{index}", "class_name": category,
            "center": center.tolist(),
            "size": dimensions,
            "orientation_xyzw": _rotation_quaternion(orientation),
            "confidence": float(row["score"]),
        })
    return validate_scene({
        "schema_version": 1, "type": "SceneSnapshot", "scene_id": frame["frame"],
        "timestamp_ns": frame["timestamp_ns"], "timestamp_domain": frame["timestamp_domain"],
        "frame_id": "lidar_flu", "units": "meters", "source": "prediction",
        "provenance": {"producer": "LiDAR Studio benchmark", "model_id": model, "dataset_id": frame["dataset"]},
        "boxes": boxes,
    })


def save_preview(path, image_path, review):
    image = cv2.imread(str(image_path))
    if image is None or list(image.shape[:2][::-1]) != review["image_size"]:
        raise ValueError(f"Image missing or calibrated size differs: {image_path}")
    for item in review["candidates"]:
        for start, end in item["projection_edges_xy"]:
            cv2.line(image, tuple(map(round, start)), tuple(map(round, end)), (70, 225, 252), 1, cv2.LINE_AA)
        x, y, _, _ = map(round, item["bbox_xyxy"])
        label = f"{item['class_name']} {item['confidence']:.2f}"
        cv2.putText(image, label, (max(0, x), max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, .44, (12, 18, 25), 3, cv2.LINE_AA)
        cv2.putText(image, label, (max(0, x), max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, .44, (235, 247, 255), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), image):
        raise ValueError(f"Cannot write {path}")


def kitti_pose_tracks(records):
    samples = defaultdict(dict)
    for frame in records:
        if frame.get("dataset") != "kitti-raw" or "world_from_lidar" not in frame:
            continue
        poses = samples[frame["scene"], frame["timestamp_domain"]]
        stamp = frame["ego_timestamp_ns"]
        if stamp in poses:
            raise ValueError(f"Repeated KITTI pose timestamp in {frame['scene']}: {stamp}")
        poses[stamp] = rigid_transform(frame["world_from_lidar"])
    return {key: (sorted(poses), poses) for key, poses in samples.items()}


def lidar_pose_at(track, timestamp, max_gap_ns):
    times, poses = track
    if timestamp in poses:
        return poses[timestamp]
    right = bisect_left(times, timestamp)
    if right == 0 or right == len(times):
        return None
    before, after = times[right - 1:right + 1]
    if after - before > max_gap_ns:
        return None
    fraction = (timestamp - before) / (after - before)
    left, right = poses[before], poses[after]
    left_q = np.array(_rotation_quaternion(left[:3, :3]))
    right_q = np.array(_rotation_quaternion(right[:3, :3]))
    dot = float(left_q @ right_q)
    if dot < 0:
        dot, right_q = -dot, -right_q
    if dot > .9995:
        quaternion = (1 - fraction) * left_q + fraction * right_q
    else:
        angle = acos(dot)
        quaternion = (sin((1 - fraction) * angle) * left_q + sin(fraction * angle) * right_q) / sin(angle)
    translation = (1 - fraction) * left[:3, 3] + fraction * right[:3, 3]
    return transform(rotation_xyzw((quaternion / np.linalg.norm(quaternion)).tolist()), translation)


def world_lidar_at_scan(frame, kitti_tracks, max_gap_ns):
    if "world_from_lidar" not in frame:
        return None
    if frame.get("ego_timestamp_ns") == frame["timestamp_ns"]:
        return rigid_transform(frame["world_from_lidar"])
    if frame.get("dataset") != "kitti-raw":
        return None
    track = kitti_tracks.get((frame["scene"], frame["timestamp_domain"]))
    return lidar_pose_at(track, frame["timestamp_ns"], max_gap_ns) if track else None


def align_kitti_captures(group, max_gap_ns=250_000_000):
    """Align recorded ego poses and camera projection to each KITTI LiDAR sweep."""
    tracks = kitti_pose_tracks(group)
    for frame in group:
        track = tracks.get((frame["scene"], frame["timestamp_domain"]))
        scan_pose = world_lidar_at_scan(frame, tracks, max_gap_ns)
        if scan_pose is None or track is None:
            continue
        lidar_from_ego = np.linalg.solve(rigid_transform(frame["world_from_lidar"]),
                                        rigid_transform(frame["world_from_ego"]))
        cameras = []
        for camera in frame["cameras"]:
            pose = lidar_pose_at(track, camera["timestamp_ns"], max_gap_ns)
            if pose is None:
                continue
            mount = rigid_transform(camera["T_camera_source"])
            projection = mount @ np.linalg.solve(pose, scan_pose)
            cameras.append({**camera, "T_camera_lidar_same_time": mount.tolist(), "T_camera_source": projection.tolist()})
        if cameras:
            yield {**frame, "world_from_lidar": scan_pose.tolist(), "world_from_ego": (scan_pose @ lidar_from_ego).tolist(),
                   "ego_timestamp_ns": frame["timestamp_ns"], "cameras": cameras}


def benchmark_transforms(manifest, recording, records, processed):
    with manifest.open(newline="", encoding="utf-8") as source:
        rows = {}
        for row in csv.DictReader(source, delimiter="\t"):
            key = row["scene"], row["frame"]
            if key in rows:
                raise ValueError(f"Repeated scan in benchmark manifest: {key}")
            rows[key] = row
    if rows.keys() != processed:
        raise ValueError("The benchmark manifest does not match the completed detector scans")
    transforms = {}
    for frame in records:
        key = frame["scene"], frame["frame"]
        row = rows[key]
        if (row["keyframe"] != "1" or int(row["timestamp_ns"]) != frame["timestamp_ns"]
                or (manifest.parent / row["cloud"]).resolve() != (recording / frame["cloud"]).resolve()):
            raise ValueError(f"Benchmark keyframe does not match the prepared scan: {key}")
        rotation = [float(row[f"r{i}{j}"]) for i in range(3) for j in range(3)]
        # The benchmark rotates around the LiDAR origin and only adds mount height.
        # Horizontal calibration offsets are used by the evaluator in the ego frame.
        transforms[key] = rigid_transform(transform(rotation, (0., 0., float(row["tz"]))))
    return transforms


def project(recording, run, output, model, tolerance_ns, min_score, previews,
            compensate_ego_motion=False, max_pose_gap_ns=250_000_000, run_manifest=None,
            exclude_ego_vehicles=False, filter_snapshot=False):
    results = defaultdict(list)
    with (run / "detections.tsv").open(newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            results[(row["scene"], row["frame"])].append(row)
    with (run / "timings.tsv").open(newline="") as source:
        processed = {(row["scene"], row["frame"]) for row in csv.DictReader(source, delimiter="\t")
                     if row.get("detector_ms")}
    with (recording / "frames.jsonl").open() as frames:
        records = [json.loads(line) for line in frames]
    frame_keys = {(row["scene"], row["frame"]) for row in records}
    if (not records or not results.keys() <= processed or not frame_keys <= processed
            or (run_manifest is None and processed != frame_keys)):
        raise ValueError("The detector run and recording must contain the same processed scans")
    transforms = benchmark_transforms(run_manifest, recording, records, processed) if run_manifest else {}
    tracks = kitti_pose_tracks(records) if compensate_ego_motion else {}
    view_count = candidate_count = skipped = 0
    compensated = no_pose = 0
    removed_ego_boxes = 0
    ego_centers = {}
    if exclude_ego_vehicles:
        for frame in records:
            ego_centers[frame["scene"], frame["frame"]] = ego_center_at_lidar_time(frame)
    for frame in records:
        scene_id, token = frame["scene"], frame["frame"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", scene_id) or not re.fullmatch(r"[0-9a-f]+", token):
            raise ValueError("Invalid recording identifiers")
        key = scene_id, token
        detector_frame = dict(frame, detector_from_lidar=transforms[key]) if key in transforms else frame
        detections = results.get(key, ())
        if filter_snapshot:
            detections = [row for row in detections if float(row["score"]) >= min_score]
        scene = teacher_scene(detector_frame, detections, model, ego_centers.get(key))
        removed_ego_boxes += len(detections) - len(scene["boxes"])
        folder = output / scene_id / token
        folder.mkdir(parents=True)
        save_scene(folder / "scene.json", scene)
        compensate_kitti = compensate_ego_motion and frame["dataset"] == "kitti-raw"
        track = tracks.get((scene_id, frame["timestamp_domain"]))
        scan_pose = lidar_pose_at(track, frame["timestamp_ns"], max_pose_gap_ns) if track else None
        for camera in frame["cameras"]:
            name = camera["camera_id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError("Invalid camera channel")
            if abs(camera["timestamp_ns"] - frame["timestamp_ns"]) > tolerance_ns:
                skipped += 1
                continue
            camera_from_lidar = camera["T_camera_source"]
            if compensate_kitti and camera["timestamp_domain"] != frame["timestamp_domain"]:
                skipped += 1
                no_pose += 1
                continue
            if compensate_kitti and camera["timestamp_ns"] != frame["timestamp_ns"]:
                camera_pose = lidar_pose_at(track, camera["timestamp_ns"], max_pose_gap_ns) if track else None
                if scan_pose is None or camera_pose is None:
                    skipped += 1
                    no_pose += 1
                    continue
                camera_from_lidar = rigid_transform(camera_from_lidar) @ np.linalg.solve(camera_pose, scan_pose)
                compensated += 1
            review = project_teacher_boxes_to_camera(scene, camera["K"],
                T_camera_lidar=camera_from_lidar, image_size=camera["image_size"],
                calibrated=camera["calibrated"], calibration_id=camera["calibration_id"], camera_id=name,
                image_timestamp_ns=camera["timestamp_ns"], image_timestamp_domain=camera["timestamp_domain"],
                min_confidence=min_score, max_time_delta_ns=tolerance_ns)
            save_review(folder / f"{name}.json", review)
            if previews:
                save_preview(folder / f"{name}.jpg", camera["image"], review)
            view_count += 1
            candidate_count += len(review["candidates"])
    report = {"frames": len(records), "camera_views": view_count, "candidates": candidate_count,
              "skipped_camera_views": skipped}
    if compensate_ego_motion:
        report.update(ego_motion_compensated_views=compensated, missing_pose_views=no_pose)
    if exclude_ego_vehicles:
        report["ego_vehicle_boxes_removed"] = removed_ego_boxes
    return report


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive frame count")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-kitti", help="Download an aligned KITTI Raw clip from the official archive")
    fetch.add_argument("drive")
    fetch.add_argument("--output", required=True, type=Path)
    fetch.add_argument("--start", type=int, default=0)
    fetch.add_argument("--frames", type=positive, default=12)
    fetch.add_argument("--stride", type=positive, default=1, help="Step between downloaded synchronized frames")
    fetch.add_argument("--max-mb", type=positive, default=256)
    kitti = commands.add_parser("kitti", help="Index synchronized rectified KITTI Raw drives")
    kitti.add_argument("drives", nargs="+", type=Path)
    kitti.add_argument("--lidar-height", type=float, required=True, help="Ground height offset for the teacher in meters")
    kitti.add_argument("--align-captures", action="store_true", help="Interpolate ego poses at sensor captures and use time-aligned projections")
    nusc_parser = commands.add_parser("nuscenes", help="Index six-camera nuScenes keyframes by scene")
    nusc_parser.add_argument("root", type=Path)
    nusc_parser.add_argument("--version", choices=("v1.0-mini", "v1.0-trainval", "v1.0-test"), default="v1.0-mini")
    selected_scenes = nusc_parser.add_mutually_exclusive_group(required=True)
    selected_scenes.add_argument("--scene", action="append")
    selected_scenes.add_argument("--all-scenes", action="store_true", help="Index every scene in the selected release")
    for prepare in (kitti, nusc_parser):
        prepare.add_argument("--max-frames", type=positive, help="Limit each sequence for a quick check")
        prepare.add_argument("--output", required=True, type=Path)
    label = commands.add_parser("project", help="Project a completed LiDAR detector run into the cameras")
    label.add_argument("recording", type=Path)
    label.add_argument("run", type=Path)
    label.add_argument("--output", required=True, type=Path)
    label.add_argument("--model", required=True)
    label.add_argument("--max-skew-ms", type=int, choices=range(0, 1001), metavar="0..1000", default=50)
    label.add_argument("--min-score", type=float, default=.35)
    label.add_argument("--previews", action="store_true")
    label.add_argument("--run-manifest", type=Path, help="Use a completed benchmark's frames.tsv to link its camera keyframes")
    label.add_argument("--exclude-ego-vehicles", action="store_true", help="Exclude vehicle boxes whose footprint contains the recorded ego origin")
    label.add_argument("--compensate-ego-motion", action="store_true", help="Align KITTI projections to the camera exposure time")
    label.add_argument("--max-pose-gap-ms", type=int, choices=range(1, 1001), metavar="1..1000", default=250)
    args = parser.parse_args()
    try:
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=args.command == "fetch-kitti")
        if args.command == "fetch-kitti":
            if args.start < 0:
                raise ValueError("Start frame must be nonnegative")
            budget = Budget(args.output / "download-ledger.json", args.max_mb * 1_000_000)
            path = fetch_kitti(args.drive, args.output, args.start, args.frames, budget, args.stride)
            report = {"drive": str(path), "frames": args.frames, "start": args.start, "stride": args.stride}
        elif args.command == "project":
            if not 0 <= args.min_score <= 1:
                raise ValueError("Score must be between 0 and 1")
            report = project(args.recording, args.run, args.output, args.model,
                             args.max_skew_ms * 10**6, args.min_score, args.previews,
                             args.compensate_ego_motion, args.max_pose_gap_ms * 10**6, args.run_manifest, args.exclude_ego_vehicles)
        elif args.command == "kitti":
            if not 0 < args.lidar_height < 10:
                raise ValueError("Mount height must be between 0 and 10 meters")
            groups = (kitti_frames(drive.resolve(), args.output, args.max_frames, args.lidar_height) for drive in args.drives)
            frames = (frame for group in groups for frame in (align_kitti_captures(list(group)) if args.align_captures else group))
            report = {"frames": write_recording(args.output, frames)}
        else:
            frames = nusc_frames(args.root.resolve(), args.version, args.scene, args.max_frames)
            report = {"frames": write_recording(args.output, frames)}
        print(json.dumps(report))
    except (OSError, ValueError, IndexError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Perception Studio: {error}\n")


if __name__ == "__main__":
    main()
