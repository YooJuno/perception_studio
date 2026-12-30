"""Prepare the official Audi A2D2 preview as calibrated Studio recordings."""

from collections import defaultdict
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import TemporaryDirectory

import cv2
import ijson
import numpy as np

if __package__:
    from .recording_progress import report_progress
    from .nuscenes_download import download, install_lock
    from .perception_data import write_recording
else:
    from recording_progress import report_progress
    from nuscenes_download import download, install_lock
    from perception_data import write_recording


SOURCE = "https://aev-autonomous-driving-dataset.s3.eu-central-1.amazonaws.com"
ARCHIVE = "a2d2-preview.tar"
ARCHIVE_BYTES = 4_633_241_600
PUBLISHED_MD5 = "91d2be900c07e857845f9701e8dec270"
CALIBRATION_SHA256 = "ffec04167050b9c0397121720b8f0bad2cacee83d03c1b7e864619394629c8d2"
SCENES = ("20180810_150607", "20190401_121727", "20190401_145936")
CHANNELS = ("front_center", "front_left", "front_right", "side_left", "side_right", "rear_center")
DATASET = "a2d2-preview"
CLOCK = "a2d2_camera_clock"
LIDAR_CLOCK_OFFSET_US = 37_000_000
PAIR_LIMIT_US = 18_000
OPTICAL_FROM_FLU = np.array([[0., -1., 0., 0.], [0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]])


def verify_archive(path):
    report_progress("Verifying archive")
    if path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("Audi A2D2 preview archive has an unexpected size.")
    with path.open("rb") as stream:
        digest = file_digest(stream, "md5").hexdigest()
    if digest != PUBLISHED_MD5:
        raise ValueError("Audi A2D2 preview archive does not match the published checksum.")


def source_files(root):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive, calibration = raw / ARCHIVE, raw / "cams_lidars.json"
    if not archive.is_file():
        pending = archive.with_suffix(".tar.part")
        if not pending.is_file() or pending.stat().st_size != ARCHIVE_BYTES:
            download(pending, f"{SOURCE}/{ARCHIVE}", label="Audi A2D2 preview", max_bytes=ARCHIVE_BYTES)
        verify_archive(pending)
        pending.replace(archive)
        pending.with_suffix(pending.suffix + ".json").unlink(missing_ok=True)
    else:
        verify_archive(archive)
    if not calibration.is_file():
        pending = calibration.with_suffix(".json.part")
        download(pending, f"{SOURCE}/cams_lidars.json", label="A2D2 camera calibration", max_bytes=32_768)
        if sha256(pending.read_bytes()).hexdigest() != CALIBRATION_SHA256:
            raise ValueError("Audi A2D2 camera calibration differs from the published preview configuration.")
        pending.replace(calibration)
        pending.with_suffix(pending.suffix + ".json").unlink(missing_ok=True)
    config = calibration.read_bytes()
    if sha256(config).hexdigest() != CALIBRATION_SHA256:
        raise ValueError("Audi A2D2 camera calibration differs from the published preview configuration.")
    return archive, json.loads(config)


def rigid_view(view):
    x = np.asarray(view["x-axis"], dtype=float)
    y = np.asarray(view["y-axis"], dtype=float)
    xyz = np.asarray(view["origin"], dtype=float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (x, y, xyz)) or np.linalg.norm(x) < 1.e-8:
        raise ValueError("Invalid A2D2 sensor axes.")
    x = x / np.linalg.norm(x)
    y = y - np.dot(x, y) * x
    if np.linalg.norm(y) < 1.e-8:
        raise ValueError("Invalid A2D2 sensor axes.")
    y = y / np.linalg.norm(y)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((x, y, np.cross(x, y)))
    matrix[:3, 3] = xyz
    return matrix


def apply(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def sensor_groups(source, members, scene):
    channels = defaultdict(list)
    group = scene.replace("_", "")
    for name, member in members.items():
        if not name.startswith(group + "_camera_") or not name.endswith(".json"):
            continue
        metadata = json.load(source.extractfile(member))
        name = metadata["cam_name"]
        image, cloud = metadata["image_png"], metadata["pcld_npz"]
        if name not in CHANNELS or not image.startswith(group) or not cloud.startswith(group):
            raise ValueError("A2D2 camera metadata references a different recording.")
        if image in members and cloud in members:
            channels[name].append(metadata)
    for sequence in channels.values():
        sequence.sort(key=lambda capture: capture["cam_tstamp"])
    used = set()
    for front in channels["front_center"]:
        bundle = [front]
        for channel in CHANNELS[1:]:
            sequence = channels[channel]
            if not sequence:
                continue
            nearest = min(sequence, key=lambda meta: abs(meta["cam_tstamp"] - front["cam_tstamp"]))
            if abs(nearest["cam_tstamp"] - front["cam_tstamp"]) <= PAIR_LIMIT_US and nearest["image_png"] not in used:
                used.add(nearest["image_png"])
                bundle.append(nearest)
        if len(bundle) >= 3:
            yield bundle


def can_signals(stream, first, last):
    names = {"vehicle_speed": ("Unit_KiloMeterPerHour", 1. / 3.6),
             "angular_velocity_omega_z": ("Unit_DegreOfArcPerSecon", np.pi / 180.)}
    units, observations = {}, defaultdict(list)
    row = []
    for prefix, event, value in ijson.parse(stream, use_float=True):
        name, _, field = prefix.partition(".")
        if name not in names:
            continue
        if field == "unit" and event == "string":
            units[name] = value
        elif field == "values.item" and event == "start_array":
            row = []
        elif field == "values.item.item" and event == "number":
            row.append(value)
        elif field == "values.item" and event == "end_array":
            if len(row) != 2 or type(row[0]) is not int:
                raise ValueError(f"Invalid A2D2 CAN sample: {name}")
            stamp, observed = row
            if first - 500_000 <= stamp <= last + 500_000:
                observations[name].append((stamp, observed))
    data = {}
    for key, (unit, scale) in names.items():
        if units.get(key) != unit:
            raise ValueError(f"A2D2 CAN channel uses an unexpected unit: {key}")
        values = sorted((stamp, value * scale) for stamp, value in observations[key])
        if not values or values[0][0] > first or values[-1][0] < last:
            raise ValueError(f"A2D2 CAN data does not bracket the recording: {key}")
        times, observed = map(np.asarray, zip(*values))
        if not np.isfinite(observed).all() or np.any(np.diff(times) <= 0) or np.max(np.diff(times)) > 200_000:
            raise ValueError(f"Invalid A2D2 CAN timing: {key}")
        data[key] = times, observed
    return data


def ego_poses(stamps, signals):
    first, last = min(stamps), max(stamps)
    grid = np.unique(np.concatenate([stamps, *(times[(times >= first) & (times <= last)] for times, _ in signals.values())]))
    dt = np.diff(grid) * 1.e-6
    speed = np.interp(grid, *signals["vehicle_speed"])
    gyro = np.interp(grid, *signals["angular_velocity_omega_z"])
    yaw = np.r_[0., np.cumsum((gyro[1:] + gyro[:-1]) * .5 * dt)]
    midpoint_yaw = (yaw[1:] + yaw[:-1]) * .5
    length = (speed[1:] + speed[:-1]) * .5 * dt
    xy = np.column_stack([np.r_[0., np.cumsum(np.cos(midpoint_yaw) * length)],
                          np.r_[0., np.cumsum(np.sin(midpoint_yaw) * length)]])
    poses = {}
    for stamp, index in zip(stamps, np.searchsorted(grid, stamps), strict=True):
        heading = yaw[index]
        pose = np.eye(4)
        pose[:2, :2] = [[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]]
        pose[:2, 3] = xy[index]
        poses[int(stamp)] = pose
    return poses


def raw_view(source, member, intrinsics, stamp):
    if not 0 < member.size < 16 * 1024**2:
        raise ValueError("Unexpected A2D2 LiDAR view size.")
    with np.load(BytesIO(source.extractfile(member).read()), allow_pickle=False) as loaded:
        legacy = "pcloud_points" in loaded.files
        points = np.asarray(loaded["pcloud_points" if legacy else "points"])
        prefix = "pcloud_attr." if legacy else ""
        attributes = {key: loaded[prefix + key].reshape(-1) for key in ("row", "col", "timestamp", "reflectance")}
    if (points.ndim != 2 or points.shape[1] != 3 or not 100 < len(points) < 600_000
            or any(len(values) != len(points) for values in attributes.values()) or not np.isfinite(points).all()):
        raise ValueError("A2D2 returned an invalid registered LiDAR view.")
    keep = points[:, 0] > .1
    xyz = points[keep]
    u = -xyz[:, 1] / xyz[:, 0] * intrinsics[0, 0] + intrinsics[0, 2]
    v = -xyz[:, 2] / xyz[:, 0] * intrinsics[1, 1] + intrinsics[1, 2]
    pixel = np.hypot(u - attributes["col"][keep], v - attributes["row"][keep])
    p95 = float(np.percentile(pixel, 95))
    offset = attributes["timestamp"][keep].astype("int64") + LIDAR_CLOCK_OFFSET_US - stamp
    clock_p95 = float(np.percentile(np.abs(offset), 95))
    reflectance = np.asarray(attributes["reflectance"][keep], dtype=float)
    if not np.isfinite([p95, clock_p95]).all() or p95 > .75 or clock_p95 > 250_000 or not np.isfinite(reflectance).all():
        raise ValueError("A2D2 view does not agree with the recorded projection or sensor clock.")
    return xyz, reflectance, p95, clock_p95


def rectification(config):
    result = {}
    for name in CHANNELS:
        camera = config["cameras"][name]
        size = tuple(camera["Resolution"])
        k = np.asarray(camera["CamMatrix"])
        raw = np.asarray(camera["CamMatrixOriginal"])
        distortion = np.asarray(camera["Distortion"])
        remap = cv2.fisheye.initUndistortRectifyMap if camera["Lens"] == "Fisheye" else cv2.initUndistortRectifyMap
        result[name] = size, k, remap(raw, distortion, np.eye(3), k, size, cv2.CV_16SC2)
    return result


def prepare_scene(source, members, scene, config, output):
    bundles = list(sensor_groups(source, members, scene))
    stamps = [meta["cam_tstamp"] for bundle in bundles for meta in bundle]
    if len(bundles) < 5:
        raise ValueError(f"The preview does not contain a synchronized window for {scene}.")
    compact = scene.replace("_", "")
    with source.extractfile(members[f"bus_signals_{compact}.json"]) as stream:
        poses = ego_poses(stamps, can_signals(stream, min(stamps), max(stamps)))
    calibration = rectification(config)
    ego_from_cloud = np.eye(4)
    ego_from_cloud[:3, 3] = config["cameras"]["front_center"]["view"]["origin"]
    cloud_from_ego = np.linalg.inv(ego_from_cloud)
    ego_limits = config["vehicle"]["ego-dimensions"]
    bounds = np.array([ego_limits[f"{axis}-range"] for axis in "xyz"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".a2d2-", dir=output.parent) as directory:
        stage = Path(directory) / "recording"
        (stage / "scans").mkdir(parents=True)
        (stage / "cameras").mkdir()
        for name in CHANNELS:
            (stage / "cameras" / name).mkdir()
        records = []
        pixel_p95, residual_p95, camera_total = [], [], 0
        for bundle in bundles:
            stamp = bundle[0]["cam_tstamp"]
            anchor = poses[stamp]
            world_from_cloud = anchor @ ego_from_cloud
            token = str(stamp)
            views, blocks = [], []
            for meta in bundle:
                channel = meta["cam_name"]
                capture = meta["cam_tstamp"]
                if meta["image_zoom"] != 1.:
                    raise ValueError("Zoomed A2D2 frames require a separate camera model.")
                size, k, maps = calibration[channel]
                image_member = members[meta["image_png"]]
                if not 0 < image_member.size < 20 * 1024**2:
                    raise ValueError("Unexpected A2D2 camera image size.")
                image = cv2.imdecode(np.frombuffer(source.extractfile(image_member).read(), np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != size[::-1]:
                    raise ValueError("A2D2 image dimensions differ from the sensor calibration.")
                camera_path = Path("cameras") / channel / f"{capture}.jpg"
                if not cv2.imwrite(str(stage / camera_path), cv2.remap(image, *maps, cv2.INTER_LINEAR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 96]):
                    raise OSError("Could not write the rectified A2D2 image.")
                xyz, intensity, p95, time = raw_view(source, members[meta["pcld_npz"]], k, capture)
                pixel_p95.append(p95)
                residual_p95.append(time)
                ego_from_view = rigid_view(meta["pcld_view"])
                in_ego = apply(xyz, ego_from_view)
                keep = ~((in_ego >= bounds[:, 0]) & (in_ego <= bounds[:, 1])).all(axis=1)
                cloud_from_capture = np.linalg.solve(world_from_cloud, poses[capture])
                blocks.append(np.column_stack((apply(in_ego[keep], cloud_from_capture), intensity[keep])))
                optical_from_ego = OPTICAL_FROM_FLU @ np.linalg.inv(ego_from_view)
                camera_total += 1
                views.append(dict(camera_id=channel, calibration_id=f"{CALIBRATION_SHA256[:12]}/{channel}",
                                  image=camera_path.as_posix(), calibrated=True, K=k.tolist(), image_size=size,
                                  timestamp_ns=capture * 1000, timestamp_domain=CLOCK,
                                  T_camera_source=(optical_from_ego @ np.linalg.inv(cloud_from_capture)).tolist(),
                                  T_camera_lidar_same_time=(optical_from_ego @ ego_from_cloud).tolist()))
            points = np.concatenate(blocks)
            _, keep = np.unique(np.floor(points[:, :3] * 40.).astype("int32"), return_index=True, axis=0)
            points = points[np.sort(keep)]
            if len(points) < 1000 or not np.isfinite(points).all():
                raise ValueError("A2D2 surround cloud has too few valid returns.")
            cloud = f"scans/{token}.bin"
            np.asarray(points, dtype="<f4").tofile(stage / cloud)
            records.append(dict(dataset=DATASET, scene=scene, frame=token, timestamp_ns=stamp * 1000, timestamp_domain=CLOCK,
                                ego_timestamp_ns=stamp * 1000, ego_timestamp_domain=CLOCK, lidar=cloud, cloud=cloud,
                                world_from_ego=anchor.tolist(), world_from_lidar=world_from_cloud.tolist(),
                                detector_from_lidar=ego_from_cloud.tolist(), cameras=views))
            report_progress("Synchronizing", len(records), len(bundles), "frames")
            if len(records) % 10 == 0 or len(records) == len(bundles):
                print(f"Audi A2D2 {scene} · {len(records)} / {len(bundles)} synchronized bundles", flush=True)
        count = write_recording(stage, records, detector_path_base=output)
        receipt = dict(type="AudiA2D2PreviewRecording", schema_version=1, scene=scene, frames=count,
                       source=f"{SOURCE}/{ARCHIVE}", archive_md5=PUBLISHED_MD5, calibration_sha256=CALIBRATION_SHA256,
                       split="unannotated", camera_views=camera_total, rectified_jpeg_quality=96,
                       ego_pose="local planar integration of recorded CAN speed and yaw rate",
                       clock="front-center camera registration time and verified CAN clock",
                       raw_lidar_clock_offset_us=LIDAR_CLOCK_OFFSET_US, max_view_p95_time_residual_us=max(residual_p95),
                       max_view_p95_projection_px=max(pixel_p95))
        (stage / "source.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)


def prepare_a2d2(datasets):
    root = datasets / "a2d2"
    root.mkdir(parents=True, exist_ok=True)
    recordings = root / "recordings"
    with install_lock(root / ".preview.lock", wait=True):
        outputs = {scene: recordings / scene for scene in SCENES}
        missing = [scene for scene, output in outputs.items() if not (output / "frames.jsonl").is_file()]
        if missing:
            for scene in missing:
                if outputs[scene].exists():
                    raise ValueError(f"Incomplete recording at {outputs[scene]}")
            archive, config = source_files(root)
            report_progress("Reading camera and LiDAR files")
            cv2.setNumThreads(1)
            with tarfile.open(archive, mode="r:") as source:
                members = {}
                for member in source:
                    path = PurePosixPath(member.name)
                    if member.isfile() and len(path.parts) >= 3 and path.parts[0] == "camera_lidar":
                        if path.name in members:
                            raise ValueError("Repeated A2D2 sample in the preview archive.")
                        members[path.name] = member
                for scene in missing:
                    prepare_scene(source, members, scene, config, outputs[scene])
    return outputs["20190401_121727"] / "frames.jsonl"
