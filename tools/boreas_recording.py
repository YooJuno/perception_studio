"""Prepare annotated Boreas-Objects training windows from the public Boreas S3 bucket."""

import argparse
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from math import cos, sin
from pathlib import Path
import shutil
import ssl
import struct
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import certifi
import numpy as np

if __package__:
    from .recording_progress import report_progress
    from .perception_data import driving_ego_pose, rectified_camera, save_scene, transform
else:
    from recording_progress import report_progress
    from perception_data import driving_ego_pose, rectified_camera, save_scene, transform

BASE = "https://boreas.s3.us-west-2.amazonaws.com/"
SEQUENCE = "boreas-objects-v1"
CLOCK = "boreas_unix"
# Training windows from pyboreas/data/splits.py, 8e100ff82ecd4992511da61b016398dbd230f205.
WINDOWS = {
    "long-71s": (1598989321106021, 1598989392972662),
    "long-59s": (1598989516069069, 1598989574765082),
}
TLS = ssl.create_default_context(cafile=certifi.where())


def download(key, local):
    if local.is_file() and local.stat().st_size:
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(BASE + key, context=TLS, timeout=25) as source:
                payload = source.read(24 * 1024 * 1024)
                if len(payload) != int(source.headers["Content-Length"]) or not payload:
                    raise ValueError(f"Incomplete Boreas object: {key}")
            with tempfile.NamedTemporaryFile(dir=local.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
            try:
                temporary.replace(local)
            finally:
                temporary.unlink(missing_ok=True)
            return local
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(.3 * (attempt + 1))


def labelled_times(start, end):
    prefix = f"{SEQUENCE}/labels_detection/"
    query = {"list-type": 2, "prefix": prefix, "start-after": f"{prefix}{start - 1}.txt"}
    times = []
    while True:
        with urlopen(BASE + "?" + urlencode(query), context=TLS, timeout=25) as response:
            listing = ET.fromstring(response.read())
        for item in listing.findall("{*}Contents"):
            key = item.findtext("{*}Key")
            if not key.endswith(".txt"):
                continue
            stamp = int(Path(key).stem)
            if stamp > end:
                return times
            if start <= stamp:
                times.append(stamp)
        token = listing.findtext("{*}NextContinuationToken")
        if not token:
            return times
        query["continuation-token"] = token


def poses(csv_path):
    """Boreas sensor to ENU, using pyboreas' passive R_x R_y R_z convention."""
    result = {}
    with csv_path.open(newline="") as source:
        reader = csv.DictReader(source)
        time_column = next((name for name in ("ROSTime", "GPSTime") if name in (reader.fieldnames or [])), None)
        if time_column is None:
            raise ValueError(f"Missing Boreas timestamp column in {csv_path}")
        for row in reader:
            roll, pitch, heading = (float(row[k]) for k in ("roll", "pitch", "heading"))
            rx = ((1, 0, 0), (0, cos(roll), sin(roll)), (0, -sin(roll), cos(roll)))
            ry = ((cos(pitch), 0, -sin(pitch)), (0, 1, 0), (sin(pitch), 0, cos(pitch)))
            rz = ((cos(heading), sin(heading), 0), (-sin(heading), cos(heading), 0), (0, 0, 1))
            stamp = int(row[time_column])
            if stamp in result:
                raise ValueError(f"Repeated Boreas sensor timestamp {stamp} in {csv_path}")
            result[stamp] = transform(np.asarray(rx) @ ry @ rz,
                                      [float(row[k]) for k in ("easting", "northing", "altitude")])
    return result


def calibration(matrix_path):
    matrix = np.loadtxt(matrix_path)
    # The published extrinsics are rounded to four decimals.
    u, _, vh = np.linalg.svd(matrix[:3, :3])
    rotation = u @ vh
    if np.linalg.det(rotation) < 0 or np.linalg.norm(matrix[:3, :3] - rotation) > .001:
        raise ValueError(f"Invalid Boreas extrinsic: {matrix_path}")
    return transform(rotation, matrix[:3, 3])


def image_size(image):
    with image.open("rb") as source:
        header = source.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Invalid Boreas PNG: {image}")
    return struct.unpack(">II", header[16:24])


def boxes(label_file):
    for line in label_file.read_text().splitlines():
        columns = line.split()
        if not columns:
            continue
        yaw = -float(columns[8])
        yield {"id": columns[0], "class_name": columns[1].lower(), "size": list(map(float, columns[2:5])),
               "center": list(map(float, columns[5:8])), "orientation_xyzw": [0, 0, sin(yaw/2), cos(yaw/2)]}


def fill_annotation_gaps(labelled, scan_times):
    """Retain the original labelled frames and fill longer gaps near 5 Hz."""
    selected = [labelled[0]]
    for left, right in zip(labelled, labelled[1:]):
        previous = left
        if right - left > 450_000:
            for stamp in scan_times[bisect_right(scan_times, left):bisect_left(scan_times, right)]:
                if stamp - previous >= 175_000 and right - stamp >= 90_000:
                    selected.append(stamp)
                    previous = stamp
        selected.append(right)
    return selected


def prepare(window, cache, output, max_frames=None, *, continuous=False, detector_height=None):
    if detector_height is not None and not 0 < detector_height < 10:
        raise ValueError("Use a detector mount height between 0 and 10 meters.")
    local = cache / SEQUENCE

    def fetch(relative):
        return download(f"{SEQUENCE}/{relative}", local / relative)

    if output.exists():
        raise ValueError(f"Prepared output already exists: {output}")
    report_progress("Reading frame list")
    labelled = labelled_times(*WINDOWS[window])
    if not labelled:
        raise ValueError("No annotated Boreas frames in the selected window")
    scene = f"boreas-objects-{window}"
    lidar = poses(fetch("applanix/lidar_poses.csv"))
    times = (fill_annotation_gaps(labelled, sorted(lidar)) if continuous else labelled)[:max_frames]
    labelled = set(labelled)
    camera = poses(fetch("applanix/camera_poses.csv"))
    camera_times = sorted(camera)
    intrinsic = np.loadtxt(fetch("calib/P_camera.txt"))[:3, :3]
    camera_mount = calibration(fetch("calib/T_camera_lidar.txt"))
    lidar_from_ego = np.linalg.inv(calibration(fetch("calib/T_applanix_lidar.txt")))
    origin = lidar[times[0]][:3, 3].copy()
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))

    def convert(stamp):
        right = bisect_left(camera_times, stamp)
        exposure = min(camera_times[max(0, right - 1):right + 1], key=lambda value: abs(value - stamp))
        if abs(exposure - stamp) > 50_000:
            raise ValueError(f"No Boreas exposure within 50 ms of LiDAR frame {stamp}")
        camera_from_scan = np.linalg.solve(camera[exposure], lidar[stamp])
        # Validate optical axes and ensure the two poses agree with the static calibration.
        if (np.linalg.norm(camera_from_scan[:3, :3] - camera_mount[:3, :3]) > .10 or
                np.linalg.norm(camera_from_scan[:3, 3] - camera_mount[:3, 3]) > 1.8):
            raise ValueError(f"Boreas sensor poses disagree with the published camera mount at {stamp}")
        image = fetch(f"camera/{exposure}.png")
        raw = fetch(f"lidar/{stamp}.bin")
        scan_path = Path("scans") / f"{stamp}.bin"
        data = np.fromfile(raw, dtype="<f4").reshape(-1, 6)
        if not len(data):
            raise ValueError(f"Empty Boreas LiDAR frame: {raw}")
        data[:, :4].tofile(staging / scan_path)

        stamp_ns = stamp * 1000
        world_from_scan = lidar[stamp].copy()
        world_from_scan[:3, 3] -= origin
        frame = {"dataset": SEQUENCE, "scene": scene, "frame": str(stamp), "timestamp_ns": stamp_ns,
                 "timestamp_domain": CLOCK, "lidar": scan_path.as_posix(),
                 "ego_timestamp_ns": stamp_ns, "world_from_lidar": world_from_scan.tolist(),
                 "world_from_ego": driving_ego_pose(SEQUENCE, world_from_scan, world_from_scan @ lidar_from_ego).tolist(),
                 "cameras": [rectified_camera("CAM_FRONT", f"{SEQUENCE}/P_camera", image,
                                              exposure * 1000, CLOCK, intrinsic, image_size(image), camera_from_scan)]}
        if detector_height is not None:
            frame["detector_from_lidar"] = transform(np.eye(3), (0, 0, detector_height)).tolist()
        if stamp in labelled:
            label = fetch(f"labels_detection/{stamp}.txt")
            save_scene(staging / "labels" / scene / str(stamp) / "scene.json", {
                "schema_version": 1, "type": "SceneSnapshot", "scene_id": str(stamp), "timestamp_ns": stamp_ns,
                "timestamp_domain": CLOCK, "frame_id": "lidar_flu", "units": "meters", "source": "ground_truth",
                "provenance": {"producer": "Boreas 3D annotations", "dataset_id": SEQUENCE,
                               "annotation_origin": "dataset"}, "boxes": list(boxes(label)),
            })
        return frame

    try:
        (staging / "scans").mkdir()
        with (staging / "frames.jsonl").open("w") as manifest, ThreadPoolExecutor(max_workers=8) as pool:
            for index, frame in enumerate(pool.map(convert, times), 1):
                manifest.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
                report_progress("Preparing recording", index, len(times), "frames")
                if index % 25 == 0:
                    print(f"{scene}: {index}/{len(times)}", flush=True)
        summary = {"dataset": SEQUENCE, "window_us": list(WINDOWS[window]), "frames": len(times),
                   "labeled_frames": sum(stamp in labelled for stamp in times), "source": BASE + SEQUENCE,
                   "duration_seconds": (times[-1]-times[0])/1e6}
        if detector_height is not None:
            summary["detector_mount_height_m"] = detector_height
        (staging / "source.json").write_text(json.dumps(summary, indent=2) + "\n")
        staging.rename(output)
    finally:
        if staging.is_dir():
            shutil.rmtree(staging)
    return {**summary, "manifest": str(output / "frames.jsonl")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=WINDOWS)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--continuous", action="store_true", help="Fill annotation gaps with unlabeled sensor frames")
    parser.add_argument("--detector-height", type=float, help="Mount height in meters used for CenterPoint research runs")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    try:
        print(json.dumps(prepare(args.window, args.cache.resolve(), args.output.resolve(),
                                 args.max_frames, continuous=args.continuous, detector_height=args.detector_height)))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Möbius: {error}\n")


if __name__ == "__main__":
    main()
