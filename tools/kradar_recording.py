"""Import KAIST AVELab's public K-Radar example pair. One static bundle, no independent exposure clock."""
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .recording_progress import report_progress
    from .perception_data import write_recording
else:
    from recording_progress import report_progress
    from perception_data import write_recording


REVISION = "f90c28993d1757ce0236632b4d912c92a14976b2"
SOURCE = "https://github.com/kaist-avelab/K-Radar"
FILES = {
    "imgs/frame/img_example.png": (1225660, "83f0747b709fe33bd16b17efc4322382849d656e9fca573b32e47ca4d7effe7b"),
    "imgs/frame/label_example.txt": (1267, "e2688678191727ac0f397b32807f38707480df09fd0edc022b1816459915da26"),
    "imgs/frame/pc_example.pcd": (6155293, "b90327ee46064da2ed24e279c9390b84ab55cc636d4b82329b8641e8e3a513ef"),
    "cam_calib/common/cam_front0.yml": (360, "da9dfa1824c45f86e33d8af6434e754be59e26c9f286b9817a52323e2d80c08e"),
    "cam_calib/common/cam_front1.yml": (372, "f36d45bb66d19a215aaa6e87f28c1b3e6c117620408bb1ede6d4aee5a5ab6182"),
}
DATASET = "k-radar-frame"
CLOCK = "kradar_annotation_bundle"


def download(name):
    size, digest = FILES[name]
    url = f"https://raw.githubusercontent.com/kaist-avelab/K-Radar/{REVISION}/resources/{name}"
    with urlopen(url, timeout=45) as response:
        raw = response.read(size+1)
    if len(raw) != size or sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected K-Radar resource: {name}")
    return raw


def keyframe(header):
    match = re.fullmatch(r"\* idx\(tesseract_os2-64_cam-front_os1-128_cam-lrr\)="
                         r"\d+_(\d+)_(\d+)_\d+_\d+, timestamp=(\d+\.\d{1,9})", header.strip())
    if not match:
        raise ValueError("Invalid K-Radar frame indices")
    lidar, camera, stamp = match.groups()
    return lidar, camera, int(Decimal(stamp)*1_000_000_000)


def scan(data):
    stream = BytesIO(data)
    fields = {}
    for _ in range(15):
        row = stream.readline().decode("ascii").split()
        if not row or row[0] == "#":
            continue
        fields[row[0]] = row[1:]
        if row[0] == "DATA":
            break
    if (fields.get("DATA") != ["ascii"] or fields.get("FIELDS", [])[:4] != ["x", "y", "z", "intensity"]
            or fields.get("POINTS") != ["131072"]):
        raise ValueError("Expected a 64 × 2048 Ouster scan")
    points = np.loadtxt(stream, dtype="<f4", usecols=(0, 1, 2, 3))
    if points.shape != (131072, 4) or not np.isfinite(points).all():
        raise ValueError("Incomplete K-Radar scan")
    # The example includes empty beams at the origin and close returns from the sensor platform.
    points = points[np.linalg.norm(points[:, :3], axis=1) > .8]
    road = (points[:, 0] > 4) & (points[:, 0] < 15) & (np.abs(points[:, 1]) < 3) & (points[:, 2] < -1)
    if road.sum() < 100:
        raise ValueError("Not enough pavement returns to establish the local frame")
    height = -float(np.median(points[road, 2]))
    if not 1.1 < height < 2.5:
        raise ValueError("Unexpected K-Radar sensor height")
    return points, height


def rectify(pixels, config):
    # The pinned common calibration files are scalar key/value tables. The other
    # calibration directory contains serialized Python objects and is never read.
    params = {}
    for line in config.decode("ascii").splitlines():
        if line.strip():
            key, value = line.split(":", 1)
            params[key.strip()] = float(value)
    w, h = int(params["img_size_w"]), int(params["img_size_h"])
    if pixels.shape != (h, w, 3) or (w, h) != (1280, 720):
        raise ValueError("K-Radar front camera size mismatch")
    k = np.array([[params["fx"], 0., params["px"]], [0., params["fy"], params["py"]], [0., 0., 1.]])
    d = np.array([params[f"k{i}"] for i in range(1, 6)])
    mount = np.eye(4)
    angles = [params[a+"_ldr2cam"] for a in ("yaw", "pitch", "roll")]
    mount[:3, :3] = Rotation.from_euler("zyx", angles, degrees=True).as_matrix()
    mount[:3, 3] = [params[a+"_ldr2cam"] for a in "xyz"]
    if not np.isfinite(mount).all() or not np.isfinite(k).all() or not np.isfinite(d).all():
        raise ValueError("Invalid K-Radar calibration")
    rectified = cv2.getOptimalNewCameraMatrix(k, d, (w, h), alpha=0.)[0]
    return cv2.undistort(pixels, k, d, None, rectified), rectified, mount


def prepare_kradar(output):
    print("KAIST K-Radar · 전방 카메라 두 대와 OS2-64 한 프레임", flush=True)
    received = 0
    total = sum(size for size, _ in FILES.values())

    def fetch(name):
        nonlocal received
        data = download(name)
        received += len(data)
        report_progress("Downloading", received, total)
        return data

    lidar, cam, stamp = keyframe(fetch("imgs/frame/label_example.txt").decode("ascii").splitlines()[0])
    points, height = scan(fetch("imgs/frame/pc_example.pcd"))
    raw = np.frombuffer(fetch("imgs/frame/img_example.png"), dtype=np.uint8)
    pair = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if pair is None or pair.shape != (720, 2560, 3):
        raise ValueError("Missing K-Radar stereo image")
    with TemporaryDirectory(prefix=".kradar-", dir=output.parent) as temp:
        stage = Path(temp)
        cloud = f"os2-64-{lidar}.bin"
        points.astype("<f4").tofile(stage / cloud)
        cameras = []
        for i, original in enumerate(np.hsplit(pair, 2)):
            key = f"cam_front{i}"
            pixels, k, mount = rectify(original, fetch(f"cam_calib/common/{key}.yml"))
            filename = f"{key}-{cam}.png"
            ok, encoded = cv2.imencode(".png", pixels)
            if not ok:
                raise ValueError("Failed to encode the rectified view")
            (stage / filename).write_bytes(encoded.tobytes())
            cameras.append(dict(camera_id=("CAM_FRONT", "CAM_FRONT_1")[i], image=filename, calibrated=True,
                                calibration_id=f"{REVISION[:12]}/{key}", image_size=[1280,720], K=k.tolist(),
                                timestamp_ns=stamp, timestamp_domain=CLOCK, T_camera_source=mount.tolist(),
                                T_camera_lidar_same_time=mount.tolist()))
        ground_from_sensor = np.eye(4)
        ground_from_sensor[2,3] = height
        # A local, stationary origin for this one frame. The common stamp is the
        # annotation bundle time, never an independently measured camera offset.
        record = dict(dataset=DATASET, scene="K-Radar", frame=f"os2-{lidar}-cam-{cam}", timestamp_ns=stamp,
                      timestamp_domain=CLOCK, ego_timestamp_ns=stamp, ego_timestamp_domain=CLOCK, cameras=cameras,
                      world_from_ego=np.eye(4).tolist(), world_from_lidar=ground_from_sensor.tolist(),
                      detector_from_lidar=ground_from_sensor.tolist(), lidar=cloud, cloud=cloud)
        write_recording(stage, [record], detector_path_base=output)
        receipt = dict(type="KradarExample", schema_version=1, frames=1, source=SOURCE, revision=REVISION,
                       license="KAIST AVELab · CC BY-NC-ND", files=FILES, points=len(points),
                       time="Single annotation bundle. Separate exposure times are unavailable.",
                       pose="Local ground origin. No odometry.", estimated_height_m=height)
        (stage/"source.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
        stage.rename(output)
