"""ParkRecon3D AVM replay. Keep network inference independent of evaluation labels."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

if __package__:
    from .parking_data import acquire, TestArchive, VPS_REVISION
    from .parking_occupancy import load_classifier
    from .parking_geometry import load_detector
    from .parking_geometry_scores import score_geometry
    from .nuscenes_download import install_lock
else:
    from parking_data import acquire, TestArchive, VPS_REVISION
    from parking_occupancy import load_classifier
    from parking_geometry import load_detector
    from parking_geometry_scores import score_geometry
    from nuscenes_download import install_lock

REVISION = "f30877abb31698f2ebe6fb11c7b31d8f8c519838"
URL = f"https://huggingface.co/datasets/pipa83165/ParkRecon3D/resolve/{REVISION}/data3.zip"
TOTAL = 2075078397
BEV = 477164864
PARTS = {
    "data3.bev": (
        URL + "?part=bev",
        0,
        BEV,
        "69eda549b2cdb67f40f0025bf4164854a6376ea6d72dfe4d76edd3a33c1a01e9",
    ),
    "data3.tail": (
        URL + "?part=tail",
        TOTAL - 3000000,
        3000000,
        "a8e21868b131f5bdbc8bc54bb5edcd936fcc138c4888ff4aa8368cb0fc02d46c",
    ),
}
DATA1 = URL.replace("data3.zip", "data1.zip")
RECORDINGS = {
    "data3": (TOTAL, BEV, PARTS, 1870),
    "data1": (
        1643223035,
        382097605,
        {
            "data1.bev": (
                DATA1 + "?part=bev",
                0,
                382097605,
                "e9bfa2cbc0939324171c1cedadf4f16f8fb68c6217fb556bf514c78fd635ca4b",
            ),
            "data1.tail": (
                DATA1 + "?part=tail",
                1640223035,
                3000000,
                "39426c737cb0225ca81ae9abe38353e2143d9717d176caea1fd16e1e493934ec",
            ),
        },
        1426,
    ),
}


def recording_root(home, recording):
    if recording not in RECORDINGS:
        raise ValueError("Unknown ParkRecon3D recording")
    root = home / "parking-sequences"
    return root if recording == "data3" else root / recording


CROP = np.array([47, 186])
SCALE = 600 / 1260
PPM = 95 * SCALE


def closest(rows, stamp, tolerance_ns=50_000_000):
    t = rows[:, 0]
    i = int(np.searchsorted(t, stamp))
    idx = min({max(0, i - 1), min(len(t) - 1, i)}, key=lambda j: (abs(t[j] - stamp), j))
    if abs(t[idx] - stamp) <= tolerance_ns:
        return rows[idx, 1:]
    return None


def last_available(rows, stamp, tolerance_ns=50_000_000):
    i = int(np.searchsorted(rows[:, 0], stamp, side="right")) - 1
    return rows[i, 1:] if i >= 0 and stamp - rows[i, 0] <= tolerance_ns else None


def reference_geometry(data):
    entrances, polygons = [], []
    for a, b, *metadata in data["slots"]:
        if not all(1 <= i <= len(data["marks"]) for i in (a, b)):
            return None, None
        left, right = [data["marks"][int(i) - 1] for i in (a, b)]
        pair = (np.asarray([left[:2], right[:2]]) - CROP) * SCALE
        if not np.all((pair >= 0) & (pair < 600)):
            continue
        entrances.append(pair.tolist())
        shape = None
        if len(left) >= 4 and len(right) >= 4:
            back = (np.asarray([right[2:4], left[2:4]]) - CROP) * SCALE
            vectors = back[::-1] - pair
            norm = np.linalg.norm(vectors, axis=1)
            width = np.linalg.norm(pair[1] - pair[0])
            # Score orientation only when both sides and the annotated angle agree.
            if (len(metadata) == 2 and np.isfinite(back).all() and width > 0 and min(norm) > PPM and
                    vectors[0] @ vectors[1] > np.cos(np.deg2rad(8)) * np.prod(norm)):
                cosines = vectors @ (pair[1] - pair[0]) / (width * norm)
                angles = np.rad2deg(np.arccos(np.clip(cosines, -1., 1.)))
                if np.max(np.abs(angles - float(metadata[1]))) <= 4.0:
                    shape = np.vstack((pair, back)).tolist()
        polygons.append(shape)
    return entrances, polygons


def reference(data):
    return reference_geometry(data)[0]


def analyze(home, quick, recording="data3"):
    import torch

    root = recording_root(home, recording)
    weights = home / "parking-vision"
    weights.mkdir(exist_ok=True)
    root.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    version = hashlib.sha256(
        (VPS_REVISION + torch.__version__ + device + cv2.__version__ + "crop1260-v1").encode()
    ).hexdigest()
    cache = root / "detections" / version
    cache.mkdir(exist_ok=True, parents=True)
    images = root / "images"
    images.mkdir(exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=root) as work:
        total, bev, parts, count = RECORDINGS[recording]
        base = f"{recording}/BEV/Data/"
        download_size = sum(item[2] for item in parts.values())
        completed = 0

        def download_progress(received):
            print(f"Parking download {completed + received}/{download_size}", flush=True)

        archives = []
        for name, item in parts.items():
            archives.append(acquire(root, name, parts, total, progress=download_progress))
            completed += item[2]
        prefix, tail = archives
        # Verified immutable assets are shared. Model extraction uses this run’s private directory.
        print("Parking loading model", flush=True)
        classify = load_classifier(weights, Path(work), device)
        predict = load_detector(weights, Path(work), device)
        with prefix.open("rb") as fp, ZipFile(TestArchive(fp, tail.read_bytes(), total, bev)) as z:

            def samples(sensor):
                a = np.loadtxt(io.BytesIO(z.read(f"{recording}/{sensor}/Data/data.csv")), delimiter=",")
                if not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) < 0):
                    raise ValueError("Invalid sensor timestamps")
                return a

            wheel, imu = samples("Wheel"), samples("IMU")
            times = [int(line.split(",")[0]) for line in z.read(base + "data.csv").decode().splitlines()]
            if len(times) != count or np.any(np.diff(times) <= 0):
                raise ValueError("Unexpected ParkRecon3D time series")
            if quick:
                times = times[:120]
            for i, stamp in enumerate(times):
                raw = z.read(base + f"Image/{stamp}.jpg")
                key = hashlib.sha256(raw).hexdigest()
                record = cache / (key + ".json")
                preview = images / f"{stamp}.jpg"
                if not record.exists() or not preview.exists():
                    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if image is None or image.shape != (1632, 1354, 3):
                        raise ValueError("Invalid ParkRecon3D BEV image")
                    x, y = CROP
                    frame = cv2.resize(
                        image[y : y + 1260, x : x + 1260], (600, 600), interpolation=cv2.INTER_AREA
                    )
                    polygons, angles = predict(frame)
                    states = classify(frame, polygons, polygons)
                    for s, angle in zip(states, angles):
                        s["angle"] = angle
                    tmp = Path(work) / "image.jpg"
                    tmp.write_bytes(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
                    tmp.replace(preview)
                    tmp = Path(work) / "cache.json"
                    tmp.write_text(json.dumps(states, allow_nan=False))
                    tmp.replace(record)
                speeds = closest(wheel, stamp)
                gyro = closest(imu, stamp)
                past_wheel = last_available(wheel, stamp)
                past_imu = last_available(imu, stamp)
                rows.append(
                    dict(
                        timestamp_ns=stamp,
                        causal_sensors=dict(
                            timestamp_ns=stamp,
                            wheel=None if past_wheel is None else past_wheel[:4].tolist(),
                            gyro_z=None if past_imu is None else float(past_imu[2]),
                        ),
                        detected=json.loads(record.read_text()),
                        wheel=None if speeds is None else speeds[:4].tolist(),
                        gyro_z=None if gyro is None else float(gyro[2]),
                    )
                )
                if i % 5 == 0:
                    print(f"Parking {i+1}/{len(times)}", flush=True)
            for row in rows:
                row["truth"], row["truth_polygons"] = reference_geometry(
                    json.loads(z.read(base + "label/" + str(row["timestamp_ns"]) + ".json"))
                )
    return rows, device


def run(home, output, quick, recording="data3"):
    root = recording_root(home, recording)
    root.mkdir(exist_ok=True, parents=True)
    with install_lock(root / ".lock"):
        rows, device = analyze(home, quick, recording)
        if __package__:
            from .parking_tracks import track
        else:
            from parking_tracks import track
        metrics = track(rows, root / "images", PPM)
        score_geometry(rows, metrics, PPM)
        report = dict(
            type="ParkingSequence",
            schema_version=1,
            dataset=f"ParkRecon3D {recording}",
            recording=recording,
            revision=REVISION,
            detector="VPS-Net",
            vps_revision=VPS_REVISION,
            device=device,
            quick=quick,
            metrics=metrics,
            frames=rows,
        )
        output.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=output.parent) as work:
            stage = Path(work) / "result"
            stage.mkdir()
            (stage / "report.json").write_text(json.dumps(report, allow_nan=False))
            stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--recording", choices=tuple(RECORDINGS), default="data3")
    parser.add_argument("--clip", type=Path)
    args = parser.parse_args()
    if args.clip:
        if __package__:
            from . import parking_recording
        else:
            import parking_recording
        parking_recording.run(args.home, args.clip, args.output)
    else:
        run(args.home, args.output, args.quick, args.recording)
