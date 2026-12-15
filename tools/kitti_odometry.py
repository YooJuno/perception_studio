"""Install one KITTI Odometry training sequence from the official Velodyne and pose archives."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen
from zipfile import ZIP_STORED, ZipFile
from zlib import crc32

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .nuscenes_download import install_lock, tls_context
else:
    from nuscenes_download import install_lock, tls_context

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_"
VELODYNE = BASE + "velodyne.zip"
TOTAL = 84_786_535_790
TAIL = 16_000_000
ETAG = '"34d95a5a43ab5c3c4bd2190b4f380190-5054"'
ASSETS = {
    "calib.zip": (
        BASE + "calib.zip",
        600238,
        "fa45d2bbff828776e6df689b161415fb7cd719345454b6d3567c2ff81fa4d075",
    ),
    "poses.zip": (
        BASE + "poses.zip",
        1309620,
        "a969190799bb3fc4a15f5f0675b1ee6b7067292599b3269bdafc1e5ba883b9e1",
    ),
    "velodyne.tail": (VELODYNE, TAIL, "7f82a3ad812e0aeb259dbde642c2ab2b63ed9474c5ff327314bc7e7af0ee813d"),
}
SEQUENCES = {
    f"{i:02d}": n for i, n in enumerate([4541, 1101, 4661, 801, 271, 2761, 1101, 1101, 4071, 1591, 1201])
}


def fetch(url, size, context, offset=None):
    headers = {"Accept-Encoding": "identity"}
    if offset is not None:
        headers.update({"Range": f"bytes={offset}-{offset+size-1}", "If-Match": ETAG})
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=120, context=context) as response:
                if offset is not None:
                    expected = f"bytes {offset}-{offset+size-1}/{TOTAL}"
                    if (
                        response.status != 206
                        or response.headers.get("Content-Range") != expected
                        or response.headers.get("ETag") != ETAG
                    ):
                        raise ValueError("The KITTI server did not confirm the requested archive range")
                payload = response.read(size + 1)
                if len(payload) != size:
                    raise OSError("Incomplete KITTI archive response")
                return payload
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def metadata(cache, context):
    cache.mkdir(parents=True, exist_ok=True)
    with install_lock(cache / ".lock"), TemporaryDirectory(dir=cache) as temporary:
        for name, (url, size, checksum) in ASSETS.items():
            path = cache / name
            if (
                path.is_file()
                and path.stat().st_size == size
                and sha256(path.read_bytes()).hexdigest() == checksum
            ):
                continue
            print("Reading KITTI archive index and reference poses", flush=True)
            data = fetch(url, size, context, TOTAL - TAIL if url == VELODYNE else None)
            if sha256(data).hexdigest() != checksum:
                raise ValueError(f"KITTI metadata checksum mismatch for {name}")
            staged = Path(temporary) / name
            staged.write_bytes(data)
            staged.replace(path)


def members(tail, sequence):
    # Python's ZIP64 reader rebases header offsets to the start of the local tail.
    prefix = f"dataset/sequences/{sequence}/velodyne/"
    with ZipFile(tail) as archive:
        files = [
            entry
            for entry in archive.infolist()
            if entry.filename.startswith(prefix) and entry.filename.endswith(".bin")
        ]
    expected = {f"{prefix}{i:06d}.bin" for i in range(SEQUENCES[sequence])}
    if len(files) != len(expected) or {f.filename for f in files} != expected:
        raise ValueError("Incomplete KITTI Velodyne file index")
    for f in files:
        f.header_offset += TOTAL - TAIL
        if (
            f.compress_type != ZIP_STORED
            or f.file_size != f.compress_size
            or not 0 < f.file_size < 3_000_000
            or f.file_size % 16
            or not 0 <= f.header_offset < TOTAL - f.file_size
        ):
            raise ValueError("Unexpected KITTI Velodyne member layout")
    return sorted(files, key=lambda f: f.header_offset)


def matrix(row):
    transform = np.eye(4)
    transform[:3, :] = row.reshape(3, 4)
    r = transform[:3, :3]
    if (
        not np.isfinite(transform).all()
        or np.linalg.det(r) < 0
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-4, rtol=0)
    ):
        raise ValueError("Invalid KITTI rotation")
    # Remove text rounding error without changing the measured translation.
    transform[:3, :3] = Rotation.from_matrix(r).as_matrix()
    return transform


def frames(cache, root, sequence):
    prefix = f"dataset/sequences/{sequence}/"
    with ZipFile(cache / "calib.zip") as z:
        times = np.loadtxt(BytesIO(z.read(prefix + "times.txt")))
        calib = z.read(prefix + "calib.txt").decode("ascii")
        tr = matrix(np.fromstring(calib.split("Tr:")[1].splitlines()[0], sep=" "))
    with ZipFile(cache / "poses.zip") as z:
        poses = np.loadtxt(BytesIO(z.read(f"dataset/poses/{sequence}.txt")))
    count = SEQUENCES[sequence]
    if (
        len(times) != count
        or poses.shape != (count, 12)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Invalid scan times or pose count")
    lidar_from_camera = np.linalg.inv(tr)
    for i, (t, pose) in enumerate(zip(times, poses)):
        stamp = round(t * 1e9)
        world = lidar_from_camera @ matrix(pose) @ tr
        yield dict(
            dataset="kitti-odometry",
            scene="kitti-" + sequence,
            frame=f"{i:06d}",
            timestamp_ns=stamp,
            timestamp_domain="kitti-" + sequence,
            ego_timestamp_ns=stamp,
            world_from_lidar=world.tolist(),
            cameras=[],
            lidar=str(root / "scans" / f"{i:06d}.bin"),
        )


def valid(path, entry):
    return (
        not path.is_symlink()
        and path.is_file()
        and path.stat().st_size == entry.file_size
        and crc32(path.read_bytes()) == entry.CRC
    )


def extract(data, offset, entry):
    pos = entry.header_offset - offset
    if pos < 0 or pos + 30 > len(data) or data[pos : pos + 4] != b"PK\x03\x04":
        raise ValueError("Invalid ZIP local header")
    length, extra = struct.unpack_from("<HH", data, pos + 26)
    if data[pos + 30 : pos + 30 + length] != entry.filename.encode("ascii"):
        raise ValueError("KITTI scan name does not match the ZIP index")
    start = pos + 30 + length + extra
    payload = data[start : start + entry.file_size]
    if len(payload) != entry.file_size or crc32(payload) != entry.CRC:
        raise ValueError("Failed to verify KITTI scan CRC")
    return payload


def transfer(files, scans, context):
    total = len(files)
    pending = [f for f in files if not valid(scans / Path(f.filename).name, f)]
    ready = total - len(pending)
    print(f"Scans {ready}/{total}", flush=True)
    if not pending:
        return
    if shutil.disk_usage(scans).free < sum(f.file_size for f in pending) + 32_000_000:
        raise ValueError("Not enough free space for the selected KITTI recording")
    batches = []
    for f in pending:
        if (
            not batches
            or f.header_offset + f.file_size - batches[-1][0].header_offset > 10_500_000
            or (f.header_offset - batches[-1][-1].header_offset - batches[-1][-1].file_size > 4096)
        ):
            batches.append([])
        batches[-1].append(f)

    def batch(group):
        start = group[0].header_offset
        size = group[-1].header_offset + group[-1].file_size + 512 - start
        data = fetch(VELODYNE, size, context, start)
        for f in group:
            target = scans / Path(f.filename).name
            stage = target.with_suffix(".part")
            stage.unlink(missing_ok=True)
            with stage.open("xb") as out:
                out.write(extract(data, start, f))
            stage.replace(target)
        return len(group)

    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(batch, g) for g in batches]
        try:
            for job in as_completed(jobs):
                ready += job.result()
                print(f"Scans {ready}/{total}", flush=True)
        finally:
            for job in jobs:
                job.cancel()


def install(datasets, sequence):
    if sequence not in SEQUENCES:
        raise ValueError("Choose KITTI Odometry 00 through 10")
    root = datasets.resolve() / ("prepared-odometry-" + sequence)
    scans = root / "scans"
    scans.mkdir(parents=True, exist_ok=True)
    cache = root.parent / "kitti-odometry-index"
    context = tls_context()
    with install_lock(root / ".lock"):
        metadata(cache, context)
        entries = members(cache / "velodyne.tail", sequence)
        manifest = root / "frames.jsonl"
        text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in frames(cache, root, sequence))
        if manifest.exists() and manifest.read_text(encoding="utf-8") != text:
            raise ValueError("A different recording already occupies the KITTI output folder")
        transfer(entries, scans, context)
        if not manifest.exists():
            with TemporaryDirectory(dir=root) as temporary:
                stage = Path(temporary) / manifest.name
                stage.write_text(text, encoding="utf-8")
                stage.replace(manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("sequence", choices=SEQUENCES)
    args = parser.parse_args()
    try:
        print(install(args.datasets, args.sequence))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"KITTI Odometry: {exc}\n")
