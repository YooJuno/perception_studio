"""Range-read reduced-resolution camera images matching the official nuScenes timestamps."""

import json
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZIP_DEFLATED

if __package__:
    from .parking_data import acquire
    from .nuscenes_download import tls_context
else:
    from parking_data import acquire
    from nuscenes_download import tls_context

REVISION = "9f294a24f75b60b34cce40ac81d061a28e610540"
TOTAL = 10627780313
TAIL = 42000000
URL = f"https://huggingface.co/datasets/shiftwilliam/DriveCode-data/resolve/{REVISION}/nuscenes.zip"
INDEX = {
    "drive.index": (
        URL + "?part=directory",
        TOTAL - TAIL,
        TAIL,
        "c1dbe37d4e6074073887c04c5a1028ae7a67e58ed1aacf01940d64b8a7ce3d92",
    )
}


def extract(payload, entry):
    if payload[:4] != b"PK\x03\x04" or len(payload) < 30 or entry.compress_type != ZIP_DEFLATED:
        raise ValueError("Invalid camera data")
    n, extra = struct.unpack_from("<HH", payload, 26)
    if payload[30 : 30 + n] != entry.filename.encode("ascii"):
        raise ValueError("Incorrect nuScenes camera filename")
    start = 30 + n + extra
    decoder = zlib.decompressobj(-15)
    image = decoder.decompress(payload[start : start + entry.compress_size], entry.file_size + 1)
    if not decoder.eof or len(image) != entry.file_size or zlib.crc32(image) != entry.CRC:
        raise ValueError("Invalid camera image CRC")
    return image


def fetch(root, filenames):
    directory = root / "views"
    directory.mkdir(exist_ok=True)
    index = acquire(root, "drive.index", INDEX, TOTAL)
    context = tls_context()
    with ZipFile(index) as archive:
        entries = [archive.getinfo("nuscenes/" + name) for name in sorted(set(filenames))]

    def one(entry):
        name = Path(entry.filename).name
        if (
            not name.endswith(".jpg")
            or not 0 < entry.file_size < 500000
            or not 0 < entry.compress_size < 500000
        ):
            raise ValueError("Unexpected camera image size")
        target = directory / name
        if (
            target.is_file()
            and target.stat().st_size == entry.file_size
            and zlib.crc32(target.read_bytes()) == entry.CRC
        ):
            return
        start = entry.header_offset + TOTAL - TAIL
        end = min(TOTAL - 1, start + entry.compress_size + 511)
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        for attempt in range(3):
            try:
                with urlopen(
                    Request(URL + f"?part={start}", headers=headers), context=context, timeout=60
                ) as r:
                    if r.status != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{TOTAL}":
                        raise ValueError("Unexpected nuScenes camera range")
                    data = extract(r.read(end - start + 1), entry)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        with TemporaryDirectory(dir=directory) as work:
            temp = Path(work) / name
            temp.write_bytes(data)
            temp.replace(target)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(pool.map(one, entries), 1):
            if i % 10 == 0:
                print(f"Camera files {i}/{len(entries)}", flush=True)


CHANNELS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")


def cameras(root, drives):
    import tarfile
    import ijson

    samples = {r["sample"]: r["timestamp"] for drive in drives.values() for r in drive}
    cache = root / f"mounts-{REVISION}.json"
    if cache.exists():
        return json.loads(cache.read_bytes())
    ranges = [(r[0]["timestamp"] - 100000, r[-1]["timestamp"] + 100000) for r in drives.values()]
    groups = {k: {} for k in samples}
    with tarfile.open(root / "metadata.tgz", "r|gz", bufsize=2**20) as archive:
        for item in archive:
            if item.name == "v1.0-trainval/ego_pose.json":
                poses = {
                    r["token"]: r
                    for r in ijson.items(archive.extractfile(item), "item", use_float=True)
                    if any(lo <= r["timestamp"] <= hi for lo, hi in ranges)
                }
            elif item.name == "v1.0-trainval/calibrated_sensor.json":
                mounts = {r["token"]: r for r in json.load(archive.extractfile(item))}
            elif item.name == "v1.0-trainval/sample_data.json":
                for r in ijson.items(archive.extractfile(item), "item", use_float=True):
                    key = r["sample_token"]
                    if (
                        key not in samples
                        or not r["is_key_frame"]
                        or not r["filename"].startswith("samples/CAM_")
                    ):
                        continue
                    channel = r["filename"].split("/")[1]
                    if (
                        channel in groups[key]
                        or abs(r["timestamp"] - samples[key]) > 100000
                        or (r["width"], r["height"]) != (1600, 900)
                    ):
                        raise ValueError("Invalid nuScenes camera group")
                    groups[key][channel] = dict(
                        filename=r["filename"],
                        timestamp=r["timestamp"],
                        pose=poses[r["ego_pose_token"]],
                        calibration=mounts[r["calibrated_sensor_token"]],
                    )
                break
    if any(set(g) != set(CHANNELS) for g in groups.values()):
        raise ValueError("Missing a synchronized camera")
    with TemporaryDirectory(dir=root) as work:
        path = Path(work) / "mounts.json"
        path.write_text(json.dumps(groups))
        path.replace(cache)
    return groups
