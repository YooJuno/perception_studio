"""Fetch a bounded sample without creating a recording or populating an import cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
from urllib.parse import urlencode, urlparse
from urllib.request import urlopen
from xml.etree import ElementTree
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modules/vision/python"))
from fetch_examples import Budget, HTTPRange, extract_zip, load_catalog, partial_tum_rgb, timestamp_ns

if __package__:
    from . import av2_examples, driving_camera_recording
else:
    import av2_examples, driving_camera_recording

LIMIT = 32_000_000
FRAMES = 10


def indices(count, fps, maximum=FRAMES):
    """Subsample a continuous time window, never stitch different scenes together."""
    span = min(count, max(1, round(3 * fps)))
    return np.linspace(0, span - 1, min(span, maximum)).round().astype(int).tolist()


def get(url, size, digest=None):
    if not 0 < size <= LIMIT or urlparse(url).scheme != "https":
        raise ValueError("Invalid preview asset")
    with urlopen(url, timeout=20) as response:
        data = response.read(size + 1)
    if not data or len(data) > size or (digest and sha256(data).hexdigest() != digest):
        raise ValueError("Preview asset did not match the published file")
    return data


def write_frame(folder, index, image=None, points=None):
    if image is not None:
        if isinstance(image, bytes):
            image = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if image is None or not image.size:
            raise ValueError("Invalid preview image")
        ratio = min(1., 640 / max(image.shape[:2]))
        image = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 87])
        if not ok:
            raise ValueError("Image preview could not be encoded")
        buf.tofile(folder / f"{index}.jpg")
    if points is not None:
        points = points[np.isfinite(points[:, :3]).all(axis=1)]
        if not len(points):
            raise ValueError("Empty LiDAR preview")
        if len(points) > 24000:
            points = points[np.random.default_rng(1).choice(len(points), 24000, replace=False)]
        points[:, :4].astype("<f4").tofile(folder / f"{index}.bin")


def lidar(folder, request):
    assets = request["scans"]
    if not 1 <= len(assets) <= FRAMES or sum(row["size"] for row in assets) > LIMIT:
        raise ValueError("Preview exceeds transfer budget")

    def load(pair):
        i, asset = pair
        host = urlparse(asset["url"]).hostname
        if host not in ("huggingface.co", "boreas.s3.us-west-2.amazonaws.com", "raw.githubusercontent.com"):
            raise ValueError("Unsupported source for scan previews")
        data = get(asset["url"], asset["size"], asset["sha256"])
        points = np.frombuffer(data, "<f4").reshape(-1, asset["columns"])
        write_frame(folder, i, points=points)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(load, enumerate(assets)))
    return [row["time"] for row in assets]


def kitti(folder, item, paired):
    source = item["source"]
    root = source["archive_camera_root"]
    remote = HTTPRange(source["archive_url"], Budget(folder / "ranges.json", LIMIT))
    if remote.size != source["archive_bytes"] or remote.etag != source["archive_etag"]:
        raise ValueError("KITTI archive changed")
    chosen = indices(source["frame_count"], 10, 8 if paired else FRAMES)
    from studio_sample_tools import _prefetch_stereo_groups, _stereo_zip_groups
    with zipfile.ZipFile(remote) as archive:
        pending = []
        for i, index in enumerate(chosen):
            name = f"data/{index + source.get('start_frame', 0):010d}"
            pending.append((archive.getinfo(root + name + ".png"), f"{i}.png"))
            if paired:
                cloud = root.rsplit("image_", 1)[0] + "velodyne_points/" + name + ".bin"
                pending.append((archive.getinfo(cloud), f"{i}.raw"))
        if any(info.file_size > 8_000_000 for info, _ in pending):
            raise ValueError("Unexpected KITTI file size")
        for group, stream in _prefetch_stereo_groups(remote, _stereo_zip_groups(archive, pending)):
            for info, filename in group:
                extract_zip(stream, info, folder, filename)
    for i in range(len(chosen)):
        points = np.fromfile(folder / f"{i}.raw", "<f4").reshape(-1, 4) if paired else None
        write_frame(folder, i, (folder / f"{i}.png").read_bytes(), points)
    return [x / 10 for x in chosen]


def listing(base, path, start=""):
    params = {"list-type": 2, "prefix": path, "max-keys": 80}
    if start:
        params["start-after"] = path + start
    response = ElementTree.fromstring(get(base + "?" + urlencode(params), 256000))
    assets = {}
    for entry in response.findall("{*}Contents"):
        key = entry.findtext("{*}Key", "")
        stamp = Path(key).stem
        if key.startswith(path) and stamp.isdecimal():
            assets[int(stamp)] = (base + key, int(entry.findtext("{*}Size")))
    if not assets:
        raise ValueError("No sample frames available")
    return assets


def paired_sample(folder, source, datasets):
    python = None
    boreas = source == "boreas"
    if boreas:
        if __package__:
            from .boreas_recording import BASE, SEQUENCE, WINDOWS
        else:
            from boreas_recording import BASE, SEQUENCE, WINDOWS
        start = str(WINDOWS["long-71s"][0] - 1)
        scans = listing(BASE, SEQUENCE + "/lidar/", start)
        images = listing(BASE, SEQUENCE + "/camera/", str(int(start) - 60000))
        unit = 1e6
    else:
        base = "https://argoverse.s3.amazonaws.com/"
        prefix = "datasets/av2/sensor/val/" + av2_examples.log_id(source[4:]) + "/sensors/"
        images = listing(base, prefix + "cameras/ring_front_center/")
        scans = listing(base, prefix + "lidar/")
        unit = 1e9
        try:
            import pyarrow.feather
        except ImportError:
            runtime = datasets / "argoverse2/runtime/sdk-0.3.6"
            python = runtime / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            if not python.is_file():
                scans = {}
    stamps = sorted(scans or images)
    stamps = [s for s in stamps if s - stamps[0] < 3 * unit]
    samples = []
    for s in stamps:
        im = min(images, key=lambda stamp: abs(stamp - s))
        if abs(im - s) <= .05 * unit:
            samples.append((s, images[im], scans.get(s)))
    if not samples:
        raise ValueError("No synchronized sample frames")
    for n in range(min(FRAMES, len(samples)), 0, -1):
        selected = [samples[i] for i in np.linspace(0, len(samples) - 1, n).round().astype(int)]
        if sum(image[1] + (cloud[1] if cloud else 0) for _, image, cloud in selected) < LIMIT - 512000:
            break
    else:
        raise ValueError("Sample exceeds preview budget")

    def load(pair):
        i, (_, image, cloud) = pair
        points = None
        if cloud:
            data = get(*cloud)
            if boreas:
                points = np.frombuffer(data, "<f4").reshape(-1, 6)
            else:
                (folder / f"{i}.feather").write_bytes(data)
        write_frame(folder, i, get(*image), points)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(load, enumerate(selected)))
    if scans and not boreas:
        if python is None:
            convert_feather(folder)
        else:
            import subprocess
            subprocess.run([python, __file__, "--feather", folder], check=True, timeout=20)
    return [(stamp - selected[0][0]) / unit for stamp, _, _ in selected]


def convert_feather(folder):
    import pyarrow.feather as feather
    for path in folder.glob("*.feather"):
        table = feather.read_table(path, columns=["x", "y", "z", "intensity"])
        write_frame(folder, int(path.stem), points=np.column_stack([c.to_numpy() for c in table.columns]))
        path.unlink()


def camera_sample(folder, item):
    key, cfg = item["id"], item["source"]
    if key == "surround_avm_example":
        front = next(a for a in cfg["artifacts"] if a["path"] == "images/front.png")
        write_frame(folder, 0, get(cfg["base_url"] + front["path"], front["bytes"], front["sha256"]))
        return [0.]
    if key in ("redwood_rgbd", "fountain_rgbd"):
        data = get(cfg["archive_url"], cfg["archive_bytes"], cfg["archive_sha256"])
        with zipfile.ZipFile(BytesIO(data)) as archive:
            if key == "redwood_rgbd":
                frames = [(i * 100_000_000, archive.read(f"color/{i:05}.jpg")) for i in range(5)]
            else:
                from studio_fountain_sample import _capture_members
                members = _capture_members(archive, "image", "jpg")
                frames = [(t, archive.read(info)) for _, t, info in members[:FRAMES]
                          if t - members[0][1] < 3_000_000_000]
    elif key in ("tum_fr1_xyz", "tum_fr3_long_office"):
        remote = HTTPRange(cfg["archive_url"], Budget(folder / "ranges.json", LIMIT))
        if remote.size != cfg["archive_bytes"] or ("archive_etag" in cfg and remote.etag != cfg["archive_etag"]):
            raise ValueError("TUM archive changed")
        data = remote.at(0, cfg.get("prefix_bytes", 12_000_000))
        if "prefix_sha256" in cfg and sha256(data).hexdigest() != cfg["prefix_sha256"]:
            raise ValueError("Unexpected TUM preview data")
        # TUM archive members are unordered. Pick the densest three seconds by capture time.
        members = partial_tum_rgb(data, cfg["archive_root"], cfg.get("max_frames", 64))
        rows = [(timestamp_ns(Path(name).stem), data) for name, data, _ in members]
        frames = max(([row for row in rows[i:i+FRAMES] if row[0] - t < 3_000_000_000]
                      for i, (t, _) in enumerate(rows)), key=len)
    else:
        raise ValueError("Preview is available after download")
    for index, (_, image) in enumerate(frames):
        write_frame(folder, index, image)
    return [(t - frames[0][0]) / 1e9 for t, _ in frames]


def cached_camera(folder, key):
    from studio_core import FileSource
    from studio_paths import STATE_ROOT

    settings = STATE_ROOT / ".cache" / "settings.json"
    config = json.loads(settings.read_text(encoding="utf-8")) if settings.is_file() else {}
    cache = Path(config.get("dataset_cache", settings.parent / "examples"))
    if not cache.is_absolute() or not key.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid camera cache")
    reader = FileSource(cache / key)
    times = []
    try:
        for i, row in enumerate(driving_camera_recording.camera_frames(reader, key, key)):
            if i == 0:
                start = row.get("timestamp_ns", 0)
            t = (row["timestamp_ns"] - start) / 1e9 if "timestamp_ns" in row else i * .1
            if t >= 3. or (times and key == "camvid_samples"):
                break
            if times and t < times[-1] + .28:
                continue
            write_frame(folder, len(times), Path(row["cameras"][0]["image"]).read_bytes())
            times.append(t)
            if len(times) == FRAMES:
                break
    finally:
        reader.close()
    return times


def prepare(folder, request, datasets):
    source = request["source"]
    if "scans" in request:
        return lidar(folder, request)
    if source.startswith("av2-") or source == "boreas":
        return paired_sample(folder, source, datasets)
    if source == "kradar":
        if __package__:
            from .kradar_recording import download, scan
        else:
            from kradar_recording import download, scan
        image = cv2.imdecode(np.frombuffer(download("imgs/frame/img_example.png"), np.uint8), 1)
        points, _ = scan(download("imgs/frame/pc_example.pcd"))
        write_frame(folder, 0, image[:, :image.shape[1]//2], points)
        return [0.]
    key = "kitti_raw_0005_120" if source == "kitti" else source.removeprefix("camera-")
    if request.get("cached"):
        return cached_camera(folder, key)
    item = next((item for item in load_catalog()["datasets"] if item["id"] == key), None)
    if not item or not item.get("sampler"):
        raise ValueError("Preview is available after download")
    if key.startswith("kitti_"):
        return kitti(folder, item, source == "kitti")
    if key == "camvid_samples":
        cfg = item["source"]
        # The three published samples come from different sequences.
        name = "pr/" + cfg["stems"][0] + ".png"
        write_frame(folder, 0, get(cfg["base_url"] + name, 4000000, cfg["expected_sha256"][name]))
        return [0.]
    return camera_sample(folder, item)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feather", type=Path)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--datasets", type=Path)
    args = parser.parse_args()
    if args.feather:
        return convert_feather(args.feather)
    folder = args.folder
    request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp)
        times = prepare(staging, request, args.datasets)
        for file in staging.iterdir():
            if file.suffix in (".jpg", ".bin"):
                file.replace(folder / file.name)
        (staging / "clip.json").write_text(json.dumps(times))
        (staging / "clip.json").replace(folder / "clip.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"Preview unavailable. {error}")
