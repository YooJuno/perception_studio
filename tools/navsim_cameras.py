"""Find and fetch only the original camera frames needed for a NAVSIM split."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
import io
import json
from pathlib import Path, PurePosixPath
import pickle
import re
import shutil
import ssl
import tarfile
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import Request, urlopen

import certifi
from PIL import Image
import yaml

if __package__:
    from .navsim_evaluation import SCRIPT_DIR, SPLITS, check_tokens, split_tokens
else:
    from navsim_evaluation import SCRIPT_DIR, SPLITS, check_tokens, split_tokens

OPENSCENE_RELEASE = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/a76f840b65e972bc45e56c2adced897498e9a026/openscene-v1.1"
CAMERAS = ("CAM_L0", "CAM_F0", "CAM_R0")
TLS_CONTEXT = ssl.create_default_context(cafile=certifi.where())
ARCHIVE_BLOCK_BYTES = 16 * 1024 * 1024


def original_camera_files(log_root, log_names, tokens):
    files = set()
    seen = set()
    for log_name in log_names:
        with (log_root / f"{log_name}.pkl").open("rb") as source:
            frames = pickle.load(source)
        for frame in frames:
            token = frame["token"]
            if token not in tokens:
                continue
            if token in seen:
                raise ValueError(f"Repeated original NAVSIM token: {token}")
            seen.add(token)
            for camera in CAMERAS:
                path = PurePosixPath(frame["cams"][camera]["data_path"])
                if (path.parts[:2] != (log_name, camera) or len(path.parts) != 3
                        or path.suffix.lower() not in (".jpg", ".jpeg")):
                    raise ValueError(f"Unexpected camera path for {token}: {path}")
                files.add(path)
    check_tokens(tokens, seen, "Original logs")
    return files


def camera_archives(files, index):
    archive_by_log = {}
    for shard, log_names in index.items():
        number = shard.removeprefix("openscene_sensor_test_")
        if not number.isdecimal() or not 0 <= int(number) < 32:
            raise ValueError(f"Invalid OpenScene camera archive key: {shard}")
        for log_name in log_names:
            if log_name in archive_by_log:
                raise ValueError(f"Repeated OpenScene recording in the archive index: {log_name}")
            archive_by_log[log_name] = int(number)
    grouped = defaultdict(set)
    for path in files:
        log_name = path.parts[0]
        if log_name not in archive_by_log:
            raise ValueError(f"No camera archive for recording {log_name}")
        grouped[archive_by_log[log_name]].add(path)
    return grouped


def check_jpeg(path):
    with Image.open(path) as image:
        if image.format != "JPEG":
            raise ValueError(f"Expected a JPEG camera frame: {path}")
        image.load()


def missing_cameras(destination, requested):
    missing = set()
    for path in requested:
        try:
            check_jpeg(destination / path)
        except (OSError, ValueError, Image.DecompressionBombError):
            missing.add(path)
    return missing


def extract_cameras(stream, destination, requested):
    missing = set(requested)
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(*PurePosixPath(member.name).parts[-3:])
            if not member.isfile() or path not in missing:
                continue
            final_path = destination / path
            final_path.parent.mkdir(parents=True, exist_ok=True)
            output = NamedTemporaryFile(dir=final_path.parent, suffix=".part", delete=False)
            temporary = Path(output.name)
            try:
                with output, archive.extractfile(member) as source:
                    shutil.copyfileobj(source, output)
                check_jpeg(temporary)
                temporary.replace(final_path)
            finally:
                temporary.unlink(missing_ok=True)
            missing.remove(path)
            if not missing:
                break
    return missing


class CameraArchiveStream(io.RawIOBase):
    """Retry a compressed archive block without restarting the gzip decoder."""

    def __init__(self, url, opener=urlopen):
        super().__init__()
        self.url = url
        self.opener = opener
        self.position = 0
        self.total = None
        self.etag = None

    def readable(self):
        return True

    def readinto(self, buffer):
        first = self.position
        last = first + min(len(buffer), ARCHIVE_BLOCK_BYTES) - 1
        if self.total is not None:
            last = min(last, self.total - 1)
        if last < first:
            return 0

        headers = {"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"}
        if self.etag and not self.etag.startswith("W/"):
            headers["If-Match"] = self.etag
        request = Request(self.url, headers=headers)
        for attempt in range(4):
            try:
                with self.opener(request, timeout=45, context=TLS_CONTEXT) as response:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status != 206 or not match or response.headers.get("Content-Encoding", "identity") != "identity":
                        raise ValueError("OpenScene did not serve an unencoded byte range")
                    start, end, total = map(int, match.groups())
                    etag = response.headers.get("ETag")
                    if ((start, end) != (first, min(last, total - 1)) or start > end
                            or (self.total is not None and self.total != total)
                            or (self.etag and self.etag != etag)):
                        raise ValueError("OpenScene archive range or version changed during transfer")
                    body = response.read(end - start + 1)
                    if len(body) != end - start + 1:
                        raise OSError("OpenScene returned an incomplete camera archive block")
                self.total, self.etag = total, etag
                buffer[:len(body)] = body
                self.position += len(body)
                return len(body)
            except (OSError, IncompleteRead) as error:
                if attempt == 3:
                    name = self.url.rsplit("/", 1)[-1]
                    raise OSError(f"Could not download bytes {first}–{last} of {name}: {error}") from error
                sleep(.5 * (attempt + 1))


def fetch_archive(shard, requested, destination):
    name = f"openscene_sensor_test_camera_{shard}.tgz"
    url = f"{OPENSCENE_RELEASE}/openscene_sensor_test_camera/{name}"
    missing = missing_cameras(destination, requested)
    if not missing:
        return
    with io.BufferedReader(CameraArchiveStream(url), buffer_size=ARCHIVE_BLOCK_BYTES) as stream:
        unresolved = extract_cameras(stream, destination, missing)
    if unresolved:
        raise ValueError(f"{name} lacks {len(unresolved)} required images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", choices=SPLITS, default=SPLITS[0])
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--fetch", action="store_true", help="Stream the needed OpenScene archives and retain selected JPEGs")
    args = parser.parse_args()
    try:
        split_root = SCRIPT_DIR / "config/common/train_test_split"
        config = yaml.safe_load((split_root / f"{args.split}.yaml").read_text())
        if config["data_split"] != "test":
            raise ValueError("The camera archive index covers the OpenScene test split")
        log_names = yaml.safe_load((split_root / "scene_filter" / f"{args.split}.yaml").read_text())["log_names"]
        destination = args.dataset / "sensor_blobs/test"
        first, _ = split_tokens(args.split, args.group)
        files = original_camera_files(args.dataset / "navsim_logs/test", log_names, first)
        missing = missing_cameras(destination, files)
        archives = {}
        if missing:
            with urlopen(f"{OPENSCENE_RELEASE}/openscene_sensor_test_0-31.json", timeout=30, context=TLS_CONTEXT) as source:
                archives = camera_archives(missing, json.load(source))
        if args.fetch and archives:
            with ThreadPoolExecutor(max_workers=3) as pool:
                tasks = [pool.submit(fetch_archive, shard, paths, destination) for shard, paths in archives.items()]
                for task in tasks:
                    task.result()
            missing = missing_cameras(destination, files)
        print(json.dumps({"split": args.split, "scenarios": len(first), "images": len(files), "missing": len(missing),
                          "archives": {str(shard): len(paths) for shard, paths in sorted(archives.items())}}))
    except (OSError, KeyError, ValueError, tarfile.TarError, EOFError) as error:
        parser.exit(1, f"NAVSIM cameras: {error}\n")


if __name__ == "__main__":
    main()
