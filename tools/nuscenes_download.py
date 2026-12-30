"""Download and safely install the official nuScenes Mini archive."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import ssl
import tarfile
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

if __package__:
    from .recording_progress import report_progress
else:
    from recording_progress import report_progress

URL = "https://www.nuscenes.org/data/v1.0-mini.tgz"
MAX_ARCHIVE = 6 * 1024**3
MAX_EXTRACTED = 20 * 1024**3


@contextmanager
def install_lock(path, *, wait=False):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.write(b"0")
            lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def tls_context():
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        return context
    context.load_verify_locations(cafile=certifi.where())
    return context


def download(path, url, *, label="nuScenes Mini", max_bytes=MAX_ARCHIVE):
    state_path = path.with_suffix(path.suffix + ".json")
    try:
        state = json.loads(state_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        state = {}
    if not isinstance(state, dict):
        state = {}
    offset = path.stat().st_size if path.exists() and state.get("url") == url and state.get("validator") else 0
    headers = {"Range": f"bytes={offset}-", "Accept-Encoding": "identity"}
    if offset:
        headers["If-Range"] = state["validator"]
    request = Request(url, headers=headers)
    try:
        response = urlopen(request, timeout=60, context=tls_context())
    except HTTPError as error:
        if error.code == 416 and offset and state.get("bytes") == offset:
            # Verify a fully written partial file after interruption before its rename.
            with urlopen(Request(url, method="HEAD"), timeout=60, context=tls_context()) as head:
                validator = head.headers.get("ETag") or head.headers.get("Last-Modified")
                if validator == state["validator"] and int(head.headers.get("Content-Length", 0)) == offset:
                    return offset
        raise
    with response:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status == 206:
            if not match or int(match[1]) != offset:
                raise ValueError("Server returned an unexpected download range")
            total = int(match[3])
        elif response.status == 200:
            offset = 0
            total = int(response.headers.get("Content-Length", 0))
        else:
            raise ValueError("The official server did not return the dataset")
        if not 0 < total <= max_bytes:
            raise ValueError("The archive size is missing or exceeds the download limit")
        validator = response.headers.get("ETag") or response.headers.get("Last-Modified")
        pending = state_path.with_suffix(state_path.suffix + ".pending")
        pending.write_text(json.dumps({"url": url, "validator": validator, "bytes": total}))
        pending.replace(state_path)
        done, announced = offset, 0.
        report_progress("Downloading", done, total)
        with path.open("ab" if offset else "wb") as output:
            while block := response.read(1024 * 1024):
                done += len(block)
                if done > total:
                    raise ValueError("The download exceeds the announced size")
                output.write(block)
                report_progress("Downloading", done, total)
                if time.monotonic() - announced > 1:
                    print(f"Downloading {label} · {done / 1024**2:.0f} / {total / 1024**2:.0f} MB", flush=True)
                    announced = time.monotonic()
        if done != total:
            raise ValueError("Download interrupted. Retry to resume the archive")
    return total


def extract(archive, destination):
    report_progress("Extracting archive")
    total, count = 0, 0
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsafe entry in the nuScenes archive: {member.name}")
            target = destination.joinpath(*name.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Archive entry escapes the dataset folder")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            total += member.size
            if total > MAX_EXTRACTED or member.size < 0:
                raise ValueError("Extracted dataset exceeds the installation limit")
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as content, target.open("xb") as output:
                shutil.copyfileobj(content, output, 1024 * 1024)
            count += 1
            if count % 1000 == 0:
                print(f"Extracting nuScenes Mini · {count} files", flush=True)
    scenes = json.loads((destination / "v1.0-mini/scene.json").read_text())
    if not isinstance(scenes, list) or not scenes or not (destination / "samples/LIDAR_TOP").is_dir():
        raise ValueError("Archive does not contain a nuScenes Mini dataset")
    return count, total


def install(cache, url=URL):
    cache = cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    dataset = cache / "raw"
    with install_lock(cache / ".download.lock"):
        if dataset.exists():
            receipt = json.loads((dataset / "download.json").read_text())
            if receipt.get("type") != "NuScenesMiniDownload" or receipt.get("url") != url:
                raise ValueError("The existing dataset has a different download receipt")
            if not (dataset / "v1.0-mini/scene.json").is_file() or not (dataset / "samples/LIDAR_TOP").is_dir():
                raise ValueError("The existing nuScenes Mini installation is incomplete")
            return dataset
        archive = cache / "v1.0-mini.tgz"
        partial = cache / "v1.0-mini.tgz.part"
        if not archive.exists():
            download(partial, url)
            partial.rename(archive)
            partial.with_suffix(partial.suffix + ".json").unlink(missing_ok=True)
        if shutil.disk_usage(cache).free < min(MAX_EXTRACTED, archive.stat().st_size * 3):
            raise ValueError("Not enough space to extract nuScenes Mini")
        report_progress("Verifying archive")
        checksum = hashlib.sha256()
        with archive.open("rb") as source:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                checksum.update(block)
        with TemporaryDirectory(prefix=".mini-", dir=cache) as temporary:
            staging = Path(temporary) / "raw"
            staging.mkdir()
            try:
                count, size = extract(archive, staging)
            except (tarfile.TarError, EOFError, ValueError):
                archive.replace(cache / "v1.0-mini.invalid.tgz")
                raise
            receipt = {"type": "NuScenesMiniDownload", "schema_version": 1, "url": url,
                       "sha256": checksum.hexdigest(), "archive_bytes": archive.stat().st_size,
                       "files": count, "extracted_bytes": size}
            (staging / "download.json").write_text(json.dumps(receipt, indent=2) + "\n")
            staging.rename(dataset)
        return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, cancel)
    try:
        dataset = install(args.cache)
        print(json.dumps({"dataset": str(dataset)}), flush=True)
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"nuScenes Mini download: {error}\n")


def cancel(*_):
    raise SystemExit(130)


if __name__ == "__main__":
    main()
