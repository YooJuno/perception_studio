"""Prepare complete public NAVhard groups for Latent TransFuser evaluation."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import yaml

if __package__:
    from . import navsim_cameras as cameras
    from .navsim_evaluation import SCRIPT_DIR, check_tokens, maps_directory, split_groups
else:
    import navsim_cameras as cameras
    from navsim_evaluation import SCRIPT_DIR, check_tokens, maps_directory, split_groups

SPLIT = "navhard_two_stage"
RELEASE = cameras.OPENSCENE_RELEASE.rsplit("/", 1)[0] + "/navsim-v2"
ARCHIVE_PREFIX = "navsim_v2.2_navhard_two_stage"
METADATA_SHA256 = "a2e429a01e9a93afd9d1f753ed306f469c094292627467182d35fae9fb2ecad7"
SCENES = PurePosixPath(SPLIT, "synthetic_scene_pickles")
ATTRIBUTES = f"{SPLIT}/synthetic_scenes_attributes.csv"
TOKEN_PATTERN = re.compile(r"[0-9a-f]{17}")


def atomic_copy(source, destination, expected_hash=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as output:
        temporary = Path(output.name)
        try:
            shutil.copyfileobj(source, output)
            output.close()
            if expected_hash is not None and file_hash(temporary) != expected_hash:
                raise ValueError(f"Metadata checksum mismatch: {destination}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def file_hash(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata_archive(path, fetch):
    if not path.exists() and fetch:
        url = f"{RELEASE}/{ARCHIVE_PREFIX}_scene_pickles.tar.gz"
        with io.BufferedReader(cameras.CameraArchiveStream(url), buffer_size=cameras.ARCHIVE_BLOCK_BYTES) as stream:
            atomic_copy(stream, path, METADATA_SHA256)
    elif file_hash(path) != METADATA_SHA256:
        raise ValueError(f"Metadata checksum mismatch: {path}")
    return path


def synthetic_inputs(rows, groups):
    expected = {token: len(pairs) for current, earlier, pairs in groups for token in (current, earlier)}
    seen = Counter()
    pair_ids = {token: set() for token in expected}
    pickles, images, maps = set(), set(), set()
    for row in rows:
        original = row["previous_original_scene_initial_token"]
        if original not in expected:
            continue
        token, pair = row["synthetic_scene_token"], row["pair_identifier"]
        if not TOKEN_PATTERN.fullmatch(token) or not TOKEN_PATTERN.fullmatch(pair):
            raise ValueError("Invalid synthetic scene token or pair identifier")
        filename = SCENES / f"{token}.pkl"
        if filename in pickles or pair in pair_ids[original]:
            raise ValueError(f"Duplicate synthetic scene or pair for {original}")
        pickles.add(filename)
        pair_ids[original].add(pair)
        seen[original] += 1
        maps.add(row["map_name"])
        for camera in cameras.CAMERAS:
            path = PurePosixPath(row[f"frame_3_{camera.lower()}_path"])
            if (len(path.parts) != 3 or path.parts[:2] != (row["log_name"], camera)
                    or any(part in ("/", "..") for part in path.parts)
                    or path.suffix.lower() not in (".jpg", ".jpeg")):
                raise ValueError(f"Unexpected synthetic camera path for {token}: {path}")
            images.add(path)
    if seen != expected or any(pair_ids[current] != pair_ids[earlier] for current, earlier, _ in groups):
        raise ValueError("Synthetic metadata does not cover the complete official groups")
    return pickles, images, maps


def extract_metadata(path, destination, groups):
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.name == ATTRIBUTES and member.isfile():
                with archive.extractfile(member) as source:
                    table = io.StringIO(source.read().decode("utf-8"))
                requested, images, maps = synthetic_inputs(csv.DictReader(table), groups)
                break
        else:
            raise ValueError("NAVhard archive has no synthetic scene metadata")
        saved = set()
        for member in archive:
            name = PurePosixPath(member.name)
            if member.isfile() and name in requested:
                with archive.extractfile(member) as source:
                    atomic_copy(source, destination / name)
                saved.add(name)
                if saved == requested:
                    break
    check_tokens({str(name) for name in requested}, {str(name) for name in saved}, "Synthetic scene pickles")
    return len(saved), images, maps


def link_directory(source, destination):
    if not source.is_dir():
        raise ValueError(f"Required dataset directory is missing: {source}")
    if destination.is_symlink() or destination.exists():
        if destination.resolve() != source.resolve():
            raise ValueError(f"Dataset directory already points to another source: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(source.resolve(), destination.parent.resolve())
    try:
        destination.symlink_to(relative, target_is_directory=True)
    except FileExistsError:
        if destination.resolve() != source.resolve():
            raise


def fetch_synthetic_cameras(requested, destination):
    if not requested:
        return 0
    url = f"{RELEASE}/{ARCHIVE_PREFIX}_curr_sensors.tar.gz"
    with io.BufferedReader(cameras.CameraArchiveStream(url), buffer_size=cameras.ARCHIVE_BLOCK_BYTES) as stream:
        missing = cameras.extract_cameras(stream, destination, requested)
        transferred = stream.raw.position
    if missing:
        raise ValueError(f"Current sensor archive lacks {len(missing)} selected images")
    return transferred


def prepare(original, destination, archive, group_ids, fetch):
    groups = split_groups(SPLIT, group_ids)
    first = {token for current, earlier, _ in groups for token in (current, earlier)}
    log_names = yaml.safe_load((SCRIPT_DIR / "config/common/train_test_split/scene_filter" / f"{SPLIT}.yaml").read_text())["log_names"]
    original_logs = original / "navsim_logs/test"
    original_images = cameras.original_camera_files(original_logs, log_names, first)
    metadata = metadata_archive(archive, fetch)
    link_directory(original_logs, destination / "navsim_logs/test")
    link_directory(maps_directory(original), destination / "nuplan-maps-v1.0")
    synthetic_count, synthetic_images, maps = extract_metadata(metadata, destination, groups)

    original_sensor_path = destination / "sensor_blobs/test"
    original_missing = cameras.missing_cameras(original_sensor_path, original_images)
    source_sensor_path = original / "sensor_blobs/test"
    local_images = original_missing - cameras.missing_cameras(source_sensor_path, original_missing)
    for image in local_images:
        with (source_sensor_path / image).open("rb") as source:
            atomic_copy(source, original_sensor_path / image)
    original_missing -= local_images
    synthetic_sensor_path = destination / SPLIT / "sensor_blobs"
    synthetic_missing = cameras.missing_cameras(synthetic_sensor_path, synthetic_images)
    transferred = 0
    if fetch:
        archives = {}
        if original_missing:
            url = f"{cameras.OPENSCENE_RELEASE}/openscene_sensor_test_0-31.json"
            with urlopen(url, timeout=30, context=cameras.TLS_CONTEXT) as source:
                archives = cameras.camera_archives(original_missing, json.load(source))
        with ThreadPoolExecutor(max_workers=3) as pool:
            synthetic_task = pool.submit(fetch_synthetic_cameras, synthetic_missing, synthetic_sensor_path)
            original_tasks = [pool.submit(cameras.fetch_archive, shard, images, original_sensor_path)
                              for shard, images in archives.items()]
            transferred = synthetic_task.result()
            for task in original_tasks:
                task.result()
        original_missing, synthetic_missing = set(), set()

    return {"split": SPLIT, "groups": [row[0] for row in groups], "maps": sorted(maps), "source": RELEASE,
            "original_scenes": len(first), "synthetic_scenes": synthetic_count,
            "original_images": len(original_images), "synthetic_images": len(synthetic_images),
            "missing_images": len(original_missing) + len(synthetic_missing),
            "synthetic_archive_bytes_read": transferred}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Dataset with official OpenScene test logs and nuPlan maps")
    parser.add_argument("dataset", type=Path, help="Output dataset root for NAVhard")
    parser.add_argument("--group", action="append", required=True, help="Official first-stage group ID, repeat to combine")
    parser.add_argument("--metadata-archive", type=Path, help="Local official NAVhard v2.2 scene pickles archive")
    parser.add_argument("--fetch", action="store_true", help="Download missing metadata and stream needed JPEGs")
    args = parser.parse_args()
    archive = args.metadata_archive or args.dataset.parent / "archives/scene_pickles.tar.gz"
    try:
        report = prepare(args.original, args.dataset, archive, args.group, args.fetch)
        print(json.dumps(report))
    except (OSError, KeyError, ValueError, tarfile.TarError, EOFError) as error:
        parser.exit(1, f"NAVhard data: {error}\n")


if __name__ == "__main__":
    main()
