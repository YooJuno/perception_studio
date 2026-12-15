"""Fetch selected BOP RGB-D frames and meshes from the official archives."""

import argparse
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
import re
import ssl
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import certifi
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modules/vision/python"))
from fetch_examples import Budget, DownloadError, HTTPRange, cache_lock, extract_zip
from studio_sample_tools import _prefetch_stereo_groups, _reuse_stereo_file, _stereo_zip_groups

DATASETS = {"itodd": ("val", "test_all"), "xyzibd": ("val",), "ycbv": ("test_all",),
            "tless": ("test_primesense_all",), "lmo": ("test_all",), "ipd": ("val",), "itoddmv": ("val",)}
IMAGE_TYPES = (".png", ".tif", ".tiff", ".jpg", ".jpeg")


def archive_name(dataset, split):
    return f"https://huggingface.co/datasets/bop-benchmark/{dataset}/resolve/main/{dataset}_{split}.zip?download=true"


def open_remote(url, budget):
    context = ssl.create_default_context(cafile=certifi.where())

    def open_range(request):
        # DNS and CDN handoffs can fail between adjacent ZIP ranges. Retry
        # requests that did not return a body before falling back to resume.
        for attempt in range(4):
            budget.checkpoint()
            try:
                return urlopen(request, timeout=25, context=context)
            except HTTPError as error:
                if error.code not in (429, 502, 503, 504) or attempt == 3:
                    raise
                error.close()
            except (URLError, TimeoutError):
                if attempt == 3:
                    raise
            time.sleep(.35 * 2**attempt)

    return HTTPRange(url, budget, opener=open_range)


def merge_nearby_ranges(groups):
    # Masks for the same frame occur together in the archive. Reading a short
    # intervening range is cheaper than opening another connection for each.
    buffered = None
    for members, start, end in groups:
        if buffered is not None:
            pending, first, last = buffered
            if first < last <= start < end <= first + 8_000_000 and start - last <= 24_576:
                pending.extend(members)
                buffered = pending, first, end
                continue
            yield buffered
        buffered = members, start, end
    if buffered is not None:
        yield buffered


def extract_selected(archive, remote, output, selected):
    pending = []
    for name, info in selected.items():
        remote.budget.checkpoint()
        if _reuse_stereo_file(remote, info, output, name, ()) is None:
            pending.append((info, name))
    copied = len(selected) - len(pending)
    remote.budget.emit(files_done=copied, files_total=len(selected))
    groups = merge_nearby_ranges(_stereo_zip_groups(archive, pending))
    for group, reader in _prefetch_stereo_groups(remote, groups):
        for info, name in group:
            remote.budget.checkpoint()
            extract_zip(reader, info, output, name)
        copied += len(group)
        remote.budget.emit(files_done=copied)


def fetch_models(dataset, output, budget):
    remote = open_remote(archive_name(dataset, "models"), budget)
    with ZipFile(remote) as archive:
        selected = {}
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if path.parent.name in ("models", "models_cad", "models_eval") and (
                    path.suffix == ".ply" or path.name == "models_info.json" or
                    re.fullmatch(r"obj_[0-9]{6}\.(?:png|jpe?g)", path.name, re.IGNORECASE)):
                selected[f"{path.parent.name}/{path.name}"] = member
        if not any(name.endswith(".ply") for name in selected):
            raise ValueError("No CAD files in the archive")
        extract_selected(archive, remote, output, selected)


def indexed_members(archive):
    scenes = defaultdict(dict)
    for member in archive.infolist():
        parts = PurePosixPath(member.filename).parts
        for i, item in enumerate(parts[:-1]):
            if re.fullmatch(r"\d{6}", item) and i > 0:
                scene = f"{parts[i-1]}/{item}"
                relative = "/".join(parts[i+1:])
                scenes[scene][relative] = member
                break
    return scenes


def scene_frames(members, scene, first, count, stride, sensor_filter, objects, output, remote, archive):
    selected = {}
    report = {}
    for name in sorted(members):
        match = re.fullmatch(r"scene_camera(\w*)\.json", name)
        if not match:
            continue
        camera = match[1]
        sensor = camera.removeprefix("_") or "default"
        if sensor_filter and sensor not in sensor_filter:
            continue
        ground_truth, info = f"scene_gt{camera}.json", f"scene_gt_info{camera}.json"
        if ground_truth not in members or info not in members:
            continue
        metadata = {f"{scene}/{filename}": members[filename] for filename in (name, ground_truth, info)}
        extract_selected(archive, remote, output, metadata)
        visibility = json.loads((output / scene / info).read_text(encoding="utf-8"))
        depths = {PurePosixPath(path).stem: path for path in members if
                  PurePosixPath(path).parent.as_posix() == f"depth{camera}"
                  and PurePosixPath(path).suffix in IMAGE_TYPES}
        images = [image for image in sorted(depths) if image.isdecimal() and int(image) >= first][::stride][:count]
        for image in images:
            selected[f"{scene}/{depths[image]}"] = members[depths[image]]
            for stream in ("rgb", "gray"):
                for extension in IMAGE_TYPES:
                    key = f"{stream}{camera}/{image}{extension}"
                    if key in members:
                        selected[f"{scene}/{key}"] = members[key]
            annotated = visibility.get(str(int(image)), ())
            best = sorted(range(len(annotated)), key=lambda i: -annotated[i].get("px_count_visib", 0))
            for instance in best[:objects] if objects else best:
                key = f"mask_visib{camera}/{image}_{instance:06}.png"
                if key in members:
                    selected[f"{scene}/{key}"] = members[key]
        if images:
            report[sensor] = len(images)
    return selected, report


def fetch_bop(dataset, split, scenes, output, *, first=0, frames=120, stride=1, sensors=None, objects=3,
              max_bytes=600_000_000, progress=None, cancel=None):
    if (split not in DATASETS[dataset] or first < 0 or min(frames, stride, max_bytes) <= 0 or objects < 0 or
            not scenes or not all(0 <= scene < 1_000_000 for scene in scenes)):
        raise ValueError("Invalid split, scene, frame selection, or transfer budget")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with cache_lock(output.parent):
        output.mkdir(parents=True, exist_ok=True)
        budget = Budget(output / "download-ledger.json", max_bytes, dataset_id=dataset, progress=progress,
                        cancel=cancel)
        fetch_models(dataset, output, budget)
        remote = open_remote(archive_name(dataset, split), budget)
        result = {}
        with ZipFile(remote) as archive:
            entries = indexed_members(archive)
            expected = {f"{scene:06}" for scene in scenes}
            for scene, members in sorted(entries.items()):
                if scene.split("/")[-1] not in expected:
                    continue
                files, report = scene_frames(members, scene, first, frames, stride, sensors,
                                             objects, output, remote, archive)
                if report:
                    budget.emit(message=f"Downloading {dataset} / {scene}")
                    extract_selected(archive, remote, output, files)
                    result[scene] = report
        if not expected <= {scene.split("/")[-1] for scene in result}:
            raise ValueError("A selected scene or sensor has no matching labeled depth images")
        source = {"complete": True, "dataset": dataset, "scenes": result, "path": str(output),
                  "downloaded_bytes": budget.bytes_done,
                  "archives": [archive_name(dataset, split), archive_name(dataset, "models")]}
        manifest = output / "SOURCE.json"
        pending = manifest.with_suffix(".tmp")
        pending.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
        pending.replace(manifest)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(DATASETS))
    parser.add_argument("--split", required=True)
    parser.add_argument("--scene", type=int, action="append", required=True)
    parser.add_argument("--sensor", action="append")
    parser.add_argument("--first-image", type=int, default=0)
    parser.add_argument("--frames", type=int, default=120, help="Frame count per selected scene and sensor")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--objects-per-image", type=int, default=3, help="Number of visible masks to keep, or zero for all")
    parser.add_argument("--max-mb", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = fetch_bop(args.dataset, args.split, args.scene, args.output, first=args.first_image,
                           frames=args.frames, stride=args.stride, sensors=args.sensor,
                           objects=args.objects_per_image, max_bytes=args.max_mb * 1_000_000)
        print(json.dumps(result))
    except (OSError, ValueError, KeyError, BadZipFile, DownloadError) as error:
        parser.exit(1, f"Industrial data: {error}\n")


if __name__ == "__main__":
    main()
