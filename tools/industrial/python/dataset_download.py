"""Launch a 3D Machine Vision example through the Vision download worker protocol."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import time
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from industrial_data import fetch_bop, open_remote
from industrial_handeye_data import prepare
from mask_model_assets import MODEL_ASSETS, matches, model_provenance
import foundationpose_assets
import meta_sam21_assets
from bop_published import fetch_published_bop
from fetch_examples import Budget, cache_lock, json_file, write_file
from dataset_download import run_job


def fetch_handeye(cache, progress, cancel, max_bytes):
    source = {
        "DS1": (44531195, "5ea8ab9b0781ea4431d5ea0316d0df695c1b0244eb7b22d6341a6f241c3a279d",
                ("daniilidis",)),
        "DS8": (44531219, "d52f32df6795519c81c5fe3b20bc5c079d47aecd1750ff387b49b3db846158ec",
                ("daniilidis", "daniilidis", "horaud")),
    }
    dataset = "usda-handeye"
    output = cache / dataset
    cache.mkdir(parents=True, exist_ok=True)
    with cache_lock(cache):
        output.mkdir(parents=True, exist_ok=True)
        budget = Budget(output / "download-ledger.json", max_bytes, dataset_id=dataset, progress=progress,
                        cancel=cancel)
        recordings = []
        archives = []
        for name, (file_id, sha256, methods) in source.items():
            url = f"https://ndownloader.figshare.com/files/{file_id}"
            archive_name = f".source/{name}.zip"
            archive_path = output / archive_name
            archives.append(url)
            cached = archive_path.is_file() and hashlib.sha256(archive_path.read_bytes()).hexdigest() == sha256
            if not cached:
                remote = open_remote(url, budget)
                budget.check(remote.size)
                data = bytearray()
                for offset in range(0, remote.size, 4_000_000):
                    count = min(4_000_000, remote.size - offset)
                    for attempt in range(3):
                        budget.checkpoint()
                        try:
                            data.extend(remote.at(offset, count))
                            break
                        except TimeoutError:
                            if attempt == 2:
                                raise
                            time.sleep(.5 * (attempt + 1))
                if hashlib.sha256(data).hexdigest() != sha256:
                    raise ValueError(f"Official {name} archive differs from its verified copy")
                write_file(output, archive_name, data, replace=True)
            with ZipFile(archive_path) as archive:
                for info in archive.infolist():
                    budget.checkpoint()
                    path = PurePosixPath(info.filename)
                    if info.is_dir() or not path.parts or path.parts[0] != name:
                        continue
                    write_file(output, f"{name}/{path.as_posix()}", archive.read(info), replace=True)
            for camera, method in enumerate(methods):
                budget.checkpoint()
                budget.emit(phase="preparing", message=f"Preparing {name} camera {camera}")
                job = prepare(output / name / name, camera, 5, method)
                json_file(output, f"{name.lower()}-camera{camera}.json", job, replace=True)
                recordings.append(job["recording"])
        result = {"complete": True, "dataset": dataset, "recordings": recordings, "archives": archives,
                  "path": str(output), "downloaded_bytes": budget.bytes_done}
        json_file(output, "SOURCE.json", result, replace=True)
    return result


def fetch_onnx_model(dataset, cache, progress, cancel, max_bytes):
    output = cache / dataset
    foundationpose = dataset == "foundationpose"
    assets = foundationpose_assets.ASSETS if foundationpose else MODEL_ASSETS[dataset]
    cache.mkdir(parents=True, exist_ok=True)
    with cache_lock(cache):
        output.mkdir(parents=True, exist_ok=True)
        budget = Budget(output / "download-ledger.json", max_bytes, dataset_id=dataset,
                        progress=progress, cancel=cancel)
        for name, (url, digest) in assets.items():
            if matches(output / name, digest):
                continue
            remote = open_remote(url, budget)
            budget.check(remote.size)
            if remote.size > (70_000_000 if foundationpose else 56_000_000):
                raise ValueError("Unexpected ONNX artifact size")
            data = bytearray()
            for offset in range(0, remote.size, 4_000_000):
                for attempt in range(3):
                    budget.checkpoint()
                    try:
                        data.extend(remote.at(offset, min(4_000_000, remote.size - offset)))
                        break
                    except TimeoutError:
                        if attempt == 2:
                            raise
                        time.sleep(.5 * (attempt + 1))
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{name} does not match its published SHA256")
            write_file(output, name, data, replace=True)
        result = {"complete": True, "dataset": dataset, "path": str(output), "artifacts": assets,
                  "downloaded_bytes": budget.bytes_done}
        result["provenance"] = foundationpose_assets.provenance() if foundationpose else model_provenance(dataset)
        if foundationpose:
            foundationpose_assets.install_runtime(output, budget)
            result.update(runtime=f"SpatialHub {foundationpose_assets.VERSION}", license=foundationpose_assets.LICENSE)
        budget.checkpoint()
        json_file(output, "SOURCE.json", result, replace=True)
    return result


def fetch_meta_sam21(cache, progress, cancel, max_bytes):
    dataset = meta_sam21_assets.MODEL_ID
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / dataset
    with cache_lock(cache):
        output.mkdir(parents=True, exist_ok=True)
        budget = Budget(output / "download-ledger.json", max_bytes, dataset_id=dataset, progress=progress, cancel=cancel)
        meta_sam21_assets.download_assets(output, budget)
        meta_sam21_assets.install_runtime(output, budget)
        result = {"complete": True, "dataset": dataset, "path": str(output), "downloaded_bytes": budget.bytes_done,
                  "runtime": f"PyTorch CPU {meta_sam21_assets.TORCH}", "provenance": meta_sam21_assets.provenance()}
        budget.checkpoint()
        json_file(output, "SOURCE.json", result, replace=True)
    return result


def fetch(dataset, *, cache, progress, cancel, max_bytes):
    if dataset == "bop-ycbv-poses":
        return fetch_published_bop(cache, progress, cancel, max_bytes)
    if dataset in MODEL_ASSETS or dataset == "foundationpose":
        return fetch_onnx_model(dataset, cache, progress, cancel, max_bytes)
    if dataset == meta_sam21_assets.MODEL_ID:
        return fetch_meta_sam21(cache, progress, cancel, max_bytes)
    if dataset == "usda-handeye":
        return fetch_handeye(cache, progress, cancel, max_bytes)
    presets = {
        "itodd": ("val", [1], 54, 0),
        "xyzibd": ("val", [30, 40], 200, 3),
        "ycbv": ("test_all", [48, 49, 50], 600, 4),
        "tless": ("test_primesense_all", [1, 19], 504, 4),
        "lmo": ("test_all", [2], 1200, 4),
        "ipd": ("val", [0, 9, 11], 7, 4),
        "itoddmv": ("val", [1], 55, 4),
    }
    split, scenes, frames, masks = presets[dataset]
    return fetch_bop(dataset, split, scenes, cache / dataset, frames=frames, objects=masks,
                     max_bytes=max_bytes, progress=progress, cancel=cancel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--max-bytes", type=int, required=True)
    parser.add_argument("--cancel-file", type=Path)
    args = parser.parse_args()

    def emit(event):
        print(json.dumps(event, allow_nan=False), flush=True)

    return run_job(args.dataset, args.cache, args.max_bytes, args.cancel_file, emit, fetcher=fetch)


if __name__ == "__main__":
    raise SystemExit(main())
