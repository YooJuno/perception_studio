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
import matching_assets
import nerf_assets
import fast_foundationstereo_assets
from bop_published import fetch_published_bop
from fetch_examples import MAX_LIMIT, Budget, cache_lock, json_file, write_file
from dataset_download import run_job


def fetch_pose_baseline(cache, progress, cancel, max_bytes):
    from benchmark_foundationpose import CASES
    output = cache / "pose-baseline-14"
    output.mkdir(parents=True, exist_ok=True)
    splits = {"itodd": "val", "xyzibd": "val", "lmo": "test_all",
              "tless": "test_primesense_all", "ycbv": "test_all"}
    done = 0
    selected = list(dict.fromkeys((name, scene, image) for name, scene, _, image, _, _ in CASES))
    sources = []
    for number, (name, scene, image) in enumerate(selected):
        previous = done

        def emit(event):
            if progress:
                received = previous + event.get("bytes_done", 0)
                progress({**event, "dataset_id": "pose-baseline-14", "bytes_done": received,
                          "bytes_remaining": max_bytes - received,
                          "max_bytes": max_bytes, "message": f"Fixed cases {number + 1}/{len(selected)} · {name} {image}"})

        result = fetch_bop(name, splits[name], [int(scene)], output / name, first=image, frames=1, objects=0,
                           max_bytes=max_bytes - done, progress=emit, cancel=cancel)
        done += result["downloaded_bytes"]
        sources.append(result)
        for case in CASES:
            if (case[0], case[1], case[3]) != (name, scene, image):
                continue
            sensor, instance = case[2], case[4]
            suffix = "" if sensor == "default" else f"_{sensor}"
            relative = next(key for key in result["scenes"] if key.endswith("/" + scene))
            path = output / name / relative
            if not (path / f"mask_visib{suffix}" / f"{image:06}_{instance:06}.png").is_file():
                raise ValueError(f"Fixed case is unavailable in the official archive: {case}")
    manifest = {"complete": True, "dataset": "pose-baseline-14", "path": str(output), "cases": CASES,
                "sources": sources, "downloaded_bytes": done}
    json_file(output, "SOURCE.json", manifest, replace=True)
    return manifest


def fetch_xyz_multiview(cache, progress, cancel, max_bytes):
    output = cache / "xyzibd-multiview" / "xyzibd"
    done, sources = 0, []
    for number in (0, 12, 25, 37):
        previous = done
        def emit(event):
            if progress:
                received = previous + event.get("bytes_done", 0)
                progress({**event, "dataset_id": "xyzibd-multiview", "bytes_done": received,
                          "bytes_remaining": max_bytes - received, "max_bytes": max_bytes,
                          "message": f"XYZ-IBD calibrated capture {number}"})
        result = fetch_bop("xyzibd", "val", [30], output, first=number, frames=1, objects=0,
                           max_bytes=max_bytes - done, progress=emit, cancel=cancel)
        done += result["downloaded_bytes"]; sources.append(result)
    manifest = {"complete": True, "dataset": "xyzibd-multiview", "path": str(output.parent),
                "captures": [0, 12, 25, 37], "scene": 30, "sources": sources, "downloaded_bytes": done}
    json_file(output.parent, "SOURCE.json", manifest, replace=True)
    return manifest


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
            budget.emit(phase="downloading", message=f"Downloading USDA {name}")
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
    learned = dataset == matching_assets.MODEL_ID
    assets = foundationpose_assets.ASSETS if foundationpose else matching_assets.ASSETS if learned else MODEL_ASSETS[dataset]
    cache.mkdir(parents=True, exist_ok=True)
    with cache_lock(cache):
        output.mkdir(parents=True, exist_ok=True)
        budget = Budget(output / "download-ledger.json", max_bytes, dataset_id=dataset,
                        progress=progress, cancel=cancel)
        if learned:
            matching_assets.download_assets(output, budget)
        for name, (url, digest) in assets.items():
            if matches(output / name, digest):
                continue
            remote = open_remote(url, budget)
            budget.check(remote.size)
            if remote.size > (70_000_000 if foundationpose else 56_000_000):
                raise ValueError("Unexpected model artifact size")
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
        result["provenance"] = foundationpose_assets.provenance() if foundationpose else matching_assets.provenance() if learned else model_provenance(dataset)
        if foundationpose:
            foundationpose_assets.install_runtime(output, budget)
            result.update(runtime=f"SpatialHub {foundationpose_assets.VERSION}", license=foundationpose_assets.LICENSE)
        elif learned:
            matching_assets.install_runtime(output, budget)
            result["runtime"] = "SuperPoint + LightGlue / PyTorch CPU 2.6.0"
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


def fetch_research_model(assets, runtime, cache, progress, cancel, max_bytes, *, allowed_bytes=MAX_LIMIT):
    if type(max_bytes) is not int or not 0 < max_bytes <= allowed_bytes:
        raise ValueError(f"Byte budget must be an integer in 1..{allowed_bytes}")
    dataset = assets.MODEL_ID
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / dataset
    with cache_lock(cache):
        output.mkdir(parents=True, exist_ok=True)
        budget = Budget(output / "download-ledger.json", min(max_bytes, MAX_LIMIT), dataset_id=dataset, progress=progress, cancel=cancel)
        # MapAnything's single pinned checkpoint exceeds the shared archive reader's cap.
        budget.limit = max_bytes
        assets.download_assets(output, budget)
        assets.install_runtime(output, budget)
        result = {"complete": True, "dataset": dataset, "path": str(output), "downloaded_bytes": budget.bytes_done,
                  "runtime": runtime, "provenance": assets.provenance()}
        budget.checkpoint(); json_file(output, "SOURCE.json", result, replace=True)
    return result


def fetch_eth3d_stereo(cache, progress, cancel, max_bytes):
    import eth3d_stereo_data
    dataset = eth3d_stereo_data.DATASET_ID
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / dataset
    with cache_lock(cache):
        output.mkdir(parents=True, exist_ok=True)
        budget = Budget(output / "download-ledger.json", max_bytes, dataset_id=dataset, progress=progress, cancel=cancel)
        eth3d_stereo_data.download_assets(output, budget)
        result = {"complete": True, "dataset": dataset, "path": str(output), "downloaded_bytes": budget.bytes_done,
                  "provenance": eth3d_stereo_data.provenance()}
        budget.checkpoint()
        json_file(output, "SOURCE.json", result, replace=True)
    return result


def fetch(dataset, *, cache, progress, cancel, max_bytes):
    if dataset == "pose-baseline-14":
        return fetch_pose_baseline(cache, progress, cancel, max_bytes)
    if dataset == "xyzibd-multiview":
        return fetch_xyz_multiview(cache, progress, cancel, max_bytes)
    if dataset == "bop-ycbv-poses":
        return fetch_published_bop(cache, progress, cancel, max_bytes)
    if dataset in MODEL_ASSETS or dataset in ("foundationpose", matching_assets.MODEL_ID):
        return fetch_onnx_model(dataset, cache, progress, cancel, max_bytes)
    if dataset == meta_sam21_assets.MODEL_ID:
        return fetch_meta_sam21(cache, progress, cancel, max_bytes)
    if dataset == nerf_assets.MODEL_ID:
        return fetch_research_model(nerf_assets, "NeRF-pytorch / PyTorch CPU 2.6.0", cache, progress, cancel, max_bytes)
    if dataset == fast_foundationstereo_assets.MODEL_ID:
        return fetch_research_model(fast_foundationstereo_assets, "NVIDIA Fast-FoundationStereo / PyTorch CPU 2.6.0",
                                    cache, progress, cancel, max_bytes)
    if dataset == "eth3d-stereo-training":
        return fetch_eth3d_stereo(cache, progress, cancel, max_bytes)
    if dataset == "mapanything-apache":
        import mapanything_assets
        return fetch_research_model(mapanything_assets, "Original MapAnything / PyTorch CPU",
                                    cache, progress, cancel, max_bytes, allowed_bytes=6_000_000_000)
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
