"""Run DUFOMap and the KTH Dynamic Map Benchmark on registered LiDAR scans."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
import uuid
import zipfile

import numpy as np

if __package__:
    from .nuscenes_download import install_lock
    from .object_clouds import write_pcd
    from .processing_queue import digest, read_json, write_json
else:
    from nuscenes_download import install_lock
    from object_clouds import write_pcd
    from processing_queue import digest, read_json, write_json

BENCHMARK_REVISION = "8b60f36a735a910b8c54b7eb12438db76fb32460"
DUFOMAP_REVISION = "9e239ddd5995136e14f5212f33382a6ebc59e518"
UFOMAP_REVISION = "fcb20f445d257280c039c07ab756c9d5b37ebd78"
RECORD = "https://zenodo.org/records/10886629"
DATASETS = {
    "00": (384805963, "87f856c4dd1ad05d0ffd4171f92780a0"),
    "05": (864031928, "6bed4fc1e19b7d3e3b08ed6da03ed664"),
    "av2": (1341182412, "98005cb45457720a4361ef84b83eab39"),
    "semindoor": (620814424, "1f15b15fc0e8d649e176e3f8f95d05c7"),
    "kthcampus": (256358471, "6263745a391e7ada169c82755b1c9d0b"),
    "twofloor": (725117990, "b8ac5b8c469b9a8a34096bcc3e20edfb"),
}
PREVIEW_POINTS = 100_000
IMAGE = f"perception-studio/dufomap:{DUFOMAP_REVISION[:8]}-{BENCHMARK_REVISION[:8]}"
PLATFORM = "linux/amd64"


def fetch(cache, dataset, archive=None):
    expected_size, md5 = DATASETS[dataset]
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / dataset
    with install_lock(cache / f".{dataset}.lock"):
        receipt = destination / "download.json"
        if receipt.is_file():
            expected = read_json(receipt)
            if expected.get("archive_md5") != md5 or len(scans(destination)) != expected.get("scans"):
                raise ValueError("The installed benchmark sequence is incomplete")
            return destination
        if destination.exists():
            raise ValueError("Choose another cache or move the incomplete sequence folder")
        if archive is None:
            archive = cache / f".{dataset}.zip.part"
            if not archive.exists() or archive.stat().st_size < expected_size:
                subprocess.run(["curl", "--fail", "--location", "--progress-bar", "--show-error", "--continue-at", "-",
                                "--output", str(archive), f"{RECORD}/files/{dataset}.zip"], check=True)
        if archive.stat().st_size != expected_size:
            raise ValueError("The KTH archive size did not match the dataset release")
        with archive.open("rb") as stream:
            hash_md5 = hashlib.md5()
            while block := stream.read(1 << 20):
                hash_md5.update(block)
        if hash_md5.hexdigest() != md5:
            raise ValueError("The KTH archive failed its published checksum")
        print(f"Extracting the official {dataset} sequence", flush=True)
        with TemporaryDirectory(prefix=f".{dataset}-", dir=cache) as temporary:
            stage = Path(temporary) / "sequence"
            (stage / "pcd").mkdir(parents=True)
            with zipfile.ZipFile(archive) as bundle:
                for entry in bundle.infolist():
                    name = Path(entry.filename)
                    if name.name == "gt_cloud.pcd":
                        out = stage / name.name
                    elif name.parent.name == "pcd" and re.fullmatch(r"\d+\.pcd", name.name):
                        out = stage / "pcd" / name.name
                    else:
                        continue
                    with bundle.open(entry) as original, out.open("xb") as target:
                        shutil.copyfileobj(original, target, 1 << 20)
            write_json(stage / "download.json", {"source": RECORD, "dataset": dataset, "archive_md5": md5,
                                                  "scans": len(scans(stage))})
            stage.rename(destination)
        if archive == cache / f".{dataset}.zip.part":
            archive.unlink()
        return destination


def scans(data):
    files = sorted((p for p in (data / "pcd").glob("*.pcd") if p.is_file()), key=lambda path: path.name)
    if not files or not all(re.fullmatch(r"\d+\.pcd", p.name) for p in files):
        raise ValueError("Choose a KTH-format folder with numerically named PCD scans in pcd/")
    return files


def points(path):
    fields = {}
    with path.open("rb") as stream:
        for _ in range(24):
            line = stream.readline(1024).strip().decode("ascii")
            if not line or line.startswith("#"):
                continue
            key, *value = line.split()
            fields[key] = value
            if key == "DATA":
                break
        offset = stream.tell()
    expected = ["x", "y", "z"]
    if (fields.get("DATA") != ["binary"] or fields.get("FIELDS", [])[:3] != expected or
            fields.get("TYPE", [])[:3] != ["F"] * 3 or fields.get("SIZE", [])[:3] != ["4"] * 3):
        raise ValueError(f"Expected an uncompressed binary XYZ PCD: {path.name}")
    sizes = [int(size) for size in fields["SIZE"]]
    counts = [int(count) for count in fields.get("COUNT", ["1"] * len(sizes))]
    if len(sizes) != len(counts) or not all(size == 4 for size in sizes) or not all(count == 1 for count in counts):
        raise ValueError(f"Unexpected PCD field layout: {path.name}")
    count = int(fields["POINTS"][0])
    if count <= 0 or offset + count * 4 * len(sizes) != path.stat().st_size:
        raise ValueError(f"Incorrect point count in {path.name}")
    return np.memmap(path, dtype="<f4", mode="r", offset=offset, shape=(count, len(sizes))), fields


def preview(path, source, selection=None):
    if selection is not None and len(selection) == 0:
        return None
    count = len(source) if selection is None else len(selection)
    chosen = np.linspace(0, count - 1, min(PREVIEW_POINTS, count), dtype=np.int64)
    result = np.zeros((len(chosen), 4), dtype=np.float32)
    result[:, :3] = source[chosen if selection is None else selection[chosen], :3]
    if not np.isfinite(result).all():
        raise ValueError("Map preview contains invalid points")
    write_pcd(path, result)
    return path.name


def score(reference, prediction, folder):
    true_points, source_fields = points(reference)
    projected, pred_fields = points(prediction)
    if (len(true_points) != len(projected) or source_fields["FIELDS"] != ["x", "y", "z", "intensity"] or
            pred_fields["FIELDS"] != source_fields["FIELDS"]):
        raise ValueError("The benchmark prediction does not match the labeled reference layout")
    if not np.all((true_points[:, 3] == 0) | (true_points[:, 3] == 1)) or not np.all(
            (projected[:, 3] == 0) | (projected[:, 3] == 1)):
        raise ValueError("KTH labels must contain only static 0 and dynamic 1")
    if not np.array_equal(true_points[:, :3], projected[:, :3]):
        raise ValueError("The benchmark did not preserve ground-truth point ordering")
    truth_static = true_points[:, 3] == 0
    kept = projected[:, 3] == 0
    counts = {"static_kept": int(np.count_nonzero(truth_static & kept)),
              "static_removed": int(np.count_nonzero(truth_static & ~kept)),
              "dynamic_kept": int(np.count_nonzero(~truth_static & kept)),
              "dynamic_removed": int(np.count_nonzero(~truth_static & ~kept))}
    sa = counts["static_kept"] / int(truth_static.sum()) if truth_static.any() else None
    da = counts["dynamic_removed"] / int((~truth_static).sum()) if not truth_static.all() else None
    previews = {"static_removed": preview(folder / "static-removed.pcd", true_points, np.flatnonzero(truth_static & ~kept)),
                "dynamic_kept": preview(folder / "dynamic-kept.pcd", true_points, np.flatnonzero(~truth_static & kept))}
    return {**counts, "static_accuracy": sa, "dynamic_accuracy": da,
            "associated_accuracy": math.sqrt(sa * da) if sa is not None and da is not None else None}, previews


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    with install_lock(cache / ".dufomap-install.lock"), TemporaryDirectory(dir=cache) as context:
        report = cache / "runtime.json"
        print("Building the original DUFOMap and KTH evaluator in an isolated Linux image", flush=True)
        subprocess.run(["docker", "build", "--platform", PLATFORM, "--tag", IMAGE,
                        "--build-arg", f"DUFOMAP_REVISION={DUFOMAP_REVISION}",
                        "--build-arg", f"UFOMAP_REVISION={UFOMAP_REVISION}",
                        "--build-arg", f"BENCHMARK_REVISION={BENCHMARK_REVISION}",
                        "--file", str(Path(__file__).resolve().with_name("dufomap.Dockerfile")), context], check=True)
        container(["/usr/local/bin/dufomap_run"])
        identity = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE], text=True).strip()
        write_json(report, {"type": "KthDynamicMapRuntime", "schema_version": 1, "image": identity,
                            "dufomap_revision": DUFOMAP_REVISION, "ufomap_revision": UFOMAP_REVISION,
                            "benchmark_revision": BENCHMARK_REVISION})


def container(command, mount=None, image=IMAGE):
    name = "perception-map-" + uuid.uuid4().hex
    args = ["docker", "run", "--rm", "--name", name, "--platform", PLATFORM, "--network", "none"]
    if hasattr(os, "getuid"):
        args.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
    if mount:
        args.extend(["--mount", f"type=bind,source={mount},target=/work"])
    try:
        subprocess.run([*args, image, *command], check=True)
    except KeyboardInterrupt:
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        raise


def run(data, output, dufomap, evaluator, config, threshold, runtime=None):
    source = scans(data)
    image = None
    if runtime:
        installed = read_json(runtime)
        if (installed.get("dufomap_revision"), installed.get("ufomap_revision"), installed.get("benchmark_revision")) != (
                DUFOMAP_REVISION, UFOMAP_REVISION, BENCHMARK_REVISION):
            raise ValueError("Prepare the current DUFOMap runtime")
        image = installed["image"]
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise ValueError("Invalid benchmark runtime image ID")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output folder for map cleaning")
    output.mkdir(parents=True, exist_ok=True)
    pc_folder = output / "pcd"
    pc_folder.mkdir()
    for scan in source:
        # Keep the original input bytes and do not rewrite the source recording.
        try:
            os.link(scan, pc_folder / scan.name)
        except OSError:
            shutil.copyfile(scan, pc_folder / scan.name)
    print(f"Running original DUFOMap on {len(source)} registered scans", flush=True)
    if image:
        container(["sh", "-ec", 'sed "s/^num_threads = 0/num_threads = 8/" /opt/dufomap.toml > /work/dufomap.toml; '
                   "exec /usr/local/bin/dufomap_run /work /work/dufomap.toml"], output, image)
    else:
        shutil.copy2(config, output / "dufomap.toml")
        subprocess.run([str(dufomap), str(output), str(output / "dufomap.toml")], check=True)
    cloud = output / "dufomap_output.pcd"
    cleaned, _ = points(cloud)
    previews = {"clean": preview(output / "clean-preview.pcd", cleaned)}
    summary = {"type": "KthDynamicMapReview", "schema_version": 1, "dataset": data.name,
               "scans": len(source), "algorithm": "DUFOMap", "dufomap_revision": DUFOMAP_REVISION,
               "benchmark_revision": BENCHMARK_REVISION, "points_kept": len(cleaned),
               "clean_map": cloud.name, "clean_map_sha256": digest(cloud), "threshold_m": threshold,
               "config_sha256": digest(output / "dufomap.toml"), "container_image": image}
    reference = data / "gt_cloud.pcd"
    if reference.is_file():
        if evaluator is None and not image:
            raise ValueError("The official KTH label projection tool is required for reference scoring")
        print("Projecting the original KTH labels for map evaluation", flush=True)
        try:
            os.link(reference, output / reference.name)
        except OSError:
            shutil.copyfile(reference, output / reference.name)
        if image:
            container(["/usr/local/bin/export_eval_pcd", "/work", cloud.name, str(threshold)], output, image)
        else:
            subprocess.run([str(evaluator), str(output), cloud.name, str(threshold)], check=True)
        labels = output / "eval/dufomap_output_exportGT.pcd"
        summary["metrics"], errors = score(reference, labels, output)
        previews.update(errors)
        summary["reference_sha256"] = digest(reference)
    summary["previews"] = previews
    write_json(output / "dynamic-map.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("download")
    setup.add_argument("dataset", choices=DATASETS)
    setup.add_argument("--cache", type=Path, required=True)
    setup.add_argument("--archive", type=Path)
    installer = sub.add_parser("prepare")
    installer.add_argument("--cache", type=Path, required=True)
    job = sub.add_parser("run")
    job.add_argument("data", type=Path)
    job.add_argument("--output", type=Path, required=True)
    runtime = job.add_mutually_exclusive_group(required=True)
    runtime.add_argument("--dufomap", type=Path)
    runtime.add_argument("--runtime", type=Path)
    job.add_argument("--evaluator", type=Path)
    job.add_argument("--config", type=Path)
    job.add_argument("--threshold", type=float, default=.05)
    args = parser.parse_args()

    def cancel(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        if args.command == "download":
            print(fetch(args.cache.resolve(), args.dataset, args.archive and args.archive.resolve()), flush=True)
        elif args.command == "prepare":
            prepare(args.cache.resolve())
        else:
            if not .001 <= args.threshold <= .2:
                raise ValueError("Set the label matching distance between 1 mm and 20 cm")
            if args.dufomap and not args.config:
                raise ValueError("Choose the config for the supplied DUFOMap executable")
            run(args.data.resolve(), args.output.resolve(), args.dufomap and args.dufomap.resolve(),
                args.evaluator and args.evaluator.resolve(), args.config and args.config.resolve(), args.threshold,
                args.runtime and args.runtime.resolve())
    except KeyboardInterrupt:
        parser.exit(130, "Dynamic map job stopped.\n")
    except (KeyError, ValueError, OSError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Dynamic map benchmark: {error}\n")


if __name__ == "__main__":
    main()
