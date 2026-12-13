"""Fetch the original OpenScene Mini logs and nuPlan maps for NAVSIM training."""

import argparse
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import zipfile

if __package__:
    from .spatial_retrieval_inputs import download, safe_asset, sha256, write_json
else:
    from spatial_retrieval_inputs import download, safe_asset, sha256, write_json


DATA_REVISION = "a76f840b65e972bc45e56c2adced897498e9a026"
ARCHIVES = {
    "openscene_metadata_mini.tgz": {
        "url": f"https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/{DATA_REVISION}/openscene-v1.1/openscene_metadata_mini.tgz",
        "size": 534344190, "sha256": "c2e08867e062ba916eccd56df191e728d42fb94de854c28f2226eed14cecd8be"},
    "nuplan-maps-v1.1.zip": {
        "url": "https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip",
        "size": 970997691, "sha256": "444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05"},
}


def extract_tar(archive, output):
    with tarfile.open(archive, "r:gz") as source:
        for member in source.getmembers():
            # Original Mini metadata contains only directories and pickle files. Never materialize links.
            if not (member.isfile() or member.isdir()):
                raise ValueError("A Mini archive member is not a regular file or directory")
            safe_asset(member.name.rstrip("/"))
            (output / member.name).resolve().relative_to(output.resolve())
        source.extractall(output, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))


def extract_zip(archive, output):
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            safe_asset(member.filename.rstrip("/"))
            (output / member.filename).resolve().relative_to(output.resolve())
            kind = (member.external_attr >> 16) & 0o170000
            if kind not in (0, 0o040000, 0o100000):
                raise ValueError("A map archive member is not a regular file or directory")
        source.extractall(output)  # ZipFile checks each extracted member's CRC.


def fetch(args):
    if os.path.lexists(args.output):
        raise FileExistsError("Choose a new NAVSIM input directory")
    if args.cache == args.output or args.output in args.cache.parents:
        raise ValueError("Keep the archive cache outside the extracted input directory")
    args.cache.mkdir(parents=True, exist_ok=True)
    for name, origin in ARCHIVES.items():
        print("Checking/downloading " + name, flush=True)
        archive = args.cache / name
        download(origin["url"], archive, origin["sha256"])
        if archive.stat().st_size != origin["size"]:
            raise ValueError("A training archive has a different published byte count")
    if os.path.lexists(args.output):
        raise FileExistsError("Choose a new NAVSIM input directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".navsim-inputs-", dir=args.output.parent) as directory:
        stage = Path(directory) / "result"
        stage.mkdir()
        extract_tar(args.cache / "openscene_metadata_mini.tgz", stage)
        extract_zip(args.cache / "nuplan-maps-v1.1.zip", stage)
        original_logs = stage / "openscene-v1.1/meta_datas/mini"
        logs = stage / "navsim_logs/mini"
        logs.parent.mkdir()
        original_logs.rename(logs)
        original_logs.parent.rmdir()
        original_logs.parent.parent.rmdir()
        maps = stage / "nuplan-maps-v1.0"
        if not list(logs.glob("*.pkl")) or not (maps / "nuplan-maps-v1.0.json").is_file():
            raise ValueError("The original archives did not contain Mini logs and nuPlan maps")
        (stage / "sensor_blobs/mini").mkdir(parents=True)
        record = {"type": "NavsimMiniTrainingInputs", "schema_version": 1, "archives": ARCHIVES,
                  "scope": "Mini metadata and maps; no camera/LiDAR sensor blobs or reactive scenes",
                  "dataset_revision": DATA_REVISION,
                  "artifacts": {str(path.relative_to(stage)): sha256(path) for path in stage.rglob("*") if path.is_file()}}
        write_json(stage / "provenance.json", record)
        if os.path.lexists(args.output):
            raise FileExistsError("Another process created the input directory")
        stage.rename(args.output)
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Reuse SHA-256 checked complete archives")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache, args.output = args.cache.absolute(), args.output.absolute()
    try:
        fetch(args)
    except (KeyError, OSError, TypeError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(1, f"NAVSIM inputs: {error}\n")


if __name__ == "__main__":
    main()
