"""Prepare original front cameras from disjoint OpenScene Mini training/validation recordings."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import pickle
import shutil
from tempfile import TemporaryDirectory

import yaml

if __package__:
    from .navsim_training import CONFIG, check_source, split_logs
    from .navsim_training_data import DATA_REVISION, tls_context
    from .navsim_cameras import extract_cameras, original_camera_files
    from .spatial_retrieval_inputs import download, sha256, write_json
else:
    from navsim_training import CONFIG, check_source, split_logs
    from navsim_training_data import DATA_REVISION, tls_context
    from navsim_cameras import extract_cameras, original_camera_files
    from spatial_retrieval_inputs import download, sha256, write_json


BASE = f"https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/{DATA_REVISION}/openscene-v1.1"
INDEX = ("openscene_sensor_mini_0-31.json", 4088, "7c8a6cded3b688d252c070879afc008101c0f3e1576a3ad8de696748451c6075")
ARCHIVE = ("openscene_sensor_mini_camera/openscene_sensor_mini_camera_1.tgz", 2643534070,
           "f133603b0c1541986ff63254d6f568581f28fcf9355b293c0c0699eed3ea3cef")


def prepare(args):
    check_source()
    source = json.loads((args.inputs / "provenance.json").read_text())
    if source.get("type") != "NavsimMiniTrainingInputs" or source.get("dataset_revision") != DATA_REVISION:
        raise ValueError("Choose the audited original Mini metadata/maps input directory")
    if os.path.lexists(args.output):
        raise FileExistsError("Choose a new camera training input directory")
    args.cache.mkdir(parents=True, exist_ok=True)
    assets = {}
    for name, size, checksum in (INDEX, ARCHIVE):
        path = args.cache / PurePosixPath(name).name
        print("Checking/downloading " + path.name, flush=True)
        download(BASE + "/" + name, path, checksum, ssl_context=tls_context())
        if path.stat().st_size != size:
            raise ValueError("An original camera release asset changed size")
        assets[name] = {"url": BASE + "/" + name, "bytes": size, "sha256": checksum}
    index = json.loads((args.cache / INDEX[0]).read_text())
    logs = index["openscene_sensor_mini_1"]
    official = yaml.safe_load((CONFIG / "training/default_train_val_test_log_split.yaml").read_text())
    selected = split_logs(logs, official)
    if selected["excluded_logs"]:
        raise ValueError("The chosen original shard includes a test recording")
    root = args.inputs / "navsim_logs/mini"
    tokens = set()
    for name in logs:
        path = root / (name + ".pkl")
        if sha256(path) != source["artifacts"]["navsim_logs/mini/" + path.name]:
            raise ValueError("An original Mini metadata recording changed")
        with path.open("rb") as stream:
            frames = pickle.load(stream)
        current = {frame["token"] for frame in frames}
        if len(current) != len(frames) or tokens & current:
            raise ValueError("Original source frames must not repeat across train and validation")
        tokens |= current
    requested = original_camera_files(root, logs, tokens)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".navsim-cameras-", dir=args.output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        destination = stage / "sensor_blobs/mini"
        destination.mkdir(parents=True)
        with (args.cache / PurePosixPath(ARCHIVE[0]).name).open("rb") as archive:
            missing = extract_cameras(archive, destination, requested)
        if missing:
            raise ValueError(f"The original archive is missing {len(missing)} requested front images")
        log_destination = stage / "navsim_logs/mini"
        log_destination.mkdir(parents=True)
        for name in logs:
            shutil.copyfile(root / (name + ".pkl"), log_destination / (name + ".pkl"))
        record = {"type": "NavsimMiniCameraTrainingInputs", "schema_version": 1, "dataset_revision": DATA_REVISION,
                  "scope": "One original complete training recording and one disjoint validation recording; three front cameras",
                  "source_inputs_sha256": sha256(args.inputs / "provenance.json"), "assets": assets,
                  "split": selected, "raw_frames": len(tokens), "images": len(requested),
                  "artifacts": {path.relative_to(stage).as_posix(): sha256(path) for path in stage.rglob("*") if path.is_file()}}
        write_json(stage / "provenance.json", record)
        if os.path.lexists(args.output):
            raise FileExistsError("Another process created the camera training input directory")
        stage.rename(args.output)
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        args.inputs, args.cache, args.output = args.inputs.absolute(), args.cache.absolute(), args.output.absolute()
        prepare(args)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"NAVSIM training cameras: {error}\n")


if __name__ == "__main__":
    main()
