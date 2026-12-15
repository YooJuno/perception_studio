"""Prepare real Mini geographic inputs with the original SpatialRetrievalAD converters."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import urllib.request
from unittest.mock import patch

import numpy as np

if __package__:
    from .bevformer_inference import audit_training_split, expected_samples, sha256, write_json
else:
    from bevformer_inference import audit_training_split, expected_samples, sha256, write_json


DEVKIT_REPOSITORY = "https://github.com/SpatialRetrievalAD/SpatialRetrievalAD-Dataset-Devkit"
DEVKIT_REVISION = "2e772f42a2dd7cd9866fa8b685f85ab67c6cecef"
MAP_REPOSITORY = "https://github.com/SpatialRetrievalAD/Online-Mapping"
MAP_REVISION = "cc463405f514159a2afd0056090cdd0e5237d4df"
MAP_CONFIG = "projects/configs/maptrv2_geo/maptrv2_nusc_r50_24ep_geo.py"
MAP_CHECKPOINT_SHA256 = "0fce0c51b913d8851fee5b45e55ed58cc50cddbdc7fca9bee16ee9097db647b5"
DATA_REPOSITORY = "SpatialRetrievalAD/nuScenes-Geography-Data"
DATA_REVISION = "8dd272d343c8da0f9d713d1d4d78a8b47dad7f4d"
METADATA = {
    "frame_metadata.json": "cebb7e4c6a1594f3783060b9d437b925cb84120c89870425bb222be5b3603af9",
    "pano_metadata.json": "ff953e4693f552f7832ea8718f1bbfe83d1fb3db6ed9bd7331b585d3741c80b9",
    "unavailable_metadata.json": "31e9f5f340a81e88bd50aca9afc3b96f872e7b3fb595e03cac97d2995d08736a",
    "streetview/quality_labels.json": "175f2cf64b21d74aa6b0464d563c23aa3491d5fd78471038e704c0b3381d40a0",
}
LOCATIONS = ("boston-seaport", "singapore-hollandvillage", "singapore-onenorth", "singapore-queenstown")
VERSION = "v1.0-mini"
CAMERAS = {"CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def original_checkout(path, revision):
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision or subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError(f"Use an unmodified original checkout at {revision}")


def safe_asset(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or str(path) != name:
        raise ValueError("A geographic asset path is not a relative dataset member")
    return path


def required_assets(dataset_root, frames):
    # Released geography indexes both LiDAR sample-data and ego-pose tokens.
    tokens = set()
    for table in ("sample_data", "ego_pose"):
        tokens.update(row["token"] for row in read_json(dataset_root / VERSION / (table + ".json")))
    panos = {frames[token]["pano_id"] for token in tokens & frames.keys() if frames[token].get("pano_id")}
    if not panos or any(not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name) for name in panos):
        raise ValueError("The geographic metadata does not identify valid panoramas for this Mini dataset")
    return {"sat/" + location + ".png" for location in LOCATIONS} | {"streetview/panos/" + name + ".jpg" for name in panos}


def checked_assets(root, dataset_root):
    for name, checksum in METADATA.items():
        if sha256(root / name) != checksum:
            raise ValueError(f"Geographic metadata differs from the pinned release: {name}")
    manifest = read_json(root / "assets-manifest.json")
    rows = manifest["files"]
    wanted = required_assets(dataset_root, read_json(root / "frame_metadata.json"))
    if (manifest["revision"] != DATA_REVISION or len(rows) != len(wanted)
            or {row["path"] for row in rows} != wanted):
        raise ValueError("Use the pinned geographic assets for this complete Mini dataset")
    files = dict(METADATA)
    for row in rows:
        path = root / safe_asset(row["path"])
        checksum = row["lfs"]["oid"]
        if (type(row["size"]) is not int or row["size"] <= 0 or not re.fullmatch("[0-9a-f]{64}", checksum)
                or path.stat().st_size != row["size"] or sha256(path) != checksum):
            raise ValueError(f"A geographic image differs from its released size/hash: {row['path']}")
        files[row["path"]] = checksum
    return files


def download(url, path, checksum=None, *, ssl_context=None):
    if path.is_file() and checksum and sha256(path) == checksum:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60, context=ssl_context) as source, temporary.open("wb") as target:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            target.write(block)
            digest.update(block)
    if checksum and digest.hexdigest() != checksum:
        raise ValueError(f"The downloaded geographic asset has a different hash: {path.name}")
    temporary.replace(path)


def fetch(args):
    root = args.assets
    root.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{DATA_REPOSITORY}/resolve/{DATA_REVISION}/"
    for name, checksum in METADATA.items():
        download(base + name, root / name, checksum)
    paths = sorted(required_assets(args.dataset_root, read_json(root / "frame_metadata.json")))
    request = urllib.request.Request(f"https://huggingface.co/api/datasets/{DATA_REPOSITORY}/paths-info/{DATA_REVISION}",
        data=json.dumps({"paths": paths, "expand": True}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        files = json.load(response)
    if len(files) != len(paths) or {row["path"] for row in files} != set(paths):
        raise ValueError("The released geographic dataset is missing requested Mini images")
    for row in files:
        safe_asset(row["path"])
        if not re.fullmatch("[0-9a-f]{64}", row["lfs"]["oid"]):
            raise ValueError("The dataset did not provide an image SHA-256")

    def fetch_one(row):
        download(base + row["path"], root / row["path"], row["lfs"]["oid"])
        if (root / row["path"]).stat().st_size != row["size"]:
            raise ValueError("A downloaded geographic image has a different byte count")
        return row["path"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, name in enumerate(pool.map(fetch_one, files)):
            print(f"{index + 1}/{len(files)} {name}", flush=True)
    manifest = root / "assets-manifest.json"
    temporary = root / "assets-manifest.json.part"
    if temporary.exists():
        temporary.unlink()
    write_json(temporary, {"revision": DATA_REVISION, "files": files})
    temporary.replace(manifest)
    checked_assets(root, args.dataset_root)


def tables(root):
    result = {path.name: sha256(path) for path in sorted((root / VERSION).glob("*.json"))}
    if not {"sample.json", "sample_data.json", "ego_pose.json", "scene.json"} <= result.keys():
        raise ValueError("Use the complete original nuScenes Mini tables")
    return result


def geography(args, stage):
    original_checkout(args.devkit, DEVKIT_REVISION)
    files = checked_assets(args.assets, args.dataset_root)
    for name in files:
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(args.assets / name, target)
        except OSError:
            shutil.copy2(args.assets / name, target)
    sys.path.insert(0, str(args.devkit))
    from nuscenes_geoext.nugeo import NuScenesGeoExt
    geo = NuScenesGeoExt(dataroot=str(args.dataset_root), version=VERSION, geoext_dataroot=str(stage), max_workers=1)
    artifacts = {str(path.relative_to(stage)): sha256(path) for folder in ("streetview/cams", "sat_slice")
                 for path in sorted((stage / folder).rglob("*")) if path.is_file()}
    artifacts.update({name: sha256(stage / name)
                      for name in ("streetview_data_v1.0-mini.pkl", "satellite_data_v1.0-mini.pkl")})
    return {"type": "SpatialRetrievalPreparedGeography", "schema_version": 1,
            "source": {"repository": DEVKIT_REPOSITORY, "revision": DEVKIT_REVISION},
            "dataset": {"root": str(args.dataset_root), "version": VERSION, "tables_sha256": tables(args.dataset_root)},
            "geographic_release": {"repository": DATA_REPOSITORY, "revision": DATA_REVISION, "assets_sha256": files},
            "coverage": {"streetview_cameras": len(geo.streetview_data), "satellite_samples": len(geo.satellite_data)},
            "artifacts": artifacts}


def checked_geography(root, dataset_root):
    record = read_json(root / "provenance.json")
    if (record.get("type") != "SpatialRetrievalPreparedGeography" or record.get("schema_version") != 1
            or record["source"]["revision"] != DEVKIT_REVISION
            or record["dataset"]["version"] != VERSION
            or record["dataset"]["tables_sha256"] != tables(dataset_root)
            or record["geographic_release"]["revision"] != DATA_REVISION):
        raise ValueError("Geographic views belong to a different original source or nuScenes input")
    for name, checksum in {**record["geographic_release"]["assets_sha256"], **record["artifacts"]}.items():
        if sha256(root / safe_asset(name)) != checksum:
            raise ValueError(f"A prepared geographic input changed: {name}")
    return record


def audit_geographic_infos(infos, root):
    counts = {"samples": len(infos), "streetview_cameras": 0, "missing_streetview_cameras": 0, "satellite_samples": 0}
    for info in infos:
        if set(info["streetview"]) != CAMERAS:
            raise ValueError("Every map frame needs explicit availability for all six geographic cameras")
        views = [(view, (("K", (3, 3)), ("extrinsic", (4, 4)))) for view in info["streetview"].values()]
        views.append((info["satellite"], (("pix2ego", (3, 3)),)))
        for view, matrices in views:
            if type(view.get("available")) is not bool:
                raise ValueError("Geographic input availability must be explicit")
            if not view["available"]:
                continue
            path = Path(view["data_path"])
            try:
                path.resolve().relative_to(root.resolve())
            except ValueError:
                raise ValueError("A geographic view is outside the prepared geography")
            if not path.is_file():
                raise ValueError("A geographic view is missing or outside the prepared geography")
            for key, shape in matrices:
                matrix = np.asarray(view.get(key), dtype=float)
                if matrix.shape != shape or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-8:
                    raise ValueError("A geographic projection/calibration is missing or singular")
        available = sum(view["available"] for view in info["streetview"].values())
        counts["streetview_cameras"] += available
        counts["missing_streetview_cameras"] += 6 - available
        counts["satellite_samples"] += int(info["satellite"]["available"])
    return counts


def original_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit_vector_annotations(infos):
    counts = {name: 0 for name in ("divider", "ped_crossing", "boundary", "centerline")}
    for info in infos:
        annotation = info.get("annotation", {})
        if set(annotation) != set(counts):
            raise ValueError("Use the original MapTRv2 converter with offline vector annotations")
        for name, lines in annotation.items():
            for line in lines:
                points = np.asarray(line)
                if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 2 or not np.isfinite(points).all():
                    raise ValueError("An original map annotation has invalid XY polyline points")
            counts[name] += len(lines)
    return counts


def mapping(args, stage):
    import mmcv
    from nuscenes import NuScenes

    original_checkout(args.upstream, MAP_REVISION)
    original_checkout(args.devkit, DEVKIT_REVISION)
    if sha256(args.checkpoint) != MAP_CHECKPOINT_SHA256:
        raise ValueError("Use the pinned official MapTRv2+Geo 24 epoch checkpoint")
    checked_geography(args.geography, args.dataset_root)
    for location in LOCATIONS:
        if not (args.dataset_root / "maps/expansion" / (location + ".json")).is_file():
            raise ValueError("Install the official nuScenes map expansion v1.3 before preparing map training inputs")
    sys.path[:0] = [str(args.devkit), str(args.upstream)]
    converter_path = args.upstream / "tools/maptrv2/custom_nusc_map_converter.py"
    # The original module parses CLI arguments on import; supply its real required output argument.
    with patch.object(sys, "argv", [str(converter_path), "--out-dir", str(stage)]):
        converter = original_module("studio_spatial_map_converter", converter_path)
    converter.create_nuscenes_infos(str(args.dataset_root), str(stage), str(args.canbus_root), "nuscenes", version=VERSION)
    names = ["nuscenes_map_infos_temporal_train.pkl", "nuscenes_map_infos_temporal_val.pkl"]
    merge = original_module("studio_spatial_map_merge", args.upstream / "tools/merge_data.py")
    merge.NUSCENES_ROOT = str(args.dataset_root)
    merge.GEOEXT_DATAROOT = str(args.geography)
    merge.PKL_FILE_PATHS = [str(stage / name) for name in names]
    merge.NUSCENES_VERSION = VERSION
    merge.main()
    train = mmcv.load(str(stage / names[0]))["infos"]
    validation = mmcv.load(str(stage / names[1]))["infos"]
    nusc = NuScenes(version=VERSION, dataroot=str(args.dataset_root), verbose=False)
    splits = audit_training_split(train, validation, expected_samples(nusc, "mini_train"), expected_samples(nusc))
    coverage = {"mini_train": audit_geographic_infos(train, args.geography),
                "mini_val": audit_geographic_infos(validation, args.geography)}
    annotations = {"mini_train": audit_vector_annotations(train), "mini_val": audit_vector_annotations(validation)}
    return {"type": "SpatialRetrievalMapInputs", "schema_version": 1,
            "source": {"repository": MAP_REPOSITORY, "revision": MAP_REVISION, "config": MAP_CONFIG,
                       "config_sha256": sha256(args.upstream / MAP_CONFIG), "checkpoint_sha256": MAP_CHECKPOINT_SHA256,
                       "converter": "tools/maptrv2/custom_nusc_map_converter.py", "converter_sha256": sha256(converter_path)},
            "dataset": {"root": str(args.dataset_root), "version": VERSION, "tables_sha256": tables(args.dataset_root),
                        "map_sha256": {location: sha256(args.dataset_root / "maps/expansion" / (location + ".json")) for location in LOCATIONS}},
            "geography_provenance_sha256": sha256(args.geography / "provenance.json"),
            "splits": splits, "coverage": coverage, "vector_annotations": annotations,
            "artifacts": {name: sha256(stage / name) for name in names}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("fetch", "geography", "mapping"):
        command = commands.add_parser(name)
        command.add_argument("--dataset-root", type=Path, required=True, help="Original complete nuScenes Mini root")
        if name in ("fetch", "geography"):
            command.add_argument("--assets", type=Path, required=True)
        if name != "fetch":
            command.add_argument("--devkit", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
        if name == "mapping":
            command.add_argument("--upstream", type=Path, required=True)
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--geography", type=Path, required=True)
            command.add_argument("--canbus-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        for key, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, key, value.absolute())
        if args.action == "fetch":
            fetch(args)
            return
        output = args.output
        if os.path.lexists(output):
            raise FileExistsError("Choose a new prepared geographic input directory")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".spatial-retrieval-", dir=output.parent) as temporary:
            stage = Path(temporary) / "result"
            stage.mkdir()
            provenance = geography(args, stage) if args.action == "geography" else mapping(args, stage)
            write_json(stage / "provenance.json", provenance)
            if os.path.lexists(output):
                raise FileExistsError("The output directory was created by another process")
            stage.rename(output)
        print(output)
    except (AssertionError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"Spatial retrieval inputs: {error}\n")


if __name__ == "__main__":
    main()
