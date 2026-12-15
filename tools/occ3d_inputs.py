"""Download pinned Occ3D distribution files and audit real nuScenes Mini voxel labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .nuscenes_download import install_lock, tls_context
    from .spatial_retrieval_inputs import download, read_json, safe_asset, sha256, tables, write_json, VERSION
else:
    from nuscenes_download import install_lock, tls_context
    from spatial_retrieval_inputs import download, read_json, safe_asset, sha256, tables, write_json, VERSION


OFFICIAL = "https://drive.google.com/drive/folders/1wZ-8OI1IJkrXo6BudFSGmaKXBUYQ3ts_"
REPOSITORY = "RoyYao233/occ3d-nuscenes-transfer"
REVISION = "b679e0ace1dc03d0a86737cb73fa790df03a0ad5"
FILES = {
    "gts.tar.gz": (2737816708, "0635d1383d8b99cce26a0344ec3ca3c4346f53907a06e82ea525acf7b1abba53"),
    "annotations.json": (150463571, "87cc81f04ef1cd82bd72647c32110b84de8e5620652ecb2b5beae83ee65a1ba2"),
}
SHAPE = (200, 200, 16)


def check_files(source):
    for name, (size, checksum) in FILES.items():
        path = source / name
        if path.stat().st_size != size or sha256(path) != checksum:
            raise ValueError(f"Use the pinned Occ3D distribution size and SHA-256: {name}")


def fetch(args):
    args.source.mkdir(parents=True, exist_ok=True)
    def one(item):
        name, (_, checksum) = item
        download(f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{name}", args.source / name, checksum, ssl_context=tls_context())
        print("Verified " + name, flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one, FILES.items()))
    check_files(args.source)


def audit_labels(path):
    with np.load(path, allow_pickle=False) as data:
        labels, lidar, camera = (data[key] for key in ("semantics", "mask_lidar", "mask_camera"))
        if (labels.shape != SHAPE or labels.dtype.kind not in "iu" or np.any((labels < 0) | (labels > 17))
                or any(mask.shape != SHAPE or np.any((mask != 0) & (mask != 1)) for mask in (lidar, camera))):
            raise ValueError("Use original Occ3D 200×200×16 classes 0–17 and binary LiDAR/camera masks")
        visible = camera.astype(bool)
        return {"camera_visible_voxels": int(visible.sum()), "lidar_visible_voxels": int(lidar.sum()),
                "camera_visible_class_counts": np.bincount(labels[visible], minlength=18).tolist()}


def matching_pose(annotated, official):
    # Both use the original nuScenes WXYZ quaternion and world translation.
    a = np.asarray(annotated["rotation"], dtype=float)
    b = np.asarray(official["rotation"], dtype=float)
    return (a.shape == b.shape == (4,) and np.isfinite(a).all() and np.isclose(np.linalg.norm(a), 1., atol=1e-6) and
            (np.allclose(a, b, atol=1e-8, rtol=0) or np.allclose(a, -b, atol=1e-8, rtol=0)) and
            np.asarray(annotated["translation"]).shape == (3,) and
            np.allclose(annotated["translation"], official["translation"], atol=1e-6, rtol=0))


def mini_annotations(root, annotations):
    def index(name):
        rows = read_json(root / VERSION / (name + ".json"))
        result = {row["token"]: row for row in rows}
        if len(result) != len(rows):
            raise ValueError("Original nuScenes table tokens must be unique")
        return result
    scenes, sample_data, poses, sensors = (index(name) for name in ("scene", "sample_data", "ego_pose", "calibrated_sensor"))
    channels = index("sensor")
    captures = {}
    for sd in sample_data.values():
        if not sd["is_key_frame"]:
            continue
        channel = channels[sensors[sd["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        sample = captures.setdefault(sd["sample_token"], {})
        if channel in sample:
            raise ValueError("A nuScenes keyframe has duplicate captures for one sensor")
        sample[channel] = sd
    samples = index("sample")
    frames = {}
    for token, sample in samples.items():
        scene = scenes[sample["scene_token"]]["name"]
        entry = annotations["scene_infos"][scene][token]
        capture = captures[token]
        lidar = capture["LIDAR_TOP"]
        if (type(entry["timestamp"]) is not int or entry["timestamp"] != lidar["timestamp"]
                or not matching_pose(entry["ego_pose"], poses[lidar["ego_pose_token"]])):
            raise ValueError("An Occ3D grid does not match the recorded LiDAR time and ego pose")
        cameras = entry["camera_sensor"]
        expected = {name for name in capture if name.startswith("CAM_")}
        if set(cameras) != expected or len(expected) != 6:
            raise ValueError("Each Occ3D frame must identify all six recorded cameras")
        for name, camera in cameras.items():
            sd = capture[name]
            sensor = sensors[sd["calibrated_sensor_token"]]
            k = np.asarray(camera["intrinsics"], dtype=float)
            if (camera["ego_pose"]["timestamp"] != sd["timestamp"]
                    or not matching_pose(camera["ego_pose"], poses[sd["ego_pose_token"]])
                    or not matching_pose(camera["extrinsic"], sensor) or k.shape != (3, 3)
                    or not np.allclose(k, sensor["camera_intrinsic"], atol=1e-6, rtol=0)
                    or tuple(PurePosixPath(camera["img_path"]).parts[-2:]) != tuple(PurePosixPath(sd["filename"]).parts[-2:])):
                raise ValueError(f"Occ3D camera time, calibration or source capture differs: {name}")
        name = f"gts/{scene}/{token}/labels.npz"
        safe_asset(name)
        frames[name] = {"sample_token": token, "scene": scene, "annotation": entry}
    if len(frames) != 404 or len(scenes) != 10:
        raise ValueError("Provide complete original nuScenes Mini tables: 404 samples in 10 scenes")
    return frames


def prepare(args, stage):
    check_files(args.source)
    annotations = read_json(args.source / "annotations.json")
    frames = mini_annotations(args.dataset_root, annotations)
    remaining = set(frames)
    with tarfile.open(args.source / "gts.tar.gz", "r|gz") as archive:
        for member in archive:
            name = str(PurePosixPath(member.name))
            if name not in frames:
                continue
            if name not in remaining or not member.isfile():
                raise ValueError("An Occ3D sample appears twice or is not an original regular NPZ file")
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
            frames[name]["coverage"] = audit_labels(target)
            remaining.remove(name)
            print(f"{len(frames) - len(remaining)}/{len(frames)} {name}", flush=True)
    if remaining:
        raise ValueError(f"The distribution is missing {len(remaining)} Mini ground-truth frames")
    selected = {}
    for item in frames.values():
        selected.setdefault(item["scene"], {})[item["sample_token"]] = item["annotation"]
    write_json(stage / "annotations-mini.json", {"scene_infos": selected,
        "train_split": [name for name in annotations["train_split"] if name in selected],
        "val_split": [name for name in annotations["val_split"] if name in selected]})
    return {"type": "Occ3DMiniInputs", "schema_version": 1,
            "source": {"original_dataset": "https://github.com/Tsinghua-MARS-Lab/Occ3D", "official_download": OFFICIAL,
                       "distribution": "third_party_mirror", "repository": REPOSITORY, "revision": REVISION,
                       "official_archive_checksum_available": False,
                       "files": {name: {"bytes": size, "sha256": checksum} for name, (size, checksum) in FILES.items()}},
            "dataset": {"root": str(args.dataset_root), "version": VERSION, "tables_sha256": tables(args.dataset_root),
                        "samples": len(frames), "scenes": len(selected)},
            "grid": {"shape": list(SHAPE), "voxel_size_m": [.4, .4, .4], "origin_m": [-40., -40., -1.],
                     "coordinates": "recorded_lidar_ego_pose", "evaluation_mask": "mask_camera"},
            "frames": {name: {key: value for key, value in row.items() if key != "annotation"} for name, row in frames.items()},
            "artifacts": {path.relative_to(stage).as_posix(): sha256(path) for path in stage.rglob("*") if path.is_file()}}


def ground_truth_scene(recording, source, sample):
    if __package__:
        from .research_results import frame_by_sample, occupancy_scene
        from .perception_data import nusc, rigid_transform, validate_scene
    else:
        from research_results import frame_by_sample, occupancy_scene
        from perception_data import nusc, rigid_transform, validate_scene
    record = read_json(source / "provenance.json")
    if record.get("type") != "Occ3DMiniInputs" or record.get("schema_version") != 1:
        raise ValueError("Choose the audited Occ3D Mini label directory")
    frame = frame_by_sample(recording, sample)
    if frame["dataset"] != "nuscenes":
        raise ValueError("Open the same original nuScenes recording as the occupancy labels")
    name = f"gts/{frame['scene']}/{sample}/labels.npz"
    safe_asset(name)
    for member in (name, "annotations-mini.json"):
        if sha256(source / member) != record["artifacts"][member]:
            raise ValueError("An audited occupancy label or sensor annotation changed")
    annotation = read_json(source / "annotations-mini.json")["scene_infos"][frame["scene"]][sample]
    world = np.eye(4)
    world[:3, :3] = np.asarray(nusc._rotation_matrix(nusc._quaternion(annotation["ego_pose"]["rotation"], "Occ3D ego pose"))).reshape(3, 3)
    world[:3, 3] = annotation["ego_pose"]["translation"]
    if (frame["timestamp_domain"] != "nuscenes_unix" or frame["timestamp_ns"] != annotation["timestamp"] * 1000
            or not np.allclose(rigid_transform(frame["world_from_ego"]), world, atol=1e-6, rtol=0)):
        raise ValueError("Occupancy labels do not match the recorded LiDAR time and ego pose")
    audit_labels(source / name)
    with np.load(source / name, allow_pickle=False) as labels:
        # Only observed occupied cells enter the sparse display; no free labels are fabricated for unknown voxels.
        visible = np.where(labels["mask_camera"].astype(bool), labels["semantics"], 17).astype(np.uint8)
        scene = occupancy_scene(frame, visible, "Occ3D labels")
    scene["source"] = "ground_truth"
    provenance = scene["provenance"]
    provenance.pop("model_id", None)
    provenance.update(producer="perception_studio.occ3d_inputs", annotation_origin="dataset",
        notes="Occ3D camera-visible occupied ground truth, sparse display (at most 40000 cells). "
              "Free/unobserved cells omitted; 1.0 denotes an observed discrete class, not model confidence. "
              f"Distribution: {REPOSITORY}@{REVISION}; labels SHA-256 {record['artifacts'][name]}.")
    return validate_scene(scene)


def prepare_directory(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".occ3d-mini-", dir=args.output.parent) as directory:
        stage = Path(directory) / "result"
        stage.mkdir()
        record = prepare(args, stage)
        write_json(stage / "provenance.json", record)
        if os.path.lexists(args.output):
            raise FileExistsError("Another process created the output directory")
        stage.rename(args.output)


def install(args):
    if not (args.dataset_root / VERSION / "sample.json").is_file():
        raise ValueError("Select the original nuScenes Mini folder containing v1.0-mini")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with install_lock(args.output.parent / f".{args.output.name}.lock"):
        if args.output.is_dir():
            provenance = read_json(args.output / "provenance.json")
            if (provenance.get("type") == "Occ3DMiniInputs" and provenance.get("schema_version") == 1
                    and provenance["dataset"]["tables_sha256"] == tables(args.dataset_root)):
                return
            raise ValueError("The installed labels have a different nuScenes Mini source")
        args.source.mkdir(parents=True, exist_ok=True)
        with install_lock(args.source / ".download.lock"):
            try:
                check_files(args.source)
            except (OSError, ValueError):
                needed = sum(size for name, (size, _) in FILES.items()
                             if not (args.source / name).is_file() or (args.source / name).stat().st_size != size)
                if shutil.disk_usage(args.source).free < needed + 100_000_000:
                    raise ValueError("Occ3D needs enough free space for its 2.89 GB source archives")
                fetch(args)
        prepare_directory(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("fetch", "prepare", "install", "scene"):
        command = commands.add_parser(name)
        command.add_argument("--source", type=Path, required=True)
        if name in ("prepare", "install"):
            command.add_argument("--dataset-root", type=Path, required=True)
        if name == "scene":
            command.add_argument("--recording", type=Path, required=True)
            command.add_argument("--sample", required=True)
        if name != "fetch":
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        for key, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, key, value.absolute())
        if args.action == "fetch":
            fetch(args)
            return
        if args.action == "install":
            install(args)
            print(args.output)
            return
        if os.path.lexists(args.output):
            raise FileExistsError("Choose a new Occ3D Mini input directory")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.action == "scene":
            if __package__:
                from .perception_data import save_scene
            else:
                from perception_data import save_scene
            save_scene(args.output, ground_truth_scene(args.recording, args.source, args.sample))
            print(args.output)
            return
        prepare_directory(args)
        print(args.output)
    except (AssertionError, KeyError, OSError, RuntimeError, TypeError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"Occ3D inputs: {error}\n")


if __name__ == "__main__":
    main()
