"""Evaluate LiDAR odometry on consecutive recorded KITTI-360 Velodyne scans."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np

if __package__:
    from .kitti360_calibration import rectified_camera_from_velodyne
    from .mapping_evaluation import evo_commands
    from .nuscenes_download import install_lock
    from .occtrack360_sequence import ROOT, capture_indices, drive_cache, timestamp_stamp
    from .parking_data import acquire
    from .processing_queue import digest as checksum_file
    from .recorded_odometry import METHODS, compare_prepared
else:
    from kitti360_calibration import rectified_camera_from_velodyne
    from mapping_evaluation import evo_commands
    from nuscenes_download import install_lock
    from occtrack360_sequence import ROOT, capture_indices, drive_cache, timestamp_stamp
    from parking_data import acquire
    from processing_queue import digest as checksum_file
    from recorded_odometry import METHODS, compare_prepared


CATALOG = ROOT / "config/occtrack360-odometry06.json"


def acquire_files(folder, catalog, items):
    folder.mkdir(parents=True,exist_ok=True)
    base = f"https://huggingface.co/datasets/{catalog['dataset']}/resolve/{catalog['revision']}/"
    assets = {row["file"]:(base+quote(row["member"],safe="/"),None,row["bytes"],row["sha256"]) for row in items}
    with install_lock(folder / ".lock",wait=True), ThreadPoolExecutor(max_workers=6) as pool:
        for index, _ in enumerate(pool.map(lambda name: acquire(folder,name,artifacts=assets),assets),1):
            if index % 8 == 0 or index == len(assets):
                print(f"OccTrack360 odometry files {index}/{len(assets)}",flush=True)


def link_scan(raw, target, digest):
    if target.is_file() and (target.samefile(raw) or checksum_file(target) == digest):
        return
    with TemporaryDirectory(prefix=".scan-",dir=target.parent) as temporary:
        pending = Path(temporary) / target.name
        try:
            pending.hardlink_to(raw)
        except OSError:
            copyfile(raw,pending)
        pending.replace(target)


def prepare(home, catalog):
    cache = drive_cache(home,catalog["drive"])
    raw = cache / "sensors"
    acquire_files(cache,catalog,catalog["static_metadata"])
    acquire_files(raw,catalog,catalog["scans"])
    match = capture_indices(cache / "kitti_360_match.txt",catalog["scene"])
    times = (cache / "timestamps.txt").read_text(encoding="utf-8").splitlines()
    camera_poses = {int(row[0]):row[1:].reshape(4,4) for row in np.loadtxt(cache / "cam0_to_world.txt")}
    rect_from_velo = rectified_camera_from_velodyne(cache)
    captures = [match[row["frame"]] for row in catalog["scans"]]
    stamps = [timestamp_stamp(times[index]) for index in captures]
    if captures != [row["capture"] for row in catalog["scans"]] or np.any(np.diff(captures) != 1):
        raise ValueError("The raw odometry clip capture mapping has changed")
    gaps = np.diff(stamps)
    if (gaps <= 0).any() or (gaps > 150_000_000).any():
        raise ValueError("The raw odometry clip contains a discontinuity")
    folder = home / "datasets/prepared-occtrack360-06-odometry"
    folder.mkdir(parents=True,exist_ok=True)
    frames = []
    with install_lock(folder / ".lock",wait=True):
        for row, stamp, capture in zip(catalog["scans"],stamps,captures,strict=True):
            pose = camera_poses[capture] @ rect_from_velo
            u, _, vt = np.linalg.svd(pose[:3,:3])
            pose[:3,:3] = u @ vt
            link_scan(raw / row["file"],folder / row["file"],row["sha256"])
            frames.append(dict(scene=catalog["scene"],frame=f"{row['frame']:06}",dataset="kitti",
                               lidar=row["file"],timestamp_ns=stamp,timestamp_domain="kitti360_velodyne_recorded",
                               ego_timestamp_ns=stamp,world_from_lidar=pose.tolist(),cameras=[]))
        encoded = "".join(json.dumps(frame,allow_nan=False)+"\n" for frame in frames).encode()
        manifest = folder / "frames.jsonl"
        if not manifest.is_file() or manifest.read_bytes()!=encoded:
            with TemporaryDirectory(prefix=".manifest-",dir=folder) as temporary:
                pending = Path(temporary) / "frames.jsonl"
                pending.write_bytes(encoded)
                pending.replace(manifest)
    return manifest,sha256(encoded).hexdigest(),(stamps[-1]-stamps[0])/1e9


def aligned_paths(evaluation, report):
    raw = np.loadtxt(evaluation / "reference.tum")
    reference = raw[:,1:4]-raw[0,1:4]
    center = reference.mean(axis=0)
    traces = {"Reference":reference.tolist()}
    for method, model in report["models"].items():
        data = np.loadtxt(evaluation / f"estimate-{method}.tum")
        if not np.array_equal(data[:,0],raw[:,0]):
            raise ValueError("The odometry plot uses different timestamps from the metrics")
        points = data[:,1:4]-data[:,1:4].mean(axis=0)
        u, _, vt = np.linalg.svd(points.T @ (reference-center))
        if np.linalg.det(u @ vt) < 0:
            u[:,-1] *= -1
        aligned = points @ (u @ vt) + center
        rmse = float(np.sqrt(np.mean(np.sum((aligned-reference)**2,axis=1))))
        if not np.isclose(rmse,model["ape_se3_m"]["rmse"],atol=1e-5):
            raise ValueError("The aligned odometry plot does not match the evo error")
        traces[method] = aligned.tolist()
    return traces


def run(home, output, runner):
    evo_commands(None)
    catalog = json.loads(CATALOG.read_bytes())
    manifest,digest,duration = prepare(home,catalog)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".occtrack360-odom-",dir=output.parent) as temporary:
        staging = Path(temporary)
        report = compare_prepared(manifest,staging,output,runner,"OccTrack360 odometry",(*METHODS,"KISS-ICP"))
        report.update(type="OccTrack360Odometry",schema_version=1,manifest=str(manifest.resolve()),
                      manifest_sha256=digest,recording_duration_s=duration,revision=catalog["revision"],
                      drive=catalog["drive"],first=catalog["scans"][0]["frame"],last=catalog["scans"][-1]["frame"],
                      aligned_paths_m=aligned_paths(staging / "evaluation",report))
        (staging / "report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        staging.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    parser.add_argument("--runner",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    try:
        print(run(args.home.resolve(),args.output.resolve(),args.runner.resolve()))
    except (OSError,ValueError,KeyError,RuntimeError) as problem:
        parser.exit(1,f"OccTrack360 odometry: {problem}\n")
