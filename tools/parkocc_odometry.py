"""Compare Studio LiDAR odometry with the published ParkOcc poses."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import yaml

if __package__:
    from .mapping_evaluation import evaluate, evo_commands
    from .nuscenes_download import install_lock
    from .parking_parkocc import ROOT, REPOSITORY, acquire_members
    from .parkocc_registered_map import pose_records
else:
    from mapping_evaluation import evaluate, evo_commands
    from nuscenes_download import install_lock
    from parking_parkocc import ROOT, REPOSITORY, acquire_members
    from parkocc_registered_map import pose_records


METHODS = ("ICP", "GICP", "NDT")
CATALOG = ROOT / "config" / "parkocc-odometry25.json"


def prepare(home, catalog):
    folder = home / "datasets" / "prepared-parkocc-25-odometry"
    folder.mkdir(parents=True, exist_ok=True)
    with install_lock(folder / ".lock"):
        acquire_members(folder, catalog)
        contents = (folder / "poses.yaml").read_bytes()
        records = yaml.load(contents, Loader=yaml.BaseLoader)
        indices = catalog["frame_indices"]
        times = [int(Decimal(records[str(index)]["headstamp"]) * 1_000_000_000) for index in indices]
        if sorted(set(times)) != times:
            raise ValueError("ParkOcc scan timestamps must be unique and ordered")
        poses = pose_records(contents, indices, times)
        for pose in poses:
            # The published float matrices have rounding error. Project each validated rotation onto SO(3).
            u, _, vt = np.linalg.svd(pose[:3, :3])
            pose[:3, :3] = u @ vt
            pose[3] = [0, 0, 0, 1]
        frames = [dict(scene="parkocc-25-garage", frame=f"{index:04d}", dataset="parkocc",
                       lidar=f"lidar-{index:04d}.bin", timestamp_ns=stamp, timestamp_domain="parkocc_unix",
                       ego_timestamp_ns=stamp, world_from_lidar=pose.tolist(), cameras=[])
                  for index, stamp, pose in zip(indices, times, poses, strict=True)]
        manifest = folder / "frames.jsonl"
        text = "".join(json.dumps(frame, allow_nan=False) + "\n" for frame in frames)
        if not manifest.is_file() or manifest.read_text(encoding="utf-8") != text:
            pending = manifest.with_suffix(".pending")
            pending.write_text(text, encoding="utf-8")
            pending.replace(manifest)
    return manifest, sha256(text.encode()).hexdigest(), (times[-1] - times[0]) / 1e9


def compare(home, output, runner):
    evo_commands(None)
    catalog = json.loads(CATALOG.read_bytes())
    manifest, digest, duration = prepare(home, catalog)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".parkocc-", dir=output.parent) as directory:
        staging = Path(directory)
        maps = staging / "maps"
        trajectories, seconds, failures = {}, {}, {}
        for number, method in enumerate(METHODS, 1):
            print(f"ParkOcc odometry {number}/{len(METHODS)} {method}", flush=True)
            start = monotonic()
            result = run([runner, "lidar", "--map-session", manifest, "--output", maps,
                          "--method", method], capture_output=True, text=True)
            seconds[method] = monotonic() - start
            paths = list(maps.glob(f"Mapping-{method}-*/trajectory.csv"))
            if result.returncode != 0 or len(paths) != 1:
                failures[method] = result.stderr.strip() or f"{method} did not export a trajectory"
            else:
                trajectories[method] = paths[0]
        if not trajectories:
            raise ValueError("No ParkOcc trajectory was exported. " + " | ".join(failures.values()))
        print("ParkOcc odometry scoring", flush=True)
        summary = evaluate(manifest, staging / "evaluation", [f"{method}={path}" for method, path in trajectories.items()])
        report = json.loads(summary.read_bytes())
        for method, model in report["models"].items():
            model["trajectory_csv"] = str(output / trajectories[method].relative_to(staging))
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        report.update(type="ParkOccOdometry", schema_version=1, manifest=str(manifest.resolve()),
                      manifest_sha256=digest, recording_duration_s=duration, mapping_seconds=seconds,
                      failures=failures, first=catalog["frame_indices"][0], last=catalog["frame_indices"][-1],
                      dataset_version=catalog["version"], source=REPOSITORY)
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        staging.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(compare(args.home.resolve(), args.output.resolve(), args.runner.resolve()))
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"ParkOcc odometry: {error}\n")
