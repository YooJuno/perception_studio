"""Prepare two overlapping public Boreas LiDAR routes in the dataset's shared ENU frame."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

if __package__:
    from .boreas_recording import BASE, CLOCK, download, poses
else:
    from boreas_recording import BASE, CLOCK, download, poses

WORLD_FRAME = "boreas_wgs84_enu_ref"
WINDOWS = {
    "reference": ("boreas-2020-11-26-13-58", 1606417806528839, 1606417834944092),
    "revisit": ("boreas-2021-07-27-14-43", 1627412189055922, 1627412214878295),
}


def prepare_window(name, selection, cache, parent):
    sequence, start, end = selection
    directory = parent / name
    scans = directory / "scans"
    scans.mkdir(parents=True)

    def fetch(relative):
        key = f"{sequence}/{relative}"
        return download(key, cache / key)

    trajectory = poses(fetch("applanix/lidar_poses.csv"))
    times = sorted(stamp for stamp in trajectory if start <= stamp <= end)
    if not times or times[0] != start or times[-1] != end:
        raise ValueError(f"Published sensor poses do not cover the intended window in {sequence}")

    def convert(stamp):
        raw = fetch(f"lidar/{stamp}.bin")
        data = np.fromfile(raw, dtype="<f4").reshape(-1, 6)
        if not len(data):
            raise ValueError(f"Empty Boreas scan: {raw}")
        relative = Path("scans") / f"{stamp}.npy"
        np.save(directory / relative, np.ascontiguousarray(data[:, :4]), allow_pickle=False)
        return {"dataset": "boreas", "scene": sequence, "frame": str(stamp), "lidar": relative.as_posix(),
                "timestamp_ns": stamp * 1000, "timestamp_domain": CLOCK, "cameras": [],
                "ego_timestamp_ns": stamp * 1000, "ego_timestamp_domain": CLOCK,
                "reference_world_frame": WORLD_FRAME, "world_from_lidar": trajectory[stamp].tolist()}

    with (directory / "frames.jsonl").open("w", encoding="utf-8") as manifest:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for index, frame in enumerate(pool.map(convert, times), 1):
                manifest.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
                if index % 50 == 0 or index == len(times):
                    print(f"{sequence}: {index}/{len(times)} scans", flush=True)
    source = {"sequence": sequence, "window_us": [start, end], "scans": len(times),
              "duration_seconds": (end - start) / 1e6, "reference_world_frame": WORLD_FRAME,
              "source": BASE + sequence, "point_fields": ["x", "y", "z", "intensity"],
              "license": "CC-BY-4.0"}
    (directory / "source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    return source


def prepare(cache, output, attach_motion=None):
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        result = {}
        for name, window in WINDOWS.items():
            result[name] = prepare_window(name, window, cache, staging)
            if attach_motion:
                attach_motion(staging / name, window[0], name, cache)
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.cache, args.output)))
    except (OSError, ValueError) as problem:
        parser.exit(1, f"Boreas revisit: {problem}\n")


if __name__ == "__main__":
    main()
