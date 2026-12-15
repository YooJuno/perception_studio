"""Time uncached, sequential six-camera detection and LiDAR fusion on fixed nuScenes Mini input."""

import argparse
from collections import defaultdict
import hashlib
import json
import platform
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from .perception_data import nusc_frames
    from .surround_depth import load_scan
    from .surround_filter import Tracker
    from .surround_observations import observations
else:
    from perception_data import nusc_frames
    from surround_depth import load_scan
    from surround_filter import Tracker
    from surround_observations import observations


def peak_memory():
    # ru_maxrss is in bytes on Darwin and KiB on Linux.
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        return usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("page_faults", wintypes.DWORD),
                ("peak", ctypes.c_size_t),
                ("other", ctypes.c_size_t * 7),
            ]

        data = Counters()
        data.size = ctypes.sizeof(data)
        current = ctypes.windll.kernel32.GetCurrentProcess
        current.restype = wintypes.HANDLE
        read = ctypes.windll.psapi.GetProcessMemoryInfo
        read.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if read(current(), ctypes.byref(data), data.size):
            return data.peak / 1024**2
    return None


def selection(frames):
    scenes = defaultdict(list)
    for f in frames:
        if len(scenes[f["scene"]]) < 3:
            scenes[f["scene"]].append(f)
    groups = [scenes[k] for k in sorted(scenes)]
    if len(groups) != 10 or any(len(group) != 3 for group in groups):
        raise ValueError("Expected three consecutive frames for each nuScenes Mini scene")
    return groups


def step(frame, detector, tracker, seconds):
    start = perf_counter()
    images = []
    for cam in frame["cameras"]:
        img = cv2.imdecode(np.fromfile(cam["image"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or list(img.shape[1::-1]) != list(cam["image_size"]):
            raise ValueError("Missing or resized camera image")
        images.append(img)
    decoded = perf_counter()
    for cam, img in zip(frame["cameras"], images, strict=True):
        cam["detections"] = detector.predict(img)[0]
    detected = perf_counter()
    measurements = observations(frame, load_scan(frame))
    projected = perf_counter()
    tracks = tracker.step(seconds, measurements)
    done = perf_counter()
    return (
        dict(
            read=decoded - start,
            detect=detected - decoded,
            fuse=projected - detected,
            track=done - projected,
            total=done - start,
        ),
        len(measurements),
        len(tracks),
    )


def timing(rows):
    out = {}
    for stage in ("read", "detect", "fuse", "track", "total"):
        times = np.array([r[stage] for r in rows]) * 1000.0
        out[stage] = dict(p50=float(np.median(times)), p95=float(np.percentile(times, 95)))
    return out


def run(home, output, mode):
    import studio_models

    # GCD does not promise a fixed number of worker threads.
    cv2.setNumThreads(0 if mode == "serial" else -1)
    root = home / "datasets/nuscenes-mini/raw"
    groups = selection(nusc_frames(root, "v1.0-mini", None, None))
    installed = studio_models.install_model("yolox_s")
    detector = studio_models.YoloXDetector()
    # Warm up once. A fresh tracker starts each scene, including the first.
    step(groups[0][0], detector, Tracker(False), 0.0)
    rows = []
    tokens = []
    measurements = tracks = 0
    for group in groups:
        tracker = Tracker(False)
        for frame in group:
            print(f"Profiling {len(rows)+1}/30", flush=True)
            elapsed = (frame["timestamp_ns"] - group[0]["timestamp_ns"]) * 1.0e-9
            times, n, m = step(frame, detector, tracker, elapsed)
            rows.append(times)
            measurements += n
            tracks += m
            tokens.append(frame["sample_token"])
    report = dict(
        type="SurroundProfile",
        schema_version=1,
        protocol="nuscenes-mini-yolox-s-fusion-kf-v1",
        system=platform.system(),
        machine=platform.machine(),
        opencv=cv2.__version__,
        mode=mode,
        reported_threads=cv2.getNumThreads(),
        weights=installed["files"][0]["sha256"],
        samples_sha256=hashlib.sha256(" ".join(tokens).encode()).hexdigest(),
        measurements=measurements,
        tracks=tracks,
        frames=len(rows),
        peak_mib=peak_memory(),
        groups_per_second=len(rows) / sum(r["total"] for r in rows),
        ms=timing(rows),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        ready = Path(work) / "result"
        ready.mkdir()
        (ready / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        ready.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("serial", "auto"), required=True)
    args = parser.parse_args()
    run(args.home, args.output, args.mode)
