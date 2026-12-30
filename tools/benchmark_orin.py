"""Measure fresh Möbius Scene inference on the same sensor frames, without the GUI."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

if __package__:
    from .driving_models import PIPELINES, PLAYBACK_GPU_MODELS
else:
    from driving_models import PIPELINES, PLAYBACK_GPU_MODELS

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(frames, mode, warmup):
    if not 0 <= warmup < len(frames):
        raise ValueError("Need at least one measured frame after warmup.")
    for item in frames:
        if not item["live_inference"] or item["lidar_cached"] or item["camera_cache_hits"]:
            raise ValueError("Expected freshly inferred sensor results.")
        if item["camera_views_skipped"]:
            raise ValueError("A camera failed to load. Fix the recording before comparing.")
        if mode == "tensorrt":
            if (item["lidar_provider"] != "TensorRT" or item["gpu_backend"] != "TensorRT"
                    or item["gpu_fallback"] or "centerpoint" not in item["gpu_models"]
                    or (item["camera_views"] and "yolox_s" not in item["gpu_models"])):
                raise ValueError("Incomplete TensorRT run. Refusing to report GPU speed.")
        if mode == "cpu" and (item["lidar_provider"] != "CPUExecutionProvider" or item["gpu_models"]):
            raise ValueError("Expected CPU-only inference.")
    measured = frames[warmup:]
    if not sum(f["camera_views"] for f in measured):
        raise ValueError("No causal camera views in the measurement window.")

    def stats(times):
        if not np.isfinite(times).all() or min(times) < 0:
            raise ValueError("Invalid timing.")
        return dict(mean=float(np.mean(times)), p50=float(np.median(times)), p95=float(np.percentile(times, 95)))

    times = {key: stats([f[key] for f in measured]) for key in ("processing_ms", "lidar_ms")}
    for key in ("camera_ms", "sensor_ms", "fusion_tracking_ms"):
        times[key] = stats([f["pipeline_timing"][key] for f in measured])
    times["road_wait_ms"] = stats([f["pipeline_timing"].get("road_wait_ms", 0.) for f in measured])
    if times["processing_ms"]["mean"] <= 0.:
        raise ValueError("No measured processing time.")
    providers = Counter(f["lidar_provider"] for f in measured)
    cameras = Counter(f["gpu_backend"] if "yolox_s" in f["gpu_models"] else "CPU"
                      for f in measured if f["camera_views"])
    return dict(warmup_frames=warmup, measured_frames=len(measured), camera_views=sum(f["camera_views"] for f in measured),
                first_frame_ms=frames[0]["processing_ms"],
                first_lidar_startup_ms=frames[0]["pipeline_timing"].get("lidar_startup_ms", 0.),
                lidar_frames=providers, camera_batches=cameras,
                fallback_frames=sum(bool(f["gpu_fallback"]) for f in measured),
                compute_fps=1000. / times["processing_ms"]["mean"], **times)


def run(args, mode, count):
    folder = args.output / mode
    with TemporaryDirectory(prefix="play-", dir=args.output) as tmp:
        for i in range(args.start, args.start + count):
            (Path(tmp) / str(i)).mkdir()
        started = perf_counter()
        subprocess.run([sys.executable, "-u", str(ROOT / "tools/driving_perception.py"), str(args.recording),
                        "--scene", args.scene, "--output", str(folder), "--camera-model", args.pipeline,
                        *(["--road-models", str(args.road_models)] if args.road_models else []),
                        "--python-root", str(ROOT / "modules/lidar/python"), "--native-dir", str(args.native_dir),
                        "--detector-config", str(args.detector_config), "--accelerator", mode,
                        "--lidar-threads", "3", "--camera-workers", "3" if args.mode == "compare-auto" else "1",
                        "--playback-start", str(args.start),
                        "--playback-permits", tmp, "--limit", str(count)], check=True)
        elapsed = perf_counter() - started
    receipt = read(folder / "report.json")
    frames = sorted((read(p) for p in (folder / "frames").glob("*.json")), key=lambda f: f["frame_index"])
    if len(frames) != count or receipt["frames"] != count:
        raise ValueError("Incomplete run.")
    if args.road_models and any(not f.get("road", {}).get("available") or f["road"].get("cached") for f in frames):
        raise ValueError("Requested road inference was missing or cached. Choose frames with a current front camera.")
    result = summarize(frames, mode, args.warmup)
    result["wall_seconds_including_setup"] = elapsed
    result["engine_setup"] = receipt["engine_setup"]
    result["manifest_sha256"] = receipt["manifest_sha256"]
    return result, frames


def compare(first, second, backend="tensorrt"):
    if __package__:
        from .surround_metrics import match_centers
    else:
        from surround_metrics import match_centers

    def centers(frame):
        return [dict(kind=b["class_name"], xy=b["ego_xy"]) for b in frame["objects"]]

    common = cpu_only = other_only = 0
    for a, b in zip(first, second, strict=True):
        if any(a[k] != b[k] for k in ("scene", "frame", "frame_index", "timestamp_ns", "camera_views", "lidar_points")):
            raise ValueError("Runs used different sensor frames.")
        left, right = centers(a), centers(b)
        pairs = len(match_centers(left, right)[2])
        common += pairs
        cpu_only += len(left) - pairs
        other_only += len(right) - pairs
    # Disagreement between backends is not a ground-truth error count.
    return {"matched": common, "cpu_only": cpu_only, f"{backend}_only": other_only, "center_gate_m": 2.}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the results")
    parser.add_argument("--mode", choices=("auto", "cpu", "tensorrt", "compare", "compare-auto"), default="compare")
    parser.add_argument("--pipeline", choices=PLAYBACK_GPU_MODELS, default="mobius_temporal")
    parser.add_argument("--road-models", type=Path, help="Include current front-camera road inference")
    parser.add_argument("--start", type=int, default=0, help="Zero-based position within the scene")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--frames", type=int, default=20, help="Timed frames after warmup")
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    parser.add_argument("--detector-config", type=Path, default=config / "lidar_viewer/detector.cfg")
    parser.add_argument("--native-dir", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    if args.mode in ("compare", "tensorrt") and PIPELINES[args.pipeline].lidar != "tiny":
        parser.error("Strict TensorRT requires CenterPoint tiny. Use --mode compare-auto for TransFusion.")
    if min(args.start, args.warmup) < 0 or args.frames < 1:
        parser.error("Use non-negative start and warmup, and a positive frame count.")
    count = args.frames + args.warmup
    with args.recording.open(encoding="utf-8") as stream:
        if sum(json.loads(line)["scene"] == args.scene for line in stream if line.strip()) < args.start + count:
            parser.error("The scene does not contain the requested range.")
    args.output.mkdir(parents=True)
    report = dict(scene=args.scene, start=args.start, pipeline=args.pipeline, road=bool(args.road_models), runs={})
    frames = {}
    backend = {"compare": "tensorrt", "compare-auto": "auto"}.get(args.mode)
    for mode in ((backend, "cpu") if backend else (args.mode,)):
        run_summary, frames[mode] = run(args, mode, count)
        report["runs"][mode] = run_summary
        print(f"{mode}: {run_summary['compute_fps']:.2f} compute FPS, p95 {run_summary['processing_ms']['p95']:.1f} ms")
    if backend:
        if report["runs"]["cpu"]["manifest_sha256"] != report["runs"][backend]["manifest_sha256"]:
            raise ValueError("Recording changed between runs.")
        report["box_agreement"] = compare(frames["cpu"][args.warmup:], frames[backend][args.warmup:], backend)
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(f"Perception worker exited with status {error.returncode}. See the diagnostic above.")
    except (OSError, ValueError) as error:
        sys.exit(f"Benchmark failed: {error}")
