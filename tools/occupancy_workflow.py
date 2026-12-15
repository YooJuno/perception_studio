"""Prepare Mini, run LiDAR coverage or original BEVFormer-Occ, and publish live Studio reviews."""

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

if __package__:
    from . import cvt_occ_inference as original, nuscenes_download, occ3d_inputs, occupancy_coverage, occupancy_review
    from .perception_data import nusc_frames, write_recording
    from .processing_queue import read_json, write_json, digest
else:
    import cvt_occ_inference as original
    import nuscenes_download
    import occ3d_inputs
    import occupancy_coverage
    import occupancy_review
    from perception_data import nusc_frames, write_recording
    from processing_queue import read_json, write_json, digest

TOOLS = Path(__file__).resolve().parent
WEIGHTS = "https://drive.usercontent.google.com/download?id=1x81JjFIALkVq_U6ZVUaTkVedyH5rTrjQ&export=download&confirm=t"
WEIGHT_BYTES = 757369564


def status(text):
    print("Occupancy | " + text, flush=True)


def prepare(datasets):
    raw = datasets / "nuscenes-mini/raw"
    labels = datasets / "occ3d-mini"
    if not raw.is_dir():
        status("Downloading nuScenes Mini")
        raw = nuscenes_download.install(raw.parent)
    status("Checking Occ3D labels against nuScenes Mini")
    occ3d_inputs.install(SimpleNamespace(source=datasets / "occ3d-source", dataset_root=raw, output=labels))
    original.check_labels(labels, raw)
    return raw, labels


def model_assets(cache, upstream=None, checkpoint=None):
    cache.mkdir(parents=True, exist_ok=True)
    if upstream is None:
        upstream = cache / original.REVISION
        if not upstream.exists():
            status("Downloading the original CVT-Occ source")
            with TemporaryDirectory(dir=cache) as tmp:
                repo = Path(tmp) / "source"
                subprocess.run(["git", "init", "--quiet", repo], check=True)
                subprocess.run(["git", "-C", repo, "fetch", "--depth=1", original.REPOSITORY, original.REVISION], check=True)
                subprocess.run(["git", "-C", repo, "checkout", "--quiet", "--detach", original.REVISION], check=True)
                original.original_checkout(repo, original.REVISION)
                repo.rename(upstream)
    original.original_checkout(upstream, original.REVISION)
    if checkpoint is None:
        checkpoint = cache / "bevformer-occ-24ep.pth"
        if not checkpoint.exists():
            status("Downloading BEVFormer-Occ weights · 757 MB")
            part = checkpoint.with_suffix(".part")
            if shutil.disk_usage(cache).free < WEIGHT_BYTES + 100_000_000:
                raise ValueError("Free at least 860 MB for the original weights.")
            nuscenes_download.download(part, WEIGHTS, label="BEVFormer-Occ", max_bytes=WEIGHT_BYTES)
            if part.stat().st_size != WEIGHT_BYTES or digest(part) != original.CHECKPOINT_SHA256:
                with part.open("rb") as stream:
                    quota = b"quota exceeded" in stream.read(8192).lower()
                part.unlink(missing_ok=True)
                if quota:
                    raise ValueError("Google Drive download limit reached. Choose the 24 epoch weights under Model files.")
                raise ValueError("Download did not match the official weights. Choose the 24 epoch weights under Model files.")
            part.replace(checkpoint)
    original.source_identity(SimpleNamespace(upstream=upstream, checkpoint=checkpoint))
    return upstream, checkpoint


def model_environment(folder, device):
    if folder is None:
        raise ValueError("Choose the original CVT-Occ Python 3.8 environment.")
    python = next((folder / name for name in ("bin/python", "Scripts/python.exe", "python.exe")
                   if (folder / name).is_file()), None)
    if python is None:
        raise ValueError("Select the environment folder containing Python.")
    check = """import sys
if sys.version_info[:2] != (3, 8): raise SystemExit("Expected Python 3.8")
import torch, mmcv, nuscenes
from importlib.metadata import version
if (torch.__version__.split('+')[0],mmcv.__version__,version('mmdet'),version('mmdet3d')) != ('1.10.0','1.4.0','2.22.0','0.17.1'):
    raise SystemExit('Expected Torch 1.10, MMCV 1.4, MMDet 2.22 and MMDet3D 0.17.1')
if sys.argv[1] == 'cuda:0' and not torch.cuda.is_available(): raise SystemExit('CUDA unavailable. Select CPU.')
"""
    probe = subprocess.run([python, "-IB", "-c", check, device], capture_output=True, text=True)
    if probe.returncode:
        message = probe.stderr.strip().splitlines()
        raise ValueError(message[-1] if message else "The CVT-Occ environment failed its import check.")
    return python


def can_inputs(folder, raw):
    root = folder or raw
    if root.name == "can_bus":
        root = root.parent
    files = {}
    for scene in read_json(raw / "v1.0-mini/scene.json"):
        name = scene["name"] + "_pose.json"
        if len(occ3d_inputs.safe_asset(name).parts) != 1:
            raise ValueError("Invalid CAN bus log name.")
        path = root / "can_bus" / name
        if not path.is_file():
            raise ValueError(f"Select the nuScenes CAN bus folder containing {name}.")
        files[name] = digest(path)
    if len(files) != 10:
        raise ValueError("Expected ten original Mini driving logs.")
    return root, files


def monitor(command, export_args):
    # The model requires its own legacy interpreter. The Studio interpreter checks each published frame.
    evaluation = export_args.run / "evaluation.json"
    stamp = evaluation.stat().st_mtime_ns if evaluation.is_file() else None
    with subprocess.Popen([str(x) for x in command], stdin=subprocess.DEVNULL) as process:
        try:
            while process.poll() is None:
                if evaluation.is_file() and evaluation.stat().st_mtime_ns != stamp:
                    stamp = evaluation.stat().st_mtime_ns
                    result = read_json(evaluation)
                    if result["frames"]:
                        occupancy_review.export(export_args)
                        status(f"Reviewing frame {result['samples']} / {result['expected_samples']}")
                time.sleep(1)
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
            raise
    if process.returncode:
        raise ValueError("Original inference stopped. Check the run log and resume from the last saved frame.")
    if occupancy_review.export(export_args) != "complete":
        raise ValueError("The original evaluation did not finish all validation frames.")


def run_model(args, raw, labels, recording):
    output = args.output
    status("Checking Python and CAN bus inputs")
    python = model_environment(args.environment, args.device)
    can, hashes = can_inputs(args.canbus, raw)
    prepared, run = output / "prepared", output / "evaluation"
    if args.resume:
        if not (run / "history.pth").is_file():
            raise ValueError("No temporal history saved. Start a new evaluation.")
        if read_json(output / "can-bus.json") != hashes:
            raise ValueError("CAN bus logs changed. Start a new evaluation.")
    source, weights = model_assets(args.datasets / "cvt-occ", args.upstream, args.checkpoint)
    common = ["--upstream", source, "--checkpoint", weights, "--labels", labels]
    launch = [python, "-Bu", TOOLS / "cvt_occ_inference.py"]
    if not args.resume:
        status("Converting official train and validation splits")
        subprocess.run([*launch, "prepare", *common, "--dataset-root", raw, "--canbus-root", can,
                        "--output", prepared], stdin=subprocess.DEVNULL, check=True)
        write_json(output / "can-bus.json", hashes)
    status("Loading BEVFormer-Occ and checking input images")
    cmd = [*launch, "run", *common, "--prepared", prepared, "--device", args.device, "--output", run]
    if args.resume:
        cmd.append("--resume")
    monitor(cmd, SimpleNamespace(run=run, prepared=prepared, labels=labels, recording=recording, output=output))


def execute(args):
    raw, labels = prepare(args.datasets)
    if args.action == "prepare":
        status("Ready")
        return
    output = args.output
    recording = output / "input"
    if args.resume:
        if args.action != "model" or (output / "complete.json").exists():
            raise ValueError("Select an interrupted model evaluation.")
        if read_json(output / "input.json")["sha256"] != digest(recording / "frames.jsonl"):
            raise ValueError("The validation recording has changed.")
    else:
        recording.mkdir()
        rows = nusc_frames(raw, "v1.0-mini", occupancy_coverage.MINI_VALIDATION, None)
        if write_recording(recording, rows) != occupancy_coverage.SAMPLES:
            raise ValueError("Expected 81 original validation keyframes.")
        write_json(output / "input.json", {"sha256": digest(recording / "frames.jsonl")})
    if args.action in ("coverage", "tracks"):
        runs = args.datasets.parent / "detection-runs" if args.action == "tracks" else None
        occupancy_coverage.evaluate(recording, labels, output, raw, runs)
    else:
        run_model(args, raw, labels, recording)
    report = read_json(output / "review.json")
    if not report["complete_split"] or report["samples"] != occupancy_coverage.SAMPLES:
        raise ValueError("The review is incomplete.")
    write_json(output / "complete.json", {"action": args.action, "sha256": digest(output / "review.json")})
    status("Review ready")


def run_locked(args):
    review = args.output / "review.json"
    complete = args.output / "complete.json"
    if complete.exists() or (review.exists() and not args.resume):
        raise ValueError("Choose a new output folder.")
    previous = digest(review) if review.is_file() else None
    try:
        execute(args)
    except (Exception, KeyboardInterrupt) as exc:
        # Only mark results this attempt actually published. Preserve a rejected resume verbatim.
        if review.is_file() and not complete.exists() and digest(review) != previous:
            partial = read_json(review)
            partial["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            write_json(review, partial)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("coverage", "tracks", "model", "prepare"))
    parser.add_argument("--datasets", type=Path, required=True)
    for key in ("output", "environment", "upstream", "canbus", "checkpoint"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    if args.action != "prepare" and not args.output:
        parser.error("Choose a review folder.")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.absolute())
    os.environ.update(MPLBACKEND="Agg", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    os.environ.pop("PYTHONHOME", None)
    os.environ.pop("PYTHONPATH", None)

    def cancel(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    if args.action == "prepare" and (args.output or args.resume):
        parser.error("Preparation uses only the datasets directory.")
    if args.resume and args.action != "model":
        parser.error("Only interrupted model evaluations can resume.")
    try:
        args.datasets.mkdir(parents=True, exist_ok=True)
        with nuscenes_download.install_lock(args.datasets / ".occupancy-review.lock"):
            if args.action == "prepare":
                return execute(args)
            args.output.mkdir(parents=True, exist_ok=True)
            with nuscenes_download.install_lock(args.output / ".review.lock"):
                run_locked(args)
    except (KeyboardInterrupt, ValueError, RuntimeError, TypeError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, KeyboardInterrupt):
            parser.exit(130, "Occupancy canceled\n")
        if isinstance(exc, BlockingIOError):
            parser.exit(1, "Occupancy: Another preparation or evaluation is running.\n")
        parser.exit(1, f"Occupancy: {exc}\n")


if __name__ == "__main__":
    main()
