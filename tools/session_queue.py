"""Persist and resume per-scene input checks, original inference and camera labels."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version as package_version
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import uuid

if __package__:
    from .nuscenes_download import install_lock
    from .session_runs import inventory, stable_hash, STAGES as SESSION_STAGES
else:
    from nuscenes_download import install_lock
    from session_runs import inventory, stable_hash, STAGES as SESSION_STAGES

TOOLS = Path(__file__).resolve().parent
STAGES = ("inputs", "detector", "camera_labels")
NAMES = {"inputs": "Check inputs", "detector": "LiDAR detection", "camera_labels": "Camera labels and review"}
DEPENDENCIES = {
    "inputs": {"lidar", "timestamps", "ego_pose", "camera_images", "camera_calibration", "detector_alignment"},
    "detector": {"native_inputs", "detector_runtime"},
    "camera_labels": SESSION_STAGES["camera_labels"] | {"annotation_inputs"},
}


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    try:
        with pending.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def outputs(folder):
    # User review revisions are editable; original predictions and labels are verified.
    return {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and "reviews" not in p.relative_to(folder).parts
            and p.name != "receipt.json" and p.suffix != ".log"}


def cached(root, key):
    try:
        index = read_json(root / "cache" / (key + ".json"))
        folder = (root / index["artifact"]).resolve(strict=True)
        folder.relative_to((root / "artifacts" / key).resolve(strict=True))
        receipt = read_json(folder / "receipt.json")
        if (receipt.get("type") != "SceneProcessingArtifact" or receipt.get("key") != key
                or not receipt.get("files") or outputs(folder) != receipt["files"]):
            return None
        return folder, receipt
    except (OSError, KeyError, ValueError, TypeError):
        return None


def selected_inputs(snapshot, stage):
    result = {key: snapshot["fingerprints"][key] for key in sorted(DEPENDENCIES[stage])}
    implementation = snapshot["implementation"]
    result["implementation"] = implementation[stage] if isinstance(implementation, dict) else implementation
    return result


def run_queue(root, request, snapshot, execute):
    """Run fixed stage adapters; callbacks also allow filesystem-level regression tests."""
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with install_lock(root / ".worker.lock"):
        path = root / "queue.json"
        if path.exists():
            previous = read_json(path)
            if previous.get("type") != "SceneProcessingQueue" or previous.get("schema_version") != 1:
                raise ValueError("The selected queue uses an unsupported format")
            if previous.get("status") in ("checking", "running"):
                previous.update(status="interrupted", finished_at=now())
                for job in previous["jobs"]:
                    if job["status"] == "running":
                        job["status"] = "interrupted"
                write_json(root / "history" / (previous["id"] + "-interrupted.json"), previous)
        state = {"type": "SceneProcessingQueue", "schema_version": 1, "id": uuid.uuid4().hex,
                 "request": request, "status": "checking", "jobs": [], "started_at": now()}

        def save():
            state["updated_at"] = now()
            write_json(path, state)

        save()
        try:
            for scene in request["scenes"]:
                for stage in STAGES:
                    state["jobs"].append({"scene": scene, "stage": stage, "name": NAMES[stage], "status": "pending"})
            save()
            for scene in request["scenes"]:
                parents = {}
                for job in (j for j in state["jobs"] if j["scene"] == scene):
                    stage = job["stage"]
                    state["status"] = "checking"
                    save()
                    print(f"{scene} · Verifying {NAMES[stage].lower()}", flush=True)
                    current = snapshot(scene)
                    inputs = selected_inputs(current, stage)
                    parent = parents.get("detector") if stage == "camera_labels" else None
                    definition = {"recording": request["recording"], "scene": scene, "stage": stage, "inputs": inputs,
                                  "settings": request["settings"],
                                  "parent": stable_hash(parent[1]["files"]) if parent else None}
                    # Score/sweep/model settings do not affect sensor input QA.
                    if stage == "inputs":
                        definition["settings"] = {}
                    key = stable_hash(definition)
                    job.update(key=key, inputs=inputs)
                    hit = cached(root, key)
                    if hit:
                        if selected_inputs(snapshot(scene), stage) != inputs:
                            raise ValueError(f"{scene}: inputs changed while checking saved results")
                        folder, receipt = hit
                        job.update(status="cached", output=str(folder), finished_at=now())
                        parents[stage] = folder, receipt
                        save()
                        print(f"{scene} · Reused {NAMES[stage].lower()}", flush=True)
                        continue
                    job.update(status="running", started_at=now())
                    state["status"] = "running"
                    save()
                    destination = root / "artifacts" / key / uuid.uuid4().hex
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(prefix=".pending-", dir=destination.parent) as temporary:
                        work = Path(temporary) / "data"
                        work.mkdir()
                        if stage == "inputs":
                            write_json(work / "inputs.json", {"scene": scene, **current})
                        else:
                            execute(scene, stage, work, parent[0] if parent else None)
                        if selected_inputs(snapshot(scene), stage) != inputs:
                            raise ValueError(f"{scene}: inputs changed during {NAMES[stage].lower()}; refresh the queue")
                        files = outputs(work)
                        if not files:
                            raise ValueError("The scene processor returned no result files")
                        receipt = {"type": "SceneProcessingArtifact", "schema_version": 1,
                                   "key": key, "definition": definition, "files": files, "finished_at": now(),
                                   "controller_sha256": request.get("controller_sha256")}
                        write_json(work / "receipt.json", receipt)
                        work.rename(destination)
                    write_json(root / "cache" / (key + ".json"), {"artifact": destination.relative_to(root).as_posix()})
                    job.update(status="complete", output=str(destination), finished_at=now())
                    parents[stage] = destination, receipt
                    save()
                    print(f"{scene} · Finished {NAMES[stage].lower()}", flush=True)
            for scene in request["scenes"]:
                final = snapshot(scene)
                for job in (j for j in state["jobs"] if j["scene"] == scene):
                    if selected_inputs(final, job["stage"]) != job["inputs"]:
                        job["status"] = "outdated"
                        raise ValueError(f"{scene}: inputs changed after {job['name'].lower()}; update results again")
            state["status"] = "complete"
        except BaseException as error:
            cancelled = isinstance(error, (KeyboardInterrupt, SystemExit))
            state["status"] = "cancelled" if cancelled else "failed"
            state["error"] = "Processing stopped; completed stages are saved." if cancelled else str(error)
            for job in state["jobs"]:
                if job["status"] == "running":
                    job.update(status=state["status"], error=state["error"])
            raise
        finally:
            state["finished_at"] = now()
            save()
            write_json(root / "history" / (state["started_at"].replace(":", "-") + "-" + state["id"] + ".json"), state)
        return state


def tree_hash(root, *, python_only=False):
    if not root.is_dir():
        return None
    return stable_hash([(p.relative_to(root).as_posix(), digest(p)) for p in sorted(root.rglob("*"))
                        if p.is_file() and "__pycache__" not in p.parts and (not python_only or p.suffix == ".py")])


def detector_runtime(config_path, python_root):
    # Hash every configured/bundled model so the native resolver keeps control of selection.
    config = {}
    if config_path.is_file():
        for line in config_path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")
            if separator:
                config[key] = value
    folders = {value for key, value in config.items() if key.endswith("model_dir")}
    assets = python_root.parent / "detector"
    models = assets / "models"
    if models.is_dir():
        folders.update(str(p) for p in models.iterdir() if p.is_dir())
    # The native resolver can derive short-range/base siblings from model_dir.
    if config.get("model_dir"):
        folders.update(str(Path(config["model_dir"]).parent / name) for name in
                       ("centerpoint-shortrange-v2.0.0", "centerpoint-base-v4.1"))
    bundled = assets / ("runtime/python.exe" if os.name == "nt" else "runtime/bin/python3")
    interpreters = {bundled}
    if config.get("python"):
        interpreters.add(Path(config["python"]))
    interpreters = sorted(p for p in interpreters if p.is_file())
    if not interpreters:
        raise ValueError("Install a native detector runtime before processing scenes")
    runtimes = {}
    for python in interpreters:
        probe = subprocess.run([str(python), "-c", "import json,importlib.metadata as m; print(json.dumps(sorted((x.metadata['Name'],x.version) for x in m.distributions())))"],
                               check=True, capture_output=True, text=True, timeout=30)
        runtimes[str(python)] = {"python_sha256": digest(python), "packages": json.loads(probe.stdout)}
    return {"config": config, "runtimes": runtimes,
            "python_sources": tree_hash(python_root, python_only=True),
            "models": {name: tree_hash(Path(name)) for name in sorted(folders)}}


class NuScenesProcessor:
    def __init__(self, args):
        self.args = args

    def snapshot(self, scene):
        if __package__:
            from .nuscenes_detection import read_scene, prepare_scans
        else:
            from nuscenes_detection import read_scene, prepare_scans
        args = self.args
        values = inventory(args.recording, {}, {}, 50_000_000, scenes={scene})["sessions"][scene]
        root, release, frames = read_scene(args.recording, scene)
        with TemporaryDirectory(prefix=".scene-inputs-", dir=args.queue) as temporary:
            manifest = Path(temporary) / "scans.tsv"
            count, _ = prepare_scans(root, release, scene, frames, not args.sweeps, manifest)
            import csv
            with manifest.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            values["fingerprints"]["native_inputs"] = stable_hash({"manifest": digest(manifest),
                "clouds": [(row["frame"], digest(Path(row["cloud"]))) for row in rows]})
        values["fingerprints"]["detector_runtime"] = stable_hash({"runner": digest(args.runner),
            "native_libraries": {p.name: digest(p) for p in args.runner.parent.glob("*lidar_viewer_native*") if p.is_file()},
            "runtime": detector_runtime(args.detector_config, args.python_root)})
        # Ground-truth and source metadata affect scoring even with identical detections.
        values["fingerprints"]["annotation_inputs"] = stable_hash([(p.name, digest(p))
            for p in sorted((root / release).glob("*.json"))])
        original = TOOLS.parent / "modules/lidar/tools"
        source_sets = {
            "inputs": [TOOLS / name for name in ("session_runs.py", "perception_data.py", "research_results.py")],
            "detector": [TOOLS / "nuscenes_detection.py", original / "benchmark_perception.py", original / "nuscenes_benchmark_data.py"],
            "camera_labels": [TOOLS / name for name in ("nuscenes_detection.py", "perception_data.py", "nuscenes_track_review.py", "tracking_review_data.py")]
                + [original / "nuscenes_benchmark_data.py", original / "nuscenes_benchmark_metrics.py"],
        }
        runtime = {name: package_version(name) for name in ("numpy", "scipy")}
        import cv2
        runtime["opencv"] = cv2.__version__
        values["implementation"] = {stage: stable_hash({"adapter": 1, "python": sys.version, "runtime": runtime,
            "sources": {str(p.relative_to(TOOLS.parent)): digest(p) for p in files}})
            for stage, files in source_sets.items()}
        values["scan_count"] = count
        return values

    def execute(self, scene, stage, work, parent):
        args = self.args
        command = [sys.executable, "-u", str(TOOLS / "nuscenes_detection.py"), str(args.recording),
                   "--scene", scene, "--model", args.model, "--score", str(args.score),
                   "--output", str(work), "--runner", str(args.runner), "--python-root", str(args.python_root)]
        if args.sweeps:
            command.append("--sweeps")
        if stage == "detector":
            command.append("--native-only")
        else:
            command += ["--native-source", str(parent / "result")]
        run_process(command, work / "run.log")
        if stage == "camera_labels" and args.sweeps:
            run_process([sys.executable, "-u", str(TOOLS / "nuscenes_track_review.py"), str(args.recording),
                         "--run", str(work / "result")], work / "review.log")


def run_process(command, log):
    print("Running scene processor", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        try:
            previous = ""
            while process.poll() is None:
                with log.open("rb") as tail:
                    tail.seek(max(0, log.stat().st_size - 2000))
                    lines = tail.read().decode("utf-8", errors="replace").strip().splitlines()
                if lines and lines[-1] != previous:
                    previous = lines[-1]
                    print(previous, flush=True)
                time.sleep(.2)
            if process.returncode:
                text = log.read_text(encoding="utf-8", errors="replace")[-2500:]
                raise RuntimeError(text or "Scene processing exited without a result")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--scene", action="append", required=True)
    parser.add_argument("--model", choices=("tiny", "short_range", "base", "transfusion", "sigma", "short_range_v4"), default="tiny")
    parser.add_argument("--score", type=float, default=.35)
    parser.add_argument("--sweeps", action="store_true")
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--python-root", type=Path, required=True)
    parser.add_argument("--detector-config", type=Path, required=True)
    args = parser.parse_args()

    def cancel(_number, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        if not .1 <= args.score <= 1:
            raise ValueError("Choose a score in 0.1–1.0")
        for key in ("recording", "runner", "python_root", "detector_config", "queue"):
            setattr(args, key, getattr(args, key).resolve())
        if args.queue == args.recording or args.recording in args.queue.parents:
            raise ValueError("Keep the processing queue outside the source recording")
        args.queue.mkdir(parents=True, exist_ok=True)
        scenes = sorted(set(args.scene))
        if not scenes or any(not re.fullmatch(r"scene-[0-9]{4}", scene) for scene in scenes):
            raise ValueError("Choose unique imported nuScenes scenes")
        request = {"recording": str(args.recording), "scenes": scenes,
                   "settings": {"model": args.model, "score": args.score, "sweeps": args.sweeps},
                   "controller_sha256": digest(Path(__file__))}
        processor = NuScenesProcessor(args)
        run_queue(args.queue, request, processor.snapshot, processor.execute)
    except KeyboardInterrupt:
        parser.exit(130, "Processing stopped. Run again to resume completed stages.\n")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Scene processing: {error}\n")


if __name__ == "__main__":
    main()
