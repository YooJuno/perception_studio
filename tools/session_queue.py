"""Resume per-scene inference, camera and road labels, and approved training exports."""

import argparse
from importlib.metadata import version as package_version
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .processing_queue import digest, outputs, process_step, queue_run, read_json, run_process, stable_hash, write_json
    from .session_runs import inventory, STAGES as SESSION_STAGES
else:
    from processing_queue import digest, outputs, process_step, queue_run, read_json, run_process, stable_hash, write_json
    from session_runs import inventory, STAGES as SESSION_STAGES

TOOLS = Path(__file__).resolve().parent
STAGES = ("inputs", "detector", "camera_labels")
ROAD_STAGE = "road_labels"
EXPORT_STAGE = "training_export"
NAMES = {"inputs": "Check inputs", "detector": "LiDAR detection", "camera_labels": "Camera labels and review",
         ROAD_STAGE: "Road labels", EXPORT_STAGE: "Export approved labels"}
PARENTS = {"camera_labels": "detector", EXPORT_STAGE: "camera_labels"}
DEPENDENCIES = {
    "inputs": {"lidar", "timestamps", "ego_pose", "camera_images", "camera_calibration", "detector_alignment"},
    "detector": {"native_inputs", "detector_runtime"},
    "camera_labels": SESSION_STAGES["camera_labels"] | {"annotation_inputs"},
    ROAD_STAGE: {"lidar", "road_recording", "road_map"},
    EXPORT_STAGE: {"lidar", "timestamps", "ego_pose", "camera_images", "camera_calibration", "detector_alignment"},
}


def latest_review(directory, filename):
    if not directory.is_dir():
        return None
    versions = {}
    for candidate in directory.iterdir():
        name = candidate.name
        if not re.fullmatch(r"v[0-9]{1,20}", name):
            continue
        number = int(name[1:])
        file = candidate / filename
        if not 0 < number < 2**64 or not file.is_file():
            continue
        if number in versions:
            raise ValueError(f"Ambiguous saved review version {number} in {directory}")
        versions[number] = file
    return versions[max(versions)] if versions else None


def approved_reviews(run):
    frames = [file for directory in sorted((run / "labels").glob("*/*/reviews"))
              if (file := latest_review(directory, "review.json")) is not None]
    tracks = latest_review(run / "track-review" / "reviews", "tracks.json")
    return frames, tracks


def selected_inputs(snapshot, stage, parent=None, roads=None):
    result = {key: snapshot["fingerprints"][key] for key in sorted(DEPENDENCIES[stage])}
    implementation = snapshot["implementation"]
    result["implementation"] = implementation[stage] if isinstance(implementation, dict) else implementation
    if stage == EXPORT_STAGE:
        directory, receipt = parent
        if outputs(directory) != receipt["files"]:
            raise ValueError("Saved camera labels changed during approved export; update results again")
        run = directory / "result"
        frames, tracks = approved_reviews(run)
        reviews = frames + ([tracks] if tracks else [])
        result["approved_reviews"] = {file.relative_to(run).as_posix(): digest(file) for file in reviews}
        if roads:
            road_folder, road_receipt = roads
            if outputs(road_folder) != road_receipt["files"]:
                raise ValueError("Saved road labels changed during approved export; update results again")
            result["road_labels"] = stable_hash(road_receipt["files"])
    return result


def run_queue(root, request, snapshot, execute, *, maps=None):
    """Run per-scene adapters and, if selected, graphs that may span several recordings."""
    root = root.resolve()
    with queue_run(root, request, "SceneProcessingQueue") as (state, save):
        stages = (*STAGES, ROAD_STAGE) if request.get("road_labels") else STAGES
        if request.get("export_approved"):
            stages = (*stages, EXPORT_STAGE)
        jobs = {scene: [{"scene": scene, "stage": stage, "name": NAMES[stage], "status": "pending"} for stage in stages]
                for scene in request["scenes"]}
        state["jobs"] = [job for scene_jobs in jobs.values() for job in scene_jobs]
        if maps:
            state["jobs"].extend(maps.jobs())
        save()
        completed = {}
        for scene, scene_jobs in jobs.items():
            parents = {}
            completed[scene] = parents
            for job in scene_jobs:
                stage = job["stage"]
                state["status"] = "checking"
                save()
                print(f"{scene} · Verifying {NAMES[stage].lower()}", flush=True)
                current = snapshot(scene)
                parent = parents.get(PARENTS.get(stage))
                roads = parents.get(ROAD_STAGE) if stage == EXPORT_STAGE else None
                parent_path = parent[0] if parent else None
                inputs = selected_inputs(current, stage, parent, roads)
                definition = {"recording": request["recording"], "scene": scene, "stage": stage, "inputs": inputs,
                              "settings": request["settings"],
                              "parent": stable_hash(parent[1]["files"]) if parent else None}
                if stage in ("inputs", ROAD_STAGE, EXPORT_STAGE):
                    definition["settings"] = {}

                def verify(message):
                    if selected_inputs(snapshot(scene), stage, parent, roads) != inputs:
                        raise ValueError(message)

                def build(work):
                    if stage == "inputs":
                        write_json(work / "inputs.json", {"scene": scene, **current})
                    elif roads:
                        execute(scene, stage, work, parent_path, roads[0] / "result/report.json")
                    else:
                        execute(scene, stage, work, parent_path)

                parents[stage] = process_step(root, state, save, job, definition, verify, build)
        if maps:
            maps.process(root, state, save)
        for scene, scene_jobs in jobs.items():
            final = snapshot(scene)
            for job in scene_jobs:
                stage = job["stage"]
                parent = completed[scene].get(PARENTS.get(stage))
                roads = completed[scene].get(ROAD_STAGE) if stage == EXPORT_STAGE else None
                if selected_inputs(final, stage, parent, roads) != job["inputs"]:
                    job["status"] = "outdated"
                    raise ValueError(f"{scene}: inputs changed after {job['name'].lower()}; update results again")
        if maps:
            maps.verify(state)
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
        runner_hash = digest(args.runner)
        values["fingerprints"]["detector_runtime"] = stable_hash({"runner": runner_hash,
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
        if args.road_map_cache is not None:
            if __package__:
                from .nuscenes_road_labels import MAP_SHA256, map_locations, scene_manifest_sha256
            else:
                from nuscenes_road_labels import MAP_SHA256, map_locations, scene_manifest_sha256
            values["fingerprints"]["road_recording"] = scene_manifest_sha256(args.recording / "frames.jsonl", scene)
            values["fingerprints"]["road_map"] = stable_hash({"archive": MAP_SHA256, "release": release,
                "location": map_locations(root, release, {scene})[scene], "source": str(root)})
            source_sets[ROAD_STAGE] = [TOOLS / name for name in ("nuscenes_road_labels.py", "nuscenes_download.py",
                "fusion_comparison.py", "perception_data.py", "research_results.py")] + [original / "nuscenes_benchmark_data.py"]
        runtime = {name: package_version(name) for name in ("numpy", "scipy")}
        import cv2
        runtime["opencv"] = cv2.__version__
        values["implementation"] = {stage: stable_hash({"adapter": 1, "python": sys.version, "runtime": runtime,
            "sources": {str(p.relative_to(TOOLS.parent)): digest(p) for p in files}})
            for stage, files in source_sets.items()}
        values["implementation"][EXPORT_STAGE] = stable_hash({"adapter": 1, "runner": runner_hash})
        values["scan_count"] = count
        return values

    def execute(self, scene, stage, work, parent, roads=None):
        args = self.args
        if stage == EXPORT_STAGE:
            self.export_approved(scene, work, parent / "result", roads)
            return
        if stage == ROAD_STAGE:
            run_process([sys.executable, "-u", str(TOOLS / "nuscenes_road_labels.py"), str(args.recording),
                         "--scene", scene, "--cache", str(args.road_map_cache), "--output", str(work / "result")],
                        work / "run.log")
            return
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

    def export_approved(self, scene, work, run, roads=None):
        args = self.args
        frames, tracks = approved_reviews(run)
        command = [str(args.runner), "--export-reviewed-scene", str(args.recording),
                   "--scene", scene, "--labels", str(run / "labels"), "--allow-empty"]
        if roads:
            command.extend(["--road-labels", str(roads)])
        targets = {}
        if frames:
            targets["reviewed-frames"] = []
        if tracks:
            targets["reviewed-tracks"] = ["--track-revision", str(tracks)]
        bundles = []
        for kind, extra in targets.items():
            folder = work / kind
            run_process([*command, "--output", str(folder), *extra], work / f"{kind}.log")
            if folder.is_dir():
                bundle = read_json(folder / "bundle.json")
                bundles.append({"folder": kind, "frames": bundle["frames"], "approved_boxes": bundle["approved_boxes"],
                                "road_labels": "road_labels" in bundle})
        write_json(work / "exports.json", {"type": "ApprovedSceneExports", "schema_version": 1,
                  "scene": scene, "bundles": bundles, "source_run": str(run)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--scene", action="append", required=True)
    parser.add_argument("--model", choices=("tiny", "short_range", "base", "transfusion", "sigma", "short_range_v4"), default="tiny")
    parser.add_argument("--score", type=float, default=.35)
    parser.add_argument("--sweeps", action="store_true")
    parser.add_argument("--export-approved", action="store_true", help="Refresh training bundles from saved approvals")
    parser.add_argument("--road-map-cache", type=Path, help="Build road labels using the cached official nuScenes map")
    parser.add_argument("--map-graph", type=Path, action="append", help="Also refresh a saved 3D pose graph")
    parser.add_argument("--map-voxel", type=float, default=.4, help="Voxel size in metres for reconstructed maps")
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
        if args.road_map_cache is not None:
            args.road_map_cache = args.road_map_cache.resolve()
        if args.queue == args.recording or args.recording in args.queue.parents:
            raise ValueError("Keep the processing queue outside the source recording")
        args.queue.mkdir(parents=True, exist_ok=True)
        scenes = sorted(set(args.scene))
        if not scenes or any(not re.fullmatch(r"scene-[0-9]{4}", scene) for scene in scenes):
            raise ValueError("Choose unique imported nuScenes scenes")
        request = {"recording": str(args.recording), "scenes": scenes,
                   "settings": {"model": args.model, "score": args.score, "sweeps": args.sweeps},
                   "export_approved": args.export_approved,
                   "road_labels": args.road_map_cache is not None,
                   "controller_sha256": digest(Path(__file__))}
        processor = NuScenesProcessor(args)
        maps = None
        if args.map_graph:
            if __package__:
                from .loop_map_queue import LoopMapProcessor
            else:
                from loop_map_queue import LoopMapProcessor
            maps = LoopMapProcessor(args.map_graph, args.map_voxel, args.runner)
            request["map_queue"] = maps.request()
        run_queue(args.queue, request, processor.snapshot, processor.execute, maps=maps)
    except KeyboardInterrupt:
        parser.exit(130, "Processing stopped. Run again to resume completed stages.\n")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Scene processing: {error}\n")


if __name__ == "__main__":
    main()
