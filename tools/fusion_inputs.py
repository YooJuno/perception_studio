"""Load paired 3D detector outputs or run the Studio's native detector on the recorded sweeps."""
from collections import defaultdict
import csv
import re
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .fusion_comparison import predictions, read_recording_submission
    from .nuscenes_download import install_lock
    from .perception_data import ego_center_at_lidar_time, teacher_scene, write_recording
    from .processing_queue import digest, read_json, run_process, stable_hash, write_json
    from .session_queue import detector_runtime
else:
    from fusion_comparison import predictions, read_recording_submission
    from nuscenes_download import install_lock
    from perception_data import ego_center_at_lidar_time, teacher_scene, write_recording
    from processing_queue import digest, read_json, run_process, stable_hash, write_json
    from session_queue import detector_runtime


def read_native(directory, frames):
    rows = defaultdict(list)
    with (directory / "detections.tsv").open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            rows[row["scene"], row["frame"]].append(row)
    with (directory / "timings.tsv").open(newline="") as stream:
        timings = list(csv.DictReader(stream, delimiter="\t"))
    keys = [(frame["scene"], frame["frame"]) for frame in frames]
    if ([(row["scene"], row["frame"]) for row in timings if row["detector_ms"]] != keys
            or not rows.keys() <= set(keys)):
        raise ValueError("CenterPoint returned a different scan sequence")
    boxes = []
    for key, frame in zip(keys, frames, strict=True):
        scene = teacher_scene(frame, rows[key], "tiny", ego_center_at_lidar_time(frame))
        boxes.append(scene["boxes"])
    return dict(boxes=boxes, detector_ms=[float(row["detector_ms"]) for row in timings],
                providers=sorted({row["provider"] for row in timings}))


def scan_progress(directory, frames):
    """Observe completed rows between the native backend's 100-scan messages."""
    indices = {(f["scene"].encode(), f["frame"].encode()): i for i, f in enumerate(frames, 1)}
    reached = 0

    def status(last):
        nonlocal reached
        if match := re.fullmatch(r"Processed (\d+)/(\d+) scans", last):
            current, total = map(int, match.groups())
            if total == len(frames) and current <= total:
                reached = max(reached, current)
        elif last:
            return last
        for filename in ("timings.tsv", "detections.tsv", "tracks.tsv"):
            path = directory / filename
            try:
                with path.open("rb") as source:
                    source.seek(max(0, path.stat().st_size - 4096))
                    rows = source.read(4096).split(b"\n")[:-1]
            except OSError:
                continue
            for row in reversed(rows):
                key = tuple(row.split(b"\t", 2)[:2])
                if key in indices:
                    reached = max(reached, indices[key])
                    break
        return f"CenterPoint · scan {reached}/{len(frames)}" if reached else ""
    return status


def native_boxes(cache, frames, runner, python_root, config):
    """Cache by original scan contents, geometry, runtime and installed model."""
    cache = cache / "centerpoint"
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as folder:
        work = Path(folder)
        manifest = work / "scans.tsv"
        write_recording(work, ({**frame, "cloud": frame["lidar"]} for frame in frames))
        version = stable_hash(dict(manifest=digest(manifest), clouds=[digest(Path(f["lidar"])) for f in frames],
                                   ego_centers=[ego_center_at_lidar_time(f).tolist() for f in frames],
                                   runtime=detector_runtime(config, python_root), adapter=digest(Path(__file__)),
                                   geometry=digest(Path(__file__).with_name("perception_data.py")),
                                   runner=digest(runner), libraries=[digest(p) for p in sorted(
                                       runner.parent.glob("*lidar_viewer_native*")) if p.is_file()]))
        target = cache / (version + ".json")
        with install_lock(target.with_suffix(".lock"), wait=True):
            if target.exists():
                saved = read_json(target)
                if saved["sha256"] != stable_hash(saved["result"]):
                    raise ValueError(f"Damaged CenterPoint cache: {target}")
                return saved["result"]
            result = work / "native"
            result.mkdir()
            run_process([str(runner.resolve()), "--benchmark-backend", "--manifest", str(manifest),
                         "--output", str(result), "--detector", "tiny", "--score", "0.10",
                         "--python-root", str(python_root.resolve())], work / "native.log",
                        message="Detecting 3D proposals with CenterPoint tiny…", progress=scan_progress(result, frames))
            output = dict(read_native(result, frames), version=version)
            write_json(target, dict(sha256=stable_hash(output), result=output), compact=True)
            return output


def paired_boxes(frames, lidar_path, fusion_path):
    """Join two standard nuScenes prediction files by the exact recorded sample."""
    samples = {frame["sample_token"] for frame in frames}
    if len(samples) != len(frames):
        raise ValueError("The recording has repeated sample tokens")
    streams, provenance = {}, {}
    for name, path in (("lidar", lidar_path), ("fusion", fusion_path)):
        mode, submission, origin = read_recording_submission(path, samples)
        if mode != name:
            raise ValueError(f"Expected {name} detections in {path.name}")
        streams[name] = [predictions(frame, submission, name) for frame in frames]
        provenance[name] = origin["submission"]
    return streams, provenance
