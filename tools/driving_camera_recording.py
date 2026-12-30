"""Expose camera streams as Scene frames without copying images or inventing poses."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

if __package__:
    from .recording_progress import report_progress, report_transfer
else:
    from recording_progress import report_progress, report_transfer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules/vision/python"))


def camera_frames(source, dataset, title):
    for index in range(source.count):
        row = dict(dataset=dataset, scene=title, frame=str(index + 1), cameras=[])
        stamps = {}
        if hasattr(source, "groups"):
            paths, times = source.groups[index]
            stamps = times or {}
        elif hasattr(source, "right_paths"):
            paths = dict(left=source.paths[index], right=source.right_paths[index])
            if source.timestamps_recorded:
                stamps = dict(left=int(source.timestamps_ns[index]), right=int(source.right_timestamps_ns[index]))
        else:
            # Depth maps are not LiDAR scans. Show the RGB stream in Scene.
            path = source.reader.paths[index][0] if hasattr(source, "reader") else source.paths[index]
            paths = dict(rgb=path)
            if source.timestamps_recorded:
                stamps["rgb"] = int(source.timestamp_ns(index))
        if stamps:
            row.update(timestamp_ns=max(stamps.values()), timestamp_domain="camera_capture")
        for channel, path in paths.items():
            camera = dict(camera_id=channel, image=str(path))
            if channel in stamps:
                camera.update(timestamp_ns=stamps[channel], timestamp_domain=row["timestamp_domain"])
            row["cameras"].append(camera)
        yield row


def prepare_camera(datasets, source, path=None):
    from studio_core import FileSource
    if path is None:
        from fetch_examples import DEFAULT_LIMIT, fetch_dataset, load_catalog
        from studio_paths import STATE_ROOT
        camera_id = source.removeprefix("camera-")
        entry = next((item for item in load_catalog()["datasets"]
                      if item.get("sampler") and item["id"] == camera_id), None)
        if not entry:
            raise ValueError("Unknown camera dataset.")
        settings = STATE_ROOT / ".cache" / "settings.json"
        config = json.loads(settings.read_text(encoding="utf-8")) if settings.is_file() else {}
        cache = Path(config.get("dataset_cache", settings.parent / "examples"))
        if not cache.is_absolute():
            raise ValueError("Choose an absolute camera cache directory.")
        title = entry["name"]
        print(f"Preparing {title}…", flush=True)
        last = 0

        def progress(event):
            nonlocal last
            report_transfer(event)
            # Emit at most one line per 100 kB for the dataset status bar.
            current = event["bytes_done"] // 100_000
            if current > last:
                last = current
                print(f"{title} · {current / 10:.1f} MB downloaded", flush=True)

        result = fetch_dataset(camera_id, cache, progress=progress,
                               max_bytes=entry.get("download_budget_bytes", DEFAULT_LIMIT))
        path = Path(result["path"])
        folder = datasets / "recordings" / source
    else:
        path = path.resolve(strict=True)
        title = path.name
        folder = datasets / "local-cameras" / sha256(str(path).encode()).hexdigest()
    report_progress("Indexing images")
    reader = FileSource(path)
    temporary = None
    try:
        if not reader.count or getattr(reader, "cap", None) is not None:
            raise ValueError("Choose camera images or an image sequence. For video, use Analyze video.")
        folder.mkdir(parents=True, exist_ok=True)
        manifest = folder / "frames.jsonl"
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as stream:
            temporary = Path(stream.name)
            for row in camera_frames(reader, source, title):
                stream.write(json.dumps(row) + "\n")
        temporary.replace(manifest)
        return manifest
    finally:
        reader.close()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
