"""Prepare a nuScenes recording and its official labels for the Studio session browser."""

import argparse
import hashlib
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .nuscenes_labels import export_labels
    from .perception_data import nusc_frames, write_recording
else:
    from nuscenes_labels import export_labels
    from perception_data import nusc_frames, write_recording


RELEASES = ("v1.0-mini", "v1.0-trainval", "v1.0-test")
SENSOR_TABLES = ("scene", "sample", "sample_data", "sensor", "calibrated_sensor", "ego_pose")
LABEL_TABLES = ("category", "instance", "visibility", "sample_annotation")


def import_recording(dataset, release, scenes, cache, scratch=None):
    if release not in RELEASES:
        raise ValueError(f"Unsupported nuScenes release: {release}")
    dataset = dataset.resolve(strict=True)
    has_labels = release != "v1.0-test"
    tables = SENSOR_TABLES + (LABEL_TABLES if has_labels else ())
    stamp = []
    for table in tables:
        metadata = dataset / release / f"{table}.json"
        if not metadata.is_file():
            raise ValueError(f"Missing {release}/{metadata.name} in {dataset}")
        stat = metadata.stat()
        stamp.append([table, stat.st_size, stat.st_mtime_ns])
    selected = sorted(set(scenes))
    source = {"dataset": str(dataset), "release": release, "scenes": selected, "tables": stamp, "schema_version": 1}
    key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:24]
    cache = cache.resolve()
    scratch = cache if scratch is None else scratch.resolve()
    if not scratch.is_relative_to(cache):
        raise ValueError("Import staging must be inside the recording cache")
    output = cache / f"{release}-{key}"

    def existing():
        try:
            saved = json.loads((output / "import.json").read_text(encoding="utf-8"))
            if (saved["source"] == source and (output / "frames.jsonl").stat().st_size > 0
                    and (output / "scans.tsv").stat().st_size > 0
                    and (not has_labels or (output / "labels" / "source.json").is_file())):
                return {**saved, "recording": str(output), "reused": True}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        raise ValueError(f"The saved import is incomplete: {output}")

    if output.exists():
        return existing()

    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".nuscenes-import-", dir=scratch) as temporary:
        staging = Path(temporary) / "recording"
        staging.mkdir()
        print("Indexing LiDAR and camera keyframes…", flush=True)
        frames = write_recording(staging, nusc_frames(dataset, release, selected or None, None))
        annotations = {"boxes": 0, "tracks": 0}
        if has_labels:
            print("Converting official 3D boxes and track IDs…", flush=True)
            annotations = export_labels(dataset, staging, release, staging / "labels")
        metadata = {"type": "NuScenesImport", "source": source, "frames": frames,
                    "boxes": annotations["boxes"], "tracks": annotations["tracks"]}
        (staging / "import.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        try:
            staging.rename(output)
        except OSError:
            if not output.is_dir():
                raise
            return existing()
    return {**metadata, "recording": str(output), "reused": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--version", required=True, choices=RELEASES)
    parser.add_argument("--scene", action="append", default=[])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, help="Import-owned staging directory within the cache")
    args = parser.parse_args()

    def cancel(_number, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        result = import_recording(args.dataset, args.version, args.scene, args.cache, args.scratch)
        print(json.dumps({"recording": result["recording"], "frames": result["frames"],
                          "boxes": result["boxes"], "tracks": result["tracks"], "reused": result["reused"]}))
    except KeyboardInterrupt:
        parser.exit(130, "Import cancelled.\n")
    except (OSError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"nuScenes import: {error}\n")


if __name__ == "__main__":
    main()
