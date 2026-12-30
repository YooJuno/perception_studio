"""Prepare sensor recordings for the Scene dataset catalog."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .recording_progress import report_progress, report_transfer
    from .driving_camera_recording import prepare_camera
    from .kradar_recording import prepare_kradar
    from .a2d2_recording import prepare_a2d2
    from .av2_examples import SCENES
    from .boreas_recording import prepare as prepare_boreas
    from .nuscenes_download import install as install_nuscenes, install_lock
    from .nuscenes_import import import_recording
    from .perception_data import Budget, align_kitti_captures, fetch_kitti, kitti_frames, write_recording
else:
    from recording_progress import report_progress, report_transfer
    from driving_camera_recording import prepare_camera
    from kradar_recording import prepare_kradar
    from a2d2_recording import prepare_a2d2
    from av2_examples import SCENES
    from boreas_recording import prepare as prepare_boreas
    from nuscenes_download import install as install_nuscenes, install_lock
    from nuscenes_import import import_recording
    from perception_data import Budget, align_kitti_captures, fetch_kitti, kitti_frames, write_recording


KITTI_DRIVE = "2011_09_26_drive_0005"
BOREAS_WINDOW = "long-71s"
FOLDERS = {"kradar": "recordings/kaist-kradar-frame",
           "kitti": f"kitti-raw/recordings/{KITTI_DRIVE}-aligned",
           "boreas": "recordings/boreas-objects-71s-sample"}


def prepare_kitti(datasets, output):
    raw = datasets / "kitti-raw"
    raw.mkdir(parents=True, exist_ok=True)
    print("Downloading official KITTI Raw camera, LiDAR and OXTS files…", flush=True)
    budget = Budget(raw / "download-ledger.json", 500_000_000,
                    progress=report_transfer)
    drive = fetch_kitti(KITTI_DRIVE, raw, 0, 80, budget)
    report_progress("Preparing scans", received=budget.bytes_done)
    with TemporaryDirectory(prefix=".kitti-driving-", dir=output.parent) as temporary:
        stage = Path(temporary) / "recording"
        stage.mkdir()
        rows = list(kitti_frames(drive, stage, 80, 1.73))
        for row in rows:
            row["cloud"] = Path(row["cloud"]).relative_to(stage).as_posix()
        count = write_recording(stage, align_kitti_captures(rows), detector_path_base=output)
        receipt = dict(type="KittiRawDrivingRecording", schema_version=1, drive=KITTI_DRIVE, frames=count,
                       source="https://www.cvlibs.net/datasets/kitti/raw_data.php", downloaded_frames=80,
                       detector_mount_height_m=1.73, capture_alignment="interpolated_oxts")
        (stage / "source.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


def prepare(datasets, source, camera_path=None):
    if source.startswith("camera-"):
        return prepare_camera(datasets, source, camera_path)
    if source == "a2d2":
        return prepare_a2d2(datasets)
    if source == "nuscenes":
        raw = datasets / "nuscenes-mini" / "raw"
        if not (raw / "v1.0-mini/scene.json").is_file():
            raw = install_nuscenes(datasets / "nuscenes-mini")
        report_progress("Indexing scenes")
        receipt = import_recording(raw, "v1.0-mini", [], datasets / "nuscenes-imports")
        return Path(receipt["recording"]) / "frames.jsonl"
    if source.startswith("av2-"):
        report_progress("Preparing Argoverse 2")
        with TemporaryDirectory(prefix=".driving-av2-", dir=datasets) as folder:
            output = Path(folder) / "result"
            subprocess.run([sys.executable, "-u", Path(__file__).with_name("av2_import.py"), datasets,
                            "--scene", source.removeprefix("av2-"), "--output", output], check=True)
            receipt = json.loads((output / "report.json").read_text(encoding="utf-8"))
            return Path(receipt["recording"])
    output = datasets / FOLDERS[source]
    output.parent.mkdir(parents=True, exist_ok=True)
    with install_lock(output.parent / f".{output.name}.lock", wait=True):
        if not (output / "frames.jsonl").is_file():
            if output.exists():
                raise ValueError(f"Incomplete recording at {output}")
            if source == "kradar":
                prepare_kradar(output)
            elif source == "kitti":
                prepare_kitti(datasets, output)
            else:
                print("Downloading official Boreas camera, LiDAR and 3D label files…", flush=True)
                prepare_boreas(BOREAS_WINDOW, datasets / "boreas-objects-raw", output, 120,
                               continuous=True, detector_height=1.9)
    return output / "frames.jsonl"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("source")
    parser.add_argument("--camera-path", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--progress", type=Path)
    args = parser.parse_args()
    try:
        datasets = args.datasets.resolve()
        datasets.mkdir(parents=True, exist_ok=True)
        if not args.source.startswith("camera-") and args.source not in (*FOLDERS, "nuscenes", "a2d2", *("av2-" + name for name in SCENES)):
            raise ValueError("Unknown dataset.")
        if (args.source == "camera-local") != (args.camera_path is not None):
            raise ValueError("A camera path is required for local camera input only.")
        if args.progress:
            os.environ["MOBIUS_RECORDING_PROGRESS"] = str(args.progress.resolve())
            report_progress("Checking files")
        manifest = prepare(datasets, args.source, args.camera_path)
        report_progress("Indexing recording")
        if args.report:
            with args.report.open("x", encoding="utf-8") as stream:
                json.dump(dict(type="DrivingPublicRecording", schema_version=1, manifest=str(manifest)), stream)
        print(manifest, flush=True)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Public recording: {error}\n")
