"""Export a range of synchronized OccTrack360 camera and LiDAR training samples."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from uuid import uuid4

if __package__:
    from .occtrack360_image_labels import write_sample
    from .occtrack360_sequence import CAMERA_STREAMS, DRIVES, catalog_path
    from .processing_queue import digest as checksum_file
else:
    from occtrack360_image_labels import write_sample
    from occtrack360_sequence import CAMERA_STREAMS, DRIVES, catalog_path
    from processing_queue import digest as checksum_file


def selected_pairs(recording, catalog, first, last, stride):
    frames = recording["frames"]
    if not 1 <= first <= last <= len(frames) or stride < 1:
        raise ValueError("Choose a valid OccTrack360 frame range and step")
    selected, skipped = [], []
    for ordinal in range(first,last+1,stride):
        frame = frames[ordinal-1]
        scan = frame["recorded_frame"]
        sensors = catalog["frames"].get(str(scan),{})
        if "lidar" in sensors and any(camera in sensors for camera in CAMERA_STREAMS):
            if frame["capture_frame"] != catalog["capture_indices"].get(str(scan)):
                raise ValueError(f"The prepared capture index does not match the sensor files for scan {scan}")
            selected.append((ordinal,frame))
        else:
            skipped.append(scan)
    if not selected:
        raise ValueError("The selected range has no published camera and LiDAR pairs")
    return selected,skipped


def export(home, source, destination, output, first, last, stride):
    if not destination.is_dir() or output.exists():
        raise ValueError("Choose an existing training dataset folder and a new report path")
    source_bytes = source.read_bytes()
    input_sha256 = sha256(source_bytes).hexdigest()
    recording = json.loads(source_bytes)
    drive = recording.get("drive",6)
    if recording["type"] != "OccTrack360" or recording["schema_version"] != 2 or drive not in DRIVES:
        raise ValueError("Choose a prepared OccTrack360 recording")
    catalog = json.loads(catalog_path(drive,sensors=True).read_bytes())
    if recording["scene"] != catalog["scene"] or recording["revision"] != catalog["revision"]:
        raise ValueError("The prepared recording and published sensor release do not match")
    selected,skipped = selected_pairs(recording,catalog,first,last,stride)
    target = destination / f"OccTrack360-training-{drive:02d}-{uuid4().hex[:8]}"
    output.parent.mkdir(parents=True,exist_ok=True)
    pixels = views = full_paths = 0
    with (
        TemporaryDirectory(prefix=".occtrack360-training-",dir=destination) as temporary,
        TemporaryDirectory(prefix=".occtrack360-report-",dir=output.parent) as report_dir,
    ):
        stage = Path(temporary)
        (stage / "samples").mkdir()
        with (stage / "samples.jsonl").open("x",encoding="utf-8") as index:
            for count,(ordinal,frame) in enumerate(selected,1):
                print(f"OccTrack360 training samples {count}/{len(selected)}",flush=True)
                scan = frame["recorded_frame"]
                relative = Path("samples") / f"{scan:06d}"
                sample = stage / relative
                sample.mkdir()
                report = write_sample(sample,home,drive,scan)
                motion = report["ego_motion"]
                future = motion.get("valid_future_samples",0)
                planned = sum(offset > 0 for offset in motion.get("sample_offsets_s",[]))
                full_paths += planned > 0 and future == planned
                pixels += report["labelled_pixels"]
                views += len(report["views"])
                row = dict(frame=ordinal,recorded_frame=scan,capture_frame=report["capture_frame"],time_s=frame["time_s"],
                           label_pixels=report["labelled_pixels"],cameras=[view["camera"] for view in report["views"]],
                           sample=(relative/"report.json").as_posix(),sample_sha256=checksum_file(sample/"report.json"),
                           valid_future_poses=future)
                index.write(json.dumps(row,allow_nan=False)+"\n")
        if checksum_file(source) != input_sha256:
            raise ValueError("The prepared recording changed during export")
        report = dict(type="OccTrack360TrainingSet",schema_version=1,dataset=catalog["dataset"],drive=drive,
                      scene=recording["scene"],revision=recording["revision"],range=[first,last,stride],
                      input_sha256=input_sha256,skipped_scans=skipped,samples=len(selected),camera_views=views,
                      labelled_pixels=pixels,complete_future_paths=full_paths,index="samples.jsonl")
        (stage / "dataset.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        receipt = report | dict(export_path=str(target),source_recording=str(source.resolve()))
        (Path(report_dir) / "report.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if output.exists() or target.exists():
            raise ValueError("The export path already exists")
        stage.rename(target)
        Path(report_dir).rename(output)
    return output / "report.json"


def cancelled(signum, _):
    raise SystemExit(128+signum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--home",type=Path,required=True)
    parser.add_argument("--destination",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--range",nargs=3,type=int,required=True,metavar=("FIRST","LAST","STEP"))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM,cancelled)
    try:
        print(export(args.home,args.source,args.destination,args.output,*args.range))
    except (OSError,ValueError,KeyError,StopIteration) as problem:
        parser.exit(1,f"OccTrack360 training samples: {problem}\n")
