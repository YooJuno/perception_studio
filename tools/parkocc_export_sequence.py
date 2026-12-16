"""Export a selected ParkOcc frame range as point-label training data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from uuid import uuid4

if __package__:
    from .parkocc_camera_projection import open_recording, write_frame
else:
    from parkocc_camera_projection import open_recording, write_frame


def export(manifest, home, destination, output, expected_digest, first, last, step):
    recording = open_recording(manifest, home, expected_digest)
    if not 0 <= first <= last < recording.source.count or step < 1:
        raise ValueError("Choose a valid ParkOcc frame range and step")
    if not destination.is_dir() or output.exists():
        raise ValueError("Choose an existing destination and a new report folder")
    selected = range(first, last+1, step)
    indices = recording.source.indices
    timestamps = recording.source.times
    name = f"ParkOcc-25-{indices[selected[0]]:04d}-{indices[selected[-1]]:04d}-{uuid4().hex[:8]}"
    target = destination / name
    output.parent.mkdir(parents=True, exist_ok=True)
    totals = dict(points=0, occupancy_labelled=0, camera_labelled=0)
    with TemporaryDirectory(prefix=".parkocc-export-", dir=destination) as temporary, \
            TemporaryDirectory(prefix=".parkocc-report-", dir=output.parent) as temporary_report:
        stage = Path(temporary)
        bundle_dir = stage / "points"
        bundle_dir.mkdir()
        with (stage / "point-labels.jsonl").open("x", encoding="utf-8") as index:
            for number, frame in enumerate(selected, 1):
                print(f"Point-label frames {number}/{len(selected)}", flush=True)
                row = write_frame(recording, frame, bundle_dir)
                bundle = row.pop("point_label_bundle")
                for field in totals:
                    totals[field] += bundle[field]
                relative = Path("points") / bundle.pop("file")
                index.write(json.dumps(row | bundle | dict(file=relative.as_posix(),
                            sha256=sha256((stage / relative).read_bytes()).hexdigest()), allow_nan=False) + "\n")
        if sha256(manifest.read_bytes()).hexdigest() != recording.digest:
            raise ValueError("The source manifest changed during export")
        report = dict(type="ParkOccPointLabelExport", schema_version=1, input_sha256=recording.digest,
                      dataset="ParkOcc", scene="25", frames=len(selected), first=first+1, last=selected[-1]+1, step=step,
                      duration_s=(timestamps[selected[-1]]-timestamps[selected[0]])/1e9,
                      index="point-labels.jsonl", **totals)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        (stage / "dataset.json").write_text(text, encoding="utf-8")
        (Path(temporary_report) / "report.json").write_text(json.dumps(report | {"export_path": str(target)},
                                                                       indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(target)
        Path(temporary_report).rename(output)
    return target


def cancelled(signum, _):
    raise SystemExit(128+signum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, cancelled)
    try:
        print(export(args.manifest, args.home, args.destination, args.output, args.digest, args.first-1, args.last-1, args.step))
    except (OSError, KeyError, RuntimeError, ValueError) as error:
        parser.exit(1, f"ParkOcc sequence labels: {error}\n")
