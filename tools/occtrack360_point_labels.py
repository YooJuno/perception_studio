"""Export recorded Velodyne returns with the published OccTrack360 voxel labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from urllib.parse import quote
from uuid import uuid4

import numpy as np

if __package__:
    from .occtrack360_label_fusion import MAX_NEIGHBOUR_GAP_S, confirmed_static_labels, point_labels
    from .nuscenes_download import install_lock
    from .occtrack360_sequence import CAMERA_MASKS, DRIVES, ORIGIN, RECORD, VOXEL_M, catalog_path, drive_cache
    from .parking_data import acquire
    from .processing_queue import digest as checksum_file
else:
    from occtrack360_label_fusion import MAX_NEIGHBOUR_GAP_S, confirmed_static_labels, point_labels
    from nuscenes_download import install_lock
    from occtrack360_sequence import CAMERA_MASKS, DRIVES, ORIGIN, RECORD, VOXEL_M, catalog_path, drive_cache
    from parking_data import acquire
    from processing_queue import digest as checksum_file


def read_voxels(folder, row):
    member = Path(row["file"])
    if member.name != row["file"] or member.suffix != ".voxels":
        raise ValueError("The prepared OccTrack360 label path is invalid")
    label = folder / member
    if label.stat().st_size != row["voxels"]*RECORD.itemsize:
        raise ValueError("The prepared OccTrack360 labels are incomplete")
    return np.fromfile(label,dtype=RECORD)


def nearby_frames(frames, index):
    if index == 0 or index+1 == len(frames):
        return []
    clock = frames[index]["time_s"]
    neighbours = (index-1,index+1)
    if any(abs(clock-frames[pos]["time_s"]) > MAX_NEIGHBOUR_GAP_S for pos in neighbours):
        return []
    return neighbours


def export_frame(stage, row, lidar_path, digest, voxels, neighbours):
    points = np.fromfile(lidar_path,dtype="<f4").reshape(-1,4)
    semantic,instance,flags,mapped = point_labels(points,voxels)
    pose = np.array(row["world_from_velodyne"]).reshape(4,4)
    evidence = mapped.astype(np.uint8)
    if neighbours:
        recovered, labels = confirmed_static_labels(points,voxels,mapped,pose,
                                                   [(item[0],item[1]) for item in neighbours])
        semantic[recovered] = labels
        evidence[recovered] = 2
    file = f"{row['recorded_frame']:06}.npz"
    kwargs = dict(points_xyzi=points,semantic_id=semantic,instance_id=instance,
                  camera_mask_flags=flags,has_voxel_label=mapped,semantic_evidence=evidence,time_s=np.float64(row["time_s"]),
                  recorded_frame=np.int32(row["recorded_frame"]),capture_frame=np.int32(row["capture_frame"]),
                  world_from_velodyne=pose)
    np.savez_compressed(stage/file,**kwargs)
    return dict(recorded_frame=row["recorded_frame"],capture_frame=row["capture_frame"],time_s=row["time_s"],
                file=file,points=len(points),labelled_points=int(np.count_nonzero(evidence)),direct_points=int(mapped.sum()),
                recovered_static_points=int(np.count_nonzero(evidence == 2)),support_scans=[item[2] for item in neighbours],
                lidar_sha256=digest,
                label_sha256=row["source_sha256"],export_sha256=checksum_file(stage/file))


def run(home, source, output, first, last, stride, *, destination=None, adjacent=False):
    source_bytes = source.read_bytes()
    source_digest = sha256(source_bytes).hexdigest()
    recording = json.loads(source_bytes)
    frames = recording["frames"]
    if (recording["type"] != "OccTrack360" or recording["schema_version"] != 2 or
            recording["record_bytes"] != RECORD.itemsize or not 1 <= first <= last <= len(frames) or stride < 1):
        raise ValueError("Select a valid range in the prepared OccTrack360 recording")
    if any("world_from_velodyne" not in row for row in frames):
        raise ValueError("Prepare the drive again to add the original Velodyne poses")
    drive = recording.get("drive",6)
    if drive not in DRIVES:
        raise ValueError("Unknown OccTrack360 drive")
    catalog = json.loads(catalog_path(drive,sensors=True).read_bytes())
    if recording["scene"] != catalog["scene"] or recording["revision"] != catalog["revision"]:
        raise ValueError("The prepared recording and raw sensor release do not match")
    requested = range(first-1,last,stride)
    group = [(index,catalog["frames"][str(frames[index]["recorded_frame"])].get("lidar")) for index in requested]
    available = [(index,asset) for index,asset in group if asset]
    if not available:
        raise ValueError("No raw Velodyne scans were published for the selected range")
    skipped = [frames[index]["recorded_frame"] for index,asset in group if not asset]
    cache = drive_cache(home,drive) / "sensors"
    cache.mkdir(parents=True,exist_ok=True)
    base = f"https://huggingface.co/datasets/{catalog['dataset']}/resolve/{catalog['revision']}/"
    artifacts = {asset["file"]:(base+quote(asset["member"],safe="/"),None,asset["bytes"],asset["sha256"])
                 for _,asset in available}
    output.parent.mkdir(parents=True,exist_ok=True)
    export_root = destination if destination is not None else output.parent
    if not export_root.is_dir() or output.exists():
        raise ValueError("Choose an existing export folder and a new report path")
    target = (destination / f"OccTrack360-{drive:02}-{uuid4().hex[:8]}") if destination is not None else output
    with install_lock(cache / ".lock",wait=True), ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda name: acquire(cache,name,artifacts=artifacts),artifacts))
    with TemporaryDirectory(prefix=".occtrack360-export-",dir=export_root) as temporary:
        stage = Path(temporary)
        results = []

        @lru_cache(maxsize=5)
        def labels(index):
            return read_voxels(source.parent,frames[index])

        for ordinal, ((index,asset), path) in enumerate(zip(available,paths,strict=True),1):
            support = nearby_frames(frames,index) if adjacent else []
            neighbours = [(np.array(frames[pos]["world_from_velodyne"]).reshape(4,4),labels(pos),
                           frames[pos]["recorded_frame"]) for pos in support]
            results.append(export_frame(stage,frames[index],path,asset["sha256"],labels(index),neighbours))
            print(f"OccTrack360 point labels {ordinal}/{len(available)}",flush=True)
        if checksum_file(source) != source_digest:
            raise ValueError("The prepared recording changed during export")
        report = dict(type="OccTrack360PointLabels",schema_version=1,drive=drive,scene=recording["scene"],
                      revision=catalog["revision"],range=[first,last,stride],voxel_m=VOXEL_M,origin_m=ORIGIN,
                      coordinate_frame="Velodyne",label_source="Published voxel containing each recorded return",
                      input_sha256=source_digest,point_count=sum(row["points"] for row in results),
                      labelled_count=sum(row["labelled_points"] for row in results),
                      direct_labelled_count=sum(row["direct_points"] for row in results),
                      recovered_static_count=sum(row["recovered_static_points"] for row in results),
                      adjacent_static_labels=adjacent,
                      semantic_evidence_codes={0:"unlabelled",1:"direct voxel",2:"two adjacent static voxels"},
                      camera_mask_bits=CAMERA_MASKS,skipped_scans=skipped,frames=results,classes=recording["classes"])
        (stage / "report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if target.exists():
            raise ValueError(f"Output already exists: {target}")
        if destination is None:
            stage.rename(target)
        else:
            with TemporaryDirectory(prefix=".occtrack360-report-",dir=output.parent) as report_stage:
                local = Path(report_stage)
                receipt = report | {"export_path":str(target),"source_recording":str(source.resolve())}
                (local / "report.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")
                stage.rename(target)
                local.rename(output)
    return output / "report.json"


def cancelled(signum, _):
    raise SystemExit(128+signum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--home",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--destination",type=Path)
    parser.add_argument("--adjacent-static",action="store_true")
    parser.add_argument("--range",nargs=3,type=int,required=True,metavar=("FIRST","LAST","STRIDE"))
    arguments = parser.parse_args()
    signal.signal(signal.SIGTERM,cancelled)
    try:
        print(run(arguments.home,arguments.source,arguments.output,*arguments.range,
                  destination=arguments.destination,adjacent=arguments.adjacent_static))
    except (OSError,ValueError,KeyError) as problem:
        parser.exit(1,f"OccTrack360 point labels: {problem}\n")
