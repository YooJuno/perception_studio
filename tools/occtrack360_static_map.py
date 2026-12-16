"""Register the static portion of a prepared OccTrack360 recording."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .occtrack360_sequence import ORIGIN, RECORD, VOXEL_M
else:
    from occtrack360_sequence import ORIGIN, RECORD, VOXEL_M


STATIC_CLASSES = (40, 44, 48, 49, 50, 51, 52, 60, 70, 71, 72, 80, 81)
RESOLUTION_M = .4
MIN_FRAMES = 2
# Neighbourhoods fit in signed 16-bit voxel coordinates relative to the first scan.
OFFSET = 32768
CELL_MASK = 0xffff
CLASS_MASK = 0xff


def frame_votes(packed, pose, anchor):
    voxels = packed[np.isin(packed["class_id"], STATIC_CLASSES)]
    xyz = (np.column_stack([voxels["x"],voxels["y"],voxels["z"]]).astype(float)+.5)*VOXEL_M+ORIGIN
    aligned = xyz @ pose[:3,:3].T + (pose[:3,3]-anchor)
    indices = np.floor(aligned/RESOLUTION_M)
    if not np.isfinite(indices).all() or ((indices < -OFFSET) | (indices >= OFFSET)).any():
        raise ValueError("Static voxel lies outside the supported map extent")
    x, y, z = (indices.astype(np.int64)+OFFSET).T
    cells = (x << 32) | (y << 16) | z
    return np.unique((cells << 8) | voxels["class_id"].astype(np.int64))


def combine_votes(votes):
    keys, counts = np.unique(np.concatenate(votes),return_counts=True)
    confirmed = counts >= MIN_FRAMES
    classes, cells, counts = keys[confirmed] & CLASS_MASK, keys[confirmed] >> 8, counts[confirmed]
    order = np.lexsort((classes,-counts,cells))
    _, first = np.unique(cells[order],return_index=True)
    winners = order[first]
    cells = cells[winners]
    indices = np.column_stack([cells >> 32,(cells >> 16) & CELL_MASK,cells & CELL_MASK])-OFFSET
    points = np.column_stack([(indices+.5)*RESOLUTION_M,classes[winners]]).astype(np.float32)
    return points, counts[winners]


def run(source, output):
    manifest = json.loads(source.read_bytes())
    snapshot = manifest["frames"]
    if manifest["type"] != "OccTrack360" or manifest["schema_version"] != 2 or not snapshot:
        raise ValueError("Prepare the OccTrack360 recording first")
    poses = np.array([frame["world_from_velodyne"] for frame in snapshot]).reshape(-1,4,4)
    votes = []
    for ordinal, (frame,pose) in enumerate(zip(snapshot,poses,strict=True),1):
        member = Path(frame["file"])
        if member.name != frame["file"] or member.suffix != ".voxels":
            raise ValueError("Invalid prepared OccTrack360 frame")
        path = source.parent / member
        if path.stat().st_size != frame["voxels"]*RECORD.itemsize:
            raise ValueError("Prepare the OccTrack360 recording again to restore the labels")
        votes.append(frame_votes(np.fromfile(path,dtype=RECORD),pose,poses[0,:3,3]))
        if ordinal % 8 == 0 or ordinal == len(snapshot):
            print(f"OccTrack360 static map {ordinal}/{len(snapshot)}",flush=True)
    points, support = combine_votes(votes)
    if not len(points):
        raise ValueError("No static cells were observed in two labelled frames")
    labels, counts = np.unique(points[:,3].astype(int),return_counts=True)
    report = dict(type="OccTrack360StaticMap",schema_version=1,source_recording=str(source.resolve()),
                  scene=manifest["scene"],revision=manifest["revision"],frames=len(snapshot),
                  resolution_m=RESOLUTION_M,minimum_label_frames=MIN_FRAMES,cells=len(points),
                  cells_by_class=dict(zip(labels.tolist(),counts.tolist(),strict=True)),
                  max_label_frames=int(support.max()),cloud="static-map.npy")
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".occtrack360-map-",dir=output.parent) as temporary:
        stage = Path(temporary)
        np.save(stage / report["cloud"],points,allow_pickle=False)
        (stage / "report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        stage.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    arguments = parser.parse_args()
    try:
        print(run(arguments.source,arguments.output))
    except (OSError,ValueError,KeyError) as problem:
        parser.exit(1,f"OccTrack360 static map: {problem}\n")
