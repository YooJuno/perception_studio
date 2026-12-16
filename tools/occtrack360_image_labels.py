"""Export original sensors, projected occupancy labels, and recorded ego motion."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

if __package__:
    from .occtrack360_camera_projection import CELL_PIXELS, MAX_RANGE, OCCLUSION_TOLERANCE_M, project_image_labels
    from .kitti360_calibration import matrix_rows
    from .occtrack360_ego_path import MAX_POSE_INTERVAL_NS, recorded_ego_path
    from .occtrack360_sensors import acquire_group, image_label_source, read_lidar
    from .occtrack360_sequence import CAMERA_STREAMS, DRIVES, TRACKED_CLASSES
    from .processing_queue import digest as checksum_file
else:
    from occtrack360_camera_projection import CELL_PIXELS, MAX_RANGE, OCCLUSION_TOLERANCE_M, project_image_labels
    from kitti360_calibration import matrix_rows
    from occtrack360_ego_path import MAX_POSE_INTERVAL_NS, recorded_ego_path
    from occtrack360_sensors import acquire_group, image_label_source, read_lidar
    from occtrack360_sequence import CAMERA_STREAMS, DRIVES, TRACKED_CLASSES
    from processing_queue import digest as checksum_file


def bounds_for_instances(mask):
    y,x = np.where(mask["valid"])
    semantics,instances = mask["semantic_id"][y,x],mask["instance_id"][y,x]
    actors = (instances > 0) & np.isin(semantics,sorted(TRACKED_CLASSES))
    instances,semantics,x,y = instances[actors],semantics[actors],x[actors],y[actors]
    boxes = []
    for track in np.unique(instances):
        chosen = instances == track
        classes,counts = np.unique(semantics[chosen],return_counts=True)
        boxes.append(dict(instance_id=int(track),semantic_id=int(classes[np.argmax(counts)]),
                          xyxy_pixels=[int(x[chosen].min()),int(y[chosen].min()),int(x[chosen].max())+1,int(y[chosen].max())+1],
                          labelled_pixels=int(chosen.sum())))
    return boxes


def write_view(stage, camera, group, paths, cache, calibration, volume, lidar):
    asset = group[camera]
    raw_image = paths[asset["file"]]
    image = cv2.imdecode(np.frombuffer(raw_image.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode the original {camera} image")
    size = image.shape[1],image.shape[0]
    projected,dropped,raw_count = project_image_labels(volume,lidar,camera,cache,calibration,size)
    image_name = f"{camera}.png"
    annotation = f"{camera}-labels.npz"
    copyfile(raw_image,stage/image_name)
    np.savez_compressed(stage/annotation,**projected)
    return dict(camera=camera,image=image_name,labels=annotation,image_sha256=asset["sha256"],
                labels_sha256=checksum_file(stage/annotation),size=list(size),labelled_pixels=int(projected["valid"].sum()),
                occluded_pixels=dropped,lidar_projected_returns=raw_count,instances=bounds_for_instances(projected))


def save_ego_motion(stage, cache, drive, capture):
    try:
        motion = recorded_ego_path(cache,drive,capture)
    except (OSError, ValueError, KeyError) as problem:
        return dict(unavailable_reason=str(problem))
    name = "ego-motion.npz"
    np.savez_compressed(stage/name,**motion)
    offsets,valid = motion["sample_offset_s"],motion["valid"]
    return dict(file=name,sha256=checksum_file(stage/name),
                source="KITTI-360 cam0_to_world poses, Velodyne timestamps and camera-to-LiDAR calibration",
                axes="Anchor Velodyne coordinates, X forward, Y left, Z up",
                transform="anchor_from_velodyne maps the sensor at sample_offset_s into the anchor sensor frame",
                anchor_timestamp_ns=int(motion["anchor_timestamp_ns"]),sample_offsets_s=offsets.tolist(),
                valid_past_samples=int((valid & (offsets < 0)).sum()),
                valid_future_samples=int((valid & (offsets > 0)).sum()),
                max_bracket_interval_ms=MAX_POSE_INTERVAL_NS/1e6)


def write_sample(stage, home, drive, frame):
    catalog,group,cache,paths = acquire_group(home,drive,frame)
    volume,class_info,label_hash = image_label_source(cache,frame,drive)
    calibration = matrix_rows(cache / "calib_cam_to_pose.txt",("image_00","image_02","image_03"))
    lidar = read_lidar(group,paths)
    refs = stage / "calibration"
    refs.mkdir()
    for asset in catalog["calibration"]:
        copyfile(paths[asset["file"]],refs/asset["file"])
    views = [write_view(stage,camera,group,paths,cache,calibration,volume,lidar)
             for camera in CAMERA_STREAMS if camera in group]
    capture = catalog["capture_indices"][str(frame)]
    lidar_asset = group.get("lidar")
    lidar_name = None
    if lidar_asset:
        lidar_name = "lidar.bin"
        copyfile(paths[lidar_asset["file"]],stage/lidar_name)
    report = dict(type="OccTrack360ImageLabels",schema_version=1,dataset=catalog["dataset"],
                  revision=catalog["revision"],scene=catalog["scene"],drive=drive,recorded_frame=frame,
                  capture_frame=capture,voxel_label_sha256=label_hash,lidar_file=lidar_name,
                  lidar_sha256=group.get("lidar",{}).get("sha256"),calibration=catalog["calibration"],
                  ego_motion=save_ego_motion(stage,cache.parent,drive,capture),
                  classes=class_info["labels"],
                  label_method="Published camera-visible voxel centers projected using the KITTI-360 calibration",
                  projected_cell_px=CELL_PIXELS,occlusion_tolerance_m=OCCLUSION_TOLERANCE_M,max_range_m=MAX_RANGE,
                  bounding_boxes="Bounds of projected samples, xyxy with exclusive maximum",
                  labelled_pixels=sum(view["labelled_pixels"] for view in views),views=views)
    (stage / "report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report


def run(home, output, destination, drive, frame):
    if not destination.is_dir():
        raise ValueError("Choose an existing training sample folder")
    output.parent.mkdir(parents=True,exist_ok=True)
    target = destination / f"OccTrack360-sample-{drive:02}-{frame:06}-{uuid4().hex[:8]}"
    with (
        TemporaryDirectory(prefix=".occtrack360-images-",dir=destination) as temporary,
        TemporaryDirectory(prefix=".occtrack360-report-",dir=output.parent) as temporary_report,
    ):
        stage = Path(temporary)
        report = write_sample(stage,home,drive,frame)
        local = Path(temporary_report)
        (local / "report.json").write_text(json.dumps(report | {"export_path":str(target)},indent=2,allow_nan=False)+"\n",
                                          encoding="utf-8")
        if target.exists() or output.exists():
            raise ValueError("The export or report folder already exists")
        stage.rename(target)
        local.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--destination",type=Path,required=True)
    parser.add_argument("--frame",type=int,required=True)
    parser.add_argument("--drive",type=int,choices=DRIVES,required=True)
    args = parser.parse_args()
    try:
        print(run(args.home,args.output,args.destination,args.drive,args.frame))
    except (OSError,ValueError,KeyError,StopIteration) as problem:
        parser.exit(1,f"OccTrack360 training sample: {problem}\n")
