"""Export sparse camera labels projected from the published occupancy volumes."""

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
    from .occtrack360_sensors import acquire_group, image_label_source, read_lidar
    from .occtrack360_sequence import CAMERA_STREAMS, DRIVES, TRACKED_CLASSES
    from .processing_queue import digest as checksum_file
else:
    from occtrack360_camera_projection import CELL_PIXELS, MAX_RANGE, OCCLUSION_TOLERANCE_M, project_image_labels
    from kitti360_calibration import matrix_rows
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


def run(home, output, destination, drive, frame):
    catalog,group,cache,paths = acquire_group(home,drive,frame)
    volume,class_info,label_hash = image_label_source(cache,frame,drive)
    if not destination.is_dir():
        raise ValueError("Choose an existing image-label export folder")
    calibration = matrix_rows(cache / "calib_cam_to_pose.txt",("image_00","image_02","image_03"))
    lidar = read_lidar(group,paths)
    output.parent.mkdir(parents=True,exist_ok=True)
    target = destination / f"OccTrack360-images-{drive:02}-{frame:06}-{uuid4().hex[:8]}"
    with (
        TemporaryDirectory(prefix=".occtrack360-images-",dir=destination) as temporary,
        TemporaryDirectory(prefix=".occtrack360-report-",dir=output.parent) as temporary_report,
    ):
        stage = Path(temporary)
        refs = stage / "calibration"
        refs.mkdir()
        for asset in catalog["calibration"]:
            copyfile(paths[asset["file"]],refs/asset["file"])
        views = [write_view(stage,camera,group,paths,cache,calibration,volume,lidar)
                 for camera in CAMERA_STREAMS if camera in group]
        report = dict(type="OccTrack360ImageLabels",schema_version=1,dataset=catalog["dataset"],
                      revision=catalog["revision"],scene=catalog["scene"],drive=drive,recorded_frame=frame,
                      capture_frame=catalog["capture_indices"][str(frame)],voxel_label_sha256=label_hash,
                      lidar_sha256=group.get("lidar",{}).get("sha256"),calibration=catalog["calibration"],
                      classes=class_info["labels"],
                      label_method="Published camera-visible voxel centers projected using the KITTI-360 calibration",
                      projected_cell_px=CELL_PIXELS,occlusion_tolerance_m=OCCLUSION_TOLERANCE_M,max_range_m=MAX_RANGE,
                      bounding_boxes="Bounds of projected samples, xyxy with exclusive maximum",
                      labelled_pixels=sum(view["labelled_pixels"] for view in views),views=views)
        (stage / "report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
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
        parser.exit(1,f"OccTrack360 image labels: {problem}\n")
