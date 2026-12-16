"""Export sparse camera labels projected from the published occupancy volumes."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np
import yaml

if __package__:
    from .camera_projection_cells import nearest_image_cells
    from .kitti360_calibration import matrix_rows
    from .occtrack360_sensors import CELL_PIXELS, MAX_RANGE, acquire_group, label_volume, project_samples, read_lidar
    from .occtrack360_sequence import CAMERA_STREAMS, DRIVES, GRID, ORIGIN, TRACKED_CLASSES, VOXEL_M, catalog_path
    from .processing_queue import digest as checksum_file
else:
    from camera_projection_cells import nearest_image_cells
    from kitti360_calibration import matrix_rows
    from occtrack360_sensors import CELL_PIXELS, MAX_RANGE, acquire_group, label_volume, project_samples, read_lidar
    from occtrack360_sequence import CAMERA_STREAMS, DRIVES, GRID, ORIGIN, TRACKED_CLASSES, VOXEL_M, catalog_path
    from processing_queue import digest as checksum_file


CAMERA_FIELDS = dict(front="Perspective_infov",left="Left_infov",right="Right_infov")
OCCLUSION_TOLERANCE_M = .6


def image_cells(uv, width):
    stride = (width+CELL_PIXELS-1)//CELL_PIXELS
    return (uv[:,1]//CELL_PIXELS)*stride+uv[:,0]//CELL_PIXELS


def raster_labels(uv, depth, semantics, instances, size, raw_uv, raw_depth):
    width,height = size
    selected = nearest_image_cells(uv,depth,width,CELL_PIXELS)
    farther = np.zeros(selected.size,dtype=bool)
    if len(raw_depth):
        stride = (width+CELL_PIXELS-1)//CELL_PIXELS
        closest = np.full(stride*((height+CELL_PIXELS-1)//CELL_PIXELS),np.inf)
        np.minimum.at(closest,image_cells(raw_uv,width),raw_depth)
        farther = depth[selected] > closest[image_cells(uv[selected],width)] + OCCLUSION_TOLERANCE_M
    chosen = selected[~farther]
    u,v = uv[chosen].T
    sem = np.zeros((height,width),dtype=np.uint16)
    inst = np.zeros((height,width),dtype=np.uint32)
    valid = np.zeros((height,width),dtype=bool)
    distance = np.zeros((height,width),dtype=np.float32)
    sem[v,u], inst[v,u], valid[v,u], distance[v,u] = semantics[chosen], instances[chosen], True, depth[chosen]
    return dict(semantic_id=sem,instance_id=inst,valid=valid,camera_range_m=distance), int(farther.sum())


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
    semantics,instances = volume["semantics"],volume["instances"]
    mask = volume["mask_camera"] & volume[CAMERA_FIELDS[camera]] & (semantics > 0)
    cells = np.argwhere(mask)
    centers = (cells+.5)*VOXEL_M+ORIGIN
    uv, depth, chosen = project_samples(centers,camera,cache,calibration,size)
    indices = tuple(cells[chosen].T)
    if lidar is not None:
        raw_uv,raw_depth,_ = project_samples(lidar,camera,cache,calibration,size)
    else:
        raw_uv,raw_depth = np.empty((0,2),dtype=np.int32),np.empty(0)
    projected,dropped = raster_labels(uv,depth,semantics[indices],instances[indices],size,raw_uv,raw_depth)
    image_name = f"{camera}.png"
    annotation = f"{camera}-labels.npz"
    copyfile(raw_image,stage/image_name)
    np.savez_compressed(stage/annotation,**projected)
    return dict(camera=camera,image=image_name,labels=annotation,image_sha256=asset["sha256"],
                labels_sha256=checksum_file(stage/annotation),size=list(size),labelled_pixels=int(projected["valid"].sum()),
                occluded_pixels=dropped,lidar_projected_returns=len(raw_depth),instances=bounds_for_instances(projected))


def run(home, output, destination, drive, frame):
    catalog,group,cache,paths = acquire_group(home,drive,frame)
    label_catalog = catalog_path(drive)
    source, label_hash = label_volume(cache,frame,label_catalog)
    class_entry = next(row for row in json.loads(label_catalog.read_bytes())["metadata"] if row["file"] == "classes.yaml")
    class_file = cache.parent / "classes.yaml"
    if checksum_file(class_file) != class_entry["sha256"]:
        raise ValueError("Prepare the OccTrack360 recording again to restore the label classes")
    classes = yaml.safe_load(class_file.read_bytes())["labels"]
    with np.load(source,allow_pickle=False) as data:
        arrays = ("semantics","instances","mask_camera",*CAMERA_FIELDS.values())
        volume = {key:data[key] for key in arrays}
    if any(value.shape != GRID for value in volume.values()):
        raise ValueError("The OccTrack360 label volume has changed")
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
                      classes=classes,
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
