"""Retrieve one OccTrack360 sensor group and project its LiDAR into each camera."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import cv2
import numpy as np
import yaml

if __package__:
    from .kitti360_calibration import matrix_rows
    from .occtrack360_camera_projection import CAMERA_FIELDS, MAX_RANGE, project, project_fisheye, project_image_labels
    from .occtrack360_ego_path import preview_ego_path, recorded_ego_path
    from .nuscenes_download import install_lock
    from .occtrack360_sequence import CAMERA_STREAMS, DRIVES, GRID, ORIGIN, VOXEL_M, catalog_path, drive_cache
    from .parking_data import acquire
    from .processing_queue import digest as checksum_file
else:
    from kitti360_calibration import matrix_rows
    from occtrack360_camera_projection import CAMERA_FIELDS, MAX_RANGE, project, project_fisheye, project_image_labels
    from occtrack360_ego_path import preview_ego_path, recorded_ego_path
    from nuscenes_download import install_lock
    from occtrack360_sequence import CAMERA_STREAMS, DRIVES, GRID, ORIGIN, VOXEL_M, catalog_path, drive_cache
    from parking_data import acquire
    from processing_queue import digest as checksum_file

def render(image, pixels, depth):
    scale = min(1.,1280/image.shape[1])
    size = (round(image.shape[1]*scale),round(image.shape[0]*scale))
    raw = cv2.resize(image,size,interpolation=cv2.INTER_AREA)
    overlay = raw.copy()
    if len(depth):
        colors = cv2.applyColorMap(np.rint(255*depth/MAX_RANGE).astype(np.uint8),cv2.COLORMAP_TURBO)
        for position, color in zip(np.rint(pixels*scale).astype(int), colors[:,0], strict=True):
            pos = tuple(map(int,position))
            cv2.circle(overlay,pos,3,(22,21,20),-1,cv2.LINE_AA)
            cv2.circle(overlay,pos,2,tuple(map(int,color)),-1,cv2.LINE_AA)
        overlay = cv2.addWeighted(overlay,.78,raw,.22,0.)
    return raw, overlay


def label_volume(cache, frame, label_catalog):
    catalog = json.loads(label_catalog.read_bytes())
    source = next(row for row in catalog["frames"] if row["frame"] == frame)
    label_path = cache.parent / source["file"]
    if not label_path.is_file() or sha256(label_path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("Prepare the OccTrack360 recording again to load the matching labels")
    return label_path, source["sha256"]


def image_label_source(cache, frame, drive):
    label_catalog = catalog_path(drive)
    source, label_hash = label_volume(cache,frame,label_catalog)
    class_entry = next(row for row in json.loads(label_catalog.read_bytes())["metadata"] if row["file"] == "classes.yaml")
    class_file = cache.parent / "classes.yaml"
    if checksum_file(class_file) != class_entry["sha256"]:
        raise ValueError("Prepare the OccTrack360 recording again to restore the label classes")
    classes = yaml.safe_load(class_file.read_bytes())
    with np.load(source,allow_pickle=False) as data:
        arrays = ("semantics","instances","mask_camera",*CAMERA_FIELDS.values())
        volume = {key:data[key] for key in arrays}
    if any(value.shape != GRID for value in volume.values()):
        raise ValueError("The OccTrack360 label volume has changed")
    return volume, classes, label_hash


def labelled_instance(cache, frame, track, points, label_catalog):
    label_path, _ = label_volume(cache,frame,label_catalog)
    with np.load(label_path,allow_pickle=False) as data:
        instances = data["instances"]
        semantics = data["semantics"]
        valid = data["mask_camera"]
        if instances.shape != GRID or semantics.shape != GRID or valid.shape != GRID:
            raise ValueError("The OccTrack360 label volume has changed")
        mask = (instances == track) & (semantics > 0)
        # Raw returns use the recorded voxel label. The camera mask describes the separate label volume.
        indices = np.argwhere(mask & valid)
        on_track = np.empty((0,3),dtype=np.float32)
        if points is not None:
            scaled = (points.astype(np.float64)-ORIGIN)/VOXEL_M
            inside = ((scaled >= 0) & (scaled < GRID)).all(axis=1)
            cells = np.floor(scaled[inside]).astype(np.int32)
            on_track = points[inside][mask[tuple(cells.T)]]
    return (indices+.5)*VOXEL_M+ORIGIN,on_track


def render_label(image, coordinates, original_width):
    scale = image.shape[1]/original_width
    mask = np.zeros(image.shape[:2],dtype=np.uint8)
    for pixel in np.rint(coordinates*scale).astype(int):
        cv2.circle(mask,tuple(map(int,pixel)),3,255,-1)
    selected = mask > 0
    labeled = image.copy()
    labeled[selected] = (.45*image[selected]+.55*np.array([75,226,255])).astype(np.uint8)
    contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(labeled,contours,-1,(107,239,255),1,cv2.LINE_AA)
    return labeled


def normalized_bounds(pixels, width, height):
    if not len(pixels):
        return None
    extent = np.array([width,height])
    return np.r_[pixels.min(axis=0)/extent,(pixels.max(axis=0)+1)/extent].tolist()


def render_projected_labels(raw, labels, palette, original_width):
    rows,cols = np.nonzero(labels["valid"])
    scale = raw.shape[1]/original_width
    pixels = np.rint(np.column_stack([cols,rows])*scale).astype(int)
    classes = labels["semantic_id"][rows,cols]
    overlay = raw.copy()
    for (x,y), semantic in zip(pixels,classes,strict=True):
        cv2.circle(overlay,(int(x),int(y)),3,(23,23,26),-1,cv2.LINE_AA)
        color = palette.get(int(semantic),(140,180,210))
        cv2.circle(overlay,(int(x),int(y)),2,tuple(map(int,color)),-1,cv2.LINE_AA)
    return cv2.addWeighted(overlay,.80,raw,.20,0.)


def acquire_group(home, drive, frame):
    catalog = json.loads(catalog_path(drive,sensors=True).read_bytes())
    group = catalog["frames"].get(str(frame), {})
    if not any(name in group for name in CAMERA_STREAMS):
        raise ValueError(f"No camera image published for this scan in drive {drive:02}")
    cache = drive_cache(home,drive) / "sensors"
    cache.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{catalog['dataset']}/resolve/{catalog['revision']}/"
    artifacts = {file["file"]: (base+quote(file["member"],safe="/"),None,file["bytes"],file["sha256"])
                 for file in [*catalog["calibration"],*group.values()]}
    print(f"OccTrack360 sensor frame {frame:06d}",flush=True)
    with install_lock(cache / ".lock",wait=True), ThreadPoolExecutor(max_workers=4) as pool:
        downloaded = dict(zip(artifacts,pool.map(lambda name: acquire(cache,name,artifacts=artifacts),artifacts),strict=True))
    return catalog, group, cache, downloaded


def read_lidar(group, downloaded):
    if "lidar" not in group:
        return None
    raw = np.fromfile(downloaded[group["lidar"]["file"]],dtype="<f4").reshape(-1,4)
    return raw[np.isfinite(raw[:,:3]).all(axis=1),:3]


def run(home, output, frame, track=0, drive=6):
    catalog,group,cache,downloaded = acquire_group(home,drive,frame)
    calibration = matrix_rows(cache / "calib_cam_to_pose.txt", ("image_00", "image_02", "image_03"))
    points = read_lidar(group,downloaded)
    voxels, observed = labelled_instance(cache,frame,track,points,catalog_path(drive)) if track else (None,None)
    volume = classes = None
    try:
        volume,classes,_ = image_label_source(cache,frame,drive)
    except (OSError,ValueError,KeyError,StopIteration):
        # Camera and raw LiDAR remain available when the prepared labels are unavailable.
        pass
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".occtrack360-sensors-",dir=output.parent) as work:
        stage = Path(work)
        views = []
        for camera in CAMERA_STREAMS:
            if camera not in group:
                continue
            asset = group[camera]
            image = cv2.imdecode(np.frombuffer(downloaded[asset["file"]].read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode the {camera} camera image")
            height,width = image.shape[:2]
            pixels, depth = (project(points,camera,cache,calibration,(width,height)) if points is not None else
                             (np.empty((0,2),dtype=int),np.empty(0)))
            raw, overlay = render(image,pixels,depth)
            panels = {"image":raw,"overlay":overlay}
            labelled_pixels = None
            if volume is not None:
                labels, _, _ = project_image_labels(volume,points,camera,cache,calibration,(width,height))
                panels["projected-labels"] = render_projected_labels(raw,labels,classes["color_map"],width)
                labelled_pixels = int(labels["valid"].sum())
            projected_label = projected_observed = 0
            label_bounds = return_bounds = None
            if voxels is not None:
                track_uv, _ = project(voxels,camera,cache,calibration,(width,height))
                panels["track"] = render_label(raw,track_uv,width)
                projected_label = len(track_uv)
                label_bounds = normalized_bounds(track_uv,width,height)
                source_uv, _ = project(observed,camera,cache,calibration,(width,height))
                panels["track-returns"] = render_label(raw,source_uv,width)
                projected_observed = len(source_uv)
                return_bounds = normalized_bounds(source_uv,width,height)
            for name, preview in panels.items():
                ok, encoded = cv2.imencode(".jpg",preview,[cv2.IMWRITE_JPEG_QUALITY,93])
                if not ok:
                    raise OSError("Cannot save the OccTrack360 camera preview")
                (stage / f"{camera}-{name}.jpg").write_bytes(encoded.tobytes())
            views.append(dict(name=camera, projected=len(pixels), selected_label_pixels=projected_label,
                              selected_return_pixels=projected_observed,selected_label_bounds=label_bounds,
                              selected_return_bounds=return_bounds,projected_label_pixels=labelled_pixels,
                              image_sha256=asset["sha256"]))
        capture = catalog["capture_indices"][str(frame)]
        try:
            ego_path = preview_ego_path(recorded_ego_path(cache.parent,drive,capture))
        except (OSError,ValueError,KeyError) as problem:
            ego_path = dict(unavailable_reason=str(problem))
        result = dict(type="OccTrack360Sensors",schema_version=2,drive=drive,source_frame=frame,
                      capture_frame=capture,scene=catalog["scene"],ego_path=ego_path,
                      revision=catalog["revision"],views=views,lidar_points=len(points) if points is not None else 0,
                      lidar_sha256=group.get("lidar",{}).get("sha256"), range_m=MAX_RANGE, track_id=track)
        (stage / "report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        stage.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    parser.add_argument("--frame",type=int,required=True)
    parser.add_argument("--track",type=int,default=0)
    parser.add_argument("--drive",type=int,choices=DRIVES,default=6)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    try:
        if not 0 <= args.track <= 0xffffffff:
            raise ValueError("Invalid OccTrack360 instance ID")
        print(run(args.home,args.output,args.frame,args.track,args.drive))
    except (OSError,ValueError,KeyError,StopIteration) as error:
        parser.exit(1,f"OccTrack360 sensor view: {error}\n")
