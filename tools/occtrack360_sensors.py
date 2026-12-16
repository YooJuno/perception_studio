"""Retrieve one OccTrack360 sensor group and project its LiDAR into each camera."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import cv2
import numpy as np
import yaml

if __package__:
    from .camera_projection_cells import nearest_image_cells
    from .nuscenes_download import install_lock
    from .parking_data import acquire
else:
    from camera_projection_cells import nearest_image_cells
    from nuscenes_download import install_lock
    from parking_data import acquire

CATALOG = Path(__file__).resolve().parents[1] / "config/occtrack360-drive6-sensors.json"
CAMERAS = ("front", "left", "right")
MAX_RANGE = 45.
CELL_PIXELS = 4


def matrix_rows(path, keys):
    with path.open(encoding="utf-8") as source:
        rows = [line.strip().split(":", 1) for line in source if ":" in line]
    return {key: np.fromstring(values, sep=" ") for key, values in rows if key in keys}


def transform(values):
    matrix = np.eye(4)
    matrix[:3] = np.asarray(values).reshape(3, 4)
    rotation = matrix[:3, :3]
    if (not np.isfinite(matrix).all() or not np.allclose(rotation @ rotation.T,np.eye(3),atol=1e-5) or
            not np.isclose(np.linalg.det(rotation),1.,atol=1e-5)):
        raise ValueError("Invalid KITTI-360 rigid calibration")
    return matrix


def project_fisheye(xyz, intrinsics):
    xi = intrinsics["mirror_parameters"]["xi"]
    distortion = intrinsics["distortion_parameters"]
    projection = intrinsics["projection_parameters"]
    distance = np.linalg.norm(xyz, axis=1)
    x, y, z = xyz.T
    # Keep the front branch of the Mei model when its mirror parameter exceeds one.
    valid = (distance > .1) & (z > -min(xi,1/xi)*distance)
    denominator = np.where(valid, z+xi*distance, 1.)
    x, y = x/denominator, y/denominator
    radius = x*x+y*y
    radial = 1.+distortion["k1"]*radius+distortion["k2"]*radius*radius
    tangential_x = 2.*distortion["p1"]*x*y+distortion["p2"]*(radius+2.*x*x)
    tangential_y = distortion["p1"]*(radius+2.*y*y)+2.*distortion["p2"]*x*y
    u = (x*radial+tangential_x)*projection["gamma1"]+projection["u0"]
    v = (y*radial+tangential_y)*projection["gamma2"]+projection["v0"]
    return np.c_[u,v], distance, valid


def project(points, camera, folder, calibration, size):
    lidar_from_camera0 = transform(np.loadtxt(folder / "calib_cam_to_velo.txt"))
    pose_from_lidar = transform(calibration["image_00"]) @ np.linalg.inv(lidar_from_camera0)
    if camera == "front":
        projection = matrix_rows(folder / "perspective.txt", ("S_rect_00", "P_rect_00", "R_rect_00"))
        expected = tuple(projection["S_rect_00"].astype(int))
        camera_from_lidar = np.linalg.inv(lidar_from_camera0)
        xyz = (points @ camera_from_lidar[:3,:3].T + camera_from_lidar[:3,3]) @ projection["R_rect_00"].reshape(3,3).T
        pixels = np.c_[xyz,np.ones(len(xyz))] @ projection["P_rect_00"].reshape(3,4).T
        valid = pixels[:,2] > .1
        uv = pixels[:,:2]/np.where(valid,pixels[:,2],1.)[:,None]
        depth = np.linalg.norm(xyz,axis=1)
    else:
        camera_id = "image_02" if camera == "left" else "image_03"
        # OpenCV writes a nonstandard YAML header before ordinary mapping keys.
        text = (folder / f"{camera_id}.yaml").read_text(encoding="utf-8")
        intrinsic = yaml.safe_load(text.split("\n",1)[1] if text.startswith("%YAML:") else text)
        expected = intrinsic["image_width"], intrinsic["image_height"]
        camera_from_lidar = np.linalg.solve(transform(calibration[camera_id]), pose_from_lidar)
        xyz = points @ camera_from_lidar[:3,:3].T + camera_from_lidar[:3,3]
        uv, depth, valid = project_fisheye(xyz, intrinsic)
    if expected != size:
        raise ValueError(f"The {camera} image size does not match its published calibration")
    extent = np.asarray(size)
    within = valid & (depth <= MAX_RANGE) & ((uv >= 0) & (uv < extent)).all(axis=1)
    uv, depth = uv[within].astype(np.int32), depth[within]
    selected = nearest_image_cells(uv,depth,size[0],CELL_PIXELS)
    return uv[selected], depth[selected]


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


def run(home, output, frame):
    catalog = json.loads(CATALOG.read_bytes())
    group = catalog["frames"].get(str(frame), {})
    if not any(name in group for name in CAMERAS):
        raise ValueError("No camera image published for this scan in drive 06")
    cache = home / "datasets/occtrack360/drive-0006/sensors"
    cache.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{catalog['dataset']}/resolve/{catalog['revision']}/"
    artifacts = {file["file"]: (base+quote(file["member"],safe="/"),None,file["bytes"],file["sha256"])
                 for file in [*catalog["calibration"],*group.values()]}
    print(f"OccTrack360 sensor frame {frame:06d}",flush=True)
    with install_lock(cache / ".lock"):
        downloaded = {name: acquire(cache,name,artifacts=artifacts) for name in artifacts}
    calibration = matrix_rows(cache / "calib_cam_to_pose.txt", ("image_00", "image_02", "image_03"))
    points = None
    if "lidar" in group:
        raw = np.fromfile(downloaded[group["lidar"]["file"]],dtype="<f4").reshape(-1,4)
        points = raw[np.isfinite(raw[:,:3]).all(axis=1),:3]
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".occtrack360-sensors-",dir=output.parent) as work:
        stage = Path(work)
        views = []
        for camera in CAMERAS:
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
            for name, preview in [("image",raw),("overlay",overlay)]:
                ok, encoded = cv2.imencode(".jpg",preview,[cv2.IMWRITE_JPEG_QUALITY,93])
                if not ok:
                    raise OSError("Cannot save the OccTrack360 camera preview")
                (stage / f"{camera}-{name}.jpg").write_bytes(encoded.tobytes())
            views.append(dict(name=camera, projected=len(pixels), image_sha256=asset["sha256"]))
        result = dict(type="OccTrack360Sensors",schema_version=2,source_frame=frame,
                      capture_frame=catalog["capture_indices"][str(frame)],scene=catalog["scene"],
                      revision=catalog["revision"],views=views,lidar_points=len(points) if points is not None else 0,
                      lidar_sha256=group.get("lidar",{}).get("sha256"), range_m=MAX_RANGE)
        (stage / "report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        stage.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    parser.add_argument("--frame",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    try:
        print(run(args.home,args.output,args.frame))
    except (OSError,ValueError,KeyError) as error:
        parser.exit(1,f"OccTrack360 sensor view: {error}\n")
