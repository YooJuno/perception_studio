"""Project KITTI-360 sensor points and occupancy labels into the original cameras."""

import numpy as np
import yaml

if __package__:
    from .camera_projection_cells import nearest_image_cells
    from .kitti360_calibration import matrix_rows, rectified_camera_from_velodyne, transform
    from .occtrack360_sequence import ORIGIN, VOXEL_M
else:
    from camera_projection_cells import nearest_image_cells
    from kitti360_calibration import matrix_rows, rectified_camera_from_velodyne, transform
    from occtrack360_sequence import ORIGIN, VOXEL_M


MAX_RANGE = 45.
CELL_PIXELS = 4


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


def project_samples(points, camera, folder, calibration, size):
    if camera == "front":
        projection = matrix_rows(folder / "perspective.txt", ("S_rect_00", "P_rect_00"))
        expected = tuple(projection["S_rect_00"].astype(int))
        camera_from_lidar = rectified_camera_from_velodyne(folder)
        xyz = points @ camera_from_lidar[:3,:3].T + camera_from_lidar[:3,3]
        pixels = np.c_[xyz,np.ones(len(xyz))] @ projection["P_rect_00"].reshape(3,4).T
        valid = pixels[:,2] > .1
        uv = pixels[:,:2]/np.where(valid,pixels[:,2],1.)[:,None]
        depth = np.linalg.norm(xyz,axis=1)
    else:
        lidar_from_camera0 = transform(np.loadtxt(folder / "calib_cam_to_velo.txt"))
        pose_from_lidar = transform(calibration["image_00"]) @ np.linalg.inv(lidar_from_camera0)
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
    return uv[within].astype(np.int32), depth[within], np.flatnonzero(within)


def project(points, camera, folder, calibration, size):
    uv, depth, _ = project_samples(points,camera,folder,calibration,size)
    selected = nearest_image_cells(uv,depth,size[0],CELL_PIXELS)
    return uv[selected], depth[selected]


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


def project_image_labels(volume, lidar, camera, cache, calibration, size):
    semantics,instances = volume["semantics"],volume["instances"]
    mask = volume["mask_camera"] & volume[CAMERA_FIELDS[camera]] & (semantics > 0)
    cells = np.argwhere(mask)
    centers = (cells+.5)*VOXEL_M+ORIGIN
    uv,depth,chosen = project_samples(centers,camera,cache,calibration,size)
    indices = tuple(cells[chosen].T)
    if lidar is not None:
        raw_uv,raw_depth,_ = project_samples(lidar,camera,cache,calibration,size)
    else:
        raw_uv,raw_depth = np.empty((0,2),dtype=np.int32),np.empty(0)
    labels,dropped = raster_labels(uv,depth,semantics[indices],instances[indices],size,raw_uv,raw_depth)
    return labels,dropped,len(raw_depth)
