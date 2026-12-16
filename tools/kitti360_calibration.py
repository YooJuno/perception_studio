"""Read KITTI-360's published camera and Velodyne transforms."""

import numpy as np


def matrix_rows(path, keys):
    with path.open(encoding="utf-8") as source:
        rows = [line.strip().split(":",1) for line in source if ":" in line]
    return {key: np.fromstring(values,sep=" ") for key, values in rows if key in keys}


def transform(values):
    matrix = np.eye(4)
    matrix[:3] = np.asarray(values).reshape(3,4)
    rotation = matrix[:3,:3]
    if (not np.isfinite(matrix).all() or not np.allclose(rotation @ rotation.T,np.eye(3),atol=1e-5) or
            not np.isclose(np.linalg.det(rotation),1.,atol=1e-5)):
        raise ValueError("Invalid KITTI-360 rigid calibration")
    return matrix


def rectified_camera_from_velodyne(folder):
    lidar_from_camera = transform(np.loadtxt(folder / "calib_cam_to_velo.txt"))
    rectification = matrix_rows(folder / "perspective.txt", ("R_rect_00",))
    rectified_from_raw = np.eye(4)
    rectified_from_raw[:3,:3] = rectification["R_rect_00"].reshape(3,3)
    return rectified_from_raw @ np.linalg.inv(lidar_from_camera)
