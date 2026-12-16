"""Project LiDAR cuboids onto a calibrated image."""

import numpy as np

if __package__:
    from .perception_data import box_corners
else:
    from perception_data import box_corners


def project_image_box(corners, camera):
    transform = np.asarray(camera["T_camera_source"])
    xyz = corners @ transform[:3, :3].T + transform[:3, 3]
    if not np.isfinite(xyz).all() or np.min(xyz[:, 2]) <= .1:
        return None
    uv = xyz @ np.asarray(camera["K"]).T
    pixels = (uv[:, :2] / uv[:, 2:]).clip(0, camera["image_size"])
    lo, hi = pixels.min(0), pixels.max(0)
    return None if (hi - lo < 2).any() else np.r_[lo, hi]


def image_box(box, camera):
    return project_image_box(box_corners(box), camera)
