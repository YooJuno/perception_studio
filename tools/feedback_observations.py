"""Pose-conditioned replay of measured returns and camera features, with visibility limits."""

import cv2
import numpy as np

if __package__:
    from .imitate import FEATURE_SHAPE
    from .planner_sensors import cloud, ego_from_scan, grid_features, rigid_transform
else:
    from imitate import FEATURE_SHAPE
    from planner_sensors import cloud, ego_from_scan, grid_features, rigid_transform


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def relative_pose(origin, pose):
    angle = pose[2] - origin[2]
    return np.r_[(pose[:2] - origin[:2]) @ rotation(origin[2]), np.arctan2(np.sin(angle), np.cos(angle))]


def move_points(points, offset):
    result = points.copy()
    result[:, :2] = (points[:, :2] - offset[:2]) @ rotation(offset[2])
    return result


# Depth support is local. Distant or unmeasured pixels receive rotation only.
WIDTH, HEIGHT = 144, 72
PIXELS = np.indices((HEIGHT, WIDTH))[::-1].reshape(2, -1).T
RAYS = np.column_stack((PIXELS + .5, np.ones(len(PIXELS))))


class View:
    def __init__(self, camera, points, scan_from_ego):
        pixels = cv2.imread(camera["image"], cv2.IMREAD_GRAYSCALE)
        if pixels is None or list(pixels.shape[::-1]) != camera["image_size"]:
            raise ValueError(f"Missing or mismatched camera {camera['camera_id']}")
        if camera.get("camera_id") in ("CAM_FRONT", "image_02"):
            height = min(180, round(360 * pixels.shape[0]/pixels.shape[1]))
            self.preview = cv2.resize(pixels, (360, height), interpolation=cv2.INTER_AREA)
        self.features = cv2.resize(pixels, FEATURE_SHAPE, interpolation=cv2.INTER_AREA).ravel() / 255.
        self.image = cv2.resize(pixels, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        self.intrinsics = np.diag([WIDTH / pixels.shape[1], HEIGHT / pixels.shape[0], 1.]) @ camera["K"]
        extrinsic = rigid_transform(camera["T_camera_source"])
        self.camera = extrinsic @ scan_from_ego
        self.inverse = np.linalg.inv(self.camera)
        xyz = points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
        depth = np.full((HEIGHT, WIDTH), np.inf)
        front = xyz[xyz[:, 2] > .25] @ self.intrinsics.T
        xy = front[:, :2] / front[:, 2:]
        keep = np.all((xy >= 0) & (xy < (WIDTH, HEIGHT)), axis=1)
        ix, iy = xy[keep].astype(int).T
        np.minimum.at(depth, (iy, ix), front[keep, 2])
        supported = np.isfinite(depth)
        if supported.any():
            distance, labels = cv2.distanceTransformWithLabels(
                (~supported).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            nearest = np.empty(labels.max() + 1)
            nearest[labels[supported]] = depth[supported]
            depth = np.where(distance <= 3., nearest[labels], 1.e6)
        else:
            depth.fill(1.e6)
        self.xyz = (RAYS @ np.linalg.inv(self.intrinsics).T) * depth.reshape(-1, 1)
        self.base = self.reduce(self.image)

    @staticmethod
    def reduce(image):
        return cv2.resize(image.astype(np.float32), FEATURE_SHAPE, interpolation=cv2.INTER_AREA).ravel() / 255.

    def observe(self, offset):
        if np.linalg.norm(offset) < 1.e-7:
            return self.features, 1., self.image
        change = np.eye(4)
        change[:2, :2] = rotation(-offset[2])
        change[:2, 3] = -change[:2, :2] @ offset[:2]
        transform = self.camera @ change @ self.inverse
        moved = (self.xyz @ transform[:3, :3].T + transform[:3, 3]) @ self.intrinsics.T
        xy = moved[:, :2] / np.maximum(.001, moved[:, 2:])
        valid = (moved[:, 2] > .25) & np.all((xy >= 0) & (xy < (WIDTH, HEIGHT)), axis=1)
        # Splat onto adjacent pixel centres so subpixel shifts do not create
        # artificial gaps. Keep the front surface when projections overlap.
        uv = xy[valid] - .5
        base = np.floor(uv).astype(int)
        frac = uv - base
        ix, iy = base.T
        fx, fy = frac.T
        x = np.concatenate((ix, ix+1, ix, ix+1))
        y = np.concatenate((iy, iy, iy+1, iy+1))
        weights = np.concatenate(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy))
        keep = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT) & (weights > .01)
        index = (y[keep] * WIDTH + x[keep])
        z = np.tile(moved[valid, 2], 4)[keep]
        nearest = np.full(self.image.size, np.inf)
        np.minimum.at(nearest, index, z)
        visible = z <= nearest[index] * 1.02
        weight = weights[keep][visible]
        values = np.tile(self.image.ravel()[valid], 4)[keep][visible]
        total = np.bincount(index[visible], weight, minlength=self.image.size)
        flux = np.bincount(index[visible], weight * values, minlength=self.image.size)
        rendered = np.divide(flux, total, out=np.full_like(flux, 128.), where=total > 0.)
        rendered = np.rint(rendered).astype(np.uint8).reshape(self.image.shape)
        features = np.clip(self.features + (self.reduce(rendered) - self.base), 0., 1.)
        return features, np.isfinite(nearest).mean(), rendered


class Observation:
    def __init__(self, frame):
        raw, self.points = cloud(frame)
        scan_from_ego = np.linalg.inv(ego_from_scan(frame))
        self.views = {c["camera_id"]: View(c, raw, scan_from_ego)
                      for c in sorted(frame["cameras"], key=lambda c: c["camera_id"])}
        self.lidar = grid_features(self.points)
        self.pixels = np.concatenate([view.features for view in self.views.values()])

    def observe(self, offset, images=None):
        points = move_points(self.points, offset)
        lidar = grid_features(points)
        features, coverage, front = [], [], None
        for name, view in self.views.items():
            image, fraction, projected = view.observe(offset)
            if images is not None:
                images.append(projected)
            features.append(image)
            coverage.append(fraction)
            if name in ("CAM_FRONT", "image_02"):
                front = projected
        return np.concatenate(features), lidar, float(np.mean(coverage)), front, points
