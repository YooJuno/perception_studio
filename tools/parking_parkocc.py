"""ParkOcc ground-plane adapter using the dataset's Scaramuzza camera models."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import yaml

if __package__:
    from .nuscenes_download import install_lock
    from .parking_data import acquire
    from .parking_parkocc_grid import elevation_columns
    from .parking_parkocc_support import GroundSupport, image_foreground_ranges
    from .surround_near_field import ground_plane
else:
    from nuscenes_download import install_lock
    from parking_data import acquire
    from parking_parkocc_grid import elevation_columns
    from parking_parkocc_support import GroundSupport, image_foreground_ranges
    from surround_near_field import ground_plane

from studio_surround import GroundCamera, SurroundSource, local_file

CAMERAS = ("front", "back", "left", "right")
ROOT = Path(__file__).resolve().parents[1]
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/sheepsky/parkocc/"
REPOSITORY = "https://github.com/yty-sky/ParkOcc"
OCAM_FROM_CAMERA = np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], dtype=np.float64)
CANVAS = (500, 500)
METERS_PER_PIXEL = .04


def acquire_members(folder, catalog):
    artifacts = {
        row["file"]: (KAGGLE + quote(row["member"], safe="") + f"?datasetVersionNumber={catalog['version']}",
                      None, row["bytes"], row["sha256"]) for row in catalog["files"]
    }
    print(f"ParkOcc files 0/{len(artifacts)}", flush=True)
    with ThreadPoolExecutor(max_workers=5) as workers:
        downloads = workers.map(lambda name: acquire(folder, name, artifacts=artifacts), artifacts)
        for done, _ in enumerate(downloads, 1):
            if done % 5 == 0 or done == len(artifacts):
                print(f"ParkOcc files {done}/{len(artifacts)}", flush=True)


def sample_manifest(home):
    """Download the calibrated, sampled clip by immutable member and checksum."""
    catalog = json.loads((ROOT / "config" / "parkocc-scene25.json").read_bytes())
    folder = home / "avm-alignment" / "examples" / "parkocc-25"
    folder.mkdir(parents=True, exist_ok=True)
    with install_lock(folder / ".lock"):
        acquire_members(folder, catalog)
        poses = yaml.load((folder / "poses.yaml").read_text(), Loader=yaml.BaseLoader)
        frames = []
        for index in catalog["frame_indices"]:
            entry = poses[str(index)]
            frames.append(dict(index=index, lidar=f"lidar-{index:04d}.bin",
                               time_ns=int(Decimal(entry["headstamp"]) * 1_000_000_000),
                               images={cam: f"{cam}-{index:04d}.jpg" for cam in CAMERAS}))
        manifest = dict(schema_version=1, kind="parkocc_avm", name="ParkOcc · Scene 25",
                        cameras={cam: dict(model=f"{cam}-model.txt", extrinsic=f"{cam}-extrinsic.csv") for cam in CAMERAS},
                        frames=frames, provenance=dict(dataset="ParkOcc", version=catalog["version"],
                            scene=catalog["scene"], repository=REPOSITORY, time_source="Published frame headstamp"))
        path = folder / "surround.json"
        text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            pending = path.with_suffix(".pending")
            pending.write_text(text, encoding="utf-8")
            pending.replace(path)
    return path


def read_camera(model_path, extrinsic_path):
    values = [line.split() for line in model_path.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if len(values) != 5 or int(values[1][0]) != len(values[1]) - 1:
        raise ValueError(f"Invalid OCam calibration {model_path.name}")
    height, width = map(int, values[4])
    affine = list(map(float, values[3]))
    center = list(map(float, values[2]))
    inverse = list(map(float, values[1][1:]))
    matrix = np.loadtxt(extrinsic_path, delimiter=",")
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6) or
            not np.allclose(matrix[:3, :3] @ matrix[:3, :3].T, np.eye(3), atol=1e-4) or
            not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-4) or
            not 1 < len(inverse) <= 32 or not np.isfinite([*affine, *center, *inverse]).all() or
            len(affine) != 3 or len(center) != 2 or min(width, height) < 2):
        raise ValueError(f"Invalid ParkOcc camera geometry for {model_path.name}")
    return dict(size=[width, height], row_col=center, affine=affine,
                inverse_polynomial=inverse, camera_from_lidar=matrix.tolist())


def project(points, camera):
    """Return image columns, rows and coverage using the author's OCam axes."""
    transform = ocam_transform(camera)
    local = points @ transform[:, :3].T + transform[:, 3]
    radial = np.hypot(local[:, 0], local[:, 1])
    direction = np.divide(local[:, :2], radial[:, None], out=np.zeros_like(local[:, :2]),
                          where=radial[:, None] > 1e-8)
    theta = np.arctan2(local[:, 2], radial)
    rho = np.polynomial.polynomial.polyval(theta, camera["inverse_polynomial"])
    x, y = (direction * rho[:, None]).T
    c, d, e = camera["affine"]
    row = x * c + y * d + camera["row_col"][0]
    col = x * e + y + camera["row_col"][1]
    width, height = camera["size"]
    valid = (local[:, 2] < 0) & (col >= 1) & (row >= 1) & (col < width-1) & (row < height-1)
    return col, row, valid


def ocam_transform(camera):
    # Equivalent to the axis rotations in ParkOcc's camera encoder.
    return OCAM_FROM_CAMERA @ np.asarray(camera["camera_from_lidar"])[:3]


def lidar_returns(path):
    raw = np.fromfile(path, dtype="<f4")
    if raw.size % 4 or not raw.size:
        raise ValueError("Invalid ParkOcc LiDAR point data")
    return raw.reshape(-1, 4)


def lidar_points(path):
    xyz = lidar_returns(path)[:, :3]
    return xyz[np.isfinite(xyz).all(axis=1)]


def floor_from_lidar(xyz):
    x, y, z = xyz.T
    near = (abs(x) < 10) & (abs(y) < 10) & ((abs(x) > 1.1) | (y < -2.7) | (y > 2.3))
    candidate = near & (z > -2.65) & (z < -.85)
    counts, edges = np.histogram(z[candidate], bins=np.linspace(-2.65, -.85, 41))
    peak = int(counts.argmax())
    if counts[peak] < 48:
        raise ValueError("Too few nearby LiDAR returns for a ground estimate")
    level = np.median(z[candidate & (z >= edges[peak]) & (z <= edges[peak+1])])
    points = xyz.astype(np.float64)
    points[:, 2] -= level
    fit = ground_plane(points, candidate & (abs(points[:, 2]) < .30))
    if fit is None:
        return np.array([0., 0., level]), "LiDAR height"
    fit[2] += level
    return fit, "LiDAR plane"


class ProjectedCamera(GroundCamera):
    """Expose the same image and mask interface as the Vision ground warp."""

    def __init__(self, name, camera, points, outside_vehicle):
        self.name = name
        self.x = self.y = 0
        self.w, self.h = CANVAS
        self.size = tuple(camera["size"])
        col, row, valid = project(points, camera)
        valid &= outside_vehicle
        shape = (self.h, self.w)
        self.valid = valid.reshape(shape).astype(np.uint8)
        self.map_x = np.where(valid, col, -1).reshape(shape).astype(np.float32)
        self.map_y = np.where(valid, row, -1).reshape(shape).astype(np.float32)
        self.weight = cv2.distanceTransform(np.pad(self.valid, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]


class ParkOccSource:
    """Load a camera group and project it onto that frame's measured LiDAR floor."""

    canvas = CANVAS

    def __init__(self, manifest, data):
        self.root = manifest.parent.resolve()
        if data["schema_version"] != 1 or set(data["cameras"]) != set(CAMERAS) or not data["frames"]:
            raise ValueError("Invalid ParkOcc ground-view manifest")
        self.name = data["name"]
        self.count = len(data["frames"])
        self.calibration = {name: read_camera(local_file(self.root, camera["model"]),
                                              local_file(self.root, camera["extrinsic"]))
                            for name, camera in data["cameras"].items()}
        self.groups = [({cam: local_file(self.root, row["images"][cam]) for cam in CAMERAS}, None)
                       for row in data["frames"]]
        self.lidars = [local_file(self.root, row["lidar"]) for row in data["frames"]]
        self.indices = [row["index"] for row in data["frames"]]
        self.times = [row["time_ns"] for row in data["frames"]]
        if any(type(t) is not int for t in self.times) or any(a >= b for a,b in zip(self.times,self.times[1:])):
            raise ValueError("ParkOcc frame timestamps must be increasing integer nanoseconds")
        width,height = self.canvas
        row,col = np.indices((height,width), dtype=np.float32)
        self.xy = METERS_PER_PIXEL*np.c_[width*.5-col.ravel()-.5, row.ravel()+.5-height*.5]
        x,y = self.xy.T
        self.outside_vehicle = (abs(x) > 1.1) | (y < -2.7) | (y > 2.3)
        self.cached_index = None

    def time(self, index):
        return (self.times[index]-self.times[0])/1e9

    def frame_calibration(self):
        return dict(cameras=self.calibration, canvas_px=CANVAS, meters_per_pixel=METERS_PER_PIXEL)

    def frame_geometry(self, index):
        return dict(recorded_frame=self.indices[index], timestamp_ns=self.times[index],
                    ground_plane=self.plane.tolist(), ground_source=self.ground_source,
                    meters_per_pixel=METERS_PER_PIXEL)

    def _prepare(self, index):
        if not 0 <= index < self.count:
            raise ValueError("ParkOcc frame outside source")
        if index == self.cached_index:
            return
        xyz = lidar_points(self.lidars[index])
        self.plane, self.ground_source = floor_from_lidar(xyz)
        self.support = GroundSupport(xyz,self.plane,self.canvas,METERS_PER_PIXEL)
        self.lidar_xyz = xyz
        self.camera_ranges = {}
        points = np.c_[self.xy, self.xy @ self.plane[:2] + self.plane[2]]
        images = {name: cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                  for name,path in self.groups[index][0].items()}
        self.cameras = {name: ProjectedCamera(name,self.calibration[name],points,self.outside_vehicle)
                        for name in CAMERAS}
        self.warped = {name: cam.warp(images[name]) for name,cam in self.cameras.items()}
        self.raw = images
        self.cached_index = index

    def elevation_grid(self):
        return elevation_columns(self.lidar_xyz,self.plane)

    def support_at(self, name, canvas_pixel):
        if name not in self.camera_ranges:
            camera = self.calibration[name]
            transform = np.asarray(camera["camera_from_lidar"])
            center = -transform[:3, :3].T @ transform[:3, 3]
            points = self.support.foreground
            col,row,visible = project(points,camera)
            self.camera_ranges[name] = (center,image_foreground_ranges(points,col,row,visible,center,camera["size"]))
        center,ranges = self.camera_ranges[name]
        return self.support.status(canvas_pixel,self.cameras[name],center,ranges)

    def frame(self, index):
        self._prepare(index)
        total = sum(cam.weight for cam in self.cameras.values())
        for cam in self.cameras.values():
            cam.normalized_weight = np.divide(cam.weight,total,out=np.zeros_like(total),where=total > 0)
        image, _ = SurroundSource.stitch(self)
        return image, []
