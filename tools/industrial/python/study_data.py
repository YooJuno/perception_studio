"""Bounded BOP RGB-D views with explicit metric poses and input provenance."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from study_progress import checkpoint

EXTENSIONS = (".png", ".tif", ".tiff", ".jpg", ".jpeg")
SENSOR_SPLIT_POLICY = "Capture IDs and the evaluation sensor are both held out from fitting."


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rigid(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8) or
            not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4) or
            np.linalg.det(matrix[:3, :3]) < .999):
        raise ValueError("Expected a finite rigid transform in metres")
    return matrix


def bop_pose(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(rotation).reshape(3, 3)
    matrix[:3, 3] = np.asarray(translation).reshape(3) * .001
    return rigid(matrix)


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def bounded(options, key, default, minimum, maximum):
    value = float(options.get(key, default))
    if not np.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}")
    return value


def image(path, flags):
    value = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if value is None or max(value.shape[:2]) > 8192:
        raise ValueError(f"Cannot decode bounded image {path}")
    return value


def find_image(scene, stream, suffix, number):
    return next((scene / (stream + suffix) / f"{number:06}{ext}" for ext in EXTENSIONS
                 if (scene / (stream + suffix) / f"{number:06}{ext}").is_file()), None)


def voxel(points, size, colors=None):
    if not len(points):
        raise ValueError("No observed depth points")
    keys = np.floor(points / size).astype(np.int64)
    _, indices, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    count = np.bincount(inverse)
    mean = np.column_stack([np.bincount(inverse, weights=points[:, axis]) / count for axis in range(3)])
    return mean if colors is None else (mean, colors[indices])


def write_ply(path, points, colors=None, normals=None):
    with Path(path).open("w", encoding="ascii") as stream:
        stream.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n")
        if normals is not None:
            stream.write("property float nx\nproperty float ny\nproperty float nz\n")
        if colors is not None:
            stream.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        stream.write("end_header\n")
        columns, formats = [points], ["%.8g"] * 3
        if normals is not None:
            columns.append(normals); formats += ["%.8g"] * 3
        if colors is not None:
            columns.append(colors); formats += ["%d"] * 3
        np.savetxt(stream, np.column_stack(columns), fmt=formats)


def read_seed(path):
    with Path(path).open("r", encoding="ascii") as stream:
        if stream.readline().strip() != "ply" or stream.readline().strip() != "format ascii 1.0":
            raise ValueError("Expected the ASCII training point cloud from a neural export")
        properties, vertices = [], None
        for _ in range(100):
            line = stream.readline()
            if line.startswith("element vertex "): vertices = int(line.split()[-1])
            if line.startswith("property "): properties.append(line.split()[-1])
            if line.strip() == "end_header": break
        else:
            raise ValueError("Invalid bounded training point cloud header")
        if vertices is None or not 0 < vertices <= 1_000_000:
            raise ValueError("Invalid bounded training point cloud")
        columns = [properties.index(key) for key in ("x", "y", "z", "red", "green", "blue")]
        data = np.loadtxt(stream, usecols=columns, max_rows=vertices, ndmin=2)
    if len(data) != vertices or not np.isfinite(data).all():
        raise ValueError("Training point cloud is incomplete")
    return data[:, :3], np.clip(data[:, 3:], 0, 255)


@dataclass
class View:
    label: str
    sensor: str
    number: int
    rgb: np.ndarray
    depth: np.ndarray
    mask: np.ndarray
    K: np.ndarray
    world_camera: np.ndarray
    paths: dict
    instance: int | None

    def points(self, step=2):
        depth = self.depth[::step, ::step]
        y, x = np.nonzero((depth > 0) & self.mask[::step, ::step])
        y, x = y * step, x * step
        rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(self.K).T
        return transform(rays * self.depth[y, x, None], self.world_camera), self.rgb[y, x]


def neural_sensor_options(options):
    if "neural_evaluation_sensor" not in options:
        if "neural_fit_sensors" in options:
            raise ValueError("Choose an evaluation sensor when limiting the neural fitting sensors")
        return None, None
    evaluation = options["neural_evaluation_sensor"]
    if not isinstance(evaluation, str) or not evaluation.strip():
        raise ValueError("Choose a named neural evaluation sensor")
    if options.get("selected_sensor_only"):
        raise ValueError("Use neural_fit_sensors when holding out a separate neural evaluation sensor")
    fitting = options.get("neural_fit_sensors")
    if "neural_fit_sensors" in options and (
            not isinstance(fitting, list) or not fitting or
            any(not isinstance(sensor, str) or not sensor.strip() for sensor in fitting) or
            len(set(fitting)) != len(fitting) or evaluation in fitting):
        raise ValueError("Choose distinct neural fitting sensors other than the evaluation sensor")
    anchor = options.get("sensor", "default")
    if options.get("instance") is not None and (anchor == evaluation or fitting is not None and anchor not in fitting):
        raise ValueError("Choose an annotation anchor from a fitting sensor")
    return evaluation, fitting


def validate_neural_sensor_holdout(root, manifest, transforms):
    if "sensor_holdout" not in manifest:
        if manifest.get("split_policy") == SENSOR_SPLIT_POLICY:
            raise ValueError("The neural export is missing its evaluation sensor split")
        return
    split = manifest["sensor_holdout"]
    frames = manifest["frames"]
    train = [frame for frame in frames if frame["split"] == "train"]
    test = [frame for frame in frames if frame["split"] == "test"]
    fit_ids = {frame["capture_id"] for frame in train}
    test_ids = {frame["capture_id"] for frame in test}
    fit_sensors = {frame["sensor"] for frame in train}
    eval_sensor = split["evaluation_sensor"]
    if (not train or not test or len(train) + len(test) != len(frames) or fit_ids & test_ids or
            {frame["sensor"] for frame in test} != {eval_sensor} or eval_sensor in fit_sensors or
            sorted(fit_sensors) != split["fit_sensors"] or sorted(fit_ids) != split["fit_capture_ids"] or
            sorted(test_ids) != split["heldout_capture_ids"]):
        raise ValueError("The neural export does not preserve its held-out sensor and capture split")
    if (len({frame["source"] for frame in frames}) != len(frames) or
            len({(frame["sensor"], frame["capture_id"]) for frame in frames}) != len(frames)):
        raise ValueError("Each neural source view must be unique")
    if "annotation_anchor" in split:
        anchor = split["annotation_anchor"]
        if not any((frame["sensor"], frame["capture_id"]) == (anchor["sensor"], anchor["capture_id"]) for frame in train):
            raise ValueError("The annotation anchor must identify a fitting view")
    if split["seed_source_views"] != [frame["source"] for frame in train]:
        raise ValueError("The neural depth seed sources must match the fitting views")
    root = root.resolve()
    assets = [(root / frame[key]).resolve() for frame in frames
              for key in ("file_path", "depth_file_path", "mask_path")]
    if len(set(assets)) != len(assets) or any(not path.is_relative_to(root) for path in assets):
        raise ValueError("Each neural RGB, depth, and mask asset needs a unique export path")
    train_paths = {frame["file_path"] for frame in train}
    test_paths = {frame["file_path"] for frame in test}
    for key, paths in (("train_filenames", train_paths), ("test_filenames", test_paths), ("val_filenames", test_paths)):
        if set(transforms[key]) != paths or len(transforms[key]) != len(paths):
            raise ValueError("The transform file does not preserve the neural training and evaluation lists")
    cameras = {row["file_path"] for row in transforms["frames"]}
    if len(cameras) != len(transforms["frames"]) or set(cameras) != train_paths | test_paths:
        raise ValueError("The neural sensor split and calibrated camera records disagree")


def load_views(options):
    root = Path(options["root"]).resolve(strict=True)
    scene = (root / options["scene"]).resolve(strict=True)
    if not scene.is_relative_to(root):
        raise ValueError("Scene must be inside the dataset")
    max_frames = int(bounded(options, "max_frames", 24, 2, 64))
    selected_image = int(options["image"])
    selected_sensor = options.get("sensor", "default")
    evaluation, fitting = neural_sensor_options(options)
    allowed_sensors = None if fitting is None else {*fitting, evaluation}
    maximum_depth = bounded(options, "max_depth_m", 3., .01, 65.)
    cameras, truths = {}, {}
    for path in sorted(scene.glob("scene_camera*.json")):
        suffix = path.stem.removeprefix("scene_camera")
        cameras[suffix] = read_json(path)
        truth = scene / f"scene_gt{suffix}.json"
        if truth.exists():
            truths[suffix] = read_json(truth)
    selected_suffix = "" if selected_sensor == "default" else "_" + selected_sensor

    def world_camera(camera):
        rotation = camera.get("R_w2c", camera.get("cam_R_w2c"))
        translation = camera.get("t_w2c", camera.get("cam_t_w2c"))
        if rotation is None or translation is None:
            raise ValueError("This study needs dataset world-to-camera extrinsics (R_w2c/t_w2c)")
        return np.linalg.inv(bop_pose(rotation, translation))

    reference, object_id = None, None
    if options.get("instance") is not None:
        index = int(options["instance"])
        target = truths[selected_suffix][str(selected_image)][index]
        reference = world_camera(cameras[selected_suffix][str(selected_image)]) @ bop_pose(target["cam_R_m2c"], target["cam_t_m2c"])
        object_id = target["obj_id"]
    candidates = [(int(number), suffix) for suffix, rows in cameras.items() for number in rows
                  if (not options.get("selected_sensor_only", False) or suffix == selected_suffix)
                  and (allowed_sensors is None or (suffix.removeprefix("_") or "default") in allowed_sensors)
                  and find_image(scene, "depth", suffix, int(number))]
    candidates.sort(key=lambda row: (row[0] != selected_image, row[0], row[1] != selected_suffix, row[1]))
    views, excluded = [], []
    loaded_pixels = 0
    for number, suffix in candidates:
        if len(views) == max_frames:
            break
        label = f"{scene.name}/{suffix.removeprefix('_') or 'default'}/{number}"
        checkpoint(f"Reading calibrated dataset view {len(views) + 1}/{max_frames}: {label}")
        try:
            camera = cameras[suffix][str(number)]
            pose = world_camera(camera)
            K = np.asarray(camera["cam_K"], dtype=np.float64).reshape(3, 3)
            if (not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0 or
                    not np.allclose(K[2], [0, 0, 1]) or K[1, 0] != 0 or K[0, 1] != 0):
                raise ValueError("Invalid calibrated pinhole intrinsics")
            color_path = find_image(scene, "rgb", suffix, number) or find_image(scene, "gray", suffix, number)
            depth_path = find_image(scene, "depth", suffix, number)
            if color_path is None:
                raise ValueError("Registered color or monochrome is missing")
            rgb = cv2.cvtColor(image(color_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            pixels = rgb.shape[0] * rgb.shape[1]
            if pixels > 16_000_000 or loaded_pixels + pixels > 48_000_000:
                raise ValueError("Selected high-resolution views exceed the study image budget; choose fewer views")
            scale = float(camera["depth_scale"]) * .001
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid metric depth scale")
            depth = image(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32) * scale
            if depth.ndim != 2 or depth.shape != rgb.shape[:2]:
                raise ValueError("RGB and depth must use the same registered pixel grid")
            depth[(depth <= 0) | (depth > maximum_depth) | ~np.isfinite(depth)] = 0
            mask = np.ones(depth.shape, dtype=bool)
            instance, mask_path = None, None
            if reference is not None:
                choices = []
                for index, target in enumerate(truths.get(suffix, {}).get(str(number), [])):
                    if target["obj_id"] != object_id:
                        continue
                    location = pose @ bop_pose(target["cam_R_m2c"], target["cam_t_m2c"])
                    choices.append((np.linalg.norm(location[:3, 3] - reference[:3, 3]), index))
                choices.sort()
                if not choices or choices[0][0] > .02 or (len(choices) > 1 and choices[1][0] - choices[0][0] < .001):
                    raise ValueError("No unambiguous annotation of the same stationary part")
                instance = choices[0][1]
                mask_path = scene / f"mask_visib{suffix}/{number:06}_{instance:06}.png"
                mask = image(mask_path, cv2.IMREAD_GRAYSCALE) > 0
                if mask.shape != depth.shape:
                    raise ValueError("Annotation mask and depth grids differ")
            paths = {"color": str(color_path), "depth": str(depth_path), "camera": str(scene / f"scene_camera{suffix}.json")}
            if mask_path is not None:
                paths.update(mask=str(mask_path), annotation=str(scene / f"scene_gt{suffix}.json"))
            view = View(label, suffix.removeprefix("_") or "default", number, rgb, depth, mask, K, pose, paths, instance)
            if len(view.points(4)[0]) < 20:
                raise ValueError("Too few valid selected depth observations")
            views.append(view)
            loaded_pixels += pixels
        except (OSError, ValueError, KeyError, IndexError) as error:
            excluded.append({"view": label, "reason": str(error)})
    if len(views) < 2:
        reason = excluded[0]["reason"] if excluded else "No downloaded calibrated RGB-D views"
        raise ValueError(f"Need two usable dataset views: {reason}")
    provenance = {"root": str(root), "scene": str(scene.relative_to(root)), "views": [], "excluded": excluded,
                  "scope": "same part, associated by supplied BOP annotations" if reference is not None else "full scene",
                  "pose_source": "supplied dataset extrinsics; no live sensor or robot connection"}
    provenance["loaded_pixels"] = loaded_pixels
    provenance["sensor_policy"] = "selected sensor only" if options.get("selected_sensor_only", False) else "all available sensors"
    digests = {}
    for view in views:
        files = {}
        for key, path in view.paths.items():
            if path not in digests:
                with Path(path).open("rb") as source:
                    digests[path] = hashlib.file_digest(source, "sha256").hexdigest()
            files[key] = {"path": path, "sha256": digests[path]}
        provenance["views"].append({"label": view.label, "sensor": view.sensor, "image": view.number,
            "instance": view.instance, "camera_matrix": view.K.tolist(), "T_world_camera": view.world_camera.tolist(), "files": files})
    return views, provenance
