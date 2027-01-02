"""Stream predicted surround perception for a calibrated driving recording."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from itertools import chain
import json
from math import atan2, cos, sin
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import local
from time import perf_counter, sleep
from typing import NamedTuple

import cv2
import numpy as np

if __package__:
    from .camera_cuboid_projection import image_box
    from .driving_acceleration import TensorRTBackend, live_gpu, shared_yolox
    from .driving_models import PIPELINES, PLAYBACK_GPU_MODELS, STANDARD_FUSION
    from .driving_visual_tracking import VisualAssociation
    from .driving_classes import CLASSES
    from .driving_frustum import supplement as camera_frusta
    from .driving_inference_cache import InferenceCache
    from .driving_lidar_geometry import LidarPedestrianGeometry
    from .fusion_association import initial_vehicle_velocity, match_view, proposal_groups
    from .fusion_comparison import records, sensor_path
    from .fusion_moving_surface import firing_offsets
    from .perception_data import _rotation_quaternion, driving_ego_pose, rigid_transform, rotation_xyzw, vehicle_box_contains_ego_xy
    from .surround_appearance import PEDESTRIAN_CAMERA_IOU, PEDESTRIAN_CAMERA_SCORE, pedestrian_signatures
    from .surround_filter import PEDESTRIAN_APPEARANCE_WEIGHT, PEDESTRIAN_MOTION_MARGIN, Tracker
else:
    from camera_cuboid_projection import image_box
    from driving_acceleration import TensorRTBackend, live_gpu, shared_yolox
    from driving_models import PIPELINES, PLAYBACK_GPU_MODELS, STANDARD_FUSION
    from driving_visual_tracking import VisualAssociation
    from driving_classes import CLASSES
    from driving_frustum import supplement as camera_frusta
    from driving_inference_cache import InferenceCache
    from driving_lidar_geometry import LidarPedestrianGeometry
    from fusion_association import initial_vehicle_velocity, match_view, proposal_groups
    from fusion_comparison import records, sensor_path
    from fusion_moving_surface import firing_offsets
    from perception_data import _rotation_quaternion, driving_ego_pose, rigid_transform, rotation_xyzw, vehicle_box_contains_ego_xy
    from surround_appearance import PEDESTRIAN_CAMERA_IOU, PEDESTRIAN_CAMERA_SCORE, pedestrian_signatures
    from surround_filter import PEDESTRIAN_APPEARANCE_WEIGHT, PEDESTRIAN_MOTION_MARGIN, Tracker

from studio_core import read_image


ROOT = Path(__file__).resolve().parents[1]
SCAN_CHANNELS = {"argoverse2": 5, "nuscenes": 5, "kitti-raw": 4, "boreas-objects-v1": 4, "a2d2-preview": 4, "k-radar-frame": 4}
MAX_CAMERA_OFFSET_NS = 75_000_000
LIDAR_SCORE = .35
RECOVERY_SCORE = .15
ADAPTIVE_SCORE = .10
CAMERA_SCORE = .50
MAX_RANGE_M = 70.
MAX_POINT_COUNT = 4_000_000


def atomic_json(path, document):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(document, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    pending.replace(path)


def recording_frames(manifest, scene, *, start=0, live=False, use_cameras=True):
    clock = dataset = None
    last_stamp = None
    position = 0
    tokens = set()
    for index, raw in enumerate(records(manifest)):
        if raw["scene"] != scene:
            continue
        stamp = raw["timestamp_ns"]
        if clock is None:
            clock = raw["timestamp_domain"]
            dataset = raw["dataset"]
        if (not clock or raw["timestamp_domain"] != clock or dataset not in SCAN_CHANNELS or raw["dataset"] != dataset
                or type(stamp) is not int or stamp < 0 or (last_stamp is not None and stamp <= last_stamp)
                or raw["frame"] in tokens or raw.get("ego_timestamp_ns") != stamp
                or raw.get("ego_timestamp_domain", clock) != clock):
            raise ValueError("This scene needs ordered sensor timestamps and an ego pose for each LiDAR scan.")
        tokens.add(raw["frame"])
        last_stamp = stamp
        position += 1
        if position <= start:
            continue
        raw["index"] = index
        raw["cloud"] = sensor_path(manifest, raw.get("lidar", raw.get("cloud")))
        raw["world_from_lidar"] = rigid_transform(raw["world_from_lidar"])
        raw["world_from_ego"] = driving_ego_pose(dataset, raw["world_from_lidar"], raw["world_from_ego"])
        raw["detector_from_lidar"] = rigid_transform(raw["detector_from_lidar"])
        if raw["detector_from_lidar"][2, 3] <= 0:
            raise ValueError("The 3D detector requires a calibrated LiDAR mount height.")
        raw["ego_from_lidar"] = np.linalg.solve(raw["world_from_ego"], raw["world_from_lidar"])
        raw["cameras"] = calibrated_views(raw, manifest, clock, live=live) if use_cameras else []
        yield raw


def load_recording(manifest, scene, *, causal_cameras=False, use_cameras=True):
    frames = list(recording_frames(manifest, scene, live=causal_cameras, use_cameras=use_cameras))
    if not frames:
        raise ValueError("The selected scene contains no LiDAR scans.")
    if use_cameras and not any(frame["cameras"] for frame in frames):
        raise ValueError("Choose a scene with synchronized, calibrated camera and LiDAR frames.")
    return frames


def permitted_frames(frames, permits, first, count):
    for position in range(first, first + count):
        marker = permits / str(position)
        # The next tick normally follows publication within one UI refresh.
        # Keep the handoff short, then back off if playback is paused.
        fast_until = perf_counter() + .25
        while not marker.is_dir():
            sleep(.005 if perf_counter() < fast_until else .02)
        frame = next(frames, None)
        if frame is None:
            raise ValueError("The recording ended before the selected playback range.")
        yield frame


def calibrated_views(frame, manifest, clock, *, live=False):
    views = []
    names = set()
    for camera in frame["cameras"]:
        name = camera["camera_id"]
        if name in names:
            raise ValueError(f"The same camera occurs twice in a frame: {name}")
        names.add(name)
        time = camera.get("timestamp_ns")
        if (camera.get("calibrated") is not True or camera.get("timestamp_domain") != clock
                or type(time) is not int or abs(time - frame["timestamp_ns"]) > MAX_CAMERA_OFFSET_NS):
            continue
        source_time = camera.get("source_timestamp_ns", time)
        if live and (type(source_time) is not int or max(time, source_time) > frame["timestamp_ns"]):
            continue
        transform = camera["T_camera_source"]
        if live and source_time != time:
            # A retimed calibration can interpolate poses from the full log.
            transform = camera.get("T_camera_lidar_same_time")
            if transform is None:
                continue
        intrinsics = np.asarray(camera["K"], dtype=float)
        size = camera["image_size"]
        if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all() or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0
                or not np.allclose(intrinsics[2], (0, 0, 1), atol=1e-6, rtol=0)
                or len(size) != 2 or any(type(dim) is not int or not 0 < dim <= 16384 for dim in size)):
            raise ValueError(f"Invalid camera calibration: {name}")
        views.append({**camera, "image": sensor_path(manifest, camera["image"], strict=not live), "K": intrinsics,
                      "T_camera_source": rigid_transform(transform)})
    return views


def file_sha256(path):
    # JetPack 6 ships Python 3.10, before hashlib.file_digest.
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def lidar_settings(config, python_root, model):
    values = {}
    if config.is_file():
        for line in config.read_text(encoding="utf-8").splitlines():
            key, has_value, value = line.partition("=")
            if has_value:
                values[key] = value
    python = Path(values.get("python", ""))
    weights = Path(values.get("model_dir" if model == "tiny" else "transfusion_model_dir", ""))
    from lidar_detection.models import MODELS
    files = [name for name, _, _ in MODELS[model].files if name.endswith(".onnx")]
    if not python.is_file() or not all((weights / name).is_file() for name in files):
        bundled = python_root.parent / "detector"
        platform_python = "Scripts/python.exe" if os.name == "nt" else "bin/python3"
        python = bundled / "runtime" / platform_python
        weights = bundled / "models" / MODELS[model].folder
        values = {"provider": "cpu", "managed_runtime": "1"}
    if not python.is_file() or not all((weights / name).is_file() for name in files):
        raise ValueError(f"Install the {MODELS[model].title} detector before running perception.")
    return python, weights, values.get("provider") == "cpu", values.get("managed_runtime") == "1"


def detector_points(frame, points):
    pose = frame["detector_from_lidar"]
    points[:, :3] = points[:, :3] @ pose[:3, :3].T + pose[:3, 3]
    return np.asarray(points, dtype="<f4", order="C")


class LidarWorker:
    def __init__(self, python_root, settings, native_dir, threads, model, minimum_score=RECOVERY_SCORE, *, live=False):
        from lidar_detection.worker import REQUEST, RESPONSE, read_exact
        self.request, self.response, self.read_exact = REQUEST, RESPONSE, read_exact
        self.with_intensity = model == "transfusion"
        self.minimum_score = minimum_score
        python, self.weights, cpu, managed = settings
        command = [str(python), "-Bu", *(["-E", "-s"] if managed else []), str(python_root / "detector_worker.py"),
                   "--model", model, "--model-dir", str(self.weights), "--provider", "cpu" if cpu else "auto",
                   "--native-dir", str(native_dir), "--cpu-threads", str(threads)]
        if live:
            # A permitted real scan is already waiting. Do not run a dummy scan first.
            command.append("--skip-warmup")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            _, _, self.provider = self.reply(0)
        except BaseException:
            self.close()
            raise

    def reply(self, revision):
        stream = self.process.stdout
        magic, sequence, count, elapsed, length = self.response.unpack(self.read_exact(stream, self.response.size))
        if magic not in (b"LDR1", b"LDE1") or sequence != revision or count > 4096 or length > 16384:
            raise ValueError("Invalid response from the LiDAR detector.")
        message = self.read_exact(stream, length).decode("utf-8", errors="replace")
        if magic == b"LDE1":
            raise RuntimeError(message)
        flat = self.read_exact(stream, count * 9 * 4)
        return np.frombuffer(flat, dtype="<f4").reshape(count, 9), elapsed, message

    def predict_points(self, points, revision):
        stream = self.process.stdin
        stream.write(self.request.pack(b"LDQ2" if self.with_intensity else b"LDQ1", revision, len(points), self.minimum_score))
        stream.write(memoryview(points).cast("B"))
        stream.flush()
        boxes, elapsed, _ = self.reply(revision)
        return dict(raw=boxes.tolist(), model_ms=elapsed, point_count=len(points), provider=self.provider)

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()


def read_points(frame, with_intensity=False, *, with_timing=False):
    channels = SCAN_CHANNELS[frame["dataset"]]
    cloud = frame["cloud"]
    size = cloud.stat().st_size
    if not 0 < size <= channels * 4 * MAX_POINT_COUNT or size % (channels * 4):
        raise ValueError(f"Invalid LiDAR record size: {cloud.name}")
    raw = np.fromfile(cloud, dtype="<f4").reshape(-1, channels)
    if not np.isfinite(raw[:, :4]).all():
        raise ValueError(f"Non-finite LiDAR point: {cloud.name}")
    valid = np.any(raw[:, :3] != 0., axis=1)
    points = raw[valid, :4 if with_intensity else 3]
    if with_intensity and frame["dataset"] == "argoverse2":
        if "original_lidar_feather" not in frame or np.any((points[:, 3] < 0.) | (points[:, 3] > 1.)):
            raise ValueError("TransFusion needs the original AV2 import with reversible 8-bit LiDAR reflectivity.")
        values = points[:, 3] * 255
        if not np.allclose(values, np.rint(values), atol=.001, rtol=0):
            raise ValueError("AV2 reflectivity does not correspond to the recorded 8-bit values.")
        points[:, 3] = np.rint(values)
    if with_timing:
        offsets = firing_offsets(raw[:, 4]) if frame["dataset"] == "nuscenes" else None
        return points, offsets[valid] if offsets is not None else None
    return points


def decode_boxes(frame, rows):
    lidar_from_detector = np.linalg.inv(frame["detector_from_lidar"])
    ego_center = np.linalg.inv(frame["ego_from_lidar"])[:3, 3]
    boxes = []
    for row in rows:
        if (not np.isfinite(row).all() or np.any(row[3:6] <= 0) or np.any(row[3:6] > (100, 100, 30))
                or not 0 <= row[7] <= 1 or not 0 <= row[8] < len(CLASSES) or int(row[8]) != row[8]):
            raise ValueError("Invalid 3D detector output.")
        x, y, z = lidar_from_detector[:3, :3] @ row[:3] + lidar_from_detector[:3, 3]
        if np.hypot(x - ego_center[0], y - ego_center[1]) > MAX_RANGE_M:
            continue
        category = CLASSES[int(row[8])]
        c, s = cos(float(row[6])), sin(float(row[6]))
        rotation = lidar_from_detector[:3, :3] @ ((c, -s, 0), (s, c, 0), (0, 0, 1))
        if vehicle_box_contains_ego_xy(category, ego_center, (x, y, z), rotation, row[3:6]):
            continue
        boxes.append(dict(class_name=category, center=[x, y, z], size=row[3:6].tolist(),
                          orientation_xyzw=_rotation_quaternion(rotation), confidence=float(row[7])))
    return boxes


class CameraImageError(ValueError):
    pass


def read_calibrated_camera(camera):
    path = camera["image"]
    try:
        image = read_image(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as error:
        raise CameraImageError(f"Cannot decode camera image: {path.name}") from error
    if image is None:
        raise CameraImageError(f"Cannot read camera image: {path.name}")
    width, height = image.shape[1::-1]
    expected_width, expected_height = camera["image_size"]
    if (width, height) != (expected_width, expected_height):
        raise CameraImageError(f"Camera image {path.name} is {width}×{height}; calibration expects "
                               f"{expected_width}×{expected_height}.")
    return image


def camera_detector(model, *, adaptive=False, gpu=None):
    sys.path.insert(0, str(ROOT / "modules/vision/python"))
    import studio_models
    studio_models.install_model(model)
    artifact = studio_models.MODEL_REGISTRY[model]["artifacts"][0]
    state = local()
    shared = None
    if gpu and model == "yolox_s":
        path = studio_models.model_directory(model) / artifact["filename"]
        shared = shared_yolox(gpu, path, studio_models.get_model(model))

    def infer(camera, image=None):
        if image is None:
            image = read_calibrated_camera(camera)
        if shared:
            detections, _ = shared(image)
        else:
            if not hasattr(state, "model"):
                state.model = studio_models.get_model(model)
            detections, _ = state.model.predict(image)
        if adaptive:
            # The router estimates observation quality from all detector classes.
            return detections
        return [obj for obj in detections if obj["class_name"] in (*CLASSES, "person")
                and obj["confidence"] >= CAMERA_SCORE]

    return infer, dict(model=model, weights_sha256=artifact["sha256"], minimum_score=None if adaptive else CAMERA_SCORE,
                       opencv=cv2.__version__)


class CameraInference(NamedTuple):
    camera: dict
    detections: list
    cached: bool
    masks: list | None = None
    masks_cached: bool = False
    image: np.ndarray | None = None
    mask_ms: float = 0.


def infer_camera_inputs(camera, cache, camera_key, detector, masks, image=None, *, keep_image=False):
    path = camera["image"]
    size = camera["image_size"]
    if masks is None:
        def detect():
            nonlocal image
            if keep_image and image is None:
                image = read_calibrated_camera(camera)
            return detector(camera) if image is None else detector(camera, image=image)

        detections, hit = cache.get("camera", path, dict(camera_key, image_size=size), detect)
        return CameraInference(camera, detections, hit, image=image if keep_image else None)

    mask_ms = 0.

    def pixels():
        nonlocal image
        if image is None:
            image = read_calibrated_camera(camera)
        return image

    def infer_masks():
        nonlocal mask_ms
        decoded = pixels()
        started = perf_counter()
        result = masks(camera, image=decoded)
        mask_ms = (perf_counter() - started) * 1000.
        return result

    detections, hit = cache.get("camera", path, dict(camera_key, image_size=size), lambda: detector(camera, image=pixels()))
    people, mask_hit = cache.get("camera", path, dict(masks.identity, image_size=size), infer_masks)
    return CameraInference(camera, detections, hit, people, mask_hit, image, mask_ms)


def describe_pedestrian_boxes(boxes, camera_inputs):
    by_channel = {result.camera["camera_id"]: result for result in camera_inputs}

    def read(camera):
        result = by_channel[camera["camera_id"]]
        return result.image if result.image is not None else read_calibrated_camera(camera)

    return pedestrian_signatures(boxes, {channel: result.camera for channel, result in by_channel.items()}, read)


def camera_silhouette(camera):
    if __package__:
        from .driving_frustum_mask import silhouette
    else:
        from driving_frustum_mask import silhouette
    image = None

    def segment(bounds):
        nonlocal image
        if image is None:
            image = read_calibrated_camera(camera)
        return silhouette(image, bounds)

    return segment


def lidar_identity(settings, python_root, threads, model, minimum_score=RECOVERY_SCORE, *, live=False):
    python, weights, cpu, _ = settings
    from lidar_detection.models import MODELS
    expected = {name: digest for name, _, digest in MODELS[model].files if name.endswith(".onnx")}
    # Both the ONNX worker and the TensorRT loader verify these exact digests
    # before inference. Only offline cache keys need a separate pre-load read.
    if live:
        return dict(weights_sha256=expected)
    hashes = {name: file_sha256(weights / name) for name in expected}
    adapter = "transfusion" if model == "transfusion" else "centerpoint"
    code = file_sha256(python_root / "lidar_detection/adapters" / f"{adapter}.py")
    return dict(model="centerpoint-tiny" if model == "tiny" else model, weights_sha256=hashes, implementation=code, python=str(python),
                provider="cpu" if cpu else "auto", lidar_threads=threads, minimum_score=minimum_score)


class RecordingLidar:
    """Share a single lazy detector process across keyframes and optional scan pairs."""
    def __init__(self, config, python_root, native_dir, threads, model, minimum, cache, *, gpu=None, cpu=False, live=False):
        settings = lidar_settings(config, python_root, model)
        if cpu:
            settings = (*settings[:2], True, settings[3])
        self.trt = gpu if isinstance(gpu, TensorRTBackend) else None
        if self.trt is not None:
            if model != "tiny" or cache.root is not None:
                raise ValueError("TensorRT requires live CenterPoint tiny input without a detection cache.")
            self.trt.prepare_lidar(settings[1], native_dir)
        self.minimum = minimum
        self.with_intensity = model == "transfusion"
        if live and cache.root is not None:
            raise ValueError("Live LiDAR inference cannot use a detection cache.")
        self.key = lidar_identity(settings, python_root, threads, model, minimum, live=live)
        self.arguments = (python_root, settings, native_dir, threads, model, minimum)
        self.cache = cache
        self.worker = None
        self.live = live
        self.startup_ms = 0.

    def _worker(self):
        if self.worker is None:
            started = perf_counter()
            self.worker = LidarWorker(*self.arguments, live=self.live)
            self.startup_ms = (perf_counter() - started) * 1000.
        return self.worker

    def infer(self, frame, revision, previous=None, *, scan=None):
        self.startup_ms = 0.
        if previous is not None and (self.live or self.trt is not None or self.with_intensity or frame["dataset"] != "nuscenes"):
            raise ValueError("Two-scan inference uses offline nuScenes with CenterPoint tiny.")

        def predict():
            # Alignment is in place. Road projection and fusion keep the original LiDAR axes.
            points = scan.copy() if scan is not None else read_points(frame, self.with_intensity)
            if previous is not None:
                past = read_points(dict(frame, cloud=previous.path))
                if len(points) + len(past) > MAX_POINT_COUNT:
                    raise ValueError("Too many returns in the selected LiDAR pair.")
                points = np.concatenate((points, previous.align(past)), dtype="<f4")
            points = detector_points(frame, points)
            if self.trt is not None:
                result = self.trt.lidar(points, self.minimum)
                if result is not None:
                    return result
            return self._worker().predict_points(points, revision)

        if self.live:
            return predict(), False
        if previous is not None:
            if __package__:
                from .fusion_sweeps import infer_pair
            else:
                from fusion_sweeps import infer_pair
            return infer_pair(frame, previous, self.cache, self.key, predict)
        config = dict(self.key, dataset=frame["dataset"], detector_from_lidar=frame["detector_from_lidar"].tolist())
        return self.cache.get("lidar", frame["cloud"], config, predict)

    def close(self):
        if self.worker is not None:
            self.worker.close()


def fuse(boxes, cameras, image_detections):
    boxes = [box for box in boxes if box["confidence"] >= RECOVERY_SCORE]
    views = [[] for _ in boxes]
    groups = proposal_groups(boxes) if cameras else []
    for camera, detections in zip(cameras, image_detections, strict=True):
        detections = [obj for obj in detections if obj["confidence"] >= CAMERA_SCORE]
        if not detections:
            continue
        projected = [image_box(box, camera) for box in boxes]
        view = dict(camera, detections=detections)
        for index, hit in match_view(boxes, view, projected, groups, prefer_above=LIDAR_SCORE).items():
            views[index].append(hit)
    duplicates = {i for group in groups if views[group[0]] for i in group[1:]}
    return [dict(box, camera_evidence=views[i], camera_recovered=box["confidence"] < LIDAR_SCORE)
            for i, box in enumerate(boxes) if i not in duplicates and (views[i] or box["confidence"] >= LIDAR_SCORE)]


def camera_pedestrians(camera, detections):
    """Keep valid person boxes in the original image pixel coordinates."""
    limit = np.tile(camera["image_size"], 2)
    by_bounds = {}
    for obj in detections:
        if obj["class_name"] not in ("person", "pedestrian") or not CAMERA_SCORE <= obj["confidence"] <= 1.:
            continue
        raw = np.asarray(obj["bbox_xyxy"], dtype=float)
        if raw.shape != (4,) or not np.isfinite(raw).all():
            continue
        bounds = tuple(np.clip(raw, 0., limit))
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            continue
        by_bounds[bounds] = max(by_bounds.get(bounds, 0.), float(obj["confidence"]))
    return [dict(class_name="pedestrian", bbox_xyxy=bounds, confidence=score)
            for bounds, score in sorted(by_bounds.items(), key=lambda item: (-item[1], item[0]))]


def pedestrian_label_gaps(cameras, pedestrians, objects):
    """Find image detections without a distinct measured 3D pedestrian projection."""
    measured = [box for box in objects if box["class_name"] == "pedestrian" and not
                (box.get("coasting") or box.get("interpolated") or box.get("backfilled"))]
    groups = [[i] for i in range(len(measured))]
    # A rider already accounted for by a bicycle is not a missing pedestrian.
    riders = {(hit["camera"], tuple(hit["bounds"])) for box in objects for hit in box.get("rider_evidence", [])}
    gaps = []
    for camera, detections in zip(cameras, pedestrians, strict=True):
        if riders:
            detections = [d for d in detections if (camera["camera_id"], tuple(d["bbox_xyxy"])) not in riders]
        if not detections:
            continue
        projections = [image_box(box, camera) for box in measured]
        # Count valid one-to-one pairs before optimizing overlap in crowded views.
        matches = match_view(measured, dict(camera, detections=detections), projections, groups, prefer_above=0.)
        assigned = {tuple(hit["bounds"]) for hit in matches.values()}
        gaps.extend(dict(camera=camera["camera_id"], camera_timestamp_ns=camera["timestamp_ns"],
                         bounds=obj["bbox_xyxy"], score=obj["confidence"])
                    for obj in detections if tuple(obj["bbox_xyxy"]) not in assigned)
    return gaps


class SceneTracker:
    def __init__(self, first_timestamp, *, pedestrian_tiebreak=False, visual=None):
        self.first_timestamp = first_timestamp
        self.tracker = Tracker(turning=True, pedestrian_tiebreak=pedestrian_tiebreak)
        self.geometry = {}
        self.visual = visual

    def update(self, frame, boxes, *, appearance=None, camera_inputs=()):
        now = (frame["timestamp_ns"] - self.first_timestamp) * 1.e-9
        world_from_lidar = frame["world_from_lidar"]
        lidar_from_world = np.linalg.inv(world_from_lidar)
        ego_from_world = np.linalg.inv(frame["world_from_ego"])
        observations = []
        visual = self.visual.observations(boxes, camera_inputs) if self.visual else None
        for index, box in enumerate(boxes):
            kind = "person" if box["class_name"] == "pedestrian" else box["class_name"]
            center = world_from_lidar[:3, :3] @ box["center"] + world_from_lidar[:3, 3]
            sigma = .30 if kind in ("person", "bicycle") else .55
            if box.get("frustum"):
                sigma *= 2.
            measurement = dict(kind=kind, xy=center[:2], views=[], observation_id=index,
                               sigma=sigma, tentative_birth=box["camera_recovered"] and not box.get("confirmed_birth"))
            if "temporal_track" in box:
                measurement["update_only"] = int(box["temporal_track"])
                measurement["sigma"] *= 1.6
            if appearance is not None:
                measurement["appearance"] = appearance[index]
            if visual is not None:
                measurement["visual"] = visual[index]
            if kind in ("car", "truck", "bus") and not box.get("frustum"):
                forward = world_from_lidar[:2, :3] @ rotation_xyzw(box["orientation_xyzw"])[:, 0]
                length = np.linalg.norm(forward)
                if length > .5:
                    measurement["vehicle_axis"] = forward / length
                    measurement["velocity_prior"] = initial_vehicle_velocity(measurement["vehicle_axis"])
            observations.append(measurement)
        tracks = self.tracker.step(now, observations, include_covariance=True, association=self.visual)
        alive = {}
        result = []
        for track in tracks:
            ident = track["id"]
            if track["coasting"]:
                last_direct, box, z, rotation, first = self.geometry[ident]
            else:
                box = boxes[track["observation_id"]]
                z = world_from_lidar[2, :3] @ box["center"] + world_from_lidar[2, 3]
                rotation = world_from_lidar[:3, :3] @ rotation_xyzw(box["orientation_xyzw"])
                history = self.geometry.get(ident)
                first = history[4] if history else now
                last_direct = history[0] if history else None
                weak_sweep = (box.get("sweep_support") and not box["camera_evidence"] and box["lidar_returns"] < 3)
                if not weak_sweep and not box.get("temporal_track"):
                    last_direct = now
            alive[ident] = last_direct, box, z, rotation, first
            # A sweep update with one or two current returns needs camera evidence to renew coasting.
            if track["coasting"] and (last_direct is None or now - last_direct > .55):
                continue
            center = (*track["xy"], z)
            local_center = lidar_from_world[:3, :3] @ center + lidar_from_world[:3, 3]
            ego = ego_from_world[:3, :3] @ center + ego_from_world[:3, 3]
            velocity = ego_from_world[:3, :2] @ track["velocity"]
            var_x, xy, var_y = track["position_covariance"]
            horizontal = ego_from_world[:2, :2]
            covariance = horizontal @ np.array([[var_x, xy], [xy, var_y]]) @ horizontal.T
            trail = [ego_from_world[:3, :3] @ (*xy, z) + ego_from_world[:3, 3] for xy in track["trail"]]
            output = dict(box, id=str(ident), center=local_center.tolist(),
                               orientation_xyzw=_rotation_quaternion(lidar_from_world[:3, :3] @ rotation),
                               camera_evidence=[] if track["coasting"] else box["camera_evidence"],
                               coasting=track["coasting"], ego_xy=ego[:2].tolist(), range_m=float(np.linalg.norm(ego[:2])),
                               heading_rad=atan2(*(ego_from_world[:3, :3] @ rotation)[[1, 0], 0]),
                               velocity_ego=velocity[:2].tolist() if track["hits"] >= 3 and now-first >= .25 else None,
                               position_covariance_ego=[float(covariance[0, 0]), float(covariance[0, 1]), float(covariance[1, 1])],
                               position_covariance_world=track["position_covariance"],
                               trail_ego=[point[:2].tolist() for point in trail])
            if track["coasting"]:
                output.pop("sweep_support", None)
                output.pop("temporal_track", None)
            result.append(output)
        self.geometry = alive
        return sorted(result, key=lambda box: (box["range_m"], int(box["id"])))


def playback_resources(model, mode, threads, *, live):
    """Select camera acceleration independently of the LiDAR detector."""
    supported = live and model in PLAYBACK_GPU_MODELS
    if mode != "auto" and not supported:
        raise ValueError("Accelerator selection requires live YOLOX-s fusion.")
    transfusion = PIPELINES[model].lidar == "transfusion"
    if mode == "tensorrt" and transfusion:
        raise ValueError("Explicit TensorRT requires CenterPoint tiny.")
    gpu = live_gpu(mode) if supported else None
    if threads == 0:
        # TransFusion dominates even with CPU cameras. Bound its ONNX pool
        # so that it does not take every core away from decoding and the UI.
        parallel = gpu is not None or (live and transfusion)
        threads = max(1, min(3, (os.cpu_count() or 1) - 1)) if parallel else 1
    return gpu, threads


def run(args, *, alter_cameras=None):
    # Release engine allocations even when setup of the second model fails.
    with ExitStack() as resources:
        return _run(args, alter_cameras, resources)


def _run(args, alter_cameras, resources):
    live = args.playback_permits is not None
    pipeline = PIPELINES[args.camera_model]
    use_cameras = pipeline.camera != "none"
    visual = VisualAssociation(pipeline.vision, read_calibrated_camera) if pipeline.vision != "motion_3d" else None
    use_pedestrian_masks = args.camera_model == "rfdetr_causal"
    pedestrian_detail = args.camera_model == "detail_mini"
    two_sweeps = pedestrian_detail or args.camera_model == "two_sweep_mini"
    offline = two_sweeps or args.camera_model == "offline_mini"
    if live and (offline or args.inference_cache is not None or not args.limit):
        raise ValueError("Live playback needs a causal model, a frame count and fresh inference.")
    manifest_hash = file_sha256(args.recording)
    if live:
        feed = recording_frames(args.recording, args.scene, start=args.playback_start, live=True, use_cameras=use_cameras)
        allowed = permitted_frames(feed, args.playback_permits, args.playback_start, args.limit)
        first = next(allowed)
        frames = chain((first,), allowed)
        frame_count = args.limit
    else:
        causal = (use_pedestrian_masks or pipeline.temporal or visual is not None or
                  args.camera_model in (*STANDARD_FUSION, "temporal_yolox_s"))
        frames = load_recording(args.recording, args.scene, causal_cameras=causal, use_cameras=use_cameras)
        if args.limit:
            frames = frames[:args.limit]
        first = frames[0]
        frame_count = len(frames)
    args.output.mkdir(parents=True)
    folder = args.output / "frames"
    folder.mkdir()
    print("Preparing camera and LiDAR models…" if use_cameras else "Preparing LiDAR model…", flush=True)
    cv2.setNumThreads(1)
    sys.path.insert(0, str(args.python_root))
    lidar_model = pipeline.lidar
    if lidar_model == "transfusion" and first["dataset"] not in ("argoverse2", "nuscenes"):
        raise ValueError("This TransFusion recipe needs AV2 or nuScenes recorded LiDAR reflectivity.")
    vehicle_appearance = args.camera_model == "adaptive_vehicle_mini"
    adaptive = offline or vehicle_appearance or args.camera_model == "adaptive_mini"
    frustum = args.camera_model in ("yolox_frustum", "yolox_mask_frustum")
    sweeps = None
    temporal = None
    mask_model = mask_recovery = None
    mask_history = None
    mask_alignment = None
    appearance_settings = None
    if pipeline.temporal:
        if __package__:
            from .driving_temporal import TemporalFusion
        else:
            from driving_temporal import TemporalFusion
        temporal = TemporalFusion()
    if args.camera_model == "temporal_yolox_s":
        if __package__:
            from .driving_pedestrian_sweeps import PedestrianSweeps
        else:
            from driving_pedestrian_sweeps import PedestrianSweeps
        sweeps = PedestrianSweeps()
    if use_pedestrian_masks:
        if __package__:
            from .driving_mask_fusion import MAX_AGE_NS, MAX_SWEEPS, PedestrianMaskRecovery
            from .driving_rfdetr import RfDetrPedestrians, weights_path
            from .fusion_alignment import AlignmentMonitor, vehicle_correspondences
            from .fusion_sweeps import RecordedPastSweeps, scan_sources as mask_scan_sources
        else:
            from driving_mask_fusion import MAX_AGE_NS, MAX_SWEEPS, PedestrianMaskRecovery
            from driving_rfdetr import RfDetrPedestrians, weights_path
            from fusion_alignment import AlignmentMonitor, vehicle_correspondences
            from fusion_sweeps import RecordedPastSweeps, scan_sources as mask_scan_sources
        weights = args.rf_detr_weights or weights_path(args.detector_config.parent)
        mask_model = RfDetrPedestrians(weights, threads=1)
        mask_recovery = PedestrianMaskRecovery()
        mask_alignment = AlignmentMonitor(single_camera=True)
        appearance_settings = dict(method="hsv_histogram", motion_margin=PEDESTRIAN_MOTION_MARGIN,
                                   weight=PEDESTRIAN_APPEARANCE_WEIGHT, camera_score=PEDESTRIAN_CAMERA_SCORE,
                                   camera_iou=PEDESTRIAN_CAMERA_IOU)
        if first["dataset"] == "nuscenes" and (args.recording.parent / "import.json").is_file():
            mask_history = RecordedPastSweeps(args.recording, args.scene, count=MAX_SWEEPS, max_age_ns=MAX_AGE_NS)
    segmenter = camera_silhouette if args.camera_model == "yolox_mask_frustum" else None
    buffered = []
    pedestrian_gaps = []
    refinement = None
    if adaptive and first["dataset"] != "nuscenes":
        raise ValueError("Adaptive Mini uses nuScenes camera and LiDAR calibration")
    minimum = ADAPTIVE_SCORE if adaptive else RECOVERY_SCORE
    history = []
    pair_sources = []
    if two_sweeps:
        if __package__:
            from .fusion_sweeps import previous_sweeps, scan_sources
        else:
            from fusion_sweeps import previous_sweeps, scan_sources
        history = previous_sweeps(args.recording, frames)
        pair_sources = scan_sources(history)
    cache = InferenceCache(args.inference_cache)
    mode = getattr(args, "accelerator", "auto")
    gpu, threads = playback_resources(args.camera_model, mode, args.lidar_threads, live=live)
    if isinstance(gpu, TensorRTBackend):
        resources.callback(gpu.close)
    # TensorRT only has a CenterPoint LiDAR engine. TransFusion stays on its
    # configured ONNX provider even when the cameras use a GPU.
    lidar = RecordingLidar(args.detector_config, args.python_root, args.native_dir, threads,
                           lidar_model, minimum, cache, gpu=gpu if lidar_model == "tiny" else None,
                           cpu=mode == "cpu", live=live)
    camera_name = pipeline.camera
    infer_camera, camera_key = (None, {}) if camera_name == "none" else camera_detector(camera_name, adaptive=adaptive, gpu=gpu)
    provider = None
    lidar_hits = camera_hits = pair_hits = 0
    mask_hits = 0
    mask_inputs = {}
    lidar_geometry = LidarPedestrianGeometry(LIDAR_SCORE) if not use_cameras else None
    lidar_geometry_rejections = 0
    road_enabled = live and infer_camera is not None and bool(getattr(args, "road_models", None))
    road_model = None
    road_error = ""
    if road_enabled:
        if __package__:
            from .driving_live_road import LiveRoad, forward_camera
        else:
            from driving_live_road import LiveRoad, forward_camera

    def infer_road(frame, camera, pixels, xyz):
        nonlocal road_model, road_error
        image = pixels.result()
        # This job finishes before the next frame. Initialize once, in parallel
        # with the other detectors, only after receiving a valid forward image.
        if road_model is None:
            try:
                road_model = LiveRoad(args.road_models, korean=args.korean_road, access_lane=args.access_lane, gpu=gpu)
            except Exception as error:
                print(f"Road models unavailable: {error}", flush=True)
                road_error = "Road models unavailable"
                return None
        return road_model.infer(frame, camera, image, xyz)

    def infer_image(camera, pixels):
        try:
            image = pixels.result() if pixels is not None else None
            return infer_camera_inputs(camera, cache, camera_key, infer_camera, mask_model, image,
                                       keep_image=visual is not None)
        except CameraImageError as error:
            if not live:
                raise
            print(f"Skipping {camera['camera_id']}: {error}", flush=True)
            return None

    def collect_gaps(frame, images, people, objects):
        gaps = pedestrian_label_gaps(images, people, objects)
        if gaps:
            pedestrian_gaps.append(dict(frame=frame["frame"], frame_index=frame["index"],
                                        timestamp_ns=frame["timestamp_ns"], detections=gaps))

    if adaptive:
        if __package__:
            from .driving_adaptive import AdaptiveSceneTracker
        else:
            from driving_adaptive import AdaptiveSceneTracker
        detail = None
        if pedestrian_detail:
            if __package__:
                from .fusion_detail import CropPredictor
            else:
                from fusion_detail import CropPredictor
            detail = CropPredictor(args.inference_cache, camera_key["weights_sha256"],
                                   progress=lambda n: print(f"Pedestrian crops · {n}", flush=True))
        tracker = AdaptiveSceneTracker(camera_key["weights_sha256"], offline=offline,
                                       two_sweeps=two_sweeps, detail=detail, vehicle_appearance=vehicle_appearance)
    else:
        tracker = SceneTracker(first["timestamp_ns"], pedestrian_tiebreak=use_pedestrian_masks, visual=visual)
    try:
        camera_workers = 1 if gpu else args.camera_workers
        fusion_scan = adaptive or frustum or temporal is not None or sweeps is not None or mask_recovery is not None

        def current_scan(frame):
            if adaptive and tracker.tracker.policy.vehicle_surface_motion:
                return read_points(frame, with_timing=True)
            return read_points(frame, with_intensity=live and lidar.with_intensity), None

        with ThreadPoolExecutor(max_workers=camera_workers + 1 + int(road_enabled)) as pool:
            for revision, frame in enumerate(frames, 1):
                started = perf_counter()
                if gpu:
                    gpu.used.clear()
                available = frame["cameras"] if infer_camera else []
                if alter_cameras is not None:
                    available = alter_cameras(revision + args.playback_start, available)
                forward = forward_camera(frame, available) if road_enabled and not road_error else None
                # Read a shared scan once, strictly after this frame's playback permit.
                # Leave offline cache hits and single-consumer frames lazy.
                scan = xyz = offsets = None
                if lidar_geometry is not None:
                    scan = read_points(frame, with_intensity=lidar.with_intensity)
                    xyz = scan[:, :3]
                elif live and (forward is not None or fusion_scan):
                    scan, offsets = current_scan(frame)
                    xyz = scan[:, :3]
                    xyz.flags.writeable = False
                prediction = pool.submit(lidar.infer, frame, revision, scan=scan)
                # Schedule the shared decode first. Neither consumer can block its producer.
                pixels = pool.submit(read_calibrated_camera, forward) if forward is not None else None
                road_job = pool.submit(infer_road, frame, forward, pixels, xyz) if pixels is not None else None
                camera_started = perf_counter()
                images = (pixels if camera is forward else None for camera in available)
                detected = [result for result in pool.map(infer_image, available, images) if result is not None]
                camera_ms = (perf_counter() - camera_started) * 1000. if available else 0.
                raw, lidar_hit = prediction.result()
                sensor_ms = (perf_counter() - started) * 1000.
                provider = raw["provider"]
                boxes = decode_boxes(frame, np.asarray(raw["raw"], dtype=float).reshape(-1, 9))
                rejected = lidar_geometry.rejected(frame, xyz, boxes) if lidar_geometry is not None else set()
                lidar_geometry_rejections += len(rejected)
                cameras = [result.camera for result in detected]
                observations = [result.detections for result in detected]
                people = [camera_pedestrians(camera, detections)
                          for camera, detections in zip(cameras, observations, strict=True)]
                previous = history[revision - 1] if two_sweeps else None
                paired = []
                mask_scan_ages = []
                alignment = None
                if previous:
                    pair, pair_hit = lidar.infer(frame, revision + frame_count, previous)
                    pair_hits += pair_hit
                    paired = decode_boxes(frame, np.asarray(pair["raw"], dtype=float).reshape(-1, 9))
                if fusion_scan and xyz is None:
                    scan, offsets = current_scan(frame)
                    xyz = scan[:, :3]
                if adaptive:
                    objects = tracker.update(frame, boxes, cameras, observations, xyz, paired=paired,
                                             point_offsets=offsets)
                    alignment = tracker.alignment
                else:
                    accepted = [box for index, box in enumerate(boxes) if index not in rejected] if rejected else boxes
                    fused = fuse(accepted, cameras, observations)
                    appearance = None
                    if frustum:
                        fused = camera_frusta(xyz, frame["detector_from_lidar"], fused, cameras, observations,
                                              segmenter=segmenter, inspect=True)
                    if sweeps is not None:
                        fused = sweeps.supplement(frame, xyz, fused, cameras, people)
                    if temporal is not None:
                        fused = temporal.supplement(frame, xyz, boxes, fused, cameras, people)
                    if mask_recovery is not None:
                        pairs = vehicle_correspondences(boxes, cameras, observations)
                        alignment = mask_alignment.update(frame["timestamp_ns"], pairs)
                        views = [dict(result.camera, detections=result.masks) for result in detected]
                        mask_hits += sum(result.masks_cached for result in detected)
                        linked = ()
                        if mask_history is not None and any(view["detections"] for view in views):
                            linked = mask_history.for_frame(frame)
                        for sweep in linked:
                            if sweep.path not in mask_inputs:
                                mask_inputs[sweep.path] = (sweep, mask_scan_sources((sweep,))[0])
                        recovered, mask_scan_ages = mask_recovery.recover(
                            frame, xyz, fused, boxes, views, linked, read_points)
                        fused += recovered
                        appearance = describe_pedestrian_boxes(fused, detected)
                    objects = tracker.update(frame, fused, appearance=appearance, camera_inputs=detected)
                    if rejected:
                        # Retire the displayed prediction at a confirmed fixture. Direct measurements
                        # of another object keep their normal association and confidence.
                        near = np.asarray([boxes[i]["center"] for i in rejected])
                        objects = [box for box in objects if not (
                            box["coasting"] and box["class_name"] == "pedestrian" and
                            np.any(np.linalg.norm(near - box["center"], axis=1) < .35))]
                    if sweeps is not None:
                        sweeps.observe_tracks(frame, objects)
                    if temporal is not None:
                        objects = temporal.observe_tracks(frame, objects)
                image_hits = sum(result.cached for result in detected)
                lidar_hits += lidar_hit
                camera_hits += image_hits
                road = None
                road_status = road_error
                road_wait_ms = 0.
                if road_enabled and not road_error and road_job is None:
                    road_status = "No current front camera"
                if road_job:
                    # Only the outstanding part of the parallel road job delays this frame.
                    waiting = perf_counter()
                    try:
                        road = road_job.result()
                        road_status = road_error
                    except Exception as error:
                        print(f"Road inference failed on {frame['frame']}: {error}", flush=True)
                        road_status = "Road inference failed"
                    road_wait_ms = (perf_counter() - waiting) * 1000.
                processing_ms = (perf_counter() - started) * 1000.
                frame_data = dict(type="DrivingPerceptionFrame", schema_version=1, scene=args.scene, frame=frame["frame"],
                                  timestamp_ns=frame["timestamp_ns"], frame_index=frame["index"], objects=objects,
                                  lidar_points=raw["point_count"], camera_views=len(cameras),
                                  camera_views_skipped=len(available) - len(cameras), lidar_ms=raw["model_ms"],
                                  lidar_cached=lidar_hit, camera_cache_hits=image_hits,
                                  processing_ms=processing_ms, live_inference=live)
                if not use_cameras and not live:
                    frame_data["lidar_detections"] = [
                        dict({key: box[key] for key in ("class_name", "center", "confidence")},
                             geometry_rejected=index in rejected) for index, box in enumerate(boxes)]
                if live:
                    frame_data["gpu_models"] = sorted(gpu.used) if gpu else []
                    frame_data["gpu_backend"] = gpu.label if gpu and gpu.used else ""
                    frame_data["lidar_provider"] = provider
                    frame_data["gpu_fallback"] = sorted(gpu.failed) if isinstance(gpu, TensorRTBackend) else []
                if road is not None:
                    frame_data["road"] = road
                elif road_status:
                    frame_data["road_status"] = road_status
                if previous:
                    frame_data.update(previous_scan_ns=previous.age_ns, pair_cached=pair_hit, pair_ms=pair["model_ms"])
                    frame_data["lidar_ms"] += pair["model_ms"]
                if alignment is not None:
                    frame_data["alignment"] = alignment
                if mask_recovery is not None:
                    frame_data["mask_scan_ages_ns"] = mask_scan_ages
                if live or mask_recovery is not None:
                    frame_data["pipeline_timing"] = dict(sensor_ms=sensor_ms, camera_ms=camera_ms,
                                                         lidar_startup_ms=lidar.startup_ms,
                                                         road_wait_ms=road_wait_ms,
                                                         fusion_tracking_ms=max(0., processing_ms - sensor_ms - road_wait_ms),
                                                         mask_max_ms=max((item.mask_ms for item in detected), default=0.))
                if offline:
                    buffered.append((frame_data, people))
                else:
                    collect_gaps(frame, cameras, people, objects)
                    atomic_json(folder / f"{frame['index']}.json", frame_data)
                print(f"Perception {revision}/{frame_count}", flush=True)
        if offline:
            print("Refining recorded tracks…", flush=True)
            started = perf_counter()
            refined, refinement = tracker.refine(frames, read_points)
            refinement["refinement_ms"] = (perf_counter() - started) * 1000.
            if detail is not None:
                tracker.provenance["detail_inference"] = detail.stats()
            for index, (frame, (row, people), tracks) in enumerate(zip(frames, buffered, refined, strict=True)):
                started = perf_counter()
                objects = tracker.for_display(frame, tracks, read_points(frame))
                row["objects"] = [b for b in objects if "surface_review" not in b]
                if detail is not None:
                    row["untracked_pedestrians"] = tracker.untracked(index, frame)
                if len(row["objects"]) != len(objects):
                    row["review_candidates"] = [b for b in objects if "surface_review" in b]
                collect_gaps(frame, frame["cameras"], people, row["objects"])
                row["processing_ms"] += (perf_counter() - started) * 1000. + refinement["refinement_ms"] / frame_count
                atomic_json(folder / f"{frame['index']}.json", row)
        if file_sha256(args.recording) != manifest_hash:
            raise ValueError("The recording manifest changed during analysis.")
        if two_sweeps and scan_sources(history) != pair_sources:
            raise ValueError("A previous LiDAR sweep changed during analysis.")
        if mask_inputs and mask_scan_sources([sweep for sweep, _ in mask_inputs.values()]) != [
                source for _, source in mask_inputs.values()]:
            raise ValueError("A LiDAR sweep used by RF-DETR changed during analysis.")
        if infer_camera is not None:
            atomic_json(args.output / "pedestrian-label-gaps.json", dict(type="DrivingPedestrianLabelGaps", schema_version=1,
                scene=args.scene, manifest_sha256=manifest_hash, camera_model=args.camera_model, rows=pedestrian_gaps))
        atomic_json(args.output / "report.json", dict(type="DrivingPerception", schema_version=1, scene=args.scene,
                                                      dataset=first["dataset"], manifest_sha256=manifest_hash,
                                                      frames=frame_count, live_inference=live, accelerator=mode,
                                                      engine_setup=gpu.setup if isinstance(gpu, TensorRTBackend) else {},
                                                      lidar="CenterPoint tiny" if lidar_model == "tiny" else "TransFusion LiDAR v2.1", provider=provider,
                                                      lidar_weights_sha256=lidar.key["weights_sha256"], camera=camera_key,
                                                      scan_pairs=pair_sources, pair_cache_hits=pair_hits,
                                                      lidar_cache_hits=lidar_hits, camera_cache_hits=camera_hits,
                                                      camera_model=args.camera_model, camera_offset_limit_ms=75,
                                                      lidar_geometry_rejections=lidar_geometry_rejections,
                                                      vision_tracking=dict(method=pipeline.vision, **vars(visual.stats)) if visual else None,
                                                      minimum_lidar_score=LIDAR_SCORE, recovery_lidar_score=minimum,
                                                      camera_score=None if adaptive else CAMERA_SCORE,
                                                      causal_pedestrian_sweeps=sweeps is not None, temporal_fusion=temporal is not None,
                                                      pedestrian_mask_model=mask_model.identity if use_pedestrian_masks else None,
                                                      pedestrian_mask_additions=mask_recovery.counts if use_pedestrian_masks else None,
                                                      pedestrian_appearance=appearance_settings,
                                                      mask_cache_hits=mask_hits,
                                                      mask_scan_inputs=[source for _, source in mask_inputs.values()],
                                                      frustum_segmentation="grabcut" if segmenter is not None else None,
                                                      offline_refinement=refinement,
                                                      vehicle_links=tracker.tracker.vehicle_memory.recovered if vehicle_appearance else None,
                                                      fusion_provenance=tracker.provenance if adaptive else None))
    finally:
        lidar.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--python-root", required=True, type=Path)
    parser.add_argument("--detector-config", required=True, type=Path)
    parser.add_argument("--native-dir", required=True, type=Path)
    parser.add_argument("--camera-model", choices=tuple(PIPELINES), default="yolox_s")
    parser.add_argument("--road-models", type=Path, help="Run forward road inference during playback")
    parser.add_argument("--korean-road", action="store_true")
    parser.add_argument("--access-lane", action="store_true", help="Use ACCESS Lab for lane paint during live playback")
    parser.add_argument("--rf-detr-weights", type=Path)
    parser.add_argument("--inference-cache", type=Path)
    parser.add_argument("--accelerator", choices=("auto", "cpu", "tensorrt"), default="auto",
                        help="Live mode only. Explicit TensorRT stops on acceleration failure.")
    parser.add_argument("--lidar-threads", type=int, choices=range(9), default=2, help="0 for automatic live allocation")
    parser.add_argument("--camera-workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--playback-permits", type=Path)
    parser.add_argument("--playback-start", type=int, default=0)
    args = parser.parse_args()
    if not args.lidar_threads and args.playback_permits is None:
        parser.error("Automatic thread allocation requires live playback.")
    if args.limit is not None and args.limit < 1:
        parser.error("The frame limit must be positive.")
    if args.playback_start < 0 or (args.playback_start and args.playback_permits is None):
        parser.error("A playback start position requires playback permissions.")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        run(args)
    except (ImportError, OSError, EOFError, ValueError, KeyError, RuntimeError) as error:
        sys.exit(f"Driving perception: {error}")
