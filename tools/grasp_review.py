"""Review GG-CNN grasp proposals against real RGB-D using GraspNet's collision evaluator."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np

if __package__:
    from . import grasp_validation
    from .drivema_review import get
    from .nuscenes_download import install_lock
    from .processing_queue import digest, read_json, write_json
    from .research_source import pinned_checkout
    from .research_torch import cpu_environment
else:
    import grasp_validation
    from drivema_review import get
    from nuscenes_download import install_lock
    from processing_queue import digest, read_json, write_json
    from research_source import pinned_checkout
    from research_torch import cpu_environment


GG_REVISION = "0c50aa7600e8a30d44c5c85cebd6e3394a81f30e"
GRASPNET_REVISION = "280c215129f759ed8649cb4e89fc5dfee55f4f80"
WEIGHTS = {
    "ggcnn": ("465ef506f1fad68cf1ce461fbda3bbe0686ab9ed221e25db8e87b803c9527514", "ggcnn_epoch_23_cornell_statedict.pt"),
    "ggcnn2": ("f71e3575fe70bea6817239f9fad98264af5cfd95dd9bbe69ff4144696f34f972", "epoch_50_cornell_statedict.pt"),
}
SENSORS = ("photoneo", "realsense", "xyz")
FRAME_SIZE = 300
FINGER_HEIGHT_M = .02
INSERTION_M = .03
DEPTH_OPTIONS_M = (.01, .02, .03, .04)
MAX_OPENING_M = .1
APPROACH_M = .05
VOXEL_M = .01
COLLISION_LIMIT = .01


def read_image(path, flags=cv2.IMREAD_UNCHANGED):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"Cannot decode {path.name}")
    return image


def cameras(dataset, demo, captures, instance):
    from scipy.io import loadmat

    metadata = loadmat(demo / "meta.mat")
    result = [{"id": "graspnet-example", "group": "graspnet-example", "sensor": "GraspNet RGB-D",
        "intrinsics": metadata["intrinsic_matrix"], "scale_m": 1. / float(metadata["factor_depth"].item()),
        "depth": demo / "depth.png", "color": demo / "color.png", "mask": demo / "workspace_mask.png"}]
    if dataset is not None:
        scene = dataset / "val" / "000030"
        for capture in captures:
            reference = None
            for sensor in SENSORS:
                info = read_json(scene / f"scene_camera_{sensor}.json")[str(capture)]
                matrix = np.eye(4)
                matrix[:3, :3] = np.asarray(info.get("cam_R_w2c", info.get("R_w2c"))).reshape(3, 3)
                matrix[:3, 3] = np.asarray(info.get("cam_t_w2c", info.get("t_w2c"))) * .001
                # BOP masks use a per-image instance slot. Verify that it denotes
                # the same part in the three calibrated views before comparing.
                label = read_json(scene / f"scene_gt_{sensor}.json")[str(capture)][instance]
                center = np.linalg.solve(matrix[:3, :3], np.asarray(label["cam_t_m2c"]) * .001 - matrix[:3, 3])
                if reference is None:
                    reference = (label["obj_id"], center)
                if reference[0] != label["obj_id"] or np.linalg.norm(center - reference[1]) > .001:
                    raise ValueError("The selected XYZ-IBD slot refers to different parts across cameras")
                name = f"{capture:06}.png"
                color = scene / f"rgb_{sensor}" / name
                if not color.is_file():
                    color = scene / f"gray_{sensor}" / name
                result.append({"id": f"xyzibd-{capture}-{sensor}", "group": f"xyzibd-{capture}", "sensor": sensor,
                    "intrinsics": np.asarray(info["cam_K"]).reshape(3, 3), "scale_m": float(info["depth_scale"]) * .001,
                    "capture": capture, "object_id": label["obj_id"], "world_from_camera": np.linalg.inv(matrix), "depth": scene / f"depth_{sensor}" / name, "color": color,
                    "mask": scene / f"mask_visib_{sensor}" / f"{capture:06}_{instance:06}.png"})
    return result


def install_weights(cache):
    cache.mkdir(parents=True, exist_ok=True)
    with install_lock(cache / ".download.lock"):
        for name, (expected, _) in WEIGHTS.items():
            target = cache / f"{name}.zip"
            if target.is_file() and digest(target) == expected:
                continue
            pending = target.with_suffix(".part")
            get(f"https://github.com/dougsm/ggcnn/releases/download/v0.1/{name}_weights_cornell.zip", pending, 550_000)
            if digest(pending) != expected:
                raise ValueError(f"The official {name} checksum differs")
            pending.replace(target)


def load_graspers(weights):
    import torch
    from models.ggcnn import GGCNN
    from models.ggcnn2 import GGCNN2

    result = {}
    for name, constructor in (("ggcnn", GGCNN), ("ggcnn2", GGCNN2)):
        path = weights / f"{name}.zip"
        expected, member = WEIGHTS[name]
        if digest(path) != expected:
            raise ValueError(f"Use the original {name} Cornell checkpoint")
        with ZipFile(path) as archive:
            [published] = (file for file in archive.namelist() if file.endswith("/" + member))
            state = torch.load(io.BytesIO(archive.read(published)), weights_only=True, map_location="cpu")
        candidate = constructor().eval()
        candidate.load_state_dict(state, strict=True)
        result[name] = candidate
    return result


def unproject(uv, depth, intrinsics):
    homogeneous = np.column_stack([uv, np.ones(len(uv))])
    rays = np.linalg.solve(intrinsics, homogeneous.T).T
    return depth.reshape(-1, 1) * rays


def crop_inputs(depth, mask):
    y, x = np.nonzero(mask)
    if len(y) < 80:
        raise ValueError("The selected object needs enough measured depth for grasp review")
    height, width = depth.shape
    side = min(height, width, max(100, round(max(y.max() - y.min(), x.max() - x.min()) * 1.4)))
    top = int(np.clip((y.max() + y.min() - side) / 2, 0, height - side))
    left = int(np.clip((x.max() + x.min() - side) / 2, 0, width - side))
    crop = depth[top:top+side, left:left+side]
    selection = mask[top:top+side, left:left+side]
    size = (FRAME_SIZE, FRAME_SIZE)
    values = cv2.resize(crop, size, interpolation=cv2.INTER_NEAREST)
    target = cv2.resize(selection.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    return values, target, top, left, side


def geometric_proposals(depth, mask, k, model, limit):
    import torch
    from models.common import post_process_output
    from utils.dataset_processing.grasp import detect_grasps
    from utils.dataset_processing.image import DepthImage

    image, target, top, left, side = crop_inputs(depth, mask)
    prepared = DepthImage(image.copy())
    prepared.inpaint()
    prepared.normalise()
    with torch.inference_mode():
        fields = model(torch.from_numpy(prepared.img[None, None].astype(np.float32)))
        quality, angle, aperture = post_process_output(*fields)
    grasps = detect_grasps(np.where(target, quality, 0.), angle, aperture, no_grasps=limit)
    output = []
    for grasp in grasps:
        y, x = grasp.center
        ratio = side / FRAME_SIZE
        center = (np.asarray([x, y]) + .5) * ratio + np.asarray([left, top]) - .5
        pixel = np.rint(center).astype(int)
        # Only actual registered depth defines a 3D center; inpainting is an input to the network.
        z = depth[pixel[1], pixel[0]]
        if not mask[pixel[1], pixel[0]] or z <= 0:
            continue
        direction = np.asarray([np.cos(grasp.angle), -np.sin(grasp.angle)])
        jaw_offset = .5 * ratio * grasp.length * direction
        across = ratio * .5 * grasp.width * np.asarray([-direction[1], direction[0]])
        jaw_uv = np.stack([center - jaw_offset, center + jaw_offset])
        tips = unproject(jaw_uv, np.repeat(z, 2), k)
        closing = tips[1] - tips[0]
        span = float(np.linalg.norm(closing))
        if not .002 <= span <= MAX_OPENING_M:
            continue
        closing = closing / span
        approach = np.asarray([0., 0., 1.])
        normal = np.cross(approach, closing)
        transform = np.eye(4)
        transform[:3, :3] = np.stack([approach, closing, normal], axis=1)
        transform[:3, 3] = tips.mean(0)
        corners = [jaw_uv[0] - across, jaw_uv[1] - across, jaw_uv[1] + across, jaw_uv[0] + across]
        output.append({"score": float(quality[y, x]), "center_uv": center.tolist(), "corners_uv": np.asarray(corners).tolist(),
                       "jaw_uv": jaw_uv.tolist(), "width_m": span, "camera_from_grasp": transform.tolist()})
    return output


def collision(checker, proposals, transform=None):
    if not proposals:
        return []
    poses = np.asarray([row["camera_from_grasp"] for row in proposals])
    if transform is not None:
        poses = transform @ poses
    group = SimpleNamespace(translations=poses[:, :3, 3], rotation_matrices=poses[:, :3, :3],
        heights=np.full(len(poses), FINGER_HEIGHT_M), depths=np.asarray([row.get("insertion_m", INSERTION_M) for row in proposals]),
        widths=np.asarray([row["width_m"] for row in proposals]))
    colliding, empty, ious = checker.detect(group, approach_dist=APPROACH_M, collision_thresh=COLLISION_LIMIT,
                                             return_empty_grasp=True, return_ious=True)
    return [{"collision": bool(c), "empty": bool(e), "occupied_fraction": float(f),
             "left_finger": float(left), "right_finger": float(right), "palm": float(palm), "approach": float(approach)}
            for c, e, f, left, right, palm, approach in zip(colliding, empty, *ious, strict=True)]


def set_insertions(checker, proposals):
    expanded = [{**row, "insertion_m": depth} for row in proposals for depth in DEPTH_OPTIONS_M]
    metrics = collision(checker, expanded)
    count = len(DEPTH_OPTIONS_M)
    fixed_index = DEPTH_OPTIONS_M.index(INSERTION_M)
    for index, row in enumerate(proposals):
        statuses = metrics[index * count:(index + 1) * count]
        usable = [i for i, status in enumerate(statuses) if not (status["collision"] or status["empty"])]
        chosen = min(usable, key=lambda i: (statuses[i]["occupied_fraction"], abs(DEPTH_OPTIONS_M[i] - INSERTION_M))) if usable else fixed_index
        row["fixed_insertion"] = statuses[fixed_index]
        row["insertion_m"] = DEPTH_OPTIONS_M[chosen]
        row["self"] = statuses[chosen]
        row["insertion_checks"] = [{"insertion_m": depth, **status} for depth, status in zip(DEPTH_OPTIONS_M, statuses)]


def preview(color, output, target=None):
    height, width = color.shape[:2]
    left, top = 0, 0
    if target is not None:
        y, x = np.nonzero(target)
        if len(y):
            crop_width = min(width, max(360, int((x.max() - x.min()) * 2.8)))
            crop_height = min(height, max(320, int((y.max() - y.min()) * 2.8)))
            left = int(np.clip((x.max() + x.min() - crop_width) / 2, 0, width - crop_width))
            top = int(np.clip((y.max() + y.min() - crop_height) / 2, 0, height - crop_height))
            width, height = crop_width, crop_height
    scale = min(1., 1120. / width)
    image = cv2.resize(color[top:top+height, left:left+width], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    (success, buffer) = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        raise ValueError("Cannot encode grasp preview")
    output.write_bytes(buffer.tobytes())
    return [left, top, width, height]


def evaluate(args, gg_source, graspnet_source, weights):
    import torch
    sys.path.insert(0, str(gg_source))
    sys.path.insert(0, str(graspnet_source / "utils"))
    from collision_detector import ModelFreeCollisionDetector

    torch.set_num_threads(4)
    models = load_graspers(weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError("Choose a new grasp review directory")
    with TemporaryDirectory(prefix=".grasp-review-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        if args.all_instances:
            folds = []
            entries = []
            cameras_by_id = {}
            for instance in range(21):
                folder = stage / f"part-{instance}"
                folder.mkdir()
                print(f"Comparing XYZ-IBD instance {instance + 1} / 21", flush=True)
                current = evaluate_part(args, folder, instance, models, graspnet_source, ModelFreeCollisionDetector, cameras_by_id)
                folds.extend(current)
                entries.append({"instance": instance, "summary": grasp_validation.summarize(current),
                                "sha256": digest(folder / "report.json")})
            summary = {"type": "RgbdGraspStudy", "schema_version": 1, "scene": 30, "parts": entries,
                       "captures": args.capture, "summary": grasp_validation.summarize(folds),
                       "models": {kind: grasp_validation.summarize([f for f in folds if f["model"] == kind])
                                  for kind in models}}
            write_json(stage / "report.json", summary)
        else:
            evaluate_part(args, stage, args.instance, models, graspnet_source, ModelFreeCollisionDetector, {})
        stage.rename(args.output)


def prepare_camera(view, detector_type):
    depth = read_image(view["depth"]).astype(np.float32) * view["scale_m"]
    color = read_image(view["color"], cv2.IMREAD_COLOR)
    if depth.ndim != 2 or depth.shape != color.shape[:2] or not np.isfinite(depth).all():
        raise ValueError("Grasp review needs calibrated and registered RGB-D pixels")
    y, x = np.nonzero(depth > 0)
    points = unproject(np.column_stack([x, y]), depth[y, x], view["intrinsics"])
    detector = detector_type(points, voxel_size=VOXEL_M)
    return (depth, color, detector, {key: digest(view[key]) for key in ("depth", "color")},
            view["intrinsics"], view["scale_m"])


def evaluate_part(args, stage, instance, models, graspnet_source, detector_type, cameras_by_id):
    groups = defaultdict(list)
    for view in cameras(args.dataset, graspnet_source / "doc" / "example_data", args.capture, instance):
        # The 21 masks share one depth image and one unmodified GraspNet scene
        # per capture and sensor. Cache those inputs only within this run.
        if view["id"] not in cameras_by_id:
            cameras_by_id[view["id"]] = prepare_camera(view, detector_type)
        depth, color, detector, source_hashes, intrinsics, scale = cameras_by_id[view["id"]]
        if not np.array_equal(intrinsics, view["intrinsics"]) or scale != view["scale_m"]:
            raise ValueError("Camera calibration changed during the grasp study")
        visible = read_image(view["mask"], cv2.IMREAD_GRAYSCALE)
        if visible.shape != depth.shape:
            raise ValueError("The object mask and depth image must be registered")
        mask = (visible > 0) & (depth > 0)
        my, mx = np.nonzero(mask)
        target = unproject(np.column_stack([mx, my]), depth[my, mx], view["intrinsics"])
        name = f"{view['id']}.jpg"
        roi = preview(color, stage / name, mask if view["group"].startswith("xyzibd-") else None)
        for kind, model in models.items():
            proposals = geometric_proposals(depth, mask, view["intrinsics"], model, args.limit)
            set_insertions(detector, proposals)
            row = {"id": view["id"], "model": kind, "sensor": view["sensor"], "preview": name,
                "target": target, "capture": view.get("capture"), "object_id": view.get("object_id"),
                "width": depth.shape[1], "height": depth.shape[0],
                "preview_roi": roi, "intrinsics": view["intrinsics"].tolist(), "depth_scale_m": view["scale_m"],
                "proposals": proposals, "world_from_camera": view.get("world_from_camera"), "collision_detector": detector,
                "sampled_scene_points": len(detector.scene_points), "input_sha256": {**source_hashes, "mask": digest(view["mask"])}}
            groups[(view["group"], kind)].append(row)
        print(f"Reviewed {view['id']}", flush=True)
    folds = []
    for (group, _), views in groups.items():
        if group.startswith("xyzibd-"):
            for view in views:
                folds.extend(grasp_validation.evaluate_source(view, views, collision, DEPTH_OPTIONS_M,
                    INSERTION_M, MAX_OPENING_M, FINGER_HEIGHT_M))
    report = {"schema_version": 1, "type": "RgbdGraspReview", "ggcnn_revision": GG_REVISION,
              "graspnet_revision": GRASPNET_REVISION, "checkpoint_sha256": {model: values[0] for model, values in WEIGHTS.items()},
              "geometry": {"approach_m": APPROACH_M, "fixed_insertion_m": INSERTION_M, "insertion_options_m": DEPTH_OPTIONS_M, "voxel_m": VOXEL_M,
                           "collision_threshold": COLLISION_LIMIT, "jaw_height_m": FINGER_HEIGHT_M}, "views": []}
    for views in groups.values():
        for view in views:
            del view["collision_detector"], view["target"]
            transform = view["world_from_camera"]
            view["world_from_camera"] = transform.tolist() if transform is not None else None
            report["views"].append(view)
    if folds:
        report["instance"] = instance
        report["sensor_validation"] = grasp_validation.report(folds)
    write_json(stage / "report.json", report)
    return folds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--gg-source", type=Path)
    parser.add_argument("--graspnet-source", type=Path)
    parser.add_argument("--weights", type=Path)
    parts = parser.add_mutually_exclusive_group()
    parts.add_argument("--instance", type=int, choices=range(21), default=2)
    parts.add_argument("--all-instances", action="store_true")
    parser.add_argument("--capture", type=int, action="append")
    parser.add_argument("--limit", type=int, choices=range(1, 21), default=6)
    parser.add_argument("--direct", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.capture = args.capture or [0, 12, 25, 37]
    if args.all_instances and not args.dataset:
        parser.error("--all-instances needs XYZ-IBD data")
    if len(args.capture) > 8 or len(set(args.capture)) != len(args.capture) or min(args.capture) < 0:
        parser.error("Choose one to eight distinct nonnegative capture IDs")
    args.cache = args.cache.resolve()
    gg = pinned_checkout(args.cache / "ggcnn", "https://github.com/dougsm/ggcnn.git", GG_REVISION,
                         ("models", "utils"), args.gg_source.resolve() if args.gg_source else None)
    original = pinned_checkout(args.cache / "graspnet", "https://github.com/graspnet/graspnet-baseline.git", GRASPNET_REVISION,
                              ("utils", "doc/example_data"), args.graspnet_source.resolve() if args.graspnet_source else None)
    weights = args.weights or args.cache / "weights"
    if args.weights is None:
        install_weights(weights)
    if args.direct:
        evaluate(args, gg, original, weights)
    else:
        python = cpu_environment(args.cache, f"{GG_REVISION}/{GRASPNET_REVISION}",
                                 ("scikit-image==0.25.2", "open3d==0.19.0", "opencv-python-headless>=4.10,<4.12", "scipy==1.13.1"),
                                 "import torch, open3d, cv2, skimage, scipy.io")
        subprocess.run([python, "-u", __file__, *sys.argv[1:], "--direct", "--gg-source", gg,
                        "--graspnet-source", original, "--weights", weights], check=True)
