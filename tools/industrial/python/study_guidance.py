"""Evaluate CAD-local virtual TCP goals from recorded BOP views of one capture."""

from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from study_data import bop_pose, bounded, find_image, image, read_json, rigid
from study_neural import digest
from study_progress import checkpoint


MAX_JSON_BYTES = 64 * 1024 * 1024
REFERENCE_POSITION_TOLERANCE_M = .002
REFERENCE_ROTATION_TOLERANCE_DEG = 1.


def read_small_json(path):
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("A JSON input exceeds 64 MiB")
    return read_json(path)


def within_folder(path, root):
    path = path.resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("A BOP input escapes its dataset folder")
    return path


def rotation_error(first, second):
    return float(np.degrees(Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude()))


def position_error(first, second):
    return float(np.linalg.norm(first[:3, 3] - second[:3, 3]))


def consensus(estimates, position_limit, rotation_limit):
    """Average only mutually agreeing estimates. Dataset pose labels are external."""
    sources = sorted(estimates)
    details = {"sources": sources}
    if len(sources) < 2:
        return None, {**details, "status": "unavailable", "reason": "Need two source sensor estimates"}
    pairs = list(combinations((estimates[sensor] for sensor in sources), 2))
    spread_m = max(position_error(first, second) for first, second in pairs)
    spread_deg = max(rotation_error(first, second) for first, second in pairs)
    details.update(estimate_spread_m=spread_m, estimate_spread_deg=spread_deg)
    if spread_m > position_limit or spread_deg > rotation_limit:
        return None, {**details, "status": "rejected", "reason": "Source estimates disagree beyond the fixed limits"}
    matrices = np.asarray([estimates[sensor] for sensor in sources])
    combined = np.eye(4)
    combined[:3, 3] = matrices[:, :3, 3].mean(axis=0)
    combined[:3, :3] = Rotation.from_matrix(matrices[:, :3, :3]).mean().as_matrix()
    return combined, {**details, "status": "estimated"}


def score(pose, estimate, reference, offset, reference_reason):
    if pose is None:
        return estimate.copy()
    tcp = pose @ offset
    estimate = {**estimate, "T_world_object": pose.tolist(), "T_world_tcp": tcp.tolist()}
    if reference is None:
        return {**estimate, "status": "unscored", "reason": reference_reason}
    target = reference @ offset
    return {**estimate, "status": "measured", "position_error_m": position_error(tcp, target),
            "rotation_error_deg": rotation_error(tcp, target), "object_position_error_m": position_error(pose, reference),
            "object_rotation_error_deg": rotation_error(pose, reference)}


def finite_pose(report, key):
    return rigid(np.asarray(report[key], dtype=float))


def bop_camera(root, scene, capture, sensor):
    suffix = "" if sensor == "default" else f"_{sensor}"
    path = within_folder(scene / f"scene_camera{suffix}.json", root)
    camera = read_small_json(path)[str(capture)]
    rotation = camera.get("cam_R_w2c", camera.get("R_w2c"))
    translation = camera.get("cam_t_w2c", camera.get("t_w2c"))
    if rotation is None or translation is None:
        raise ValueError("Need supplied world-to-camera extrinsics")
    return path, camera, np.linalg.inv(bop_pose(rotation, translation))


def bind_report(root, scene, capture, sensor, instance, path, calibration):
    """Bind a saved annotated-mask FoundationPose estimate using its input hashes."""
    report = read_small_json(path)
    if report.get("schema_version") != 1 or report.get("units") != "meters":
        raise ValueError("Expected a saved metric FoundationPose report")
    dataset = report.get("dataset", {})
    fields = {"scene": scene.name, "sensor": sensor, "image": capture, "instance": instance}
    if any(key in dataset and dataset[key] != value for key, value in fields.items()):
        raise ValueError("The report names a different BOP scene, sensor, capture or instance")
    inference, obj = report["inference"], report["object"]
    if obj.get("pose_method") != "foundationpose" or obj.get("accepted") is not True:
        raise ValueError("Need an accepted FoundationPose estimate")
    pose_input = inference["inputs"]
    suffix = "" if sensor == "default" else f"_{sensor}"
    camera_path, camera, world_camera = calibration
    K = np.asarray(camera["cam_K"], dtype=float).reshape((3, 3))
    recorded_K = np.asarray(pose_input["camera_matrix"], dtype=float)
    if (not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0 or recorded_K.shape != (3, 3) or
            not np.allclose(K, recorded_K, rtol=1e-6, atol=1e-8)):
        raise ValueError("The saved pose report used different camera intrinsics")
    depth_scale = float(camera["depth_scale"]) * .001
    if depth_scale <= 0 or not np.isclose(pose_input["depth_scale_m"], depth_scale, rtol=1e-6, atol=0):
        raise ValueError("The saved pose report used a different depth scale")
    paths = {"color": find_image(scene, "rgb", suffix, capture) or find_image(scene, "gray", suffix, capture),
             "depth": find_image(scene, "depth", suffix, capture)}
    input_hashes = {}
    for name, file in paths.items():
        if file is None:
            raise ValueError(f"Missing selected {name} input")
        actual = digest(within_folder(file, root))
        if actual != pose_input["files"][name]["sha256"]:
            raise ValueError(f"The saved report used a different {name} capture")
        input_hashes[name] = actual
    mask_path = within_folder(scene / f"mask_visib{suffix}/{capture:06}_{instance:06}.png", root)
    mask = image(mask_path, cv2.IMREAD_GRAYSCALE) > 0
    mask_hash = sha256(mask.astype(np.uint8).tobytes()).hexdigest()
    if not mask.any() or list(mask.shape) != pose_input["mask_shape"] or mask_hash != pose_input["mask_sha256"]:
        raise ValueError("The saved report does not match the selected annotated object mask")
    input_hashes.update(mask=mask_hash, camera=digest(camera_path))
    if not np.isclose(pose_input["model_scale_m"], .001, rtol=1e-6, atol=0):
        raise ValueError("Expected a BOP CAD model in millimeters")
    name = obj["model"]
    if not re.fullmatch(r"obj_[0-9]{6}\.ply", name):
        raise ValueError("Expected the selected BOP CAD model name")
    obj_id = int(name[4:10])
    recorded_model_hash = pose_input["files"]["model"]["sha256"]
    candidates = (root / folder / name for folder in ("models", "models_cad", "models_eval"))
    if not any(file.is_file() and digest(within_folder(file, root)) == recorded_model_hash for file in candidates):
        raise ValueError("The saved report used different CAD geometry")
    input_hashes["model"] = recorded_model_hash
    expected = dataset.get("object_id")
    if expected is not None and expected != obj_id:
        raise ValueError("The saved report names a different object ID")
    if ("T_base_camera_at_capture" in report and
            not np.allclose(finite_pose(report, "T_base_camera_at_capture"), world_camera, atol=1e-6, rtol=0)):
        raise ValueError("Saved guidance uses a different world-to-camera calibration")
    estimate = world_camera @ finite_pose(obj, "T_camera_object")
    return estimate, obj_id, input_hashes, report.get("recording", {}), inference.get("backend")


def validated_references(root, scene, capture, bound, object_id):
    """Read BOP reference poses after fitting all-view and held-out estimates."""
    if object_id is None:
        return {}, {"status": "unavailable", "reason": "No supplied estimate matches the selected observations"}
    references = {}
    hashes = {}
    for sensor, row in bound.items():
        suffix = "" if sensor == "default" else f"_{sensor}"
        truth = within_folder(scene / f"scene_gt{suffix}.json", root)
        annotation = read_small_json(truth)[str(capture)][row["instance"]]
        if annotation["obj_id"] != object_id:
            raise ValueError("A selected annotated instance belongs to a different CAD object")
        references[sensor] = row["world_camera"] @ bop_pose(annotation["cam_R_m2c"], annotation["cam_t_m2c"])
        hashes[sensor] = digest(truth)
    pairs = list(combinations(references.values(), 2))
    spread_m = max((position_error(first, second) for first, second in pairs), default=0.)
    spread_deg = max((rotation_error(first, second) for first, second in pairs), default=0.)
    if spread_m > REFERENCE_POSITION_TOLERANCE_M or spread_deg > REFERENCE_ROTATION_TOLERANCE_DEG:
        raise ValueError("Selected BOP references do not identify the same stationary part in the same CAD axes")
    return references, {"status": "matched", "position_spread_m": spread_m, "rotation_spread_deg": spread_deg,
                        "files_sha256": hashes}


def summarize(rows, name):
    measured = [row[name] for row in rows if row[name]["status"] == "measured"]
    summary = {"measured": len(measured), "total": len(rows)}
    if measured:
        for key in ("position_error_m", "rotation_error_deg"):
            summary[f"mean_{key}"] = float(np.mean([row[key] for row in measured]))
            summary[f"median_{key}"] = float(np.median([row[key] for row in measured]))
    return summary


def paired(rows, name):
    selected = [row for row in rows if row["single"]["status"] == "measured" and row[name]["status"] == "measured"]
    summary = {"measured": len(selected), "sensors": [row["sensor"] for row in selected]}
    if selected:
        for metric in ("position_error_m", "rotation_error_deg"):
            before = [row["single"][metric] for row in selected]
            after = [row[name][metric] for row in selected]
            summary[f"mean_single_{metric}"] = float(np.mean(before))
            summary[f"mean_consensus_{metric}"] = float(np.mean(after))
            summary[f"improved_{metric}"] = sum(second < first for first, second in zip(before, after))
    return summary


def evaluate_guidance(options, output):
    root = Path(options["root"]).resolve(strict=True)
    scene = within_folder(root / options["scene"], root)
    capture, default_instance = options["image"], options["instance"]
    if type(capture) is not int or not 0 <= capture <= 999999 or type(default_instance) is not int or default_instance < 0:
        raise ValueError("Choose a valid BOP capture and instance")
    offset = finite_pose(options, "T_object_tcp")
    if np.linalg.norm(offset[:3, 3]) > 2.:
        raise ValueError("The virtual CAD-local offset exceeds two meters")
    views = options["views"]
    if not isinstance(views, list) or not 3 <= len(views) <= 8:
        raise ValueError("Choose reports from three to eight sensors of the same capture")
    sensors = [row["sensor"] for row in views]
    if len(set(sensors)) != len(sensors) or not all(re.fullmatch(r"[A-Za-z0-9_-]{1,32}", sensor) for sensor in sensors):
        raise ValueError("Each named sensor must occur once")
    position_limit = bounded(options, "max_position_difference_m", .020, .0001, .2)
    rotation_limit = bounded(options, "max_rotation_difference_deg", 15., .1, 90.)
    selected = {}
    rows = []
    estimates = {}
    identities = set()
    recording_instances = set()
    for view in views:
        sensor = view["sensor"]
        instance = view.get("instance", default_instance)
        row = {"sensor": sensor, "instance": instance, "source_report": str(Path(view["report"]).resolve())}
        rows.append(row)
        checkpoint(f"Binding saved {sensor} pose to the selected BOP observation")
        try:
            if type(instance) is not int or instance < 0:
                raise ValueError("Choose an annotated instance index")
            calibration = bop_camera(root, scene, capture, sensor)
            selected[sensor] = {"instance": instance, "world_camera": calibration[2]}
            path = Path(row["source_report"])
            estimate, object_id, hashes, recording, backend = bind_report(root, scene, capture, sensor, instance, path, calibration)
            report_hash = digest(path)
            identities.add((object_id, hashes["model"]))
            declared = recording.get("object_instance")
            if declared:
                recording_instances.add(declared)
            estimates[sensor] = estimate
            row.update(report_sha256=report_hash, inference_backend=backend, input_sha256=hashes, pose_status="bound")
        except (OSError, ValueError, KeyError, IndexError, TypeError, np.linalg.LinAlgError) as error:
            row.update(pose_status="excluded", reason=str(error))
    if len(identities) > 1 or len(recording_instances) > 1:
        raise ValueError("Saved reports must describe the same CAD geometry and physical instance")
    object_id = next(iter(identities))[0] if identities else None
    all_pose, all_result = consensus(estimates, position_limit, rotation_limit)
    leave_out = {sensor: consensus({name: pose for name, pose in estimates.items() if name != sensor},
                                  position_limit, rotation_limit) for sensor in sensors}

    checkpoint("Scoring virtual TCP goals against BOP annotations")
    try:
        references, reference_validation = validated_references(root, scene, capture, selected, object_id)
    except (OSError, ValueError, KeyError, IndexError, TypeError, np.linalg.LinAlgError) as error:
        references = {}
        reference_validation = {"status": "unavailable", "reason": str(error)}
    for row in rows:
        sensor = row["sensor"]
        reference = references.get(sensor)
        reason = reference_validation.get("reason", row.get("reason", "No matching reference"))
        row["reference_status"] = "available" if reference is not None else "unavailable"
        if reference is not None:
            row["T_world_object_reference"] = reference.tolist()
            row["T_world_tcp_reference"] = (reference @ offset).tolist()
        single = ({"status": "estimated", "sources": [sensor]} if sensor in estimates else
                  {"status": "unavailable", "reason": row.get("reason", reason)})
        row["single"] = score(estimates.get(sensor), single, reference, offset, reason)
        held_pose, held_result = leave_out[sensor]
        row["leave_one_sensor_out"] = score(held_pose, held_result, reference, offset, reason)
        row["all_views"] = score(all_pose, all_result, reference, offset, reason)
    methods = ("single", "leave_one_sensor_out", "all_views")
    summary = {name: summarize(rows, name) for name in methods}
    counts = [result["measured"] for result in summary.values()]
    if all_pose is not None:
        all_result.update(T_world_object=all_pose.tolist(), T_world_tcp=(all_pose @ offset).tolist())
    metrics = {
        "status": "ready" if counts == [len(rows)] * len(counts) else "partial" if any(counts) else "unscored",
        "method": "Virtual TCP guidance from RGB-D estimates of the same capture",
        "object_id": object_id, "capture": capture, "image": capture,
        "scene": scene.relative_to(root).as_posix(), "view_count": len(rows), "measured": summary["single"]["measured"],
        "T_object_tcp": offset.tolist(), "all_views_estimate": all_result, "views": rows, "summary": summary,
        "paired": {name: paired(rows, name) for name in methods[1:]}, "reference_validation": reference_validation,
        "max_position_difference_m": position_limit, "max_rotation_difference_deg": rotation_limit,
        "fit_policy": "Per-sensor estimates in the supplied metric dataset world. All source-pose pairs must agree before averaging translation and rotation. BOP object poses are read after fitting.",
        "score_policy": "Virtual TCP placement relative to a fixed CAD-frame reference offset. A rotated symmetric CAD frame can move this specific TCP target.",
        "holdout_policy": "Sensor holdout within one capture ID. All-view scores reuse every sensor estimate.",
    }
    return metrics, np.empty((0, 3)), np.empty((0, 3))
