"""Run the original research checkpoint on a calibrated public stereo pair."""

from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

from fast_foundationstereo_assets import MAX_DISPARITY, MODEL_ID, SOURCE_ROOT, VALID_ITERS, provenance, runtime_python, verify_assets
from study_data import write_ply
from study_progress import checkpoint
from study_runtime import run_isolated


def camera_input(manifest, frame, directory):
    if manifest:
        vision_python = Path(__file__).resolve().parents[3] / "modules" / "vision" / "python"
        sys.path.insert(0, str(vision_python))
        try:
            from studio_extra_sources import StereoSource
            source = StereoSource(manifest)
        finally:
            sys.path.remove(str(vision_python))
        if (not source.timestamps_recorded or frame > source.count):
            raise ValueError("Choose an in-range frame with recorded stereo timestamps")
        i = frame - 1
        left = cv2.cvtColor(source.read(i), cv2.COLOR_BGR2RGB)
        right = cv2.cvtColor(source.secondary_frame(i)[0], cv2.COLOR_BGR2RGB)
        path = Path(source.manifest_path)
        inputs = {"stereo_manifest": str(path), "stereo_manifest_sha256": sha256(path.read_bytes()).hexdigest(),
                  "dataset": source.source_manifest.get("dataset", path.parent.name), "frame": frame,
                  "left_timestamp_ns": source.timestamp_ns(i), "right_timestamp_ns": int(source.right_timestamps_ns[i]),
                  "clock_id": source.clock_id, "rectification": "Vision Studio calibrated stereo"}
        raw = (source.paths[i].read_bytes(), source.right_paths[i].read_bytes())
        k, baseline = source.k, source.baseline_m
    else:
        if frame != 1:
            raise ValueError("The NVIDIA example contains one stereo pair")
        with ZipFile(directory / "source.zip") as archive:
            raw = tuple(archive.read(f"{SOURCE_ROOT}/demo_data/{side}.png") for side in ("left", "right"))
            calibration = np.fromstring(archive.read(f"{SOURCE_ROOT}/demo_data/K.txt").decode("ascii"), sep=" ")
        k, baseline = calibration[:9].reshape(3, 3), float(calibration[9])
        left, right = [cv2.cvtColor(cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                       for image in raw]
        inputs = {"dataset": "NVIDIA Fast-FoundationStereo author example", "frame": 1, "rectification": "author supplied"}
    inputs.update(left_sha256=sha256(raw[0]).hexdigest(), right_sha256=sha256(raw[1]).hexdigest(),
                  rectified_left_sha256=sha256(left.tobytes()).hexdigest(), rectified_right_sha256=sha256(right.tobytes()).hexdigest(),
                  left_intrinsics=k.tolist(), baseline_m=baseline)
    return left, right, k, baseline, inputs


def metric_depth(disparity, k, baseline):
    depth = np.full_like(disparity, np.nan, dtype=np.float32)
    np.divide(float(k[0, 0]) * baseline, disparity, out=depth, where=np.isfinite(disparity) & (disparity > 0))
    depth[(depth < .1) | (depth > 100.)] = np.nan
    return depth


def color_preview(values, low, high):
    valid = np.isfinite(values)
    normalized = np.clip((np.where(valid, values, low) - low) * 255 / max(high - low, 1e-5), 0, 255)
    image = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_TURBO)
    image[~valid] = [255, 0, 255]
    return image


def save_png(path, image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Could not encode the stereo preview")
    path.write_bytes(encoded.tobytes())


def run_fast_foundationstereo(options, output):
    directory = Path(options["model_cache"]).resolve() / MODEL_ID
    python = runtime_python(directory)
    frame = options.get("stereo_frame", 1)
    if type(frame) is not int or frame < 1:
        raise ValueError("Stereo frame must be a positive one-based index")
    if not (directory / "SOURCE.json").is_file() or not python.is_file():
        raise ValueError("Download Fast-FoundationStereo in Dataset Lab before running the study")
    verify_assets(directory)
    checkpoint("Preparing calibrated stereo pair", .15)
    benchmark = options.get("eth3d_case")
    if benchmark is None:
        left, right, k, baseline, inputs = camera_input(options.get("stereo_manifest"), frame, directory)
    else:
        import eth3d_stereo_data
        if options.get("stereo_manifest") or frame != 1:
            raise ValueError("An ETH3D case provides its own original stereo pair")
        data = directory.parent / eth3d_stereo_data.DATASET_ID
        left, right, k, baseline, target, nonoccluded, inputs = eth3d_stereo_data.read_case(data, benchmark)
    with TemporaryDirectory(prefix=".fast-stereo-", dir=output) as temporary:
        request, reply = Path(temporary) / "pair.npz", Path(temporary) / "result.npz"
        np.savez(request, left=left, right=right)
        checkpoint("Running original NVIDIA Fast-FoundationStereo", .35)
        worker = Path(__file__).with_name("fast_foundationstereo_worker.py")
        log = output / "stereo-model.log"
        if run_isolated([python, "-I", worker, directory, "--input", request, "--output", reply], log, 240):
            detail = log.read_text(errors="replace").strip().splitlines()
            raise ValueError("Fast-FoundationStereo failed: " + (detail[-1] if detail else "see " + str(log)))
        with np.load(reply, allow_pickle=False) as result:
            disparity, elapsed = result["disparity"], float(result["inference_ms"])
    checkpoint("Saving stereo disparity and metric point cloud", .8)
    depth = metric_depth(disparity, k, baseline)
    valid = np.isfinite(depth)
    row, column = np.nonzero(valid)
    z = depth[valid]
    if not len(z):
        raise ValueError("No positive metric depth within the 0.1–100 m display range")
    cloud = np.column_stack(((column - k[0, 2]) * z / k[0, 0], (row - k[1, 2]) * z / k[1, 1], z))
    files = {"disparity": "disparity-px.npy", "metric_depth": "depth-m.npy", "point_cloud": "rectified-left.ply"}
    np.save(output / files["disparity"], disparity, allow_pickle=False)
    np.save(output / files["metric_depth"], depth, allow_pickle=False)
    write_ply(output / files["point_cloud"], cloud, left[valid])
    d1, d99 = np.quantile(disparity, [.01, .99])
    z1, z99 = np.quantile(z, [.01, .99])
    rgb_preview = output / "stereo-disparity.png"
    panels = [cv2.cvtColor(item, cv2.COLOR_RGB2BGR) for item in (left, right)]
    panels.append(color_preview(disparity, d1, d99))
    save_png(rgb_preview, np.concatenate(panels, axis=1))
    depth_preview = output / "stereo-depth.png"
    save_png(depth_preview, color_preview(depth, z1, z99))
    metrics = {"method": "NVIDIA Fast-FoundationStereo (CVPR 2026)", "status": "ready", "width": int(depth.shape[1]),
               "height": int(depth.shape[0]), "valid_depth_fraction": float(valid.mean()), "depth_points": int(len(z)),
               "median_depth_m": float(np.median(z)), "median_disparity_px": float(np.median(disparity)),
               "inference_ms": elapsed, "device": "cpu", "precision": "float32", "official_model": provenance(),
               "settings": {"valid_iters": VALID_ITERS, "max_disparity_px": MAX_DISPARITY, "scale": 1.,
                            "volume_backend": "pytorch1", "torch_compile": False, "remove_invisible": False,
                            "depth_range_m": [.1, 100.]}, "files": files,
               "preview_frames": [{"label": f"Stereo frame {frame} · left, right, disparity", "file": str(rgb_preview),
                                   "depth_file": str(depth_preview), "depth_range_m": [float(z1), float(z99)]}]}
    if benchmark is not None:
        metrics["reference_disparity"] = {"case": benchmark, **eth3d_stereo_data.score_disparity(disparity, target, nonoccluded)}
        files.update(reference_disparity="eth3d-reference-disparity-px.npy", nonoccluded_mask="eth3d-nonoccluded.npy")
        np.save(output / files["reference_disparity"], target, allow_pickle=False)
        np.save(output / files["nonoccluded_mask"], nonoccluded, allow_pickle=False)
    return metrics, cloud, np.empty((0, 3)), inputs
