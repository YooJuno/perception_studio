"""Run the pinned SpatialHub FoundationPose adapter on one registered RGB-D frame."""

import contextlib
from importlib.metadata import version
import json
import platform
import struct
import sys
import time
from pathlib import Path

from foundationpose_assets import VERSION, provenance, verify_assets


def register(config, directory, mask_png=b""):
    started = time.perf_counter()
    import cv2
    import moderngl
    import numpy as np
    from spatialhub.models.foundationpose import FoundationPose
    from spatialhub.utils.mesh import center_mesh, load_mesh, scale_mesh

    if version("spatialhub") != VERSION:
        raise ValueError(f"Reinstall FoundationPose with SpatialHub {VERSION}")
    verify_assets(directory)

    def read_image(key, flags):
        image = cv2.imdecode(np.fromfile(config[key], dtype=np.uint8), flags)
        if image is None:
            raise ValueError(f"Cannot read the {key} image")
        return image

    rgb = cv2.cvtColor(read_image("color", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    depth = read_image("depth", cv2.IMREAD_UNCHANGED).astype(np.float32)
    depth *= config["depth_scale_m"]
    depth[~np.isfinite(depth) | (depth <= 0)] = 0
    candidate = (cv2.imdecode(np.frombuffer(mask_png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                 if mask_png else read_image("mask", cv2.IMREAD_GRAYSCALE))
    if candidate is None:
        raise ValueError("Cannot decode the selected FoundationPose mask")
    mask = candidate > 0
    if rgb.shape[:2] != depth.shape or mask.shape != depth.shape:
        raise ValueError("FoundationPose needs color, depth and mask registered on the same pixel grid")

    # SpatialHub registers in its centered mesh frame. Compose the offset to recover the BOP CAD frame.
    mesh = load_mesh(config["model"])
    scale = config["model_scale_m"]
    _, offset = center_mesh(scale_mesh(mesh.copy(), model_unit=scale))
    camera = np.asarray(config["camera_matrix"], dtype=np.float32)
    options = {"backend": "egl"} if platform.system() == "Linux" else {}
    context = moderngl.create_standalone_context(require=330, **options)
    try:
        with FoundationPose(
            intrinsics=camera,
            model=mesh,
            model_unit=scale,
            providers=["CPUExecutionProvider"],
            glctx=context,
            refinenet_onnx_path=directory / "refine_net.onnx",
            scorenet_onnx_path=directory / "score_net.onnx",
        ) as estimator:
            inference_started = time.perf_counter()
            result = estimator.register(rgb, depth, mask, iteration=5)
            seconds = time.perf_counter() - inference_started
            if estimator.current_pose is None:
                raise ValueError("Too few valid masked depth pixels after filtering for FoundationPose")
            pose = np.asarray(result.pose, dtype=np.float64).reshape(4, 4).copy()
            pose[:3, 3] += pose[:3, :3] @ offset
            return {
                "T_camera_object": pose.tolist(),
                "backend": f"SpatialHub {VERSION} · ONNX Runtime CPU",
                "provenance": {**provenance(), "runtime": "onnxruntime", "runtime_version": version("onnxruntime")},
                "renderer": context.info["GL_RENDERER"],
                "depth_inlier_score": float(result.scores[0]),
                "hypotheses": len(estimator.rot_grid),
                "refinement_iterations": 5,
                "register_ms": seconds * 1000,
                "elapsed_ms": (time.perf_counter() - started) * 1000,
            }
    finally:
        context.release()


def main():
    output = sys.stdout.buffer
    try:
        def read_exact(size):
            data = sys.stdin.buffer.read(size)
            if len(data) != size:
                raise ValueError("Truncated FoundationPose request")
            return data

        size, = struct.unpack("<I", read_exact(4))
        if not 0 < size <= 65_536:
            raise ValueError("Invalid FoundationPose request size")
        request = json.loads(read_exact(size))
        mask_size = request.get("mask_png_bytes", 0)
        if not isinstance(mask_size, int) or not 0 <= mask_size <= 16_000_000:
            raise ValueError("Invalid FoundationPose mask size")
        mask_png = read_exact(mask_size)
        with contextlib.redirect_stdout(sys.stderr):
            result = register(request, Path(sys.argv[1]), mask_png)
        payload = json.dumps(result, allow_nan=False).encode()
    except Exception as error:
        payload = json.dumps({"error": str(error)}).encode()
    output.write(struct.pack("<I", len(payload)) + payload)
    output.flush()


if __name__ == "__main__":
    main()
