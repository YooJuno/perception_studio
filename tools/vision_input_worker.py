"""Add prepared recording operations to the pinned Vision Studio worker."""

from collections import OrderedDict
from contextlib import redirect_stdout, suppress
from itertools import islice
import json
from pathlib import Path
import sys

import cv2
import numpy as np

if __package__:
    from .driving_inference_cache import source_revision
else:
    from driving_inference_cache import source_revision


class SceneDetectionCache:
    """Reuse rendered 2D detections for recently viewed frames of each model."""

    LIMIT = 24 * 1024 * 1024

    def __init__(self):
        self.frames = OrderedDict()
        self.size = 0

    def detect(self, engine, request):
        path = Path(request["current"]).resolve(strict=True)
        revision = source_revision(path)
        key = (*revision, request.get("detector", "yolox_s"), request.get("detector_directory", ""))
        if key in self.frames:
            metadata, pixels = self.frames[key]
            self.frames.move_to_end(key)
            return {**metadata, "info": {**metadata["info"], "cache_hit": True}}, pixels

        metadata, pixels = scene_camera(engine, {**request, "current": str(path)})
        if source_revision(path) != revision:
            raise ValueError(f"The camera image changed during inference: {path.name}")
        if pixels is not None and len(pixels) <= self.LIMIT:
            while self.size + len(pixels) > self.LIMIT:
                _, (_, evicted) = self.frames.popitem(last=False)
                self.size -= len(evicted)
            self.frames[key] = metadata, pixels
            self.size += len(pixels)
        return metadata, pixels


def mapping_input(source, request):
    index = request.get("index")
    if source is None or type(index) is not int or not 0 <= index < source.count:
        raise ValueError("Choose a frame from the open mapping recording")
    width = request.get("preview_width", 960)
    if type(width) is not int or not 320 <= width <= 1920:
        raise ValueError("Preview width must be an integer between 320 and 1920")

    view = request["view"]
    if view == "mapping_rgbd":
        if getattr(source, "dataset_format", "") != "rgbd_mapping":
            raise ValueError("Open a registered RGB-D recording to view measured depth")
        left, depth, _, _ = source.reader.read(index)
        valid = np.isfinite(depth) & (depth > 0)
        levels = np.clip(np.where(valid, depth, 0) * (255 / 6), 0, 255).astype(np.uint8)
        right = cv2.applyColorMap(levels, cv2.COLORMAP_TURBO)
        right[~valid] = 0
        labels = ["RGB camera", "Depth (0–6 m)"]
    else:
        if not getattr(source, "stereo_mapping_supported", False):
            raise ValueError("Open a calibrated stereo recording to view both cameras")
        left, _ = source.frame(index)
        right, metadata = source.secondary_frame(index)
        if not metadata.get("available") or right is None:
            raise ValueError("There is no right camera image for this recording frame")
        labels = ["Left camera", "Right camera"]

    height = left.shape[0]
    if right.shape != left.shape:
        raise ValueError("The mapping input images do not share the same dimensions")
    panel_width = min(left.shape[1], (width - 4) // 2)
    panel_height = max(1, round(height * panel_width / left.shape[1]))
    if panel_width != left.shape[1]:
        size = (panel_width, panel_height)
        left = cv2.resize(left, size, interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, size, interpolation=cv2.INTER_NEAREST if view == "mapping_rgbd" else cv2.INTER_AREA)
    separator = np.zeros((panel_height, 4, 3), dtype=np.uint8)
    pixels = cv2.cvtColor(np.concatenate((left, separator, right), axis=1), cv2.COLOR_BGR2RGBA)
    return {"view": view, "index": index, "timestamp_ns": source.timestamp_ns(index), "input_panels": labels,
            "width": pixels.shape[1], "height": pixels.shape[0], "image_bytes": pixels.nbytes}, pixels.tobytes()


def close_source(source):
    if hasattr(source, "close"):
        with suppress(Exception):
            source.close()


def live_mapping_preview(workbench):
    session = workbench.session
    cloud_size = len(session.cloud.cells)
    max_preview_points = 4000
    point_stride = max(1, (cloud_size + max_preview_points - 1) // max_preview_points)
    points = [{"position": point.tolist(), "color_rgb": np.rint(color).astype(np.uint8).tolist()}
              for point, color, _ in islice(session.cloud.cells.values(), 0, None, point_stride)]
    accepted = [pose for pose in session.poses if pose["pose_valid"]]
    max_preview_segments = 500
    pose_stride = max(1, (len(accepted) - 1 + max_preview_segments - 1) // max_preview_segments)
    path = accepted[::pose_stride]
    if accepted and path[-1] is not accepted[-1]:
        path.append(accepted[-1])
    lines = [{"start": first["position"], "end": second["position"], "color_rgb": [70, 230, 140]}
             for first, second in zip(path, path[1:])]
    report = {**workbench.state["report"], "processed_frames": len(session.poses),
              "next_frame": session.next_frame, "accepted_poses": len(accepted), "pose_count": len(accepted),
              "last_pose": accepted[-1] if accepted else None, "cloud_points": cloud_size,
              "cloud_voxel_size_m": session.cloud.voxel_size_m, "landmark_count": len(session.landmarks),
              "grid_status": None, "exports": dict(session.exports)}
    report.pop("preview_frame", None)
    report.pop("localization", None)
    return {"kind": "rgbd_mapping", "preview_kind": "live_mapping", "report": report,
            "primitives": {"frame_id": session.frame_id, "units": "meters",
                           "boxes": [], "lines": lines, "points": points}}


def mapping_camera_preview(session):
    from studio_core import read_image

    pose = session.poses[-1]
    source = session.source
    stereo = getattr(source, "stereo", None)
    image = stereo.read(pose["frame"]) if stereo is not None else read_image(source.paths[pose["frame"]][0])
    if image is None or image.shape != (source.height, source.width, 3):
        raise ValueError("The mapping camera image could not be decoded")
    scale = min(1., 640 / source.width, 360 / source.height)
    if scale < 1.:
        image = cv2.resize(image, (max(1, round(source.width * scale)), max(1, round(source.height * scale))),
                           interpolation=cv2.INTER_AREA)
    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
    frame = {"index": pose["frame"], "timestamp_ns": pose["timestamp_ns"],
             "camera": "Left camera" if stereo is not None else "RGB camera"}
    return frame, rgba


def prepared_frame(engine, base_engine, request):
    from studio_workbench import Workbench

    path = Path(request["path"]).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        raise ValueError("Choose a recorded camera image")
    scene = request.get("scene")
    if scene is not None and not isinstance(scene, str):
        raise ValueError("Choose a SceneSnapshot file")
    identity = request.get("scene_identity")
    if scene and not isinstance(identity, dict):
        raise ValueError("The prepared scene needs its recording frame identity")

    runtime = base_engine()
    staged_workbench = Workbench()
    try:
        opened, _ = runtime.handle({"op": "open", "path": str(path)})
        if opened["source"]["count"] != 1:
            raise ValueError("The prepared camera path must open exactly one image")
        frame, pixels = runtime.handle({"op": "frame", "index": 0, "overlays": True})
        width, height, size = (frame[key] for key in ("width", "height", "image_bytes"))
        if (pixels is None or width <= 0 or height <= 0 or len(pixels) != size
                or width * height * 4 != size or size > 64 * 1024 * 1024):
            raise ValueError("The prepared camera image could not be returned")
        if scene:
            staged_workbench.handle({"action": "scene_open", "path": scene})
            report = staged_workbench.state["report"]
            fields = ("scene_id", "timestamp_ns", "timestamp_domain", "frame_id", "units")
            if (report["frame_id"] != "lidar_flu" or report["units"] != "meters"
                    or any(type(identity.get(key)) is not type(report[key]) or identity[key] != report[key]
                           for key in fields)):
                raise ValueError("The 3D labels do not match the selected recording frame")
            staged_workbench.state["recording_input"] = opened["source"]["input_path"]
        response = {"source": opened["source"], "frame": frame, "workspace": staged_workbench.state,
                    "width": width, "height": height, "image_bytes": size}
        # Check the worker transport's JSON limit before replacing the active frame.
        if len(json.dumps({**response, "ok": True}, allow_nan=False).encode()) > 16 * 1024 * 1024:
            raise ValueError("The prepared scene exceeds the worker response limit")
    except Exception:
        close_source(runtime.source)
        raise

    previous_source = engine.source
    runtime.segmenter = engine.segmenter
    runtime.deeplab_segmenter = engine.deeplab_segmenter
    runtime.extra_models = engine.extra_models
    engine.__dict__.update(runtime.__dict__)
    workbench = getattr(engine, "workbench", staged_workbench)
    workbench.scene = staged_workbench.scene
    workbench.state = staged_workbench.state
    workbench.review = None
    engine.workbench = workbench
    close_source(previous_source)
    return response, pixels



def scene_camera(engine, request):
    """Apply the camera tools to an explicit image in the shared scene."""
    from studio_core import read_image
    from studio_models import get_model, model_status
    from studio_segmentation import PersonSegmentation, colorize, model_path, valid_weights
    from studio_stereo import stereo_depth
    from studio_vision_tools import dense_flow, image_quality

    def image_at(key):
        path = request.get(key)
        if not path:
            return None
        decoded = read_image(Path(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if decoded is None:
            raise ValueError(f"Could not read the {key} camera image")
        return decoded

    view = request["view"]
    image = image_at("current")
    if image is None:
        raise ValueError("The selected frame has no camera image")
    info = {}
    if view == "image_quality":
        info = image_quality(image, image_at("previous"))
    elif view == "optical_flow":
        image, info = dense_flow(image_at("previous"), image, method="dis")
    elif view == "stereo":
        options = request["stereo"]
        right = image_at("right")
        preview, info, _ = stereo_depth(image, right, **options, rectified=True,
                                        num_disparities=min(64, (image.shape[1] - 6) // 16 * 16))
        if info["available"]:
            image = preview
    elif view in {"detection", "segmentation"}:
        model = request.get("detector", "yolox_s") if view == "detection" else "pphumanseg"
        if model not in ("yolox_s", "nanodet", "rfdetr_boxes", "pphumanseg") or (model == "pphumanseg") != (view == "segmentation"):
            raise ValueError("Unknown camera model")
        if model not in engine.extra_models:
            if model == "rfdetr_boxes":
                from driving_rfdetr import RfDetrBoxes
                model_file = Path(request["detector_directory"]) / "rfdetr-seg-nano.onnx"
                if not model_file.is_file():
                    return {"model_to_install": model, "message": "Install RF-DETR Seg Nano to run 2D detection"}, None
                engine.extra_models[model] = RfDetrBoxes(model_file)
            else:
                available = (model_status(model)["available"] if view == "detection"
                             else valid_weights(model_path(model), model))
                if not available:
                    return {"model_to_install": model, "message": "Install the model to process this image"}, None
                engine.extra_models[model] = get_model(model) if view == "detection" else PersonSegmentation()
        result, info = engine.extra_models[model].predict(image)
        if view == "segmentation":
            image, info = colorize(image, result, info)
        else:
            info["count"] = len(result)
            image = image.copy()
            for item in result:
                x0, y0, x1, y1 = np.asarray(item["bbox_xyxy"], int)
                cv2.rectangle(image, (x0, y0), (x1, y1), (88, 224, 255), 2)
                label = f'{item["class_name"]} {item["confidence"]:.2f}'
                cv2.putText(image, label, (max(0, x0), max(15, y0 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (88, 224, 255), 1, cv2.LINE_AA)
    else:
        raise ValueError("Unknown scene camera tool")

    scale = min(1., 1400 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
    return {"info": info, "width": rgba.shape[1], "height": rgba.shape[0], "image_bytes": rgba.nbytes}, rgba.tobytes()


def main():
    worker_root = Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0, str(worker_root))
    import studio_worker

    base_engine = studio_worker.Engine

    class InputPreviewEngine(base_engine):
        def __init__(self):
            super().__init__()
            self.scene_detections = SceneDetectionCache()

        def handle(self, request):
            op = request.get("op")
            if op == "frame" and request.get("view") in {"mapping_rgbd", "mapping_stereo"}:
                return mapping_input(self.source, request)
            if op == "scene_camera":
                if request.get("view") == "detection" and request.get("current"):
                    return self.scene_detections.detect(self, request)
                return scene_camera(self, request)
            if op == "install_model" and request.get("model") == "rfdetr_boxes":
                from driving_rfdetr import weights_path
                with redirect_stdout(sys.stderr):
                    weights_path(Path(request["detector_directory"]))
                return {"ok": True}, None
            if op == "prepared_frame":
                return prepared_frame(self, base_engine, request)
            action = request.get("action") if op == "workbench" else None
            session = getattr(getattr(self, "workbench", None), "session", None)
            previous_poses = len(session.poses) if action in {"mapping_advance", "mapping_step"} and session else None
            try:
                response = super().handle(request)
            finally:
                if previous_poses is not None and len(session.poses) > previous_poses and session.exports:
                    session.exports.clear()
                    self.workbench.state["report"]["exports"] = {}
                    if self.workbench.mapping is not None:
                        self.workbench.mapping["exports"] = {}
            metadata = response[0]
            if action == "mapping_advance" and request.get("preview") is True:
                metadata["workspace"] = live_mapping_preview(self.workbench)
                if request.get("input_preview") is True and self.workbench.session.poses:
                    try:
                        frame, rgba = mapping_camera_preview(self.workbench.session)
                        metadata["workspace"]["mapping_input"] = frame
                        metadata.update(width=rgba.shape[1], height=rgba.shape[0], image_bytes=rgba.nbytes)
                        response = metadata, rgba.tobytes()
                    except (OSError, ValueError, cv2.error) as error:
                        metadata["workspace"]["input_preview_error"] = str(error)
            if action == "scene_open" and request.get("recording_scene") is True:
                metadata["workspace"]["recording_input"] = getattr(self.source, "input_path", None)
            if op in {"open", "demo"} and hasattr(self, "workbench"):
                attached = self.workbench.state.get("recording_input")
                if attached and attached != metadata["source"]["input_path"]:
                    from studio_workbench import Workbench
                    self.workbench = Workbench()
                    metadata["workspace"] = self.workbench.state
            return response

    studio_worker.Engine = InputPreviewEngine
    studio_worker.main()


if __name__ == "__main__":
    main()
