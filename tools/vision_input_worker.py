"""Add a recorded mapping-input preview to the pinned Vision Studio worker."""

from pathlib import Path
import sys

import cv2
import numpy as np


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


def main():
    worker_root = Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0, str(worker_root))
    import studio_worker

    class InputPreviewEngine(studio_worker.Engine):
        def handle(self, request):
            if request.get("op") == "frame" and request.get("view") in {"mapping_rgbd", "mapping_stereo"}:
                return mapping_input(self.source, request)
            return super().handle(request)

    studio_worker.Engine = InputPreviewEngine
    studio_worker.main()


if __name__ == "__main__":
    main()
