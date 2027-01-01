"""Run the pinned COCO RF-DETR Seg Nano ONNX export on calibrated still images."""

import base64
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np
from scipy.special import expit
from studio_core import read_image


MODEL_URL = ("https://huggingface.co/10sai-studio/rf-detr-seg-nano-onnx/resolve/"
             "c1519ade55213bfb35c8d3bf265430d247e0e341/rfdetr-seg-nano.onnx")
MODEL_SIZE = 136_814_436
MODEL_HASH = "e45a68b8d656a878b0f69eb57588c2e93d50cf7c965eba9ad49103ccb33b7466"
IMAGE_SIZE = 312
MASK_SIZE = 78
IMAGE_SCORE = .30
ROAD_CLASSES = {1: "person", 2: "bicycle", 3: "car", 6: "bus", 8: "truck"}


def weights_path(directory):
    path = Path(directory) / "rfdetr-seg-nano.onnx"
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Preparing RF-DETR Seg Nano…", flush=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        digest = sha256()
        remaining = MODEL_SIZE
        with urlopen(MODEL_URL, timeout=45) as source, pending.open("wb") as output:
            while remaining and (chunk := source.read(min(1024 * 1024, remaining))):
                output.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
            if remaining or source.read(1) or digest.hexdigest() != MODEL_HASH:
                raise ValueError("The downloaded RF-DETR model does not match the pinned export.")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


class RfDetrPedestrians:
    def __init__(self, weights, *, threads=2):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("RF-DETR needs the CPU runtime from tools/requirements/road-cpu.txt.") from error

        if weights.stat().st_size != MODEL_SIZE:
            raise ValueError("RF-DETR Seg Nano has an unexpected model size.")
        digest = sha256()
        with weights.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != MODEL_HASH:
            raise ValueError("RF-DETR Seg Nano does not match the pinned ONNX export.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(weights), sess_options=options, providers=["CPUExecutionProvider"])
        self.identity = dict(model="rfdetr_seg_nano", weights_sha256=MODEL_HASH, url=MODEL_URL,
                             onnxruntime=ort.__version__, opencv=cv2.__version__, minimum_score=IMAGE_SCORE,
                             input_size=IMAGE_SIZE, mask_encoding="float16_le")

    def __call__(self, camera, crop=None, *, image=None):
        width, height = camera["image_size"]
        if image is None:
            image = read_image(Path(camera["image"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None or image.shape[:2] != (height, width):
            raise ValueError(f"Camera image size differs from calibration: {camera['image'].name}")
        if crop is not None:
            left, top, right, bottom = crop
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError("RF-DETR crop is outside the calibrated image.")
            image = image[top:bottom, left:right]
        boxes, logits, masks = self._infer(image, ["dets", "labels", "masks"])
        detections = decode(boxes, logits, masks, image.shape[1::-1])
        if crop is not None:
            for detection in detections:
                detection["bbox_xyxy"] = np.add(detection["bbox_xyxy"], [left, top, left, top]).tolist()
                detection["mask_origin"] = [left, top]
                detection["mask_size"] = list(image.shape[1::-1])
        return detections

    def _infer(self, image, outputs):
        rgb = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)[..., ::-1] / np.float32(255.)
        rgb = (rgb - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
        return self.session.run(outputs, {"input": np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])})


class RfDetrBoxes(RfDetrPedestrians):
    """Use RF-DETR's object boxes as an independent camera detector."""

    def predict(self, image):
        boxes, logits = self._infer(image, ["dets", "labels"])
        result = decode_road_boxes(boxes, logits, image.shape[1::-1])
        return result, {"model": "RF-DETR Seg Nano", "provider": "ONNX Runtime / CPU"}


def decode_road_boxes(boxes, logits, image_size):
    if (boxes.shape != (1, 100, 4) or logits.shape != (1, 100, 91) or
            not np.isfinite(boxes).all() or not np.isfinite(logits).all()):
        raise ValueError("Unexpected RF-DETR Seg Nano output tensors.")
    scores = expit(logits[0])
    classes = np.argmax(scores, axis=1)
    confidence = scores[np.arange(len(classes)), classes]
    result = []
    width, height = image_size
    for query in np.argsort(-confidence, kind="stable"):
        name = ROAD_CLASSES.get(int(classes[query]))
        score = float(confidence[query])
        if name is None or score < IMAGE_SCORE:
            continue
        cx, cy, w, h = boxes[0, query]
        bounds = (np.clip([cx-w*.5, cy-h*.5, cx+w*.5, cy+h*.5], 0., 1.) *
                  [width, height, width, height]).tolist()
        if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
            result.append(dict(class_name=name, confidence=score, bbox_xyxy=bounds))
    return result


def decode(boxes, logits, masks, image_size):
    if (boxes.shape != (1, 100, 4) or logits.shape != (1, 100, 91) or
            masks.shape != (1, 100, MASK_SIZE, MASK_SIZE) or
            not all(np.isfinite(output).all() for output in (boxes, logits, masks))):
        raise ValueError("Unexpected RF-DETR Seg Nano output tensors.")
    top = np.argsort(logits[0], axis=None, kind="stable")[-100:][::-1]
    queries, classes = np.unravel_index(top, logits[0].shape)
    detections = []
    for query in queries[classes == 1]:
        score = float(expit(logits[0, query, 1]))
        if score < IMAGE_SCORE:
            continue
        cx, cy, w, h = boxes[0, query]
        width, height = image_size
        x0, y0, x1, y1 = (np.clip([cx - w*.5, cy - h*.5, cx + w*.5, cy + h*.5], 0., 1.) *
                         [width, height, width, height]).tolist()
        if x1 - x0 < 8. or y1 - y0 < 12.:
            continue
        mask = np.clip(masks[0, query], -100., 100.).astype("<f2", copy=False)
        detections.append(dict(class_name="person", confidence=score, bbox_xyxy=[x0, y0, x1, y1],
                               mask=base64.b64encode(mask.tobytes()).decode("ascii")))
    return detections


def mask_pixels(detection, pixels, image_size):
    """Use the export's half-pixel bilinear convention at projected LiDAR pixels."""
    data = base64.b64decode(detection["mask"], validate=True)
    if len(data) != 2 * MASK_SIZE**2:
        raise ValueError("Invalid cached RF-DETR instance mask.")
    mask = np.frombuffer(data, dtype="<f2").astype(np.float32).reshape(MASK_SIZE, MASK_SIZE)
    size = np.asarray(detection.get("mask_size", image_size), dtype=np.float32)
    relative = np.asarray(pixels, dtype=np.float32) - np.asarray(detection.get("mask_origin", (0, 0)), dtype=np.float32)
    xy = (relative + .5) * (MASK_SIZE / size) - .5
    # OpenCV's remap dimensions are signed shorts; project dense scans in bounded batches.
    result = np.empty(len(xy), dtype=bool)
    for start in range(0, len(xy), 16_000):
        end = start + 16_000
        batch = xy[start:end]
        result[start:end] = cv2.remap(mask, batch[:, 0].reshape(-1, 1), batch[:, 1].reshape(-1, 1),
                                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel() > 0.
    return result & ((relative >= 0.) & (relative < size)).all(axis=1)
