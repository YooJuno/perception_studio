"""Send the selected upstream mask engine's results to Studio."""

import json
from pathlib import Path
import struct
import sys
import time

import cv2
import numpy as np

from mask_model_assets import model_provenance, verify_assets
import meta_sam21_assets
from sam21_masks import Sam21Image


def read_exact(count):
    data = sys.stdin.buffer.read(count)
    if len(data) != count:
        raise ValueError("Truncated segmentation request")
    return data


def respond(header, payloads=()):
    data = json.dumps(header, allow_nan=False).encode()
    sys.stdout.buffer.write(struct.pack("<I", len(data)))
    sys.stdout.buffer.write(data)
    for payload in payloads:
        sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


def mask_for_proposal(session, image, proposal):
    x, y, width, height = proposal["bounds"]
    centre_x, centre_y = proposal["seed"]
    pad = max(10, round(max(width, height) * .18))
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(image.shape[1], x + width + pad), min(image.shape[0], y + height + pad)
    crop = image[top:bottom, left:right]
    size = crop.shape[:2][::-1]
    ratio = min(1., 640 / max(size))
    points = np.float32([[[[x-left, y-top], [x+width-1-left, y+height-1-top],
                           [centre_x-left, centre_y-top]]]]) * ratio
    labels = np.float32([[[2, 3, 1]]])
    if ratio < 1:
        crop = cv2.resize(crop, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.)
    logits, scores = session.run(["output_masks", "iou_predictions"],
                                 {"batched_images": rgb, "batched_point_coords": points,
                                  "batched_point_labels": labels})
    order = np.argsort(scores[0, 0])[::-1]
    masks = []
    for index in order:
        mask = (logits[0, 0, index] > 0).astype(np.uint8) * 255
        if mask.shape[::-1] != size:
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        masks.append(mask)
    return [left, top, size[0], size[1]], masks


def encode_masks(bounds, masks, payloads):
    sizes = []
    for mask in masks:
        ok, png = cv2.imencode(".png", mask)
        if not ok:
            raise RuntimeError("Could not encode segmentation output")
        payload = png.tobytes()
        sizes.append(len(payload))
        payloads.append(payload)
    return {"bounds": bounds, "mask_bytes": sizes}


def main():
    mode, directory = sys.argv[1], Path(sys.argv[2])
    started = time.perf_counter()
    try:
        request = json.loads(read_exact(struct.unpack("<I", read_exact(4))[0]))
        image = cv2.imdecode(np.frombuffer(read_exact(request["image_bytes"]), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode segmentation image")
        meta = mode == meta_sam21_assets.MODEL_ID
        sam = meta or mode == "sam2.1-tiny"
        if meta:
            from importlib.metadata import version
            from meta_sam21 import MetaSam21Image

            meta_sam21_assets.verify_assets(directory)
            model = MetaSam21Image(directory, image)
            source = {**meta_sam21_assets.provenance(), "runtime": "pytorch", "runtime_version": version("torch"),
                      "device": "cpu"}
            refine = model.refine
        else:
            try:
                import onnxruntime as ort
            except ImportError as error:
                raise RuntimeError("The mask model requires onnxruntime in the Studio Python environment") from error
            verify_assets(mode, directory)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            source = {**model_provenance(mode), "runtime": "onnxruntime", "runtime_version": ort.__version__, "device": "cpu"}
            if sam:
                model = Sam21Image(ort, options, directory, image)
                refine = model.refine
            else:
                session = ort.InferenceSession(str(directory / "efficientsam_ti.onnx"), sess_options=options,
                                               providers=["CPUExecutionProvider"])

                def refine(proposal):
                    return mask_for_proposal(session, image, proposal)
        payloads = []
        if sam and "point" in request:
            prompted = [dict(encode_masks(bounds, [mask], payloads), predicted_iou=score)
                        for bounds, mask, score in model.point_masks(request["point"])]
            respond({"prompted": prompted, "provenance": source, "worker_ms": 1000 * (time.perf_counter() - started)}, payloads)
            return
        candidates = [encode_masks(*refine(proposal), payloads) for proposal in request["proposals"]]
        discovered = []
        if sam and request.get("discover"):
            discovered = [encode_masks(bounds, [mask], payloads) for bounds, mask in model.discover()]
        respond({"candidates": candidates, "discovered": discovered, "provenance": source,
                 "worker_ms": 1000 * (time.perf_counter() - started)}, payloads)
    except Exception as error:
        respond({"error": str(error)})


if __name__ == "__main__":
    main()
