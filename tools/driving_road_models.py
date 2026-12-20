"""Pinned CPU models for the optional road scene review. No map annotations as input."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np

if __package__:
    from . import driving_road_text as sign_text
else:
    import driving_road_text as sign_text


@dataclass(frozen=True)
class Model:
    url: str
    size: int
    digest: str


MODELS = {
    "lane": Model("https://raw.githubusercontent.com/hustvl/YOLOP/"
                  "8d8f68df318c71f01d6f813c024df646c7d1978f/weights/yolop-640-640.onnx", 35_902_568,
                  "cd66a3e0087a7258ae07768cc02cb742eed93865727ae4c9baf969b8fa190696"),
    "road": Model("https://huggingface.co/tinylens/traffic-sign-light-detector-small/resolve/"
                  "9b97ca091ee62b5c0b28d5377a4569477aac633e/onnx/model.onnx", 17_976_646,
                  "47624161233b880431d1de108f89f254c6aac6bedfd06fdca60c2d3ebedc4fa5"),
    "lamp": Model("https://huggingface.co/AutowareFoundation/traffic_light_classifier/resolve/"
                  "527c4905afd8f1bfcc03253529a105f7fa5a6d36/traffic_light_classifier_mobilenetv2_batch_1.onnx",
                  8_926_508, "455b71b3b20d3a96aa0e49f32714ba50421f668a2f9b9907c30b1346ac8a3703"),
}

_OCR = "https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/resolve/3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b/"
TEXT_MODELS = {
    "text": Model("https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/"
                  "e6f4fa85f00e168c862bc462aebca69eef9b3d3d/inference.onnx", 4_826_518,
                  "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d"),
    "ocr": Model(_OCR + "inference.onnx", 7_848_423,
                 "b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f"),
    "alphabet": Model(_OCR + "inference.yml", 3964,
                      "27e91d0582f40168aa218303c76e184bc78fa7a5d105aad0cfbad8458b441067"),
}

# AutowareFoundation/traffic_light_classifier lamp_labels.txt, same revision as the weights.
LAMP_CLASSES = ("green", "left,red", "left,red,straight", "red", "red,right", "red,straight", "unknown",
                "yellow", "red,up_left", "red,right,straight", "red,up_right")
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def model_path(folder, name, *, download=False):
    model = MODELS[name] if name in MODELS else TEXT_MODELS[name]
    path = Path(folder) / (name + (".yml" if name == "alphabet" else ".onnx"))
    if path.is_file() and path.stat().st_size == model.size and sha256(path.read_bytes()).hexdigest() == model.digest:
        return path
    if not download:
        raise ValueError(f"Missing or invalid {name} model. Install the road models before analysis.")
    print(f"Preparing {name} model", flush=True)
    with urlopen(model.url, timeout=45) as source:
        data = source.read(model.size + 1)
    if len(data) != model.size or sha256(data).hexdigest() != model.digest:
        raise ValueError(f"Unexpected {name} model content.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".partial") as temp:
        pending = Path(temp.name)
    try:
        pending.write_bytes(data)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def nchw(rgb):
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


def lane_tensor(rgb):
    """YOLOP square letterbox. Only the non-padding portion corresponds to the calibrated image."""
    h, w = rgb.shape[:2]
    scale = 640. / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (640 - nw) // 2, (640 - nh) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[y:y+nh, x:x+nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return nchw((canvas - MEAN) / STD), (x, y, nw, nh)


def decode_objects(scores, boxes, size, *, minimum=.40):
    """D-FINE normalized cx,cy,width,height in the directly resized, unpadded image."""
    w, h = size
    if (scores.shape != (1, 300, 2) or boxes.shape != (1, 300, 4) or
            not np.isfinite(scores).all() or not np.isfinite(boxes).all() or
            scores.min() < 0. or scores.max() > 1.):
        raise ValueError("Unexpected sign and signal detector output")
    candidates = []
    for i in np.flatnonzero(scores[0].max(axis=1) >= minimum):
        label = int(scores[0, i].argmax())
        cx, cy, dx, dy = boxes[0, i].astype(float) * (w, h, w, h)
        x, y = max(0., cx-dx/2), max(0., cy-dy/2)
        right, bottom = min(float(w), cx+dx/2), min(float(h), cy+dy/2)
        if min(right-x, bottom-y) < 5 or max(dx/w, dy/h) > .65:
            continue
        candidates.append(dict(kind=("sign", "signal")[label], score=float(scores[0, i, label]),
                               bounds=[x, y, right, bottom]))
    # Reject duplicate queries, including nearly coincident boxes with opposing labels.
    chosen = []
    for hit in sorted(candidates, key=lambda b: -b["score"]):
        if len(chosen) >= 48:
            break
        x, y, r, b = hit["bounds"]
        for other in chosen:
            a, c, u, v = other["bounds"]
            area = max(0., min(u, r) - max(x, a)) * max(0., min(v, b) - max(y, c))
            if area > .40 * ((r-x)*(b-y)+(u-a)*(v-c)-area):
                break
        else:
            chosen.append(hit)
    return chosen


def lamp_state(probabilities, rgb):
    """Keep unsupported or compound arrow indications unresolved in the circular lamp UI."""
    if (probabilities.shape != (1, len(LAMP_CLASSES)) or not np.isfinite(probabilities).all() or
            probabilities.min() < 0. or not np.isclose(probabilities.sum(), 1., atol=.0001)):
        raise ValueError("Unexpected traffic light classifier output")
    # This ONNX export already includes its final softmax.
    scores = probabilities[0]
    index = scores.argmax()
    confidence = float(scores[index])
    result = LAMP_CLASSES[index]
    if confidence < .70 or result not in ("red", "yellow", "green") or min(rgb.shape[:2]) < 8:
        return "unknown", confidence
    # A sign, a dark housing or a rear-facing signal must not get a state from a classifier alone.
    hue, sat, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    color = {"red": (hue <= 12) | (hue >= 166), "yellow": (hue >= 13) & (hue <= 37),
             "green": (hue >= 38) & (hue <= 100)}[result]
    active = color & (sat > 76) & (value >= 125)
    if np.count_nonzero(active) < max(3, active.size * .003):
        return "unknown", confidence
    return result, confidence


class RoadNetworks:
    def __init__(self, folder, *, download=False, threads=2, read_text=False):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError("Install the CPU runtime from tools/requirements/road-cpu.txt.") from e
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.specs = dict(MODELS)
        if read_text:
            self.specs.update(TEXT_MODELS)
            self.alphabet = sign_text.vocabulary(model_path(folder, "alphabet", download=download))
        self.models = {name: ort.InferenceSession(str(model_path(folder, name, download=download)), opts,
                                                 providers=["CPUExecutionProvider"]) for name in self.specs if name != "alphabet"}

    def infer(self, rgb, *, lanes=True):
        h, w = rgb.shape[:2]
        inputs = nchw(cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_LINEAR) / np.float32(255.))
        scores, boxes = self.models["road"].run(["scores", "boxes"], {"pixel_values": inputs})
        hits = decode_objects(scores, boxes, (w, h))
        for hit in hits:
            if hit["kind"] == "signal":
                x, y, r, b = np.rint(hit["bounds"]).astype(int)
                crop = rgb[y:b, x:r]
                tensor = nchw((cv2.resize(crop, (224, 224)) - MEAN) / STD)
                probabilities, = self.models["lamp"].run(["output"], {"input": tensor})
                hit["state"], hit["state_score"] = lamp_state(probabilities, crop)
            elif "ocr" in self.models:
                reading = sign_text.read(rgb, hit["bounds"], self.models["text"], self.models["ocr"], self.alphabet)
                if reading:
                    hit["reading"] = reading
        if not lanes:
            return hits, None
        tensor, (x, y, nw, nh) = lane_tensor(rgb)
        road, line = self.models["lane"].run(["drive_area_seg", "lane_line_seg"], {"images": tensor})
        if any(a.shape != (1, 2, 640, 640) or not np.isfinite(a).all() for a in (road, line)):
            raise ValueError("Unexpected YOLOP output")
        masks = tuple(np.argmax(a[0, :, y:y+nh, x:x+nw], axis=0).astype(np.uint8) for a in (road, line))
        return hits, masks
