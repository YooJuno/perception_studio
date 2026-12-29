"""Pinned CPU models for the optional road scene review. No map annotations as input."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np

if __package__:
    from .driving_road_korean import horizontal_lamp, sign_symbol
    from . import driving_road_text as sign_text
else:
    from driving_road_korean import horizontal_lamp, sign_symbol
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

CONE_MODEL = Model("https://raw.githubusercontent.com/mkrupczak3/Coneslayer/"
                   "ce7400b9bebb634227b09f88a53e37a54fac2479/coneslayer-simplified.onnx", 24_080_902,
                   "67c8dd8922fa793a0577297c8936de1fc5decaebfb7c79c1f9a7aa1542f93faf")
CONE_SCORE = .65
CONE_NMS = .42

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

_KO = "https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx/resolve/5c6f574b8e2230adf4287b33e736d71b9fabd28e/"
KOREAN_MODELS = {
    "text": TEXT_MODELS["text"],
    "ko": Model(_KO + "inference.onnx", 13_418_787,
                "92f0b7785e64fc9090106a241cf4c1eb97472824558272751b88a2a4476d3a08"),
    "ko_alphabet": Model(_KO + "inference.yml", 96_039,
                         "f757fa1c40e99edcf27e9cce879b93eb2a51fa46f5ef39095689b8c37dd75998"),
}

_OCR6 = "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/b8f84f0b80c529de40b4fbb3544b84fa7233a513/"
PLAYBACK_MODELS = {
    "access_lane": Model("https://raw.githubusercontent.com/ACCESSLab/Lane-Detection-using-Segmentation/"
                         "e1a5ddc30a5fd64264c5cb0f2032e630e5823d10/models/new_lane_seg_model.onnx", 5_702_994,
                         "bca433605d2dc8696faa07c1bf2d5c7315ac06d61a18c7465f1ee366323f7fb5"),
    "text_v6": Model("https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/"
                     "28fe5895c24fd108c19eb3e8479f4ab385fbfc62/inference.onnx", 9_880_512,
                     "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e"),
    "ocr_v6": Model(_OCR6 + "inference.onnx", 21_159_378,
                    "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634"),
    "v6_alphabet": Model(_OCR6 + "inference.yml", 150_579,
                         "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1"),
}

# AutowareFoundation/traffic_light_classifier lamp_labels.txt, same revision as the weights.
LAMP_CLASSES = ("green", "left,red", "left,red,straight", "red", "red,right", "red,straight", "unknown",
                "yellow", "red,up_left", "red,right,straight", "red,up_right")
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def model_path(folder, name, *, download=False):
    model = (MODELS | TEXT_MODELS | KOREAN_MODELS | PLAYBACK_MODELS | {"cone": CONE_MODEL})[name]
    path = Path(folder) / (name + (".yml" if name.endswith("alphabet") else ".onnx"))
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


def lamp_class(probabilities):
    """Keep unsupported or compound arrow indications unresolved in the circular lamp UI."""
    if (probabilities.shape != (1, len(LAMP_CLASSES)) or not np.isfinite(probabilities).all() or
            probabilities.min() < 0. or not np.isclose(probabilities.sum(), 1., atol=.0001)):
        raise ValueError("Unexpected traffic light classifier output")
    # This ONNX export already includes its final softmax.
    scores = probabilities[0]
    index = scores.argmax()
    confidence = float(scores[index])
    result = LAMP_CLASSES[index]
    return result, confidence


def visible_lamp(rgb, color, high_score):
    h, w = rgb.shape[:2]
    if min(h, w) < 8 or h < 1.34*w:
        return False
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    xx = (np.arange(w)+.5)/w
    yy = (np.arange(h)[:, None]+.5)/h
    center = (xx >= .16) & (xx <= .84)
    red = ((hue <= 12) | (hue >= 166)) & (sat >= 55) & (val >= 130) & (yy < .42)
    green = (hue >= 38) & (hue <= 100) & (sat >= 68) & (val >= 130) & (yy > .45)
    yellow = (hue >= 13) & (hue <= 37) & (sat > 70) & (val >= 130) & (yy > .30) & (yy < .70)
    needed = max(4., val.size*.007)
    if color == "yellow" and high_score:
        # In a clipped highlight, look for a pale amber core limited to the middle lamp.
        core = center & (yy > .39) & (yy < .61) & (val >= 180) & (hue >= 14) & (hue <= 35) & (sat >= 18)
        if np.sum(core) >= max(9., val.size*.023):
            return True
    active = {"red": red, "green": green, "yellow": yellow}[color]
    return np.count_nonzero(active & center) >= needed


def visible_cyan_lamp(rgb):
    """Find a single circular, cyan-green emitter in the bottom of a vertical head."""
    h, w = rgb.shape[:2]
    if w < 16 or not 1.8 <= h/w <= 4.3:
        return False
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    upper = np.s_[:int(.65*h), int(.17*w):int(.83*w)]
    if np.median(val[upper]) >= 115:
        return False
    bright = (sat >= 90) & (val >= 150)
    competing = bright & ((hue <= 37) | (hue >= 165))
    if np.count_nonzero(competing[upper]) >= .035*w*w:
        return False
    cyan = bright & (hue >= 73) & (hue <= 101)
    components = cv2.morphologyEx(cyan.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(components)
    emitters = [i for i in range(1, len(stats)) if stats[i, cv2.CC_STAT_AREA] >= .12*w*w]
    if len(emitters) != 1:
        return False
    i = emitters[0]
    x, y, dx, dy, _ = stats[i]
    cx, cy = centers[i]
    if not (x > 0 and y+dy < h and x+dx < w and .30*w <= cx <= .70*w and .72*h <= cy <= .91*h
            and .35*w <= dx <= .90*w and .70 <= dx/dy <= 1.35):
        return False
    actual = np.count_nonzero(cyan & (labels == i))
    return actual >= .64*dx*dy


def lamp_decision(probabilities, rgb, classify=None):
    """Read only a vertical, circular lamp. No previous state is carried into the current frame."""
    label, score = lamp_class(probabilities)
    h, w = rgb.shape[:2]
    if min(h, w) < 8:
        return "unknown", score, "small"
    if h < 1.34*w:
        return "unknown", score, "shape"
    if label not in ("red", "green", "yellow", "unknown"):
        return "unknown", score, "arrows"
    if label != "unknown" and score >= .70 and visible_lamp(rgb, label, score >= .94):
        return label, score, "direct"
    # A narrow vertical housing can include a bright sky strip. Recheck the upper red lamp
    # on two nested crops, only in the presence of matching pixels in this original image.
    if (classify is not None and label in ("yellow", "red", "unknown") and h >= 1.5*w and w >= 12
            and not (label == "unknown" and score >= .95) and visible_lamp(rgb, "red", False)):
        confidence = []
        for margin in (.06, .11):
            x, y = round(w*margin), round(h*margin)
            alternate, value = lamp_class(classify(rgb[y:h-y, x:w-x]))
            if alternate != "red" or value < .83:
                break
            confidence.append(value)
        if len(confidence) == 2:
            return "red", min(confidence), "inset"
    # Some LED heads appear cyan in the camera. Require emitter shape and position
    # when the classifier abstains or agrees on green.
    if label in ("green", "unknown") and visible_cyan_lamp(rgb):
        return "green", 0., "cyan_pixels"
    reason = "uncertain" if score < .70 or label == "unknown" else "pixels"
    return "unknown", score, reason


def cone_boxes(rgb, network):
    """Coneslayer probabilities and decoded center/size at the model's 416 pixel input."""
    h, w = rgb.shape[:2]
    regions = [(0, 0, w, h)]
    if min(w, h) >= 416:
        tile_w, tile_h = round(.68*w), round(.68*h)
        regions += [(x, y, tile_w, tile_h) for y in (0, h-tile_h) for x in (0, w-tile_w)]
    boxes, scores = [], []
    for x, y, width, height in regions:
        ratio = 416. / max(width, height)
        rw, rh = round(width*ratio), round(height*ratio)
        left, top = (416-rw)//2, (416-rh)//2
        canvas = np.full((416, 416, 3), 114, np.uint8)
        canvas[top:top+rh, left:left+rw] = cv2.resize(rgb[y:y+height, x:x+width], (rw, rh))
        raw, = network.run(["output"], {"images": nchw(canvas / np.float32(255.))})
        if (raw.shape != (1, 10647, 6) or not np.isfinite(raw).all() or
                raw[0, :, 4:].min() < 0 or raw[0, :, 4:].max() > 1):
            raise ValueError("Unexpected Coneslayer detector output")
        for cx, cy, dx, dy, obj, cls in raw[0, raw[0, :, 4]*raw[0, :, 5] >= CONE_SCORE]:
            a, b = (cx-.5*dx-left)/ratio, (cy-.5*dy-top)/ratio
            c, d = (cx+.5*dx-left)/ratio, (cy+.5*dy-top)/ratio
            # The full image can show a clipped cone. Interior tile edges cannot.
            if (x and a < 2 or y and b < 2 or x+width < w and c > width-2 or
                    y+height < h and d > height-2):
                continue
            a, b, c, d = max(0., a)+x, max(0., b)+y, min(width, c)+x, min(height, d)+y
            if min(c-a, d-b) >= 5.:
                boxes.append([float(a), float(b), float(c-a), float(d-b)])
                scores.append(float(obj*cls))
    keep = cv2.dnn.NMSBoxes(boxes, scores, CONE_SCORE, CONE_NMS)
    hits = []
    for k in keep[:64]:
        x, y, w, h = boxes[k]
        a, b, c, d = map(round, (x, y+.50*h, x+w, y+h))
        hue, saturation, value = cv2.split(cv2.cvtColor(rgb[b:d, a:c], cv2.COLOR_RGB2HSV))
        orange = (hue >= 5) & (hue <= 27) & (saturation >= 62) & (value >= 63)
        # A red lamp can resemble the cone tip. Look for orange across the lower body.
        if np.mean(orange) < .12:
            continue
        hits.append(dict(kind="cone", score=scores[k], bounds=[x, y, x+w, y+h]))
    return hits


def road_session(folder, name, opts, *, download, gpu):
    import onnxruntime as ort
    path = model_path(folder, name, download=download)

    def cpu():
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    return gpu.session(name, path, cpu) if gpu else cpu()


class RoadNetworks:
    def __init__(self, folder, *, download=False, threads=2, read_text=False, korean=False, cones=False, gpu=None):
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
        if cones:
            self.specs["cone"] = CONE_MODEL
        self.korean = korean
        if read_text:
            self.specs.update(KOREAN_MODELS if korean else TEXT_MODELS)
            config = model_path(folder, "ko_alphabet" if korean else "alphabet", download=download)
            self.alphabet = sign_text.vocabulary(config, korean=korean)

        self.models = {name: road_session(folder, name, opts, download=download, gpu=gpu)
                       for name in self.specs if not name.endswith("alphabet")}

    def classify_lamp(self, crop):
        tensor = nchw((cv2.resize(crop, (224, 224)) - MEAN) / STD)
        probabilities, = self.models["lamp"].run(["output"], {"input": tensor})
        return probabilities

    def infer(self, rgb, *, lanes=True):
        h, w = rgb.shape[:2]
        inputs = nchw(cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_LINEAR) / np.float32(255.))
        scores, boxes = self.models["road"].run(["scores", "boxes"], {"pixel_values": inputs})
        hits = decode_objects(scores, boxes, (w, h))
        for hit in hits:
            if hit["kind"] == "signal":
                x, y, r, b = np.rint(hit["bounds"]).astype(int)
                crop = rgb[y:b, x:r]
                if self.korean and crop.shape[1] > crop.shape[0]:
                    hit["state"], hit["state_evidence"] = horizontal_lamp(crop)
                    hit["state_score"] = 0.  # No classifier posterior for a pixel measurement.
                    continue
                hit["state"], hit["state_score"], hit["state_evidence"] = lamp_decision(
                    self.classify_lamp(crop), crop, self.classify_lamp)
            elif "ko" in self.models:
                symbol = sign_symbol(rgb, hit["bounds"], self.models["ko"], self.alphabet)
                if symbol:
                    label = "유턴" if symbol == "uturn" else symbol.split(":")[1]
                    if symbol.startswith("speed:"):
                        label += " KM/H"
                    hit.update(symbol=symbol, reading=label)
                    continue
                words = sign_text.korean_words(rgb, hit["bounds"], self.models["text"], self.models["ko"], self.alphabet)
                if words:
                    hit.update(words=words, reading=words[0])
            elif "ocr" in self.models:
                reading = sign_text.read(rgb, hit["bounds"], self.models["text"], self.models["ocr"], self.alphabet)
                if reading:
                    hit["reading"] = reading
        if "cone" in self.models:
            hits.extend(cone_boxes(rgb, self.models["cone"]))
        if not lanes:
            return hits, None
        tensor, (x, y, nw, nh) = lane_tensor(rgb)
        road, line = self.models["lane"].run(["drive_area_seg", "lane_line_seg"], {"images": tensor})
        if any(a.shape != (1, 2, 640, 640) or not np.isfinite(a).all() for a in (road, line)):
            raise ValueError("Unexpected YOLOP output")
        masks = tuple(np.argmax(a[0, :, y:y+nh, x:x+nw], axis=0).astype(np.uint8) for a in (road, line))
        return hits, masks
