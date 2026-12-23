"""Second-stage association for pedestrians missed by the 3D motion matcher."""
from hashlib import sha256
from tempfile import NamedTemporaryFile
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .camera_cuboid_projection import image_box
    from .fusion_association import match_view
    from .nuscenes_download import tls_context
else:
    from camera_cuboid_projection import image_box
    from fusion_association import match_view
    from nuscenes_download import tls_context


MODEL = "osnet_x0_25_msmt17.onnx"
URL = ("https://huggingface.co/anriha/osnet_x0_25_msmt17/resolve/"
       "1e22b925c70caa5591e9fab3f5540af8484bcad8/" + MODEL)
SHA256 = "e78604f4ccda49b8f41cd0f8f7303800ce75d2361895ebb0729513c1bf53d277"
MODEL_SIZE = 907169
BATCH = 16
MEMORY_NS = 5_000_000_000


def installed_model(path):
    if path is None or not path.is_file() or path.stat().st_size != MODEL_SIZE:
        return None
    data = path.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        return None
    return cv2.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))


def load_model(cache):
    """Called under the same installation lock as the detector weights."""
    path = cache / MODEL
    data = path.read_bytes() if path.is_file() and path.stat().st_size == MODEL_SIZE else b""
    if sha256(data).hexdigest() != SHA256:
        with urlopen(URL, timeout=30, context=tls_context()) as response:
            if not response.geturl().startswith("https://"):
                raise ValueError("Refusing an insecure OSNet download")
            data = response.read(MODEL_SIZE + 1)
        if len(data) != MODEL_SIZE or sha256(data).hexdigest() != SHA256:
            raise ValueError("OSNet model size or checksum mismatch")
        with NamedTemporaryFile(dir=cache, delete=False) as pending:
            temp = Path(pending.name)
            try:
                pending.write(data)
                pending.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    return cv2.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))


def embeddings(net, crops):
    """The fixed ONNX graph expects 16 RGB crops in ImageNet normalization."""
    if not 0 < len(crops) <= BATCH:
        raise ValueError("Expected 1 to 16 pedestrian crops")
    batch = crops + [crops[-1]] * (BATCH - len(crops))
    blob = cv2.dnn.blobFromImages(batch, 1. / 255., (128, 256), swapRB=True)
    blob -= np.array([.485, .456, .406], np.float32)[None, :, None, None]
    blob /= np.array([.229, .224, .225], np.float32)[None, :, None, None]
    net.setInput(blob)
    vectors = net.forward()
    if vectors.shape != (BATCH, 512) or not np.isfinite(vectors).all():
        raise ValueError("Invalid OSNet embedding output")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors[:len(crops)] / np.maximum(norms[:len(crops)], 1.e-8)


def prepare_appearance(frames, net):
    """Extract once per crop. Do not persist images or embeddings in reports or caches."""
    batch = []
    count = 0

    def flush():
        features = embeddings(net, [entry[2] for entry in batch])
        for (destination, key, _), vector in zip(batch, features, strict=True):
            destination[key] = vector
        batch.clear()

    for frame in frames:
        for camera in frame["cameras"]:
            features = camera["person_features"] = {}
            image = None
            width, height = camera["image_size"]
            for detection in camera["detections"]:
                if detection["class_name"] not in ("person", "pedestrian"):
                    continue
                rect = detection["bbox_xyxy"]
                x, y, right, bottom = map(int, rect)
                if (rect[2] - rect[0] < 12 or rect[3] - rect[1] < 24 or
                        x < 0 or y < 0 or right > width or bottom > height):
                    continue
                if image is None:
                    content = Path(camera["image"]).read_bytes()
                    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                    if image is None or image.shape[:2] != (height, width):
                        raise ValueError("Invalid camera image for OSNet")
                crop = cv2.resize(image[y:bottom, x:right], (128, 256))
                batch.append((features, tuple(rect), crop))
                count += 1
                if len(batch) == BATCH:
                    flush()
    if batch:
        flush()
    return count


def person_features(boxes, cameras):
    """Use only admitted camera views. A crop can support a single 3D proposal per view."""
    people = [dict(b, class_name="pedestrian") for b in boxes
              if b["class_name"] in ("pedestrian", "person") and b["confidence"] >= .1]
    if not people:
        return {}
    groups = [[i] for i in range(len(people))]
    best, features = {}, {}
    for camera in cameras:
        if not camera.get("person_features"):
            continue
        projected = [image_box(box, camera) for box in people]
        hits = match_view(people, camera, projected, groups, prefer_above=.35)
        for i, hit in hits.items():
            vector = camera["person_features"].get(tuple(hit["bounds"]))
            quality = hit["score"] * hit["iou"]
            if vector is not None and quality > best.get(i, 0.):
                best[i] = quality
                features[people[i]["id"]] = vector
    return features


class PedestrianMemory:
    """An independent, short-lived appearance gallery for one replay and one scene."""

    def __init__(self):
        self.samples = {}
        self.recovered = 0

    def remember(self, live, stamp, features):
        for track in live:
            if not track.pedestrian or track.last_lidar != stamp:
                continue
            vector = features.get(track.box["id"])
            if vector is None or np.linalg.norm(vector) < 1.e-8:
                continue
            if track.identity in self.samples:
                previous = self.samples[track.identity][1]
                vector = .8 * previous + .2 * vector
                vector /= max(1.e-8, np.linalg.norm(vector))
            self.samples[track.identity] = track, vector, stamp

    def reconnect(self, live, stamp, births, features):
        # Leave every motion association untouched. Only unused strong observations
        # may restore a confirmed identity. No gallery-only predictions are published.
        self.samples = {key: entry for key, entry in self.samples.items() if stamp - entry[2] <= MEMORY_NS}
        missing = [(t, f) for t, f, _ in self.samples.values() if t.confirmed and t.last_lidar < stamp]
        candidates = [j for j, b in enumerate(births) if b["class_name"] == "pedestrian" and b["id"] in features]
        if not missing or not candidates:
            return births
        scores = np.zeros((len(missing), len(candidates)))
        for i, (track, prior) in enumerate(missing):
            # A retired track is still in memory but no longer advanced by the tracker.
            track.predict(stamp)
            dt = (stamp - track.last_lidar) * 1.e-9
            for j, index in enumerate(candidates):
                box = births[index]
                delta = np.subtract(box["center"], track.anchor)
                distance = np.linalg.norm(delta[:2])
                error = np.linalg.norm(np.subtract(box["center"][:2], track.state[:2]))
                if abs(delta[2]) > 1. or distance > 1. + 2.5 * dt or min(error, distance) > 1.2 + .9 * dt:
                    continue
                scores[i, j] = prior @ features[box["id"]]
        # Reject ambiguous look-alikes in either direction before assigning identities.
        valid = np.zeros_like(scores)
        for i, j in zip(*np.nonzero(scores >= .70)):
            alternative = max(np.delete(scores[i], j).max(initial=0.),
                              np.delete(scores[:, j], i).max(initial=0.))
            if scores[i, j] - alternative >= .04:
                valid[i, j] = scores[i, j]
        used = set()
        for i, j in zip(*linear_sum_assignment(valid, maximize=True)):
            if valid[i, j] <= 0:
                continue
            track = missing[i][0]
            if track not in live:
                live.append(track)
            track.observe_lidar(births[candidates[j]])
            used.add(candidates[j])
        self.recovered += len(used)
        return [box for j, box in enumerate(births) if j not in used]
