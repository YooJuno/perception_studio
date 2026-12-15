"""Review MapTR vectors by capture using the original buffered Chamfer scorer."""

import argparse
from collections import Counter
from functools import partial
import importlib.util
import json
from pathlib import Path
import re
import signal
import ssl
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .fusion_comparison import read_json, sha256, write_json
    from .nuscenes_download import cancel, install_lock
    from .research_results import records
    from .spatial_retrieval_inputs import download, MAP_REPOSITORY, MAP_REVISION
else:
    from fusion_comparison import read_json, sha256, write_json
    from nuscenes_download import cancel, install_lock
    from research_results import records
    from spatial_retrieval_inputs import download, MAP_REPOSITORY, MAP_REVISION

CLASSES = ("divider", "ped_crossing", "boundary")
THRESHOLDS = (0.5, 1.0, 1.5)
POINTS = 100
LIMITS = (-15, -30, 15, 30)
SCORER_FILE = "projects/mmdet3d_plugin/datasets/map_utils/tpfp_chamfer.py"
SCORER_SHA256 = "fd43601098748b7a851221f10b205cd9205da0d97daa016bec200820063bda97"
TOKEN = re.compile(r"[a-f0-9]{32}")


def original_scorer(cache):
    try:
        import shapely
        from shapely.strtree import STRtree
    except ImportError as error:
        raise RuntimeError("Install Shapely in the Perception Studio Python environment for vector map evaluation.") from error
    cache.mkdir(parents=True, exist_ok=True)
    source = cache / ("maptr_chamfer_" + MAP_REVISION + ".py")
    with install_lock(cache / ".maptr-chamfer.lock"):
        url = f"https://raw.githubusercontent.com/SpatialRetrievalAD/Online-Mapping/{MAP_REVISION}/{SCORER_FILE}"
        import certifi
        download(url, source, SCORER_SHA256, ssl_context=ssl.create_default_context(cafile=certifi.where()))
        spec = importlib.util.spec_from_file_location("original_maptr_chamfer", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    if int(shapely.__version__.split(".")[0]) >= 2:
        # The original scorer expects geometry objects from STRtree.query, as in Shapely 1.
        class GeometryTree:
            def __init__(self, geometry):
                self.geometry = geometry
                self.tree = STRtree(geometry)

            def query(self, region):
                return (self.geometry[index] for index in self.tree.query(region))

        module.STRtree = GeometryTree
    return partial(module.custom_polyline_score, linewidth=2., metric="chamfer"), shapely.__version__


def index_samples(rows):
    index = {}
    for row in rows:
        token = row["sample_token"]
        if not isinstance(token, str) or not TOKEN.fullmatch(token) or token in index:
            raise ValueError("Expected unique nuScenes sample tokens")
        index[token] = row
    return index


def vectors(row, prediction):
    result = []
    if not isinstance(row["vectors"], list) or len(row["vectors"]) > 2000:
        raise ValueError("Expected a list of at most 2,000 MapTR vectors per frame")
    for vector in row["vectors"]:
        kind = vector["type"]
        raw = np.asarray(vector["pts"])
        if (type(kind) is not int or not 0 <= kind < len(CLASSES) or vector["cls_name"] != CLASSES[kind]
                or raw.shape != (vector["pts_num"], 2) or not 2 <= len(raw) <= 2000
                or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all() or np.max(np.abs(raw)) > 500):
            raise ValueError(f"Invalid MapTR vector in sample {row['sample_token']}")
        item = {"class_id": kind, "points": raw.tolist(), "matches": [False] * len(THRESHOLDS)}
        if prediction:
            score = vector["confidence_level"]
            if type(score) not in (float, int) or not 0 <= score <= 1:
                raise ValueError("MapTR confidence must be between zero and one")
            item["score"] = score
        result.append(item)
    return result


def sample_line(points, preserve_samples=False):
    from shapely.geometry import LineString

    line = LineString(points)
    if preserve_samples and len(points) == POINTS:
        return points
    return [list(line.interpolate(distance).coords[0]) for distance in np.linspace(0, line.length, POINTS)]


def match_frame(predictions, targets, scorer):
    for kind in range(len(CLASSES)):
        prediction = [vector for vector in predictions if vector["class_id"] == kind]
        target = [vector for vector in targets if vector["class_id"] == kind]
        if not prediction or not target:
            continue
        sampled = [np.asarray([sample_line(vector["points"], preserve_samples=(group is prediction))
                               for vector in group]) for group in (prediction, target)]
        scores = scorer(*sampled)
        nearest = scores.argmax(axis=1)
        distance = -scores[np.arange(len(prediction)), nearest]
        order = np.argsort(-np.asarray([vector["score"] for vector in prediction]))
        for i, tolerance in enumerate(THRESHOLDS):
            for position in order:
                gt = target[nearest[position]]
                if distance[position] <= tolerance and not gt["matches"][i]:
                    prediction[position]["matches"][i] = gt["matches"][i] = True


def pooled_scores(frames):
    table = []
    for kind, name in enumerate(CLASSES):
        predicted = [vector for frame in frames for vector in frame["predictions"] if vector["class_id"] == kind]
        reference_count = sum(vector["class_id"] == kind for frame in frames for vector in frame["reference"])
        order = np.argsort(-np.asarray([vector["score"] for vector in predicted]))
        aps = []
        for i in range(len(THRESHOLDS)):
            if not reference_count:
                aps.append(None)
                continue
            matched = np.cumsum([predicted[index]["matches"][i] for index in order], dtype=np.float32)
            recall = np.r_[0., matched / reference_count, 1.]
            precision = np.r_[0., matched / np.arange(1, len(matched) + 1), 0.]
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            aps.append(float(np.sum(np.diff(recall) * envelope[1:])))
        table.append({"class": name, "ap": aps, "predictions": len(predicted), "reference": reference_count})
    valid = [ap for row in table for ap in row["ap"] if ap is not None]
    return {"map": float(np.mean(valid)) if valid else None, "classes": table}


def build_review(recording, predictions, reference, cache, output, model):
    manifest = recording / "frames.jsonl" if recording.is_dir() else recording
    identity = {key: sha256(path) for key, path in
                (("prepared", manifest), ("predictions", predictions), ("reference", reference))}
    captures = index_samples(records(manifest))
    inferred = index_samples(read_json(predictions)["results"])
    labels = index_samples(read_json(reference)["GTs"])
    expected = captures.keys() & labels.keys()
    coverage = inferred.keys() & captures.keys()
    if not coverage or coverage - expected:
        raise ValueError("Evaluated prediction tokens must match both the recording and reference")
    if not model.strip() or len(model) > 160:
        raise ValueError("Provide a map model name up to 160 characters")
    if output.exists():
        raise FileExistsError(f"Choose a new review folder: {output}")
    scorer, shapely_version = original_scorer(cache)
    frames = []
    for token, raw in inferred.items():
        if token not in coverage:
            continue
        frame = captures[token]
        if frame["dataset"] != "nuscenes" or type(frame["timestamp_ns"]) is not int or not TOKEN.fullmatch(frame["frame"]):
            raise ValueError("Expected nuScenes LiDAR keyframes with integer timestamps")
        pred, truth = vectors(raw, True), vectors(labels[token], False)
        match_frame(pred, truth, scorer)
        frames.append({"sample_token": token, "frame": frame["frame"], "scene": frame["scene"],
                       "timestamp_ns": frame["timestamp_ns"], "predictions": pred, "reference": truth})
        if len(frames) == 1 or len(frames) % 10 == 0:
            print(f"Scored {len(frames)} / {len(coverage)} road frames", flush=True)
    counts = Counter(frame["scene"] for frame in frames)
    scene_scores = {scene: pooled_scores([frame for frame in frames if frame["scene"] == scene])
                    for scene in sorted(counts)}
    report = {"type": "VectorMapReview", "schema_version": 1, "model": model.strip(),
              "thresholds_m": THRESHOLDS, "limits_xy_m": LIMITS, "scope": {"samples": len(frames),
              "reference_samples": len(expected), "complete_reference": expected == coverage,
              "scenes": dict(counts)}, "scores": pooled_scores(frames), "scene_scores": scene_scores,
              "source": {"repository": MAP_REPOSITORY, "revision": MAP_REVISION, "scorer_sha256": SCORER_SHA256,
                         "shapely": shapely_version, "sampled_points": POINTS, "sha256": identity}, "frames": frames}
    if any(sha256(path) != identity[key] for key, path in
           (("prepared", manifest), ("predictions", predictions), ("reference", reference))):
        raise ValueError("A vector map evaluation input changed while scoring")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".vector-map-review-", dir=output.parent) as temp:
        staged = Path(temp) / "result"
        staged.mkdir()
        write_json(staged / "report.json", report)
        staged.rename(output)
    return output / "report.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    for path in ("predictions", "reference", "cache", "output"):
        parser.add_argument("--" + path, required=True, type=Path)
    parser.add_argument("--model", default="MapTR")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, cancel)
    try:
        print(build_review(args.recording, args.predictions, args.reference, args.cache, args.output, args.model), flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.exit(1, f"Vector map review: {error}\n")


if __name__ == "__main__":
    main()
