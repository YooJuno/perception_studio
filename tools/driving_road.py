"""Offline road review for a selected calibrated camera. Does not publish object tracks or driving actions."""
import argparse
from base64 import b64decode, b64encode
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np

if __package__:
    from . import driving_road_korean as korean_road
    from . import driving_road_models as models
    from .driving_inference_cache import InferenceCache
    from .driving_perception import atomic_json, load_recording, read_points
    from .driving_road_geometry import fuse, project
    from .driving_road_tracks import observations, write_links
    from .driving_road_pairs import PaintScan, write_pairs
else:
    import driving_road_korean as korean_road
    import driving_road_models as models
    from driving_inference_cache import InferenceCache
    from driving_perception import atomic_json, load_recording, read_points
    from driving_road_geometry import fuse, project
    from driving_road_tracks import observations, write_links
    from driving_road_pairs import PaintScan, write_pairs


def encode(hits, masks):
    data = dict(hits=hits)
    if masks is not None:
        bits = np.packbits(np.stack(masks).ravel())
        data.update(shape=list(masks[0].shape), masks=b64encode(bits).decode("ascii"))
    return data


def decode(data):
    masks = None
    if "masks" in data:
        h, w = data["shape"]
        if any(type(n) is not int or not 1 <= n <= 640 for n in (h, w)):
            raise ValueError("Invalid road segmentation dimensions")
        bits = np.frombuffer(b64decode(data["masks"], validate=True), dtype=np.uint8)
        if len(bits) != (2*h*w+7)//8:
            raise ValueError("Incomplete road segmentation")
        masks = np.unpackbits(bits, count=2*h*w).reshape(2, h, w)
    return data["hits"], masks


def forward(frame, camera):
    # Only infer the forward road layout on near-forward cameras. The sign detector works in other views.
    axis = frame["ego_from_lidar"][:3, :3] @ camera["T_camera_source"][2, :3]
    return bool(axis[0] > .85)


def analyze(frame, channel, cache, predict, signature):
    result = dict(type="RoadFrame", schema_version=1, scene=frame["scene"], camera=channel,
                  frame=frame["frame"], index=frame["index"], timestamp_ns=frame["timestamp_ns"],
                  available=False, objects=[], cones=[], ground_signs=[], markings=[], traces=[], cached=False)
    camera = next((view for view in frame["cameras"] if view["camera_id"] == channel), None)
    if camera is None:
        return result
    lanes = forward(frame, camera)
    size = camera["image_size"]
    image = camera["image"]

    def infer():
        pixels = cv2.imread(str(image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if pixels is None or list(pixels.shape[1::-1]) != size:
            raise ValueError("Road frame does not match the calibrated image size")
        return encode(*predict(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB), lanes=lanes))

    data, cached = cache.get("road", image, dict(signature, lanes=lanes, size=size), infer)
    hits, masks = decode(data)
    # Only image decisions are cached. Re-project for this scan, calibration and camera time on every run.
    points = read_points(frame)
    scan = project(points, frame, camera)
    result.update(fuse(scan, hits, masks), available=True, cached=cached, lanes=lanes, image_size=size,
                  camera_timestamp_ns=camera["timestamp_ns"], point_count=len(points))
    return result


def crosscheck_front_pair(primary, other, cameras):
    """Require an unambiguous nearby counterpart after rotating rays into the other view."""
    if not primary.get("available") or not other.get("available") or primary["camera"] == other["camera"]:
        return
    left, right = (next(c for c in cameras if c["camera_id"] == row["camera"]) for row in (primary, other))
    first = np.asarray(left["T_camera_source"])[:3, :3]
    second = np.asarray(right["T_camera_source"])[:3, :3]
    warp = np.asarray(right["K"]) @ second @ first.T @ np.linalg.inv(left["K"])
    choices = {}
    counts = Counter()
    for i, hit in enumerate(primary["objects"]):
        if hit["kind"] != "sign":
            continue
        x, y, a, b = hit["bounds"]
        uv = warp @ [(.5*(x+a)), (.5*(y+b)), 1.]
        if uv[2] <= 0:
            continue
        u, v = uv[:2]/uv[2]
        candidates = []
        for j, mate in enumerate(other["objects"]):
            if mate["kind"] != "sign":
                continue
            l, t, r, d = mate["bounds"]
            if (.74 < (r-l)/(a-x) < 1.35 and .74 < (d-t)/(b-y) < 1.35 and
                    abs(u-(l+r)/2) <= max(6., .18*(a-x)) and abs(v-(t+d)/2) <= max(5., .13*(b-y))):
                candidates.append(j)
                counts[j] += 1
        if len(candidates) == 1:
            choices[i] = candidates[0]
    for i, j in choices.items():
        if counts[j] != 1:
            continue
        hit = primary["objects"][i]
        supported = [s for s in hit.get("words", ()) if s in other["objects"][j].get("words", ())]
        if supported:
            hit["paired_text"] = supported
            hit["paired_camera"] = other["camera"]


def run(args):
    cv2.setNumThreads(1)
    frames = load_recording(args.recording, args.scene)
    if not any(any(c["camera_id"] == args.camera for c in f["cameras"]) for f in frames):
        raise ValueError("No synchronized frames for the selected camera")
    first = next((i for i, f in enumerate(frames) if f["index"] == args.first), 0)
    korean = getattr(args, "korean", False)
    networks = models.RoadNetworks(args.models, download=args.download_models, read_text=args.read_text,
                                  korean=korean, cones=True)
    weights = {name: model.digest for name, model in networks.specs.items()}
    signature = dict(weights=weights, implementation=sha256(Path(models.__file__).read_bytes()).hexdigest(),
                     opencv=cv2.__version__)
    if korean:
        signature["korean"] = sha256(Path(korean_road.__file__).read_bytes()).hexdigest()
    if args.read_text:
        signature["text"] = sha256(Path(models.sign_text.__file__).read_bytes()).hexdigest()
    cache = InferenceCache(args.cache)
    output = args.output
    (output / "frames").mkdir(parents=True, exist_ok=False)
    counts = Counter()
    events = []
    sights = []
    paint = {}
    for n, frame in enumerate(frames[first:] + frames[:first]):
        result = analyze(frame, args.camera, cache, networks.infer, signature)
        if (korean and args.read_text and frame.get("dataset") == "k-radar-frame" and result["available"]
                and len(frame["cameras"]) == 2):
            channel = next(c["camera_id"] for c in frame["cameras"] if c["camera_id"] != args.camera)
            other = analyze(frame, channel, cache, networks.infer, signature)
            crosscheck_front_pair(result, other, frame["cameras"])
            counts["stereo_signs"] += sum(bool(hit.get("paired_text")) for hit in result["objects"])
        atomic_json(output / "frames" / f"{frame['index']}.json", result)
        counts["ground_signs"] += len(result["ground_signs"])
        counts["cones"] += len(result["cones"])
        counts["ranged_cones"] += sum("range_m" in cone for cone in result["cones"])
        counts["available"] += int(result["available"])
        counts["cached"] += int(result["cached"])
        counts["paint_returns"] += sum(b["returns"] for b in result["markings"])
        counts["paint_frames"] += bool(result["markings"])
        counts["traced_frames"] += bool(result["traces"])
        counts["paired_frames"] += len(result["traces"]) == 2
        for hit in result["objects"]:
            counts[hit["kind"]] += 1
            counts["ranged"] += "range_m" in hit
            if hit["kind"] == "signal":
                counts[hit["state"]] += 1
        if result["objects"]:
            camera = next(c for c in frame["cameras"] if c["camera_id"] == args.camera)
            sights.extend(observations(frame, camera, result["objects"]))
        kinds = {b["kind"] for b in result["objects"]}
        if result["cones"]:
            kinds.add("cone")
        if result["ground_signs"]:
            kinds.add("ground_sign")
        if result["markings"]:
            paint[frame["index"]] = PaintScan.collect(frame, result)
        if result["traces"]:
            kinds.add("trace")
        if kinds:
            events.append(dict(index=frame["index"], kinds=sorted(kinds)))
        print(f"Road review {n+1}/{len(frames)}", flush=True)
    print("Road review · linking observations", flush=True)
    counts.update(write_pairs(output, [paint.get(f["index"]) for f in frames], events, atomic_json))
    histories = []
    counts.update(write_links(output, sights, atomic_json, events, histories=histories))
    atomic_json(output / "report.json",
                dict(type="RoadReview", schema_version=1, scene=args.scene, camera=args.camera, frames=len(frames),
                     counts=dict(counts), korean=korean, weights=weights, tracks=histories, events=sorted(events, key=lambda r: r["index"])))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--first", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--download-models", action="store_true")
    parser.add_argument("--read-text", action="store_true", help="Read repeated text on sign tracks")
    parser.add_argument("--korean", action="store_true", help="Use Korean horizontal signals and Hangul sign OCR")
    parser.add_argument("--cache", type=Path)
    try:
        return run(parser.parse_args())
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        print(f"Road review failed: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
