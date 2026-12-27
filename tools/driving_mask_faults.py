"""Compare camera faults using the same RF-DETR fusion pipeline as Scene."""

import argparse
from collections import Counter
from hashlib import sha256
from math import dist, isfinite
from pathlib import Path
import signal
from tempfile import TemporaryDirectory

if __package__:
    from . import driving_perception as perception
    from .driving_evaluation import gather, read_json
    from .driving_fusion_ab import RADIUS_M, frame_matches
    from .research_results import scene_payload
    from .sensor_fault_ab import fault_frame, regression_case
    from .surround_metrics import match_centers
else:
    import driving_perception as perception
    from driving_evaluation import gather, read_json
    from driving_fusion_ab import RADIUS_M, frame_matches
    from research_results import scene_payload
    from sensor_fault_ab import fault_frame, regression_case
    from surround_metrics import match_centers

from studio_scene_io import save_scene


MODEL_ID = "rfdetr_causal"
MODEL_NAME = "Fusion + RF-DETR pedestrian masks"
MODES = ("normal", "dropout", "yaw")


def replay_fault(mode, camera, first, count, yaw):
    def alter(position, views):
        if not first <= position < first + count or mode == "normal":
            return views
        if mode == "dropout":
            return [view for view in views if camera != "all" and view["camera_id"] != camera]
        return fault_frame(dict(cameras=views), "yaw", camera, yaw)["cameras"]

    return alter


class MeasuredReview:
    def __init__(self):
        self.prior = {}
        self.last_track = {}
        self.last_frame = {}
        self.totals = Counter(missed=0, false_positive=0, id_switch=0)

    def step(self, frame, predictions, truth):
        switched = {}
        matched, _ = frame_matches(truth, predictions, self.prior, self.last_track, switched_from=switched)
        claimed = set(matched.values())
        events = dict(missed={obj["id"] for obj in truth} - matched.keys(),
                      false_positive=[obj for obj in predictions if obj["id"] not in claimed],
                      id_switch={obj: self.last_frame[obj] for obj in switched})
        self.totals.update({kind: len(values) for kind, values in events.items()})
        self.last_frame.update({obj: frame["frame"] for obj in matched})
        return events


def false_positive_case(frame, mode, baseline, actual):
    """Track IDs are local to each pass. Match the unmatched boxes by spatial position."""
    _, _, pairs = match_centers(baseline, actual)
    existing = {affected for _, affected in pairs}
    introduced = [str(obj["id"]) for index, obj in enumerate(actual) if index not in existing]
    if introduced:
        return dict(frame=frame["frame"], timestamp_ns=frame["timestamp_ns"], mode=mode, kind="false_positive",
                    normal=len(baseline), fault=len(actual), introduced=len(introduced),
                    resolved=len(baseline) - len(pairs), new_ids=introduced)
    return None


def export_preview(folder, frame, prediction):
    payload = scene_payload(frame, MODEL_NAME, "lidar_flu")
    payload["provenance"]["producer"] = "perception_studio.driving_mask_faults"
    fields = ("id", "class_name", "center", "size", "orientation_xyzw", "confidence")
    payload["boxes"] = [{key: obj[key] for key in fields} for obj in prediction["objects"] if not obj["coasting"]]
    save_scene(folder / frame["scene"] / frame["frame"] / "scene.json", payload)


def score_runs(manifest, scene, frames, folder):
    source = {frame["index"]: frame for frame in frames}
    data = {mode: gather(manifest, scene, [folder / "inference" / mode]) for mode in MODES}
    expected = data["normal"]["reference_sha256"]
    if any(run["reference_sha256"] != expected for run in data.values()):
        raise ValueError("Reference labels changed while the fault comparison was running.")
    reviews = {mode: MeasuredReview() for mode in MODES}
    cases = []
    for rows in zip(*(data[mode]["frames"] for mode in MODES), strict=True):
        scores = {}
        frame = source[rows[0]["index"]]
        for mode, row in zip(MODES, rows, strict=True):
            if row["index"] != frame["index"]:
                raise ValueError("The fault passes do not contain the same reference frames.")
            truth = [obj for obj in row["gt"] if dist(row["ego"], obj["xy"]) <= RADIUS_M]
            measured = [obj for obj in row[MODEL_ID] if not obj["coasting"] and dist(row["ego"], obj["xy"]) <= RADIUS_M]
            scores[mode] = reviews[mode].step(frame, measured, truth)
            prediction = read_json(folder / "inference" / mode / "frames" / f"{frame['index']}.json")
            export_preview(folder / mode, frame, prediction)
            export_preview(folder / f"{mode}-detections", frame, prediction)
        for mode in ("dropout", "yaw"):
            for kind, actual in scores[mode].items():
                baseline = scores["normal"][kind]
                if kind == "false_positive":
                    case = false_positive_case(frame, mode, baseline, actual)
                else:
                    case = regression_case(frame, mode, kind, baseline, actual)
                if case is not None:
                    cases.append(case)
    return {mode: review.totals for mode, review in reviews.items()}, cases


def run(args):
    manifest = args.recording
    digest = sha256(manifest.read_bytes()).hexdigest()
    frames = perception.load_recording(manifest, args.scene, causal_cameras=True)
    start, count = args.first_frame, args.frame_count
    if start < 1 or count < 1 or start + count - 1 > len(frames):
        raise ValueError("Choose a fault window inside the selected scene.")
    if not isfinite(args.yaw_deg) or not 0 < abs(args.yaw_deg) <= 15.:
        raise ValueError("Choose a nonzero yaw offset between −15 and +15 degrees.")
    if not any(args.camera in ("all", camera["camera_id"]) for frame in frames[start-1:start-1+count]
               for camera in frame["cameras"]):
        raise ValueError("This fault window has no eligible camera captures for the selected channel.")

    destination = args.output.parent
    if destination.exists():
        raise FileExistsError(f"Choose a new comparison output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".driving-mask-faults-", dir=destination.parent) as temp:
        stage = Path(temp) / "result"
        model_identity = None
        cache_hits = {}
        for mode in MODES:
            print(f"RF-DETR camera fault comparison · {mode}", flush=True)
            inference = argparse.Namespace(recording=manifest, scene=args.scene, output=stage / "inference" / mode,
                                           python_root=args.python_root, native_dir=args.native_dir,
                                           detector_config=args.detector_config, camera_model=MODEL_ID,
                                           rf_detr_weights=args.rf_detr_weights, inference_cache=args.inference_cache,
                                           lidar_threads=1, camera_workers=3, limit=None, playback_permits=None,
                                           playback_start=0)
            perception.run(inference, alter_cameras=replay_fault(mode, args.camera, start, count, args.yaw_deg))
            receipt = read_json(inference.output / "report.json")
            keys = ("lidar_weights_sha256", "provider", "camera", "pedestrian_mask_model", "pedestrian_appearance")
            identity = {key: receipt[key] for key in keys}
            if model_identity is not None and identity != model_identity:
                raise ValueError("The detector or tracker settings changed between fault passes.")
            model_identity = identity
            cache_hits[mode] = {key: receipt[key] for key in ("lidar_cache_hits", "camera_cache_hits", "mask_cache_hits")}
        totals, cases = score_runs(manifest, args.scene, frames, stage)
        if sha256(manifest.read_bytes()).hexdigest() != digest:
            raise ValueError("The recording changed during the fault comparison.")
        perception.atomic_json(stage / args.output.name, dict(
            type="DrivingSensorFaultAB", version=1, manifest=str(manifest), prepared_sha256=digest,
            scene=args.scene, dataset=frames[0]["dataset"], frames=len(frames), camera=args.camera,
            first_frame=start, frame_count=count,
            yaw_deg=args.yaw_deg, range_m=RADIUS_M, match_distance_m=2., pipeline="driving_masks",
            model=MODEL_NAME, measured_only=True, model_identity=model_identity,
            sensor_cache_hits=cache_hits, totals=totals, cases=cases))
        stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("--scene", required=True)
    parser.add_argument("--camera", default="all")
    parser.add_argument("--first-frame", required=True, type=int)
    parser.add_argument("--frame-count", required=True, type=int)
    parser.add_argument("--yaw-deg", type=float, default=2.)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--python-root", required=True, type=Path)
    parser.add_argument("--native-dir", required=True, type=Path)
    parser.add_argument("--detector-config", required=True, type=Path)
    parser.add_argument("--rf-detr-weights", type=Path)
    parser.add_argument("--inference-cache", required=True, type=Path)

    def cancel(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        run(parser.parse_args())
    except KeyboardInterrupt:
        parser.exit(130, "Sensor fault comparison cancelled.\n")
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"RF-DETR camera fault comparison: {error}\n")


if __name__ == "__main__":
    main()
