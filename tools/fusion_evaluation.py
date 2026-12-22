"""Score complete Studio fusion replay splits with official nuScenes detection and tracking metrics."""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .fusion_comparison import read_json, sha256, write_json
    from .nuscenes_official_metrics import recording_source, score_recording
    from .research_results import records
else:
    from fusion_comparison import read_json, sha256, write_json
    from nuscenes_official_metrics import recording_source, score_recording
    from research_results import records


def submission_box(sample, scene, box, tracking):
    x, y, z, w = box["orientation_xyzw"]
    length, width, height = box["size"]
    kind = box["class_name"]
    velocity = box["velocity"]
    entry = dict(sample_token=sample, translation=box["center"], rotation=[w, x, y, z],
                 size=[width, length, height], velocity=velocity)
    if tracking:
        entry.update(tracking_id=f'{scene}/{box["id"]}', tracking_name=kind, tracking_score=box["confidence"])
    else:
        moving = math.hypot(*velocity) > .5
        if kind == "pedestrian":
            attribute = "pedestrian.moving" if moving else "pedestrian.standing"
        elif kind in ("bicycle", "motorcycle"):
            attribute = "cycle.with_rider" if moving else "cycle.without_rider"
        elif kind in ("traffic_cone", "barrier"):
            attribute = ""
        else:
            attribute = "vehicle.moving" if moving else "vehicle.parked"
        entry.update(detection_name=kind, detection_score=box["confidence"], attribute_name=attribute)
    return entry


def collect(manifest, runs, mode):
    captured = {frame["sample_token"]: (frame["scene"], frame["frame"], frame["timestamp_ns"])
                for frame in records(manifest)}
    fingerprint = sha256(manifest)
    detections, tracks = {}, {}
    pipeline = None
    for run in runs:
        report = read_json(run / "summary.json")
        if (report["type"] != "NuScenesSensorFaultAB" or report["version"] != 1
                or report["prepared_sha256"] != fingerprint or report["replay_sha256"] != sha256(run / "replay.json")):
            raise ValueError("Replay does not match its source recording")
        if report.get("sparse_recovery", False) != bool(report["provenance"].get("routing_sha256")):
            raise ValueError("Inconsistent sparse recovery configuration")
        if report.get("offline_refinement", False) != bool(report["provenance"].get("refinement_sha256")):
            raise ValueError("Inconsistent offline tracking configuration")
        if report.get("previous_sweep", False) != bool(report["provenance"].get("sweep_sha256")):
            raise ValueError("Inconsistent previous-scan configuration")
        if report.get("pedestrian_detail", False) != bool(report["provenance"].get("detail_sha256")):
            raise ValueError("Inconsistent pedestrian detail configuration")
        if bool((report.get("tracker_policy") or {}).get("vehicle_surface_update")) != bool(
                report["provenance"].get("vehicle_surface_sha256")):
            raise ValueError("Inconsistent vehicle range update configuration")
        evidence = tuple(report["provenance"].get(key + "_sha256") for key in (
            "static_guard", "surface_review", "gap_model", "temporal_model", "vehicle_review",
            "heading", "vehicle_face", "face_weights", "vehicle_shape", "vehicle_motion", "parked", "vehicle_overlap",
            "detail", "detail_links", "crowd", "pedestrian_motion", "standing", "yaw_review", "alignment"))
        if any(evidence) and not (report.get("offline_refinement") and report.get("previous_sweep")):
            raise ValueError("Recorded evidence checks require two-scan offline tracking")
        ground = report["provenance"].get("ground_recovery", {}) if mode == "ground_recovery" else {}
        if mode == "ground_recovery" and (not report.get("ground_recovery", False)
                                           or ground.get("method") != "patchworkpp" or
                                           not all(ground.get(key) for key in ("mask_sha256", "runner_sha256", "source_sha256"))):
            raise ValueError("Ground recovery needs an audited comparison for every scene")
        settings = (report["pipeline"], report.get("frustum_recovery", False), report.get("tracker_policy"),
                    report["provenance"].get("yolox_sha256"),
                    report["provenance"].get("score_model_sha256"),
                    report["provenance"].get("appearance_sha256"),
                    report["provenance"].get("vehicle_link_sha256"),
                    report["provenance"].get("stationary_vehicle_sha256"),
                    report["provenance"].get("vehicle_surface_sha256"),
                    report["provenance"].get("routing_sha256"),
                    report["provenance"].get("refinement_sha256"),
                    report["provenance"].get("sweep_sha256"),
                    report["provenance"].get("scan_decoder_sha256"),
                    report["provenance"].get("tracker_sha256"),
                    evidence, ground.get("runner_sha256"), ground.get("source_sha256"),
                    report["provenance"].get("scan_pairs", {}).get("weights_sha256"),
                    report["camera"], report["first_frame"], report["frame_count"], report["yaw_deg"],
                    report["delay_ms"])
        if pipeline is not None and settings != pipeline:
            raise ValueError("Use one replay configuration across the split")
        pipeline = settings
        selected = mode
        if mode == "lidar_dropout" and not report.get("lidar_dropout", False):
            raise ValueError("LiDAR dropout needs a recorded fault run for every scene")
        if mode == "recovered":
            plan = report.get("totals", {}).get("yaw", {}).get("yaw_review", {})
            if (not report["provenance"].get("yaw_review_sha256") or not report["provenance"].get("alignment_sha256")
                    or type(plan.get("applied")) is not bool
                    or plan["applied"] != ("recovered" in report["totals"])):
                raise ValueError("Yaw recovery needs a recorded decision for every scene")
            # Include abstentions in the split, with the unmodified yaw results.
            selected = "recovered" if plan["applied"] else "yaw"
        scene = report["scene"]
        for index, row in enumerate(read_json(run / "replay.json"), 1):
            key = row["sample_token"]
            if key in detections or captured.get(key) != (scene, row["frame"], row["timestamp_ns"]):
                raise ValueError("Duplicate or stale replay sample")
            if mode == "recovered" and ("recovered" in row["variants"]) != (selected == "recovered"):
                raise ValueError("Yaw recovery does not match the replay")
            result = row["variants"][selected]
            if mode == "lidar_dropout":
                first, count = report["first_frame"], report["frame_count"]
                missing = first <= index < first + count
                if result.get("lidar_status") != ("missing" if missing else "accepted") or (missing and result["detected"]):
                    raise ValueError("The saved replay does not match its LiDAR dropout window.")
            detections[key] = [submission_box(key, scene, box, False) for box in result["detected"]]
            tracks[key] = [submission_box(key, scene, box, True) for box in result["tracks"]
                           if box["class_name"] in ("car", "truck", "bus", "pedestrian", "bicycle", "trailer", "motorcycle")]
    if detections.keys() != captured.keys():
        raise ValueError("Provide one replay for every recorded scene")
    meta = dict(use_camera=mode != "lidar", use_lidar=True, use_radar=False, use_map=False, use_external=True)
    return dict(meta=meta, results=detections), dict(meta=meta, results=tracks)


def fixed_tracking_thresholds(tracker, thresholds):
    """Count official tracking events at the same score cutoffs for every replay."""
    from nuscenes.eval.tracking.algo import TrackingEvaluation

    cfg = tracker.cfg
    points = [dict(threshold=threshold, classes={}) for threshold in thresholds]
    for kind in cfg.class_names:
        evaluation = TrackingEvaluation(tracker.tracks_gt, tracker.tracks_pred, kind,
                                        cfg.dist_fcn_callable, cfg.dist_th_tp, cfg.min_recall,
                                        cfg.num_thresholds, cfg.metric_worst, verbose=False)
        for point in points:
            events, _ = evaluation.accumulate_threshold(point["threshold"])
            counts = events["Type"].value_counts()
            point["classes"][kind] = {name: int(counts.get(event, 0)) for name, event in
                                      (("matches", "MATCH"), ("id_switches", "SWITCH"),
                                       ("misses", "MISS"), ("false_positives", "FP"))}
    return points


def evaluate(recording, runs, mode, output, *, tracking_thresholds=()):
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.tracking.evaluate import TrackingEval

    thresholds = sorted(set(tracking_thresholds))
    if any(not 0. <= value <= 1. for value in thresholds):
        raise ValueError("Tracking score thresholds must be between zero and one")
    manifest, root, release, split = recording_source(recording, None, None)
    if output.exists():
        raise FileExistsError("Choose a new evaluation directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "metrics"
        stage.mkdir()
        detection, tracking = collect(manifest, runs, mode)
        write_json(stage / "detection.json", detection)
        write_json(stage / "tracking.json", tracking)
        scores = score_recording(recording, stage / "detection.json", stage / "detection")
        scores.pop("output")
        tracker = TrackingEval(config=config_factory("tracking_nips_2019"),
                               result_path=str(stage / "tracking.json"), eval_set=split,
                               output_dir=str(stage / "tracking"), nusc_version=release,
                               nusc_dataroot=str(root), verbose=False)
        result = tracker.main(render_curves=False)
        scores.update({k: result[k] for k in ("amota", "ids", "frag")})
        if thresholds:
            scores["fixed_tracking_thresholds"] = fixed_tracking_thresholds(tracker, thresholds)
        scores.update(mode=mode, runs=[sha256(run / "summary.json") for run in runs])
        write_json(stage / "scores.json", scores)
        stage.rename(output)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--run", type=Path, required=True, action="append", help="Replay result directory, once per scene")
    parser.add_argument("--mode", choices=("lidar", "confirmed", "normal", "dropout", "delay", "yaw",
                                           "lidar_dropout", "ground_recovery", "recovered"), default="normal")
    parser.add_argument("--tracking-threshold", action="append", type=float, default=[],
                        help="Also score at this fixed track confidence. Can be repeated.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(evaluate(args.recording, args.run, args.mode, args.output, tracking_thresholds=args.tracking_threshold))
