"""Run reproducible comparisons across public driving scenes and summarize their scores."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .driving_evaluation import FRUSTUM_MODELS, MODELS, RANGES_M, completed_run, read_json, recording_frames
    from .nuscenes_download import install_lock
    from .processing_queue import write_json
else:
    from driving_evaluation import FRUSTUM_MODELS, MODELS, RANGES_M, completed_run, read_json, recording_frames
    from nuscenes_download import install_lock
    from processing_queue import write_json


TOOLS = Path(__file__).resolve().parent
DEFAULT_MODELS = tuple(key for key in MODELS if key not in ("transfusion_yolox_s", "adaptive_mini", "adaptive_vehicle_mini", "offline_mini",
                                                            "two_sweep_mini", "detail_mini", "yolox_mask_frustum"))
COUNT_KEYS = ("matched", "missed", "false_positives", "switches", "identity_tp", "identity_fp", "identity_fn")


def report_file(folder, field):
    path = folder / field
    if not path.is_file() or path.stat().st_size > 24 * 1024**2:
        raise ValueError(f"Missing or invalid benchmark input: {path}")
    return path


def recover_model(folder, output, frames, scene, fingerprint, model):
    for stage in sorted(folder.glob(f".{model}-*")):
        result = stage / "result"
        if not result.is_dir():
            continue
        try:
            receipt, _ = completed_run(result, frames, scene, fingerprint)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if receipt["camera_model"] == model:
            result.rename(output)
            print(f"{scene} · restored completed {MODELS[model]} analysis", flush=True)
            return True
    return False


def evaluate_scene(args, scene):
    if not scene or Path(scene).name != scene or scene in (".", ".."):
        raise ValueError("A benchmark scene must have a single identifier.")
    frames, fingerprint = recording_frames(args.recording, scene)
    folder = args.output / scene
    folder.mkdir(parents=True, exist_ok=True)
    outputs = {}
    with install_lock(folder / ".benchmark.lock", wait=True):
        for model in args.model:
            output = folder / model
            if output.is_dir():
                receipt, _ = completed_run(output, frames, scene, fingerprint)
                if receipt["camera_model"] != model:
                    raise ValueError(f"A different model is already saved in {output}")
            elif not recover_model(folder, output, frames, scene, fingerprint, model):
                print(f"{scene} · {MODELS[model]}", flush=True)
                with TemporaryDirectory(prefix=f".{model}-", dir=folder) as temporary:
                    result = Path(temporary) / "result"
                    command = [sys.executable, "-u", str(TOOLS / "driving_perception.py"), str(args.recording),
                               "--scene", scene, "--output", str(result), "--camera-model", model,
                               "--python-root", str(args.python_root), "--detector-config", str(args.detector_config),
                               "--native-dir", str(args.native_dir), "--inference-cache", str(args.inference_cache),
                               "--lidar-threads", str(args.lidar_threads), "--camera-workers", str(args.camera_workers)]
                    with (folder / f"{model}.log").open("w", encoding="utf-8") as log:
                        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                    completed_run(result, frames, scene, fingerprint)
                    result.rename(output)
            outputs[model] = output
        if args.perception_only:
            return
        standard = folder / "comparison"
        if (standard / "report.json").is_file():
            report = read_json(report_file(standard, "report.json"))
            if (report.get("type") == "DrivingEvaluation" and report.get("manifest_sha256") == fingerprint
                    and report.get("scene") == scene and set(report["models"]) == set(outputs)):
                print(standard / "report.json", flush=True)
                return standard / "report.json"
        key = sha256(json.dumps(list(outputs), separators=(",", ":")).encode()).hexdigest()[:12]
        comparison = folder / f"comparison-{key}" if standard.exists() else standard
        if not (comparison / "report.json").is_file():
            print(f"{scene} · scoring against official 3D labels", flush=True)
            command = [sys.executable, "-u", str(TOOLS / "driving_evaluation.py"), str(args.recording), "--scene", scene,
                       "--runtime-root", str(args.runtime_root), "--output", str(comparison)]
            for model in outputs.values():
                command.extend(("--run", str(model)))
            subprocess.run(command, check=True)
        print(comparison / "report.json", flush=True)
        return comparison / "report.json"


def identity_counts(score):
    gt = score["matched"] + score["missed"]
    predictions = score["matched"] + score["false_positives"]
    derived = round(score["idf1"] * (gt + predictions) / 2.)
    count = score.get("identity_tp", derived)
    if not 0 <= count <= min(gt, predictions) or not isclose(score["idf1"], 2 * count / max(1, gt + predictions)):
        raise ValueError("IDF1 and identity counts disagree in a scene report.")
    false_pos = score.get("identity_fp", predictions - count)
    false_neg = score.get("identity_fn", gt - count)
    if false_pos + count != predictions or false_neg + count != gt:
        raise ValueError("Identity totals do not match scored detections in a scene report.")
    return count, false_pos, false_neg


def summarize(scored):
    totals = dict.fromkeys(COUNT_KEYS, 0)
    for row in scored:
        for key in COUNT_KEYS[:4]:
            count = row[key]
            if type(count) is not int or count < 0:
                raise ValueError("A scene report has an invalid detection count.")
            totals[key] += count
        for key, count in zip(COUNT_KEYS[4:], identity_counts(row), strict=True):
            totals[key] += count
    matches = totals["matched"]
    ids = totals["identity_tp"] * 2
    return dict(**totals,
                idf1=ids / max(1, ids + totals["identity_fn"] + totals["identity_fp"]),
                precision=matches / max(1, matches + totals["false_positives"]),
                recall=matches / max(1, matches + totals["missed"]))


def aggregate(reports, group, requested=None):
    sources, documents = [], []
    for path in reports:
        path = report_file(path.parent, path.name)
        content = path.read_bytes()
        document = json.loads(content)
        if document.get("type") != "DrivingEvaluation" or document.get("schema_version") != 1:
            raise ValueError(f"Expected a completed evaluation report: {path}")
        sources.append(dict(scene=document["scene"], manifest_sha256=document["manifest_sha256"],
                            reference_sha256=document["reference_sha256"], path=str(path.resolve()),
                            sha256=sha256(content).hexdigest()))
        documents.append(document)
    if not documents:
        raise ValueError("Provide at least one scene report.")
    first = documents[0]
    for name in ("dataset", "gate_m", "trackeval"):
        if any(item[name] != first[name] for item in documents):
            raise ValueError("Scene reports need the same dataset, match threshold and TrackEval version.")
    if len({entry["scene"] for entry in documents}) != len(documents):
        raise ValueError("Provide exactly one evaluation report for each scene.")
    common = set.intersection(*(set(item["models"]) for item in documents))
    models = list(requested) if requested else [model for model in MODELS if model in common]
    if not models or not set(models) <= common:
        raise ValueError("Each requested model must have results on every scene.")
    scores = {}
    for radius in RANGES_M:
        scores[str(radius)] = {}
        for model in models:
            rows = [item["scores"][str(radius)][model] for item in documents]
            result = summarize(rows)
            classes = sorted({kind for item in rows for kind in item["classes"]})
            result["classes"] = {kind: summarize([row["classes"][kind] for row in rows]) for kind in classes}
            scores[str(radius)][model] = result
    return dict(type="DrivingBenchmark", schema_version=1, group=group, dataset=first["dataset"],
                gate_m=first["gate_m"], trackeval=first["trackeval"], sources=sources,
                reference_frames=sum(item["reference_frames"] for item in documents), scores=scores)


def verify_suite(recording, suite):
    if suite.get("type") != "FrustumRegressionSuite" or suite.get("schema_version") != 1:
        raise ValueError("Expected a version 1 frustum regression suite.")
    entries = suite["scenes"]
    keys = [entry["scene"] for entry in entries]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("A regression suite needs distinct scenes.")
    for entry in entries:
        scene = entry["scene"]
        if not scene or Path(scene).name != scene or scene in (".", ".."):
            raise ValueError("A benchmark scene must have a single identifier.")
        frames, _ = recording_frames(recording, scene)
        captures = [[row["frame"], row["timestamp_ns"]] for _, row in frames]
        digest = sha256(json.dumps(captures, separators=(",", ":")).encode()).hexdigest()
        if (len(frames) != entry["frames"] or digest != entry["frames_sha256"] or
                any(row["dataset"] != suite["dataset"] for _, row in frames)):
            raise ValueError(f"Recorded frames differ from the fixed suite: {scene}")
        root = recording.parent / "labels" / scene
        labels = sha256()
        for token, _ in captures:
            if not token or Path(token).name != token or token in (".", ".."):
                raise ValueError("A labeled frame must have a single identifier.")
            labels.update((root / token / "scene.json").read_bytes())
        if (labels.hexdigest() != entry["reference_sha256"] or
                sha256((root / "tracklets.jsonl").read_bytes()).hexdigest() != entry["tracklets_sha256"]):
            raise ValueError(f"Reference labels differ from the fixed suite: {scene}")
    return keys


def run_suite(args):
    suite = read_json(args.suite)
    scenes = verify_suite(args.recording, suite)
    receipt = dict(suite_sha256=sha256(args.suite.read_bytes()).hexdigest(),
                   sources={name: sha256((TOOLS / name).read_bytes()).hexdigest() for name in (
                       "driving_benchmark.py", "driving_evaluation.py", "surround_metrics.py", "driving_perception.py",
                       "driving_frustum.py", "driving_frustum_mask.py", "fusion_association.py", "surround_filter.py")})
    args.model = FRUSTUM_MODELS
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with install_lock(output / ".suite.lock", wait=True):
        run_receipt = output / "suite-inputs.json"
        if run_receipt.is_file():
            if read_json(run_receipt) != receipt:
                raise ValueError("Suite or implementation changed. Choose a new --output directory.")
        else:
            if any((output / scene).exists() for scene in scenes):
                raise ValueError("Choose a new suite output directory for a provenance-checked run.")
            write_json(run_receipt, receipt)
        reports = [evaluate_scene(args, scene) for scene in scenes]
        result = aggregate(reports, suite["name"], FRUSTUM_MODELS)
        result["suite"] = receipt
        result["scene_regressions"] = {}
        for entry, path in zip(suite["scenes"], reports, strict=True):
            report = read_json(path)
            if report["reference_sha256"] != entry["reference_sha256"] or report["reference_frames"] != entry["frames"]:
                raise ValueError(f"Scored references differ from the fixed suite: {entry['scene']}")
            result["scene_regressions"][entry["scene"]] = {
                "tags": entry["tags"], "report": str(path.resolve()), "cases": report["frustum_regressions"]}
        write_json(output / "suite-summary.json", result)
        print(output / "suite-summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run missing analyses and score each selected scene.")
    run.add_argument("recording", type=Path)
    selection = run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--scene", action="append")
    selection.add_argument("--suite", type=Path, help="Run the fixed box-versus-mask frustum regression suite.")
    run.add_argument("--model", choices=MODELS, action="append")
    for path in ("output", "python-root", "detector-config", "native-dir", "inference-cache", "runtime-root"):
        run.add_argument(f"--{path}", type=Path, required=True)
    run.add_argument("--lidar-threads", type=int, default=1, choices=range(1, 9))
    run.add_argument("--camera-workers", type=int, default=3, choices=range(1, 9))
    run.add_argument("--perception-only", action="store_true")
    summary = commands.add_parser("aggregate", help="Combine disjoint scenes using shared models and summed identity counts.")
    summary.add_argument("reports", nargs="+", type=Path)
    summary.add_argument("--group", required=True)
    summary.add_argument("--model", choices=MODELS, action="append")
    summary.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            if args.suite is not None:
                if args.model or args.perception_only:
                    raise ValueError("--suite always runs and scores both frustum models.")
                return run_suite(args)
            args.model = tuple(dict.fromkeys(args.model or DEFAULT_MODELS))
            for scene in dict.fromkeys(args.scene):
                evaluate_scene(args, scene)
        else:
            document = aggregate(args.reports, args.group, args.model)
            with args.output.open("x", encoding="utf-8") as output:
                json.dump(document, output, allow_nan=False, indent=2)
                output.write("\n")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Driving benchmark: {error}\n")


if __name__ == "__main__":
    main()
