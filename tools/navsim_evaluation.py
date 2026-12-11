"""Validate and score rear-axle trajectories with the pinned NAVSIM devkit."""

import argparse
import csv
import json
import os
from pathlib import Path
import pickle
from statistics import fmean
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import yaml

if __package__:
    from . import navsim_branches
else:
    import navsim_branches

NAVSIM_ROOT = Path(__file__).resolve().parents[1] / "modules/navsim"
SCRIPT_DIR = NAVSIM_ROOT / "navsim/planning/script"
SPLITS = ("warmup_two_stage", "navhard_two_stage")
LEARNED_AGENTS = {"ego-status-mlp": "ego_status_mlp_agent", "latent-transfuser": "transfuser_agent",
                  "transfuser": "transfuser_agent"}
SAMPLE_NS = 500_000_000
HORIZON_NS = 4_000_000_000
OFFSETS_NS = np.arange(SAMPLE_NS, HORIZON_NS + 1, SAMPLE_NS, dtype=np.int64)
SUMMARY = ("extended_pdm_score_stage_one", "extended_pdm_score_stage_two", "extended_pdm_score_combined")


def split_groups(split, selected=()):
    config = SCRIPT_DIR / "config/common/train_test_split" / f"{split}.yaml"
    if not config.is_file():
        raise ValueError("Initialize the NAVSIM submodule with git submodule update --init")
    mapping = yaml.safe_load(config.read_text())["reactive_all_mapping"]
    if not selected:
        return mapping
    ids = {row[0] for row in mapping}
    if len(set(selected)) != len(selected) or set(selected) - ids:
        raise ValueError("Choose distinct group IDs from the official split")
    return [row for row in mapping if row[0] in selected]


def split_tokens(split, selected=()):
    mapping = split_groups(split, selected)
    first = {token for current, earlier, _ in mapping for token in (current, earlier)}
    second = {token for _, _, pairs in mapping for pair in pairs for token in pair}
    if not first or not second or first & second:
        raise ValueError(f"Invalid token mapping for {split}")
    return first, second


def check_tokens(expected, actual, label):
    missing = expected - actual
    unexpected = actual - expected
    if missing or unexpected:
        missing_examples = ", ".join(sorted(missing)[:3]) or "none"
        unexpected_examples = ", ".join(sorted(unexpected)[:3]) or "none"
        raise ValueError(f"{label}: {len(missing)} missing ({missing_examples}), "
                         f"{len(unexpected)} unexpected ({unexpected_examples})")


def resample_trajectory(row):
    if row["frame_id"] != "navsim_rear_axle" or row["units"] != "meters_radians":
        raise ValueError("Expected NAVSIM local rear-axle coordinates in meters and radians")
    offsets = row["future_offset_ns"]
    if (not isinstance(offsets, list) or not offsets or
            any(type(t) is not int or not 0 < t < 2**63 for t in offsets)):
        raise ValueError("Time offsets must be positive integer nanoseconds")
    times = np.array([0, *offsets], dtype=np.int64)
    deltas = np.diff(times)
    if times[-1] < HORIZON_NS or np.any(deltas <= 0) or np.any(deltas > SAMPLE_NS):
        raise ValueError("Expected ordered poses through 4 seconds with at most 500 ms between samples")
    xyh = np.asarray(row["predicted_xyh"], dtype=float)
    if (xyh.shape != (len(offsets), 3) or not np.isfinite(xyh).all() or
            np.any(np.abs(xyh[:, :2]) > np.finfo(np.float32).max)):
        raise ValueError("Expected finite (x, y, heading) coordinates for each future time")
    positions = np.vstack((np.zeros(3), xyh))
    positions[:, 2] = np.unwrap((positions[:, 2] + np.pi) % (2 * np.pi) - np.pi)
    result = np.column_stack([np.interp(OFFSETS_NS, times, series) for series in positions.T])
    result[:, 2] = (result[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return result.astype(np.float32)


def load_predictions(path, expected, stage):
    predictions = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                token = row["token"]
                if not isinstance(token, str) or not token:
                    raise ValueError("Expected a native NAVSIM token")
                if token in predictions:
                    raise ValueError(f"Repeated token {token}")
                predictions[token] = resample_trajectory(row)
            except (KeyError, ValueError, TypeError, OverflowError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    check_tokens(expected, predictions.keys(), stage)
    return predictions


def constant_turn_rate_poses(ego_statuses):
    if len(ego_statuses) < 2:
        raise ValueError("A constant-turn-rate trajectory needs at least two past poses")
    headings = np.array([status.ego_pose[2] for status in ego_statuses], dtype=float)
    velocity = np.asarray(ego_statuses[-1].ego_velocity, dtype=float)
    if velocity.shape != (2,) or not np.isfinite(headings).all() or not np.isfinite(velocity).all():
        raise ValueError("A constant-turn-rate trajectory needs finite pose history and current velocity")
    interval = SAMPLE_NS / 1e9
    history_time = (np.arange(len(headings)) - (len(headings) - 1) / 2) * interval
    yaw_rate = (history_time @ np.unwrap(headings)) / (history_time @ history_time)
    seconds = OFFSETS_NS / 1e9
    half_turn = 0.5 * yaw_rate * seconds
    chord = np.linalg.norm(velocity) * seconds * np.sinc(half_turn / np.pi)
    heading = (2 * half_turn + np.pi) % (2 * np.pi) - np.pi
    return np.column_stack((chord * np.cos(half_turn), chord * np.sin(half_turn), heading))


def maps_directory(dataset):
    configured = os.environ.get("NUPLAN_MAPS_ROOT")
    paths = [Path(configured)] if configured else [dataset / "nuplan-maps-v1.0", dataset / "maps"]
    for path in paths:
        if (path / "nuplan-maps-v1.0.json").is_file():
            return path.resolve()
    raise ValueError("Set NUPLAN_MAPS_ROOT to the extracted nuPlan maps directory")


def generate_predictions(dataset, split, destination, stages, method, checkpoint=None, selected_stage="both"):
    maps = maps_directory(dataset)
    os.environ["NUPLAN_MAPS_ROOT"] = str(maps)
    sys.path.insert(0, str(NAVSIM_ROOT))
    from hydra.utils import instantiate
    from navsim.common.dataloader import SceneLoader
    from omegaconf import OmegaConf

    common_config = SCRIPT_DIR / "config/common"
    split_config = common_config / "train_test_split"
    scene_filter = instantiate(OmegaConf.load(split_config / "scene_filter" / f"{split}.yaml"))
    scene_filter.tokens = sorted(stages[0]) if selected_stage != "second" else []
    scene_filter.synthetic_scene_tokens = sorted(stages[1]) if selected_stage != "first" else None
    if selected_stage == "first":
        scene_filter.include_synthetic_scenes = False
    dataset_split = yaml.safe_load((split_config / f"{split}.yaml").read_text())["data_split"]
    synthetic = dataset / split
    agent_config = OmegaConf.load(common_config / "agent" / f"{LEARNED_AGENTS.get(method, 'constant_velocity_agent')}.yaml")
    if checkpoint is not None:
        if not checkpoint.is_file():
            raise ValueError(f"Checkpoint does not exist: {checkpoint}")
        agent_config.checkpoint_path = str(checkpoint.resolve())
    if method == "latent-transfuser":
        agent_config.config.latent = True
    agent = instantiate(agent_config)
    if agent.requires_scene:
        raise ValueError("Evaluation agents may only use current and past sensor observations")
    loader = SceneLoader(data_path=dataset / "navsim_logs" / dataset_split,
                         original_sensor_path=dataset / "sensor_blobs" / dataset_split,
                         synthetic_scenes_path=synthetic / "synthetic_scene_pickles",
                         synthetic_sensor_path=synthetic / "sensor_blobs", scene_filter=scene_filter,
                         sensor_config=agent.get_sensor_config())
    agent.initialize()
    if selected_stage in ("first", "both"):
        check_tokens(stages[0], set(loader.tokens_stage_one), "First stage")
    if selected_stage in ("second", "both"):
        check_tokens(stages[1], set(loader.reactive_tokens_stage_two), "Second stage")

    rows = {}
    for name, tokens in zip(("first", "second"), stages):
        if selected_stage not in ("both", name):
            continue
        rows[name] = []
        for token in sorted(tokens):
            try:
                agent_input = loader.get_agent_input_from_token(token)
                if method == "constant-turn-rate":
                    poses = constant_turn_rate_poses(agent_input.ego_statuses)
                else:
                    trajectory = agent.compute_trajectory(agent_input)
                    if trajectory.trajectory_sampling.interval_length != SAMPLE_NS / 1e9:
                        raise ValueError("Expected a trajectory sampled every 0.5 seconds")
                    poses = trajectory.poses
                if poses.shape != (len(OFFSETS_NS), 3):
                    raise ValueError("Expected eight (x, y, heading) waypoints")
                row = {"token": token, "frame_id": "navsim_rear_axle", "units": "meters_radians",
                       "future_offset_ns": OFFSETS_NS.tolist(), "predicted_xyh": poses.tolist()}
                rows[name].append(json.dumps(row, allow_nan=False))
            except (OSError, KeyError, ValueError, RuntimeError) as error:
                raise ValueError(f"{name} stage token {token}: {error}") from error
    destination.mkdir(parents=True)
    for name, stage in rows.items():
        (destination / f"{name}.jsonl").write_text("\n".join(stage) + "\n", encoding="utf-8")
    return {"first_stage": len(rows.get("first", ())), "second_stage": len(rows.get("second", ()))}


def build_cache(dataset, destination, split, stages, subset):
    if destination.exists():
        raise ValueError("Choose a new metric cache directory")
    maps = maps_directory(dataset)
    dataset, destination = dataset.resolve(), destination.resolve()
    env = dict(os.environ, NUPLAN_MAPS_ROOT=str(maps), OPENSCENE_DATA_ROOT=str(dataset),
               NAVSIM_EXP_ROOT=str(destination.parent),
               PYTHONPATH=str(NAVSIM_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    synthetic = dataset / split / "synthetic_scene_pickles"
    if not synthetic.is_dir():
        raise ValueError(f"Missing synthetic scene metadata for {split}: {synthetic}")
    args = [sys.executable, str(SCRIPT_DIR / "run_metric_caching.py"), f"train_test_split={split}",
            "worker=sequential", f"metric_cache_path={json.dumps(str(destination))}",
            f"synthetic_scenes_path={json.dumps(str(synthetic))}"]
    if subset:
        args.extend((f"train_test_split.scene_filter.tokens={json.dumps(sorted(stages[0]))}",
                     f"+train_test_split.scene_filter.synthetic_scene_tokens={json.dumps(sorted(stages[1]))}"))
    subprocess.run(args, cwd=NAVSIM_ROOT, env=env, check=True)
    check_metric_cache(destination, stages[0] | stages[1])


def pack_submission(destination, stages):
    sys.path.insert(0, str(NAVSIM_ROOT))
    from navsim.common.dataclasses import Trajectory

    root = Path(sys.modules[Trajectory.__module__].__file__).resolve()
    if NAVSIM_ROOT.resolve() not in root.parents:
        raise ValueError("The active NAVSIM package differs from the pinned submodule")
    result = {f"{name}_stage_predictions": [{token: Trajectory(poses) for token, poses in stage.items()}]
              for name, stage in zip(("first", "second"), stages)}
    with destination.open("xb") as output:
        pickle.dump(result, output, protocol=4)


def check_metric_cache(cache, required):
    metadata_files = sorted((cache / "metadata").glob("*.csv"))
    if len(metadata_files) != 1:
        raise ValueError("Expected a NAVSIM metric cache with exactly one metadata CSV")
    # NAVSIM reads the first column as plain paths, with the token in its parent directory.
    entries = metadata_files[0].read_text().splitlines()[1:]
    paths = {}
    for entry in entries:
        file = Path(entry)
        if not file.is_absolute() or not file.parent.name:
            raise ValueError("NAVSIM metric-cache metadata must contain one absolute file path per row")
        if file.parent.name in paths:
            raise ValueError(f"Repeated metric-cache token {file.parent.name}")
        paths[file.parent.name] = file
    cached = {token for token in required & paths.keys() if paths[token].is_file()}
    if required - cached:
        check_tokens(required, cached & required, "Metric cache (check the original absolute paths)")


def read_score_rows(path, expected):
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        if not {"token", "valid", "score"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected a NAVSIM score CSV: {path}")
        rows = {}
        for row in reader:
            token = row["token"]
            if not token:
                raise ValueError(f"Missing NAVSIM result token in {path}")
            if token in rows:
                raise ValueError(f"Repeated NAVSIM result token {token}")
            rows[token] = row
    check_tokens(expected | set(SUMMARY), rows.keys(), "Score output")
    failures = [token for token, row in rows.items() if (row["valid"] or "").casefold() != "true"]
    if failures:
        raise ValueError(f"NAVSIM marked {len(failures)} score rows invalid: {', '.join(failures[:5])}")
    return rows


def read_scores(path, expected):
    scores = {token: float(row["score"] or "nan") for token, row in read_score_rows(path, expected).items()}
    for token, value in scores.items():
        if not np.isfinite(value):
            raise ValueError(f"Non-finite score for {token}")
    return scores


def summarize_scores(path, expected):
    scores = read_scores(path, expected)
    worst = sorted((scores[token], token) for token in expected)[:10]
    return {"epdms": scores[SUMMARY[2]], "stage_one": scores[SUMMARY[0]], "stage_two": scores[SUMMARY[1]],
            "tokens": len(expected), "lowest_scores": [{"token": token, "score": value} for value, token in worst]}


def compare_scores(reference, candidate, stages):
    first, second = stages
    old = read_scores(reference, first | second)
    new = read_scores(candidate, first | second)

    def paired(token):
        return {"reference": old[token], "candidate": new[token], "delta": new[token] - old[token]}

    report = {"epdms": paired(SUMMARY[2])}
    for name, tokens, aggregate in zip(("stage_one", "stage_two"), stages, SUMMARY[:2]):
        pairs = [{"token": token, **paired(token)} for token in sorted(tokens)]
        improvements = sorted((row for row in pairs if row["delta"] > 1e-9), key=lambda row: -row["delta"])
        regressions = sorted((row for row in pairs if row["delta"] < -1e-9), key=lambda row: row["delta"])
        token_means = {key: fmean(row[key] for row in pairs) for key in ("reference", "candidate", "delta")}
        report[name] = {**paired(aggregate), "tokens": len(pairs), "improved": len(improvements),
                        "regressed": len(regressions), "unchanged": len(pairs) - len(improvements) - len(regressions),
                        "mean_token_score": token_means,
                        "largest_improvements": improvements[:5], "largest_regressions": regressions[:5]}
    reference_branches = navsim_branches.read_details(reference, stages)
    candidate_branches = navsim_branches.read_details(candidate, stages)
    if reference_branches is not None and candidate_branches is not None:
        report["branches"] = navsim_branches.compare_details(reference_branches, candidate_branches)
    return report


def score_submission(destination, submission, cache, split, trace=None):
    script = SCRIPT_DIR / "run_pdm_score_from_submission.py"
    runner = [str(script)] if trace is None else [navsim_branches.__file__, str(trace)]
    command = [sys.executable, *runner, f"train_test_split={split}", "experiment_name=perception_studio",
               f"submission_file_path={json.dumps(str(submission.resolve()))}",
               f"metric_cache_path={json.dumps(str(cache.resolve()))}",
               f"output_dir={json.dumps(str(destination.resolve()))}"]
    env = dict(os.environ, PYTHONPATH=str(NAVSIM_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run(command, cwd=NAVSIM_ROOT, env=env, check=True)
    reports = list(destination.glob("*.csv"))
    if len(reports) != 1:
        raise ValueError("NAVSIM did not return one score CSV")
    return reports[0]


def smoke_tracking():
    sys.path.insert(0, str(NAVSIM_ROOT))
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

    simulator = PDMSimulator(TrajectorySampling(num_poses=40, interval_length=.1))
    speed = 5.
    seconds = np.arange(41) * .1
    arc = seconds * speed / 40
    plans = np.zeros((2, len(seconds), StateIndex.size()))
    plans[0, :, StateIndex.X] = speed * seconds
    plans[1, :, StateIndex.STATE_SE2] = np.column_stack((40 * np.sin(arc), 40 * (1 - np.cos(arc)), arc))
    start = EgoState.build_from_rear_axle(StateSE2(0, .5, 0), StateVector2D(speed, 0),
                                         StateVector2D(0, 0), 0, TimePoint(0), get_pacifica_parameters())
    simulated = simulator.simulate_proposals(plans, start)
    errors = np.linalg.norm(simulated[:, :, StateIndex.POINT] - plans[:, :, StateIndex.POINT], axis=-1)
    if not np.isfinite(simulated).all() or np.any(errors[:, -1] >= errors[:, 0]):
        raise ValueError("NAVSIM tracking did not recover from the synthetic start offset")
    return {"mode": "synthetic_navsim_controller_tracking", "steps": len(seconds) - 1,
            "start_offset_m": float(errors[0, 0]), "straight_final_error_m": float(errors[0, -1]),
            "curve_final_error_m": float(errors[1, -1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default=SPLITS[0])
    parser.add_argument("--group", action="append", default=[], help="Keep a whole official group by its current Stage 1 token")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tokens", help="List the official scenario tokens for both stages")
    commands.add_parser("groups", help="List the official Stage 1 pairs and their synthetic scene counts")
    commands.add_parser("smoke-tracking", help="Exercise NAVSIM's feedback controller on synthetic paths")
    constant_velocity = commands.add_parser("constant-velocity", help="Run the official constant-velocity reference agent")
    constant_turn = commands.add_parser("constant-turn-rate", help="Extrapolate speed and yaw rate from past ego poses")
    predict = commands.add_parser("predict", help="Run a learned agent from the pinned NAVSIM devkit")
    for run_agent in (constant_velocity, constant_turn, predict):
        run_agent.add_argument("dataset", type=Path, help="NAVSIM dataset root containing navsim_logs and the split folder")
        run_agent.add_argument("--output", type=Path, required=True)
    predict.add_argument("--agent", choices=LEARNED_AGENTS, required=True)
    predict.add_argument("--checkpoint", type=Path, required=True, help="Trusted NAVSIM .ckpt for this agent")
    predict.add_argument("--stage", choices=("both", "first", "second"), default="both")
    validate = commands.add_parser("validate", help="Check token coverage, coordinates and future times")
    pack = commands.add_parser("pack", help="Build a local NAVSIM pickle with the pinned Trajectory class")
    cache = commands.add_parser("cache", help="Run the official metric cache builder")
    cache.add_argument("dataset", type=Path)
    cache.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("score", help="Score both stages with the official NAVSIM script")
    for command in (validate, pack, run):
        command.add_argument("first", type=Path)
        command.add_argument("second", type=Path)
    pack.add_argument("--output", type=Path, required=True)
    run.add_argument("--metric-cache", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--branch-details", action="store_true", help="Record official follow-up weights and EPDMS contributions")
    compare = commands.add_parser("compare", help="Compare two official score CSVs on the same scenarios")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "smoke-tracking":
            print(json.dumps(smoke_tracking()))
            return
        first, second = split_tokens(args.split, args.group)
        scope = {"split": args.split}
        if args.group:
            scope["groups"] = [row[0] for row in split_groups(args.split, args.group)]
        if args.command == "tokens":
            report = {**scope, "first": sorted(first), "second": sorted(second)}
        elif args.command == "groups":
            report = {**scope, "groups": [{"current": current, "previous": previous, "stage_two_pairs": len(pairs)}
                       for current, previous, pairs in split_groups(args.split, args.group)]}
        elif args.command == "cache":
            build_cache(args.dataset, args.output, args.split, (first, second), bool(args.group))
            report = {**scope, "metric_cache": str(args.output), "tokens": len(first | second)}
        elif args.command == "compare":
            report = {**scope, **compare_scores(args.reference, args.candidate, (first, second))}
            with args.output.open("x", encoding="utf-8") as output:
                json.dump(report, output, indent=2, allow_nan=False)
        elif args.command in ("constant-velocity", "constant-turn-rate", "predict"):
            method = args.agent if args.command == "predict" else args.command
            counts = generate_predictions(args.dataset, args.split, args.output, (first, second), method,
                                          getattr(args, "checkpoint", None), getattr(args, "stage", "both"))
            report = {**scope, **counts, "method": method, "predictions": str(args.output)}
        else:
            stages = (load_predictions(args.first, first, "First stage"),
                      load_predictions(args.second, second, "Second stage"))
            report = {**scope, "first_stage": len(first), "second_stage": len(second)}
            if args.command == "pack":
                pack_submission(args.output, stages)
                report["submission"] = str(args.output)
            elif args.command == "score":
                check_metric_cache(args.metric_cache, first | second)
                args.output.mkdir(parents=True)
                submission = args.output / "submission.pkl"
                pack_submission(submission, stages)
                with TemporaryDirectory() as temporary:
                    trace = Path(temporary) / "aggregation.json" if args.branch_details else None
                    results = score_submission(args.output, submission, args.metric_cache, args.split, trace)
                    report.update(summarize_scores(results, first | second))
                    if trace is not None:
                        groups = split_groups(args.split, args.group)
                        details = navsim_branches.attribute(json.loads(trace.read_text()), groups,
                                                            read_scores(results, first | second), SUMMARY)
                        navsim_branches.write_details(results, details)
                        report["branch_details"] = navsim_branches.DETAILS
                with (args.output / "summary.json").open("x") as output:
                    json.dump(report, output, indent=2, allow_nan=False)
        print(json.dumps(report))
    except (OSError, ImportError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"NAVSIM: {error}\n")


if __name__ == "__main__":
    main()
