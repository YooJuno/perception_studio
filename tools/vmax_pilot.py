"""Compare V-Max planners, PPO checkpoints or matched BC and BC-SAC policies on Waymo scenes."""

import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import venv

if __package__:
    from .nuscenes_download import install_lock
    from .processing_queue import digest, read_json, write_json
    from .waymax_runtime import DEPENDENCIES as WAYMAX_DEPENDENCIES, FIXTURE, FIXTURE_SHA256
    from .waymax_runtime import REVISION as WAYMAX_REVISION, run
else:
    from nuscenes_download import install_lock
    from processing_queue import digest, read_json, write_json
    from waymax_runtime import DEPENDENCIES as WAYMAX_DEPENDENCIES, FIXTURE, FIXTURE_SHA256
    from waymax_runtime import REVISION as WAYMAX_REVISION, run

REPOSITORY = "https://github.com/valeoai/V-Max.git"
REVISION = "a0c1b8e1a24817c9d741b38f8299957b1b532176"
DEPENDENCIES = (
    "hydra-core==1.3.2", "gymnasium==1.1.1", "tensorboardX==2.6.4", "einops==0.8.1",
    "distrax==0.1.5", "tf-keras==2.19.0", "pandas==2.3.3", "seaborn==0.13.2",
    "optax==0.2.9", "tensorflow-probability==0.25.0",
)
SEED = 0
METRICS = ("episode_length", "accuracy", "overlap", "offroad", "run_red_light",
           "log_divergence", "progress_ratio", "comfort", "vmax_aggregate_score")


def verify_checkout(source, revision, directory):
    git = ["git", "-C", str(source)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=all", "--", directory,
                                      f":(exclude,glob){directory}/**/__pycache__/**"])
    if head != revision or status:
        raise ValueError(f"Use an unchanged {source.name} checkout at {revision}")


def environment(source):
    return {**os.environ, "PYTHONPATH": str(source), "JAX_PLATFORMS": "cpu",
            "CUDA_VISIBLE_DEVICES": "", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "MPLBACKEND": "Agg"}


def prepare(cache, waymax):
    cache.mkdir(parents=True, exist_ok=True)
    with install_lock(cache / ".vmax-install.lock"):
        verify_checkout(waymax, WAYMAX_REVISION, "waymax")
        manifest = cache / "vmax-runtime.json"
        if manifest.is_file():
            data = read_json(manifest)
            if data.get("revision") == REVISION and data.get("waymax_revision") == WAYMAX_REVISION:
                python, source = (Path(data[field]) for field in ("python", "upstream"))
                if not any(item.is_absolute() or ".." in item.parts for item in (python, source)):
                    if (cache / python).is_file() and (cache / source / "vmax/config/base_config.yaml").is_file():
                        return
        root = Path(tempfile.mkdtemp(prefix="vmax-", dir=cache))
        try:
            upstream = root / "upstream"
            print("Downloading the original Valeo V-Max source", flush=True)
            run("git", "init", "-q", upstream)
            run("git", "fetch", "-q", "--depth=1", REPOSITORY, REVISION, cwd=upstream)
            run("git", "checkout", "-q", "--detach", "FETCH_HEAD", cwd=upstream)
            verify_checkout(upstream, REVISION, "vmax")
            print("Installing the isolated V-Max runtime", flush=True)
            virtual = root / "python"
            venv.EnvBuilder(with_pip=True).create(virtual)
            python = virtual / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            run(python, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", waymax,
                *WAYMAX_DEPENDENCIES, *DEPENDENCIES)
            subprocess.run([str(python), "-c", "import jax; from vmax.scripts.evaluate import evaluate; "
                            "from vmax.agents import learning; learning.get_train_fn('PPO'); "
                            "print('Original V-Max ready · ' + jax.default_backend())"],
                           cwd=root, env=environment(upstream), check=True)
            write_json(manifest, {"type": "VMaxRuntime", "schema_version": 1, "revision": REVISION,
                                  "waymax_revision": WAYMAX_REVISION, "python": python.relative_to(cache).as_posix(),
                                  "upstream": upstream.relative_to(cache).as_posix()})
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise


def split_records(recording, folder, first, train_count, heldout_count):
    import tensorflow as tf
    from waymax.config import DatasetConfig

    road_capacity = DatasetConfig(path="").max_num_rg_points
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    records = tf.data.TFRecordDataset(str(recording)).with_options(options)
    train, heldout, known = [], [], set()
    with tf.io.TFRecordWriter(str(folder / "train.tfrecord")) as training, \
            tf.io.TFRecordWriter(str(folder / "heldout.tfrecord")) as validation:
        for ordinal, item in enumerate(records.skip(first), first):
            raw = item.numpy()
            features = tf.train.Example.FromString(raw).features.feature
            tokens = features["scenario/id"].bytes_list.value
            if len(tokens) != 1 or not tokens[0]:
                raise ValueError(f"Waymo TFExample {ordinal + 1} has no scenario ID")
            token = tokens[0].decode("utf-8")
            if token in known:
                continue
            if len(features["roadgraph_samples/id"].int64_list.value) != road_capacity:
                raise ValueError(f"V-Max expects a Waymo TFExample with {road_capacity} roadgraph slots")
            known.add(token)
            if len(train) < train_count:
                training.write(raw)
                train.append(token)
            else:
                validation.write(raw)
                heldout.append(token)
            if len(heldout) == heldout_count:
                break
    if len(heldout) != heldout_count:
        raise ValueError(f"Need {train_count + heldout_count} distinct scenes, found {len(known)}")
    return {"train": train, "heldout": heldout}


def evaluate(kind):
    from vmax_rollouts import capture
    from vmax.scripts.evaluate import utils
    from vmax.scripts.evaluate.evaluate import run_evaluation
    from vmax.simulator import make_data_generator

    actor = kind if kind in ("expert", "idm", "pdm") else "ai"
    def scenarios():
        # The evaluator's policy RNG remains seeded, while the input preserves TFRecord order.
        return make_data_generator("heldout.tfrecord", max_num_objects=64, include_sdc_paths=False,
                                   seed=None, batch_dims=(1, 1), repeat=1)

    env, step_fn, result, keys = utils.setup_evaluation(actor, kind, "checkpoints", "heldout.tfrecord",
                                                         "evaluations", 64, False, False)
    run_evaluation(env, scenarios(), step_fn, result, termination_keys=keys, seed=SEED)
    Path(f"{kind}-metrics.csv").write_bytes((Path(result) / "evaluation_episodes.csv").read_bytes())
    write_json(Path(f"{kind}-replay.json"), capture(scenarios(), env, step_fn, SEED, plans=kind == "pdm"), compact=True)


def read_metrics(path, tokens):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(tokens):
        raise ValueError(f"Incomplete held-out evaluation in {path.name}")
    results = {}
    for index, (token, row) in enumerate(zip(tokens, rows)):
        if int(row["scenario_index"]) != index:
            raise ValueError(f"Unexpected held-out scene order in {path.name}")
        metrics = {name: float(row[name]) if row[name] else None for name in METRICS}
        results[token] = {name: value if value is None or math.isfinite(value) else None
                          for name, value in metrics.items()}
    return results


def matched_updates(events, name, steps, frequency):
    counts = {}
    for key in ("il_gradient_steps", "rl_gradient_steps"):
        series = events.Scalars("train/" + key)
        if not series or series[-1].step != steps or not float(series[-1].value).is_integer():
            raise ValueError(f"Incomplete {name} training log")
        counts[key] = int(series[-1].value)
    total = counts["il_gradient_steps"] + counts["rl_gradient_steps"]
    if total != steps // 16 or counts["il_gradient_steps"] != total // frequency:
        raise ValueError(f"Unexpected {name} gradient counts")
    return counts


def train_matched(execute, source, folder, transitions):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    # Each original BC-SAC iteration runs two environments for two 80-step episodes.
    # Use even iteration counts for an equal number of imitation and SAC epochs.
    steps = max(640, math.ceil(transitions / 640) * 640)
    runs = {}
    for name, frequency in (("imitation", 1), ("hybrid", 2)):
        print(f"Training {name} with the original BC-SAC trainer ({steps} transitions)", flush=True)
        execute([str(source / "vmax/scripts/training/train.py"), "algorithm=bc_sac",
                 "path_dataset=train.tfrecord", "waymo_dataset=true", f"total_timesteps={steps - 1}",
                 "num_envs=2", "num_episode_per_epoch=2", f"seed={SEED}", "eval_freq=0", "name_exp=pilot",
                 f"name_run={name}", "log_freq=1", "save_freq=2", "algorithm.unroll_length=8",
                 "algorithm.imitation_unroll_length=8", "algorithm.batch_size=16",
                 "algorithm.grad_updates_per_step=1", "algorithm.buffer_size=2048", "algorithm.learning_start=0",
                 f"algorithm.imitation_frequency={frequency}"], f"train-{name}.log")
        trained = folder / "pilot" / name
        events = EventAccumulator(str(trained), size_guidance={"scalars": 0}).Reload()
        counts = matched_updates(events, name, steps, frequency)
        runs[name] = {**counts, "transitions": steps, "imitation_frequency": frequency,
                      "first_epoch_sha256": digest(trained / "model/model_320.pkl")}
    if runs["imitation"]["first_epoch_sha256"] != runs["hybrid"]["first_epoch_sha256"]:
        raise ValueError("The paired policies did not start from the same imitation checkpoint")
    return {"requested_transitions": transitions, "transitions": steps, "policies": runs}


def pilot(source, waymax, recording, folder, first, train_count, heldout_count, transitions, paired=False, planners=False):
    verify_checkout(source, REVISION, "vmax")
    verify_checkout(waymax, WAYMAX_REVISION, "waymax")
    official = recording is None
    recording = recording or waymax / FIXTURE
    if not recording.is_file():
        raise ValueError("Choose a local Waymo Open Motion TFRecord file")
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Choose an empty output folder for the V-Max pilot")
    folder.mkdir(parents=True, exist_ok=True)
    print("Splitting the recording by Waymo scenario ID", flush=True)
    checksum = digest(recording)
    if official and checksum != FIXTURE_SHA256:
        raise ValueError("The official Waymax example failed verification")
    scene_ids = split_records(recording, folder, first, 0 if planners else train_count, heldout_count)
    if planners:
        (folder / "train.tfrecord").unlink()
    if digest(recording) != checksum:
        raise ValueError("The input recording changed during the split")
    write_json(folder / "split.json", {**scene_ids, "source_sha256": checksum})

    def execute(arguments, log):
        with (folder / log).open("w", encoding="utf-8") as output:
            try:
                subprocess.run([sys.executable, "-u", *arguments], cwd=folder, env=environment(source),
                               stdout=output, stderr=subprocess.STDOUT, check=True)
            except subprocess.CalledProcessError as issue:
                tail = (folder / log).read_text(encoding="utf-8", errors="replace")[-1600:]
                raise ValueError(f"Original V-Max failed. {log}\n{tail}") from issue

    if planners:
        training, models = None, {}
    elif paired:
        training = train_matched(execute, source, folder, transitions)
        models = {name: (folder / "pilot" / name, "model_final.pkl") for name in training["policies"]}
    else:
        training, models = train_ppo(execute, source, folder, transitions)
    metrics, checkpoints, rollout = {}, {}, {}
    for kind, (trained, name) in models.items():
        checkpoint = trained / "model" / name
        target = folder / "checkpoints" / kind
        (target / "model").mkdir(parents=True)
        (target / ".hydra").mkdir()
        shutil.copy2(trained / ".hydra/config.yaml", target / ".hydra/config.yaml")
        shutil.copy2(checkpoint, target / "model/model_final.pkl")
        checkpoints[kind] = {"path": checkpoint.relative_to(folder).as_posix(), "sha256": digest(checkpoint)}
    if len({item["sha256"] for item in checkpoints.values()}) != len(checkpoints):
        raise ValueError("V-Max checkpoints are identical")
    policies = ("expert", "idm", "pdm") if planners else ("expert", *models)
    for kind in policies:
        print(f"Evaluating {kind} on the same held-out split", flush=True)
        execute([str(Path(__file__).resolve()), "--evaluate", kind], f"{kind}.log")
        metrics[kind] = read_metrics(folder / f"{kind}-metrics.csv", scene_ids["heldout"])
        replays = read_json(folder / f"{kind}-replay.json")
        if len(replays) != len(scene_ids["heldout"]):
            raise ValueError(f"Incomplete held-out replay for {kind}")
        for token, replay in zip(scene_ids["heldout"], replays):
            outcomes = metrics[kind][token]
            frames = replay["frames"]
            if len(frames) - 1 != outcomes["episode_length"] or any(
                    max(frame["metrics"][event] for frame in frames[1:]) != outcomes[event]
                    for event in ("overlap", "offroad", "run_red_light")):
                raise ValueError(f"Replay diverged from original {kind} evaluation for {token}")
            entry = rollout.setdefault(token, {"road": replay["road"], "origin": replay["origin"], "policies": {}})
            if entry["origin"] != replay["origin"] or entry["road"] != replay["road"]:
                raise ValueError(f"Held-out scene order changed between policies for {token}")
            entry["policies"][kind] = frames
            outcomes["warm_step_p95_ms"] = replay["warm_step_p95_ms"]

    report_type = "VMaxPlanners" if planners else "VMaxMatchedPolicy" if paired else "VMaxPpoPilot"
    write_json(folder / "vmax-pilot.json", {"type": report_type, "schema_version": 1,
               "vmax_revision": REVISION, "waymax_revision": WAYMAX_REVISION, "device": "cpu",
               "input": {"file": recording.name, "sha256": checksum, "official": official, "first": first},
               "scenes": scene_ids, "seed": SEED, "checkpoints": checkpoints,
               "training": training, "metrics": metrics, "replay": rollout}, compact=True)


def train_ppo(execute, source, folder, transitions):
    print("Training original V-Max PPO on the training split", flush=True)
    execute([str(source / "vmax/scripts/training/train.py"), "algorithm=ppo", "path_dataset=train.tfrecord",
             "waymo_dataset=true", f"total_timesteps={transitions}", "num_envs=2", "num_episode_per_epoch=2",
             f"seed={SEED}", "eval_freq=0", "name_exp=pilot", "name_run=ppo", "log_freq=1", "save_freq=2",
             "algorithm.unroll_length=8", "algorithm.batch_size=4", "algorithm.num_minibatches=2",
             "algorithm.grad_updates_per_step=1", "algorithm.network.action_distribution=gaussian"], "train.log")

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    trained = folder / "pilot/ppo"
    events = EventAccumulator(str(trained), size_guidance={"scalars": 0}).Reload()
    gradients = events.Scalars("train/rl_gradient_steps")
    if len(gradients) < 2 or gradients[-1].value <= gradients[0].value:
        raise ValueError("No verified PPO optimizer updates")
    training = {"requested_transitions": transitions, "transitions": gradients[-1].step,
                "gradient_updates": round(gradients[-1].value), "first_transitions": gradients[0].step}
    return training, {"first": (trained, f"model_{gradients[0].step}.pkl"), "final": (trained, "model_final.pkl")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--prepare", type=Path, metavar="CACHE")
    operation.add_argument("--run", type=Path, metavar="OUTPUT_FOLDER")
    operation.add_argument("--evaluate", choices=("expert", "first", "final", "imitation", "hybrid", "idm", "pdm"), help=argparse.SUPPRESS)
    parser.add_argument("--waymax", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--training-scenes", type=int, default=4)
    parser.add_argument("--heldout-scenes", type=int, default=2)
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--planners", action="store_true", help="Evaluate original IDM and PDM without training")
    experiment.add_argument("--paired", action="store_true", help="Compare imitation updates with alternating imitation and SAC")
    parser.add_argument("--transitions", type=int, default=128)
    args = parser.parse_args()

    def cancel(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        if args.evaluate:
            evaluate(args.evaluate)
        elif not args.waymax:
            parser.error("--waymax is required")
        elif args.prepare:
            prepare(args.prepare.resolve(), args.waymax.resolve())
        elif args.upstream and args.first >= 0 and 4 <= args.training_scenes <= 128 \
                and 1 <= args.heldout_scenes <= 32 and 64 <= args.transitions <= 65536:
            pilot(args.upstream.resolve(), args.waymax.resolve(), args.records and args.records.resolve(),
                  args.run.resolve(), args.first, args.training_scenes, args.heldout_scenes, args.transitions, args.paired, args.planners)
        else:
            parser.error("Provide --upstream, a nonnegative offset, 4–128 training and 1–32 held-out scenes, and 64–65536 transitions")
    except KeyboardInterrupt:
        parser.exit(130, "V-Max job stopped.\n")
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"V-Max pilot: {error}\n")


if __name__ == "__main__":
    main()
