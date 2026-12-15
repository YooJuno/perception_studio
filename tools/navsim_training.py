"""Train original NAVSIM agents and evaluate held-out recorded trajectories."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import yaml

if __package__:
    from .bevformer_inference import sha256, write_json
else:
    from bevformer_inference import sha256, write_json


REPOSITORY = "https://github.com/autonomousvision/navsim"
REVISION = "0a380a9063d7162ec93d0f51e9990ebac585f720"
UPSTREAM = Path(__file__).resolve().parents[1] / "modules/navsim"
CONFIG = UPSTREAM / "navsim/planning/script/config"
OFFSETS_NS = np.arange(1, 9, dtype=np.int64) * 500_000_000


def camera_agent(args):
    return getattr(args, "agent", "ego-status-mlp") == "latent-transfuser"


def agent_config(args):
    from omegaconf import OmegaConf
    config = OmegaConf.load(CONFIG / ("common/agent/transfuser_agent.yaml" if camera_agent(args) else "common/agent/ego_status_mlp_agent.yaml"))
    if camera_agent(args):
        config.config.latent = True
    return config


def branch_hash(agent, needle):
    digest = hashlib.sha256()
    found = False
    for name, value in agent.named_parameters():
        if needle in name:
            found = True
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    if not found:
        raise ValueError("The original joint agent is missing its " + needle + " parameters")
    return digest.hexdigest()


def split_logs(available, official):
    train, validation = (set(official[key]) for key in ("train_logs", "val_logs"))
    if train & validation or {name.rsplit("_", 2)[0] for name in train} & {
            name.rsplit("_", 2)[0] for name in validation}:
        raise ValueError("Training and validation must use different complete source recordings")
    train, validation = set(available) & train, set(available) & validation
    if not train or not validation:
        raise ValueError("Provide real logs in both original NAVSIM training and validation splits")
    return {"train_logs": sorted(train), "val_logs": sorted(validation),
            "excluded_logs": sorted(set(available) - train - validation)}


def trajectory_errors(predictions, targets):
    predicted, reference = np.asarray(predictions, dtype=float), np.asarray(targets, dtype=float)
    if (predicted.shape != reference.shape or predicted.ndim != 3 or predicted.shape[1:] != (8, 3)
            or len(predicted) == 0 or not np.isfinite(predicted).all() or not np.isfinite(reference).all()):
        raise ValueError("Expected finite matching trajectories at eight original NAVSIM time offsets")
    displacement = np.linalg.norm(predicted[:, :, :2] - reference[:, :, :2], axis=-1)
    heading = np.abs((predicted[:, :, 2] - reference[:, :, 2] + np.pi) % (2 * np.pi) - np.pi)
    return {"samples": len(predicted), "ade_m": float(displacement.mean()),
            "fde_m": float(displacement[:, -1].mean()), "mean_heading_error_rad": float(heading.mean())}


def parameter_hash(agent):
    digest = hashlib.sha256()
    for name, value in agent.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def check_source():
    revision = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(UPSTREAM), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if revision != REVISION or dirty:
        raise ValueError("Initialize the unmodified pinned NAVSIM submodule")


def source_inputs(args):
    check_source()
    official_path = CONFIG / "training/default_train_val_test_log_split.yaml"
    files = {path.stem: path for path in args.logs.glob("*.pkl")}
    selected = split_logs(files, yaml.safe_load(official_path.read_text()))
    used = selected["train_logs"] + selected["val_logs"]
    maps = {path.relative_to(args.maps).as_posix(): sha256(path) for path in args.maps.rglob("*") if path.is_file()}
    if not (args.maps / "nuplan-maps-v1.0.json").is_file() or not any(name.endswith(".gpkg") for name in maps):
        raise ValueError("Use the extracted official nuPlan maps directory")
    record = {"source": {"repository": REPOSITORY, "revision": REVISION,
                       "agent_config_sha256": sha256(CONFIG / ("common/agent/transfuser_agent.yaml" if camera_agent(args) else "common/agent/ego_status_mlp_agent.yaml")),
                       "training_config_sha256": sha256(CONFIG / "training/default_training.yaml"),
                       "split_config_sha256": sha256(official_path)},
            "dataset": {"logs": str(args.logs), "sensor_root": str(args.sensors), "maps": str(args.maps),
                        **selected, "log_sha256": {name: sha256(files[name]) for name in used}, "map_sha256": maps}}
    if camera_agent(args):
        sensor_record = args.logs.parent.parent / "provenance.json"
        sensors = json.loads(sensor_record.read_text())
        if sensors.get("type") != "NavsimMiniCameraTrainingInputs":
            raise ValueError("Prepare the audited original Mini training/validation camera inputs first")
        camera_hashes = {}
        for name, checksum in sensors["artifacts"].items():
            path = (sensor_record.parent / name).resolve()
            path.relative_to(sensor_record.parent.resolve())
            if sha256(path) != checksum:
                raise ValueError("An original training camera or metadata recording changed")
            if name.startswith("sensor_blobs/mini/"):
                relative = path.relative_to(args.sensors.resolve())
                camera_hashes[relative.as_posix()] = checksum
        if not camera_hashes:
            raise ValueError("The joint camera agent requires real original front images")
        record["source"]["agent_settings"] = {"latent": True}
        record["dataset"]["sensor_sha256"] = camera_hashes
        record["dataset"]["sensor_provenance_sha256"] = sha256(sensor_record)
    return record


def evaluate(agent, data, loader, device, directory, model_name="EgoStatusMLP"):
    import torch
    from navsim.agents.constant_velocity_agent import ConstantVelocityAgent

    constant = ConstantVelocityAgent()
    model, targets, baseline = [], [], []
    agent.eval()
    with torch.inference_mode():
        for features, target in loader:
            model.extend(agent({key: value.to(device) for key, value in features.items()})["trajectory"].cpu().numpy())
            targets.extend(target["trajectory"].numpy())
    tokens = data._scene_loader.tokens
    if len(tokens) != len(model) or len(set(tokens)) != len(tokens):
        raise ValueError("Validation predictions do not cover the original held-out scenes exactly once")
    for token in tokens:
        baseline.append(constant.compute_trajectory(data._scene_loader.get_agent_input_from_token(token)).poses)
    with (directory / "predictions.jsonl").open("x", encoding="utf-8") as output:
        for token, prediction, target, reference in zip(tokens, model, targets, baseline):
            row = {"token": token, "frame_id": "navsim_rear_axle", "units": "meters_radians",
                   "future_offset_ns": OFFSETS_NS.tolist(), "predicted_xyh": prediction.tolist(),
                   "recorded_xyh": target.tolist(), "constant_velocity_xyh": reference.tolist()}
            output.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    result = {"type": "NavsimHeldOutTrajectoryErrors", "schema_version": 1,
              "scope": "Held-out original recordings; displacement errors, no closed-loop or EPDMS scoring",
              model_name: trajectory_errors(model, targets), "ConstantVelocity": trajectory_errors(baseline, targets)}
    write_json(directory / "summary.json", result)
    return result


def train(args, stage):
    record = source_inputs(args)
    os.environ["NUPLAN_MAPS_ROOT"] = str(args.maps)
    sys.path.insert(0, str(UPSTREAM))
    import torch
    import pytorch_lightning as pl
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from navsim.planning.script.run_training import build_datasets
    from navsim.planning.training.agent_lightning_module import AgentLightningModule

    if (platform.python_version_tuple()[:2] != ("3", "9") or torch.__version__.split("+")[0] != "2.0.1"
            or pl.__version__ != "2.2.1"):
        raise ValueError("Use the original Python 3.9, PyTorch 2.0.1 and Lightning 2.2.1 runtime")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Choose CPU or an available CUDA device")
    torch.set_num_threads(args.threads)
    pl.seed_everything(0, workers=True)
    agent = instantiate(agent_config(args))
    model_name = "LatentTransFuser" if camera_agent(args) else "EgoStatusMLP"
    if args.checkpoint:
        agent._checkpoint_path = str(args.checkpoint)
        agent.initialize()
        record["initial_checkpoint"] = {"path": str(args.checkpoint), "sha256": sha256(args.checkpoint)}
        if camera_agent(args) and record["initial_checkpoint"]["sha256"] == "d08e97ba6beb937412697d619171553041622859e026a06935a2e0e118e6309d":
            record["initial_checkpoint"].update(repository="autonomousvision/navsim_baselines",
                revision="a068068540abdc32dd6985830ae8463a7ac2f9d2", file="ltf/ltf_seed_0.ckpt")
    cfg = OmegaConf.load(CONFIG / "training/default_training.yaml")
    cfg.output_dir = str(stage)
    cfg.train_logs = record["dataset"]["train_logs"]
    cfg.val_logs = record["dataset"]["val_logs"]
    cfg.train_test_split = {"scene_filter": OmegaConf.load(CONFIG / "common/train_test_split/scene_filter/all_scenes.yaml")}
    cfg.navsim_log_path = str(args.logs)
    cfg.original_sensor_path = str(args.sensors)
    cfg.cache_path = str(stage / "training_cache")
    cfg.force_cache_computation = True
    print("NAVSIM | Preparing training and validation scenes", flush=True)
    train_data, val_data = build_datasets(cfg, agent)
    # Keep the seeded shuffle independent of the filesystem's directory enumeration order.
    for data in (train_data, val_data):
        data._scene_loader.scene_frames_dicts = dict(sorted(data._scene_loader.scene_frames_dicts.items()))
    train_tokens = set(train_data._scene_loader.tokens)
    val_tokens = set(val_data._scene_loader.tokens)
    if not train_tokens or not val_tokens or train_tokens & val_tokens:
        raise ValueError("Original loaders did not produce disjoint nonempty train/validation scenes")
    write_json(stage / "splits.json", {"train": sorted(train_tokens), "validation": sorted(val_tokens),
                                       "logs": {key: record["dataset"][key] for key in ("train_logs", "val_logs", "excluded_logs")}})
    batch_size = args.batch_size or (4 if camera_agent(args) else 64)
    train_loader = DataLoader(train_data, batch_size=batch_size, num_workers=0, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, num_workers=0, shuffle=False)
    before = parameter_hash(agent)
    if camera_agent(args):
        # Preserve the exact pre-update model, including a supplied original checkpoint.
        torch.save({"state_dict": agent.state_dict()}, str(stage / "initial.ckpt"))
    branches = ("image_encoder", "_trajectory_head") if camera_agent(args) else ()
    before_branches = {name: branch_hash(agent, name) for name in branches}
    agent.to(device)
    initial = stage / "initial-validation"
    initial.mkdir()
    print("NAVSIM | Evaluating the initial model", flush=True)
    with torch.random.fork_rng(devices=[]):
        initial_scores = evaluate(agent, val_data, val_loader, device, initial, model_name)
    lightning = AgentLightningModule(agent=agent)
    losses = []

    class RecordLoss(pl.Callback):
        gradients = None

        def on_train_batch_start(self, trainer, module, batch, batch_idx):
            if args.max_steps:
                print(f"NAVSIM | Training · step {trainer.global_step + 1} / {min(args.max_steps, args.epochs * len(train_loader))}", flush=True)
            elif batch_idx == 0:
                print(f"NAVSIM | Training · epoch {trainer.current_epoch + 1} / {args.epochs}", flush=True)

        def on_before_optimizer_step(self, trainer, module, optimizer):
            if not branches:
                return
            values = {}
            for branch in branches:
                norms = [float(parameter.grad.detach().norm()) ** 2 for name, parameter in module.agent.named_parameters()
                         if branch in name and parameter.grad is not None]
                values[branch] = float(np.sqrt(sum(norms)))
                if not np.isfinite(values[branch]) or values[branch] <= 0:
                    raise ValueError("The original joint loss did not produce a finite nonzero " + branch + " gradient")
            self.gradients = values

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            value = float(loss.detach().cpu())
            if not np.isfinite(value):
                raise ValueError("The original training loss became nonfinite")
            losses.append({"step": trainer.global_step, "epoch": trainer.current_epoch, "loss": value,
                           "lr": trainer.optimizers[0].param_groups[0]["lr"]})
            if self.gradients:
                losses[-1]["gradient_l2"] = self.gradients

    params = OmegaConf.to_container(cfg.trainer.params, resolve=True)
    params.update(max_epochs=args.epochs, accelerator=device.type, devices=[device.index or 0] if device.type == "cuda" else 1,
                  strategy="auto", precision="16-mixed" if device.type == "cuda" else "32-true",
                  default_root_dir=str(stage), enable_progress_bar=False)
    if args.max_steps:
        params["max_steps"] = args.max_steps
    callbacks = agent.get_training_callbacks()
    if camera_agent(args):
        # Original visualization callback unconditionally requires a LiDAR feature absent in the latent camera-only agent.
        callbacks = [callback for callback in callbacks if callback.__class__.__name__ != "TransfuserCallback"]
    trainer = pl.Trainer(**params, callbacks=callbacks + [RecordLoss()])
    started = time.monotonic()
    trainer.fit(lightning, train_dataloaders=train_loader, val_dataloaders=val_loader)
    elapsed = time.monotonic() - started
    after = parameter_hash(agent)
    completed_epochs = sum(sum(row["epoch"] == epoch for row in losses) == len(train_loader)
                           for epoch in {row["epoch"] for row in losses})
    after_branches = {name: branch_hash(agent, name) for name in branches}
    if any(before_branches[name] == after_branches[name] for name in branches):
        raise ValueError("The original optimizer did not update both camera encoder and trajectory head")
    if not losses or before == after:
        raise ValueError("The original optimizer did not update model parameters")
    trainer.save_checkpoint(str(stage / "trained.ckpt"))
    final = stage / "trained-validation"
    final.mkdir()
    print("NAVSIM | Evaluating the trained model", flush=True)
    final_scores = evaluate(agent.to(device), val_data, val_loader, device, final, model_name)
    # Verify that the published checkpoint, not only the live module, reproduces the validation predictions.
    reloaded = instantiate(agent_config(args))
    reloaded._checkpoint_path = str(stage / "trained.ckpt")
    reloaded.initialize()
    if parameter_hash(reloaded) != after:
        raise ValueError("The saved checkpoint did not preserve the trained parameters")
    write_json(stage / "training.json", {"epochs": completed_epochs, "configured_max_epochs": args.epochs,
                                        "optimizer_steps": trainer.global_step, "seconds": elapsed,
                                        "initial_parameter_sha256": before, "trained_parameter_sha256": after, "losses": losses,
                                        "initial_validation": initial_scores, "trained_validation": final_scores,
                                        "branch_parameters": {name: {"initial_sha256": before_branches[name], "trained_sha256": after_branches[name]} for name in branches}})
    record.update(type="NavsimOriginalTraining", schema_version=1, agent="LatentTransFuser" if camera_agent(args) else "EgoStatusMLPAgent",
                  scope=("Original camera encoder and planner joint imitation on disjoint Mini recordings; bounded training, no closed-loop/RL"
                         if camera_agent(args) else "Original available train/val log subsets; vehicle-state imitation baseline, no camera encoder or RL"),
                  runtime={"python": platform.python_version(), "torch": torch.__version__, "lightning": pl.__version__,
                           "nuplan": importlib.metadata.version("nuplan-devkit"), "device": str(device), "threads": args.threads},
                  training={"seed": 0, "epochs": completed_epochs, "configured_max_epochs": args.epochs,
                            "optimizer_steps": trainer.global_step,
                            "training_samples": len(train_tokens), "validation_samples": len(val_tokens),
                            "batch_size": batch_size, "data_workers": 0, "precision": params["precision"]},
                  artifacts={path.relative_to(stage).as_posix(): sha256(path) for path in stage.rglob("*")
                             if path.is_file() and "training_cache" not in path.parts})
    if camera_agent(args):
        record["runtime"]["adapters"] = ["Omit original visualization-only callback requiring a missing LiDAR feature"]
    return record


def verify(args, stage):
    actual = source_inputs(args)
    run = args.verify_run
    previous = json.loads((run / "provenance.json").read_text())
    if (previous.get("type") != "NavsimOriginalTraining" or previous.get("schema_version") != 1
            or previous.get("source") != actual["source"]
            or any(previous["dataset"].get(key) != actual["dataset"][key]
                   for key in ("train_logs", "val_logs", "log_sha256", "map_sha256", *(["sensor_sha256"] if camera_agent(args) else [])))):
        raise ValueError("The trained model belongs to a different original source or recorded dataset")
    for name, checksum in previous["artifacts"].items():
        path = (run / name).resolve()
        path.relative_to(run.resolve())
        if sha256(path) != checksum:
            raise ValueError(f"An original training artifact changed: {name}")
    os.environ["NUPLAN_MAPS_ROOT"] = str(args.maps)
    sys.path.insert(0, str(UPSTREAM))
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from navsim.common.dataloader import SceneLoader
    from navsim.planning.training.dataset import Dataset

    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Choose CPU or an available CUDA device")
    torch.set_num_threads(args.threads)
    agent = instantiate(agent_config(args))
    agent._checkpoint_path = str(run / "trained.ckpt")
    agent.initialize()
    training = json.loads((run / "training.json").read_text())
    if parameter_hash(agent) != training["trained_parameter_sha256"]:
        raise ValueError("The trained checkpoint has a different parameter identity")
    scene_filter = instantiate(OmegaConf.load(CONFIG / "common/train_test_split/scene_filter/all_scenes.yaml"))
    scene_filter.log_names = actual["dataset"]["val_logs"]
    scenes = SceneLoader(data_path=args.logs, original_sensor_path=args.sensors,
                         scene_filter=scene_filter, sensor_config=agent.get_sensor_config())
    scenes.scene_frames_dicts = dict(sorted(scenes.scene_frames_dicts.items()))
    data = Dataset(scene_loader=scenes, feature_builders=agent.get_feature_builders(),
                   target_builders=agent.get_target_builders())
    batch_size = previous["training"]["batch_size"]
    scores = evaluate(agent.to(device), data, DataLoader(data, batch_size=batch_size, num_workers=0, shuffle=False), device, stage,
                      "LatentTransFuser" if camera_agent(args) else "EgoStatusMLP")
    def rows(path):
        values = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        result = {row["token"]: row for row in values}
        if not result or len(result) != len(values):
            raise ValueError("Checkpoint verification needs unique original validation tokens")
        return result
    expected, repeated = rows(run / "trained-validation/predictions.jsonl"), rows(stage / "predictions.jsonl")
    if expected.keys() != repeated.keys():
        raise ValueError("Checkpoint verification used a different set of validation scenes")
    maximum = 0.
    for token in expected:
        for key in ("predicted_xyh", "recorded_xyh", "constant_velocity_xyh"):
            a, b = np.asarray(expected[token][key]), np.asarray(repeated[token][key])
            if a.shape != b.shape or not np.allclose(a, b, atol=1e-6, rtol=1e-6):
                raise ValueError("The saved checkpoint did not reproduce the held-out validation trajectories")
            maximum = max(maximum, float(np.abs(a - b).max()))
    return {"type": "NavsimCheckpointVerification", "schema_version": 1,
            "training_run_sha256": sha256(run / "provenance.json"), "checkpoint_sha256": sha256(run / "trained.ckpt"),
            "source": actual["source"], "dataset": actual["dataset"], "summary": scores,
            "runtime": {"device": str(device), "python": platform.python_version(), "torch": torch.__version__},
            "validation_samples": len(expected), "max_absolute_difference": maximum,
            "artifacts": {name: sha256(stage / name) for name in ("predictions.jsonl", "summary.json")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True, help="Original OpenScene Mini or trainval pickle directory")
    parser.add_argument("--sensors", type=Path, required=True, help="Original sensor root; EgoStatusMLP uses no sensor images")
    parser.add_argument("--maps", type=Path, required=True, help="Extracted official nuplan-maps-v1.0 directory")
    parser.add_argument("--checkpoint", type=Path, help="Optional original checkpoint for the selected agent to fine-tune")
    parser.add_argument("--agent", choices=("ego-status-mlp", "latent-transfuser"), default=None)
    parser.add_argument("--batch-size", type=int, help="Defaults to 64 for state-only, 4 for joint camera training")
    parser.add_argument("--max-steps", type=int, help="Bounded original optimizer update count; no convergence claim")
    parser.add_argument("--verify-run", type=Path, help="Reload a saved run and reproduce every validation trajectory from raw logs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        for key, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, key, value.absolute())
        if args.agent is None:
            previous_agent = json.loads((args.verify_run / "provenance.json").read_text())["agent"] if args.verify_run else "EgoStatusMLPAgent"
            args.agent = "latent-transfuser" if previous_agent == "LatentTransFuser" else "ego-status-mlp"
        if args.epochs <= 0 or args.threads <= 0:
            raise ValueError("Choose positive training epochs and CPU thread counts")
        if (args.batch_size is not None and args.batch_size < 1) or (args.max_steps is not None and args.max_steps < 1):
            raise ValueError("Use positive batch sizes and optimizer update counts")
        if args.verify_run and args.checkpoint:
            raise ValueError("Checkpoint verification uses the trained.ckpt in its original run")
        if os.path.lexists(args.output):
            raise FileExistsError("Choose a new training output directory")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".navsim-training-", dir=args.output.parent) as temporary:
            stage = Path(temporary) / "result"
            stage.mkdir()
            record = verify(args, stage) if args.verify_run else train(args, stage)
            write_json(stage / "provenance.json", record)
            if os.path.lexists(args.output):
                raise FileExistsError("Another process created the training output directory")
            stage.rename(args.output)
        print(args.output)
    except (AssertionError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"NAVSIM training: {error}\n")


if __name__ == "__main__":
    main()
