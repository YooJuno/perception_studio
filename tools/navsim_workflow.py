"""Prepare, train, reload and review the authors' NAVSIM agents from Studio."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
from tempfile import TemporaryDirectory
from types import SimpleNamespace

if __package__:
    from . import navsim_runtime as runtime, navsim_training_data as data
    from .navsim_training import check_source, REVISION, sha256
    from .nuscenes_download import install_lock
else:
    import navsim_runtime as runtime
    import navsim_training_data as data
    from navsim_training import check_source, REVISION, sha256
    from nuscenes_download import install_lock

MODELS = {"state": "ego-status-mlp", "camera": "latent-transfuser"}
LTF_REVISION = "a068068540abdc32dd6985830ae8463a7ac2f9d2"
LTF_HASH = "d08e97ba6beb937412697d619171553041622859e026a06935a2e0e118e6309d"


def status(message):
    print("NAVSIM | " + message, flush=True)


def publish(path, record):
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_space(folder, minimum):
    if shutil.disk_usage(folder).free < minimum:
        raise ValueError(f"Allow {minimum / 1e9:.1f} GB of free space for this step.")


def check_logs(root, expected_type):
    record = read(root / "provenance.json")
    if record["type"] != expected_type or record["dataset_revision"] != data.DATA_REVISION:
        raise ValueError("Choose the original OpenScene Mini inputs.")
    # SceneLoader enumerates the whole folder. Check for added pickles as well as modified ones.
    logs = root / "navsim_logs/mini"
    expected = {key: digest for key, digest in record["artifacts"].items() if key.startswith("navsim_logs/mini/")}
    if not expected or {p.relative_to(root).as_posix(): sha256(p) for p in logs.glob("*.pkl")} != expected:
        raise ValueError("The prepared Mini log files changed. Restore the original recording files.")
    return record


def inputs(cache, camera, python):
    mini, archives = cache / "mini", cache / "archives"
    warmup = cache.parent / "datasets/navsim-warmup-v2"
    if not mini.exists():
        shared = warmup / "dataset/nuplan-maps-v1.0"
        require_space(cache, 1_800_000_000 if data.reusable_maps(shared) else 4_100_000_000)
        status("Downloading OpenScene Mini and checking maps")
        data.fetch(SimpleNamespace(output=mini, cache=archives, reuse_maps=shared))
    status("Checking recorded logs and maps")
    record = check_logs(mini, "NavsimMiniTrainingInputs")
    maps = mini / "nuplan-maps-v1.0"
    if "shared_maps" in record:
        maps = Path(record["shared_maps"])
        if not data.reusable_maps(maps):
            raise ValueError("Restore the shared nuPlan maps in the NAVSIM warmup dataset.")
    elif not data.reusable_maps(maps):
        raise ValueError("Restore the nuPlan maps in the Mini folder.")
    if not camera:
        return mini, maps, None

    cameras = cache / "cameras"
    if not cameras.exists():
        require_space(cache, 10_300_000_000)
        status("Preparing three front cameras · 2.64 GB")
        runtime.command(python, "-Bu", runtime.TOOLS / "navsim_training_cameras.py",
                        "--inputs", mini, "--cache", archives, "--output", cameras)
    sensors = check_logs(cameras, "NavsimMiniCameraTrainingInputs")
    if sensors["source_inputs_sha256"] != sha256(mini / "provenance.json"):
        raise ValueError("The camera inputs belong to another Mini dataset.")
    checkpoint = warmup / "checkpoints/ltf_seed_0.ckpt"
    if not checkpoint.is_file() or sha256(checkpoint) != LTF_HASH:
        status("Checking Latent TransFuser weights · 673 MB")
        checkpoint = archives / "ltf_seed_0.ckpt"
        data.download(f"https://huggingface.co/autonomousvision/navsim_baselines/resolve/{LTF_REVISION}/ltf/ltf_seed_0.ckpt",
                      checkpoint, LTF_HASH, ssl_context=data.tls_context())
    return cameras, maps, checkpoint


def prepare_environment(args):
    cache = args.cache
    check_source()
    versions = None
    if args.environment:
        python = runtime.interpreter(args.environment.absolute())
    else:
        if args.device == "cuda":
            raise ValueError("Select the folder of a CUDA-enabled Python environment first.")
        python = runtime.interpreter(cache / "runtime")
        if not python.is_file():
            require_space(cache, 2_400_000_000)
        marker = cache / "runtime.json"
        pin = {"requirements": sha256(runtime.REQUIREMENTS), "nuplan": runtime.NUPLAN}
        if python.is_file() and marker.is_file() and read(marker) == pin:
            runtime.check_nuplan(cache / "nuplan")
            try:
                status("Checking the installed CPU environment")
                versions = runtime.probe(python)
            except (RuntimeError, ValueError, OSError):
                status("Repairing the installed CPU environment")
        if versions is None:
            status("Installing Python 3.9 and the NAVSIM CPU environment")
            python = runtime.install(cache)
    status("Checking the NAVSIM environment")
    versions = versions or runtime.probe(python, args.device == "cuda")
    if not args.environment:
        publish(marker, pin)
    return python, versions


def prepare(args):
    cache = args.cache
    python, versions = prepare_environment(args)
    source, _, _ = inputs(cache, args.model == "camera", python)
    record = {"revision": REVISION, "runtime": versions, "python": str(python),
              "model": args.model, "device": args.device, "managed": not args.environment,
              "input_sha256": sha256(source / "provenance.json")}
    if not args.environment:
        record["requirements"] = sha256(runtime.REQUIREMENTS)
    publish(cache / (args.model + ".json"), record)
    status("Ready to train")


def run(args):
    check_source()
    cache = args.cache
    settings = read(cache / (args.model + ".json"))
    if settings["model"] != args.model or settings["revision"] != REVISION:
        raise ValueError("Prepare NAVSIM for the current source version first.")
    if settings["managed"]:
        runtime.check_nuplan(cache / "nuplan")
        if "requirements" in settings and settings["requirements"] != sha256(runtime.REQUIREMENTS):
            raise ValueError("NAVSIM dependencies have changed. Run setup again.")
    python = Path(settings["python"])
    if not python.is_file():
        raise ValueError("The configured Python environment is missing. Run setup again.")
    camera = args.model == "camera"
    source, maps, checkpoint = inputs(cache, camera, python)
    if settings["input_sha256"] != sha256(source / "provenance.json"):
        raise ValueError("The training inputs changed. Prepare NAVSIM again.")
    output = cache / "runs" / args.model / f"run-{args.run_id}"
    output.mkdir(parents=True, exist_ok=True)
    train, verify, review = (output / name for name in ("training", "verification", "review"))
    command = [python, "-Bu", runtime.TOOLS / "navsim_training.py", "--logs", source / "navsim_logs/mini",
               "--sensors", source / "sensor_blobs/mini", "--maps", maps, "--agent", MODELS[args.model],
               "--device", settings["device"], "--threads", args.threads]
    if not train.exists():
        require_space(cache, 6_000_000_000 if camera else 350_000_000)
        options = ["--checkpoint", checkpoint, "--max-steps", args.steps, "--batch-size", args.batch] if camera else []
        # The camera UI limits optimizer steps. Do not let a hidden state-only epoch setting truncate it.
        epochs = args.steps if camera else args.epochs
        status("Loading original NAVSIM agent")
        runtime.command(*command, "--epochs", epochs, *options, "--output", train)
    trained = read(train / "provenance.json")
    if (trained["type"] != "NavsimOriginalTraining" or
            trained["agent"] != ("LatentTransFuser" if camera else "EgoStatusMLPAgent") or
            trained["source"]["revision"] != REVISION or
            Path(trained["dataset"]["logs"]) != source / "navsim_logs/mini" or
            Path(trained["dataset"]["maps"]) != maps):
        raise ValueError("The saved training run uses a different agent or dataset.")
    if not verify.exists():
        status("Reloading the checkpoint and comparing every validation trajectory")
        runtime.command(*command, "--verify-run", train, "--output", verify)
    checked = read(verify / "provenance.json")
    if (checked["type"] != "NavsimCheckpointVerification" or
            checked["training_run_sha256"] != sha256(train / "provenance.json") or
            checked["checkpoint_sha256"] != sha256(train / "trained.ckpt") or
            checked["checkpoint_sha256"] != trained["artifacts"]["trained.ckpt"] or
            not checked["validation_samples"] or checked["validation_samples"] != trained["training"]["validation_samples"]):
        raise ValueError("The saved checkpoint verification does not match this training run.")
    if not review.exists():
        status("Rendering held-out cases on the original maps")
        runtime.command(python, "-Bu", runtime.TOOLS / "navsim_training_review.py", train,
                        "--count", 8, "--output", review)
    comparison = review / "comparison.json"
    report = read(review / "provenance.json")
    if (report["validation_run_sha256"] != checked["training_run_sha256"] or
            sha256(comparison) != report["artifacts"]["comparison.json"]):
        raise ValueError("The review belongs to another checkpoint.")
    for folder, record in ((verify, checked), (review, report)):
        for name, digest in record["artifacts"].items():
            path = (folder / name).resolve()
            path.relative_to(folder.resolve())
            if sha256(path) != digest:
                raise ValueError("A saved validation or review file changed.")
    publish(output / "completed.json", {"training": trained["training"], "agent": trained["agent"],
                                        "checkpoint_sha256": checked["checkpoint_sha256"],
                                        "max_absolute_difference": checked["max_absolute_difference"],
                                        "comparison_sha256": sha256(comparison)})
    status("Validation complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, default="state")
    parser.add_argument("--environment", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--run-id", type=int)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()
    if args.action == "train" and (not args.run_id or args.run_id < 1 or
                                    min(args.epochs, args.steps, args.batch, args.threads) < 1):
        parser.error("Choose a positive run number and positive training settings.")
    args.cache = args.cache.absolute()
    os.environ.update(MPLBACKEND="Agg", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)

    def cancel(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        args.cache.mkdir(parents=True, exist_ok=True)
        with install_lock(args.cache / ".training.lock"):
            (prepare if args.action == "prepare" else run)(args)
    except KeyboardInterrupt:
        parser.exit(130, "NAVSIM canceled\n")
    except BlockingIOError:
        parser.exit(1, "NAVSIM: Another training job is running.\n")
    except (ValueError, TypeError, OSError, KeyError, RuntimeError) as error:
        parser.exit(1, f"NAVSIM: {error}\n")


if __name__ == "__main__":
    main()
