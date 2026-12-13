"""Run the original SpatialRetrievalAD MapTRv2+Geo checkpoint and map evaluator."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

if __package__:
    from .bevformer_inference import audit_infos, expected_samples, sha256, write_json
    from .cvt_occ_inference import replace_json, read_json
    from .spatial_retrieval_inputs import (MAP_REPOSITORY, MAP_REVISION, MAP_CONFIG, MAP_CHECKPOINT_SHA256,
        original_checkout, checked_geography, tables, audit_geographic_infos, audit_vector_annotations)
    from .spatial_retrieval_cpu import register_original, satellite_projection_views
else:
    from bevformer_inference import audit_infos, expected_samples, sha256, write_json
    from cvt_occ_inference import replace_json, read_json
    from spatial_retrieval_inputs import (MAP_REPOSITORY, MAP_REVISION, MAP_CONFIG, MAP_CHECKPOINT_SHA256,
        original_checkout, checked_geography, tables, audit_geographic_infos, audit_vector_annotations)
    from spatial_retrieval_cpu import register_original, satellite_projection_views


def check_completed(rows, tokens, output):
    if [row["sample_token"] for row in rows] != tokens[:len(rows)]:
        raise ValueError("Resume history differs from the same complete Mini validation scenes")
    for row in rows:
        path = output / "predictions" / (row["sample_token"] + ".pth")
        path.resolve().relative_to(output.resolve())
        if sha256(path) != row["prediction_sha256"]:
            raise ValueError("A completed original map prediction changed")


def source_files(upstream, installed):
    """Reject a different vanilla MMDetection3D package with the same public version."""
    paths = {}
    for path in sorted((upstream / "mmdetection3d/mmdet3d").rglob("*.py")):
        relative = path.relative_to(upstream / "mmdetection3d/mmdet3d")
        if str(relative) == "version.py":  # setup.py generates build metadata only.
            continue
        # Setuptools excludes loose CLI scripts in folders without __init__.py (e.g. unused Waymo utilities).
        if any(not (path.parents[index] / "__init__.py").is_file() for index in range(len(relative.parts) - 1)):
            continue
        checksum = sha256(path)
        if sha256(installed / relative) != checksum:
            raise ValueError("Install the unchanged author's MMDetection3D fork: " + str(relative))
        paths[str(relative)] = checksum
    return paths


def run(args):
    import torch
    import mmcv
    import mmdet3d
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from nuscenes import NuScenes

    original_checkout(args.upstream, MAP_REVISION)
    if sha256(args.checkpoint) != MAP_CHECKPOINT_SHA256:
        raise ValueError("Use the author's original MapTRv2+Geo 24 epoch checkpoint")
    prepared = read_json(args.prepared / "provenance.json")
    source = prepared.get("source", {})
    if (prepared.get("type") != "SpatialRetrievalMapInputs" or source.get("revision") != MAP_REVISION
            or source.get("config") != MAP_CONFIG or source.get("config_sha256") != sha256(args.upstream / MAP_CONFIG)
            or source.get("checkpoint_sha256") != MAP_CHECKPOINT_SHA256
            or source.get("converter") != "tools/maptrv2/custom_nusc_map_converter.py"
            or source.get("converter_sha256") != sha256(args.upstream / source["converter"])):
        raise ValueError("Prepare original offline map vector annotations with this same source and checkpoint")
    root = Path(prepared["dataset"]["root"])
    if prepared["dataset"]["tables_sha256"] != tables(root):
        raise ValueError("The original nuScenes tables changed")
    if prepared["geography_provenance_sha256"] != sha256(args.geography / "provenance.json"):
        raise ValueError("The geographic inputs differ from the original prepared map input")
    checked_geography(args.geography, root)
    for location, checksum in prepared["dataset"]["map_sha256"].items():
        if sha256(root / "maps/expansion" / (location + ".json")) != checksum:
            raise ValueError("An original map expansion label changed")
    for name, checksum in prepared["artifacts"].items():
        if sha256(args.prepared / name) != checksum:
            raise ValueError("An original prepared map annotation changed")
    if (platform.python_version_tuple()[:2] != ("3", "8") or torch.__version__.split("+")[0] != "1.10.0"
            or mmcv.__version__ != "1.4.0" or version("mmdet") != "2.14.0" or mmdet3d.__version__ != "0.17.2"
            or np.__version__ != "1.22.2"):
        raise ValueError("Use the validated original Python 3.8 / Torch 1.10 / MMCV 1.4 / MMDet 2.14 / author's MMDet3D 0.17.2 runtime")
    fork = source_files(args.upstream, Path(mmdet3d.__file__).parent)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; choose the author's CPU reference path")
    torch.set_num_threads(args.threads)
    register_original(args.upstream, cpu=device.type == "cpu")
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader

    class Parallel(MMDataParallel):
        def scatter(self, inputs, kwargs, devices):
            inputs, batches = super().scatter(inputs, kwargs, devices)
            for batch in batches:
                if device.type == "cpu":
                    for name in ("img", "streetview", "satellite"):
                        if name in batch:
                            batch[name] = [image.squeeze(0) for image in batch[name]]
                # Original loader emits 3x4, original encoder indexes a one-view list with [0].
                for augmentation in batch.get("sat_metas", []):
                    for meta in augmentation:
                        meta["lidar3d_to_sat_pix"] = satellite_projection_views(meta["lidar3d_to_sat_pix"])
            return inputs, batches

    cfg = mmcv.Config.fromfile(str(args.upstream / MAP_CONFIG))
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    if args.without_retrieval:
        # Author-provided modality switches; retain and strictly load every original parameter.
        cfg.model.use_streetview = cfg.model.use_satellite = False
    if cfg.model.video_test_mode or cfg.queue_length != 1:
        raise ValueError("This resume path requires the author's stateless queue-length-one test configuration")
    cfg.data.test.update(data_root=str(root), ann_file=str(args.prepared / "nuscenes_map_infos_temporal_val.pkl"),
                         map_ann_file=str(args.output / "map_annotations.json"), test_mode=True)
    dataset = build_dataset(cfg.data.test)
    nusc = NuScenes(version="v1.0-mini", dataroot=str(root), verbose=False)
    scope = audit_infos(dataset.data_infos, expected_samples(nusc))
    scope["geography"] = audit_geographic_infos(dataset.data_infos, args.geography)
    scope["vector_annotations"] = audit_vector_annotations(dataset.data_infos)
    tokens = [info["token"] for info in dataset.data_infos]
    images = {camera["data_path"]: sha256(Path(camera["data_path"])) for info in dataset.data_infos for camera in info["cams"].values()}
    runtime = {"python": platform.python_version(), "torch": torch.__version__, "torchvision": version("torchvision"),
               "mmcv": mmcv.__version__, "mmdet": version("mmdet"), "mmdet3d": mmdet3d.__version__,
               "numpy": np.__version__, "shapely": version("shapely"), "networkx": version("networkx"),
               "device": str(device), "threads": args.threads, "mmdet3d_source_files": fork,
               "adapters": ["Import only the selected original LSS architecture", "Wrap original satellite projection in a one-view list"]}
    if device.type == "cpu":
        runtime["adapters"] += ["Remove MMCV CPU scatter image singleton", "Use author's unchanged QuickCumsum PyTorch pooling reference"]
    identity = {"repository": MAP_REPOSITORY, "revision": MAP_REVISION, "config": MAP_CONFIG,
                "checkpoint_sha256": MAP_CHECKPOINT_SHA256, "prepared_sha256": sha256(args.prepared / "provenance.json"),
                "geography_sha256": sha256(args.geography / "provenance.json"), "camera_sha256": images, "scope": scope, "runtime": runtime}
    if args.without_retrieval:
        identity["ablation"] = {"name": "retrieval_disabled_same_checkpoint", "use_streetview": False, "use_satellite": False,
                                "description": "Disable retrieval using original model switches; not a separately trained camera-only baseline"}
    rows = []
    if args.resume:
        if read_json(args.output / "provenance.json").get("identity") != identity:
            raise ValueError("Resume requires the same original model, inputs and runtime")
        rows = read_json(args.output / "evaluation.json")["frames"]
        check_completed(rows, tokens, args.output)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "predictions").mkdir()
        write_json(args.output / "provenance.json", {"type": "SpatialRetrievalOriginalRun", "schema_version": 1, "identity": identity})
    module = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(module, str(args.checkpoint), map_location="cpu", strict=True)
    print(f"Strictly loaded {sum(p.numel() for p in module.parameters())} original parameters", flush=True)
    wrapper = Parallel(module, device_ids=[]) if device.type == "cpu" else Parallel(module.to(device), device_ids=[device.index or 0])
    wrapper.eval()
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False,
                             shuffler_sampler=cfg.data.shuffler_sampler, nonshuffler_sampler=cfg.data.nonshuffler_sampler)
    target = min(args.max_frames or len(tokens), len(tokens))

    def publish(status, metrics=None, error=None):
        times = [row["forward_ms"] for row in rows][min(5, max(0, len(rows) - 1)):]
        record = {"type": "SpatialRetrievalMiniEvaluation", "schema_version": 1, "status": status,
                  "samples": len(rows), "expected_samples": len(tokens), "complete_split": len(rows) == len(tokens),
                  "scope": scope, "official_metrics": metrics, "frames": rows,
                  "forward_ms": {"mean": float(np.mean(times)), "p95": float(np.percentile(times, 95)), "samples": len(times)} if times else None}
        if args.without_retrieval:
            record["ablation"] = identity["ablation"]
        if error:
            record["error"] = error
        replace_json(args.output / "evaluation.json", record)

    try:
        for index, data in enumerate(loader):
            if index < len(rows):
                continue
            if index >= target:
                break
            started = time.perf_counter()
            with torch.no_grad():
                result = wrapper(return_loss=False, rescale=True, **data)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            values = result[0]["pts_bbox"]
            if (len(result) != 1 or tuple(values["pts_3d"].shape) != (50, 20, 2)
                    or not torch.isfinite(values["pts_3d"]).all() or not torch.isfinite(values["scores_3d"]).all()):
                raise ValueError("The original model returned invalid map vectors")
            info = dataset.data_infos[index]
            destination = args.output / "predictions" / (info["token"] + ".pth")
            with TemporaryDirectory(prefix=".map-prediction-", dir=args.output) as temporary:
                staged = Path(temporary) / "prediction.pth"
                torch.save(result, str(staged))
                staged.replace(destination)
            rows.append({"sample_token": info["token"], "timestamp_ns": int(info["timestamp"]) * 1000,
                         "forward_ms": elapsed, "vectors": int(values["pts_3d"].shape[0]), "prediction_sha256": sha256(destination)})
            publish("running")
            print(f"{len(rows)}/{len(tokens)} {info['token']} forward {elapsed / 1000:.2f}s", flush=True)
        results = [torch.load(str(args.output / "predictions" / (row["sample_token"] + ".pth")), map_location="cpu")[0] for row in rows]
        # Both raw dense results and the author's unfiltered vector conversion remain available.
        result_file = dataset._format_bbox([result["pts_bbox"] for result in results], str(args.output / "original-results"))
        if len(rows) == len(tokens):
            publish("evaluating")
            metrics = dataset._evaluate_single(result_file, metric="chamfer")
            write_json(args.output / "original_metrics.json", {name: float(value) for name, value in metrics.items()})
            publish("complete", {name: float(value) for name, value in metrics.items()})
        else:
            publish("partial")
    except (Exception, KeyboardInterrupt) as error:
        publish("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "checkpoint", "prepared", "geography", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-frames", type=int, help="Bounded path check; original AP is computed only for all 81 validation frames")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--without-retrieval", action="store_true", help="Same checkpoint with original streetview/satellite switches disabled; not a camera-only trained baseline")
    args = parser.parse_args()
    try:
        for key, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, key, value.absolute())
        if args.threads < 1 or (args.max_frames is not None and args.max_frames < 1):
            raise ValueError("Use positive thread and frame counts")
        run(args)
    except (AssertionError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"SpatialRetrievalAD: {error}\n")


if __name__ == "__main__":
    main()
