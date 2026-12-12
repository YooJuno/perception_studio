"""Score a complete nuScenes validation recording with the official detection devkit."""

import argparse
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .fusion_comparison import checked_capture, read_json, read_nuscenes_submission, sha256, write_json
else:
    from fusion_comparison import checked_capture, read_json, read_nuscenes_submission, sha256, write_json


SPLIT_BY_RELEASE = {"v1.0-mini": "mini_val", "v1.0-trainval": "val"}
EVALUATION_CONFIG = "detection_cvpr_2019"
MODALITIES = ("use_camera", "use_lidar", "use_radar", "use_map", "use_external")


def recording_source(recording, dataset_root, requested_split):
    manifest = recording / "frames.jsonl" if recording.is_dir() else recording
    import_path = manifest.parent / "import.json"
    if import_path.is_file():
        metadata = read_json(import_path)
        if metadata.get("type") != "NuScenesImport":
            raise ValueError("Choose a prepared nuScenes recording")
        source = metadata["source"]
        release = source["release"]
        split = SPLIT_BY_RELEASE.get(release)
        if split is None or (requested_split and requested_split != split):
            raise ValueError(f"The selected official split does not match release {release}")
        dataset_root = dataset_root or Path(source["dataset"])
    else:
        if dataset_root is None or requested_split is None:
            raise ValueError("Choose a nuScenes import or provide its original dataset root and official split")
        split = requested_split
        release = next(release for release, official_split in SPLIT_BY_RELEASE.items() if official_split == split)
    return manifest.resolve(strict=True), dataset_root.resolve(strict=True), release, split


def official_samples(dataset, scene_names):
    scene_names = set(scene_names)
    scenes = {scene["name"]: scene for scene in dataset.scene if scene["name"] in scene_names}
    if scenes.keys() != scene_names:
        raise ValueError("The original dataset is missing scenes in the official validation split")
    scene_tokens = {scene["token"] for scene in scenes.values()}
    samples = {sample["token"] for sample in dataset.sample if sample["scene_token"] in scene_tokens}
    if len(samples) != sum(scene["nbr_samples"] for scene in scenes.values()):
        raise ValueError("The original dataset is missing keyframes in the official validation split")
    return samples


def verify_split(prepared, official, split):
    if not official or prepared != official:
        raise ValueError(f"Use a complete {split} recording ({len(official)} required samples, "
                         f"{len(official - prepared)} missing, {len(prepared - official)} outside the split)")


def validate_submission(submission):
    if any(type(submission["meta"].get(key)) is not bool for key in MODALITIES):
        raise ValueError("Expected the five boolean nuScenes submission modalities")
    for token, boxes in submission["results"].items():
        for box in boxes:
            if box["sample_token"] != token:
                raise ValueError(f"A detection does not match its sample token {token}")
            score = box.get("detection_score")
            if type(score) not in (int, float) or not 0 <= score <= 1:
                raise ValueError(f"Expected a detection score from 0 to 1 for sample {token}")


def score_recording(recording, source_submission, output, dataset_root=None, requested_split=None):
    try:
        package_version = version("nuscenes-devkit")
        from nuscenes import NuScenes
        from nuscenes.eval.detection.config import config_factory
        from nuscenes.eval.detection.evaluate import NuScenesEval
        from nuscenes.utils.splits import create_splits_scenes
    except (ImportError, PackageNotFoundError) as error:
        raise RuntimeError("Install nuscenes-devkit in the evaluation Python environment") from error

    manifest, dataset_root, release, split = recording_source(recording, dataset_root, requested_split)
    if output.exists():
        raise FileExistsError(f"Choose a new metrics directory: {output}")
    manifest_hash = sha256(manifest)
    frames = checked_capture(manifest, dataset_root, release, None)
    dataset = NuScenes(version=release, dataroot=str(dataset_root), verbose=False)
    expected = official_samples(dataset, create_splits_scenes()[split])
    verify_split({row["sample_token"] for row in frames}, expected, split)
    submission, provenance = read_nuscenes_submission(source_submission, expected)
    validate_submission(submission)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".nuscenes-metrics-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir()
        selected = staging / "submission.json"
        write_json(selected, submission)
        evaluator_output = Path(temporary) / "devkit"
        evaluator = NuScenesEval(dataset, config=config_factory(EVALUATION_CONFIG), result_path=str(selected),
                                 eval_set=split, output_dir=str(evaluator_output), verbose=False)
        with redirect_stdout(sys.stderr):
            evaluator.main(render_curves=False)
        artifacts = {}
        for name in ("metrics_summary.json", "metrics_details.json"):
            with (evaluator_output / name).open(encoding="utf-8") as stream:
                metrics = json.load(stream, parse_constant=lambda _: None)
            write_json(staging / name, metrics)
            artifacts[name] = sha256(staging / name)
        summary = read_json(staging / "metrics_summary.json")
        scores = {key: summary[key] for key in ("mean_ap", "nd_score")}
        if any(type(score) not in (int, float) or not 0 <= score <= 1 for score in scores.values()):
            raise ValueError("The official evaluator did not produce valid mAP and NDS")
        if sha256(manifest) != manifest_hash:
            raise ValueError("The prepared recording changed during evaluation")
        provenance.update(type="NuScenesOfficialDetectionMetrics", schema_version=1,
                          evaluator={"package": "nuscenes-devkit", "version": package_version,
                                     "config": EVALUATION_CONFIG},
                          dataset={"version": release, "split": split, "samples": len(expected),
                                   "prepared_manifest_sha256": manifest_hash},
                          artifacts=artifacts)
        provenance["submission"].update(evaluated_file=selected.name, evaluated_sha256=sha256(selected))
        write_json(staging / "provenance.json", provenance)
        if output.exists():
            raise FileExistsError(f"Choose a new metrics directory: {output}")
        staging.rename(output)

    return {"output": str(output), "split": split, "samples": len(expected), **scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Prepared nuScenes directory or frames.jsonl")
    parser.add_argument("--submission", type=Path, required=True, help="Original nuScenes detection JSON")
    parser.add_argument("--output", type=Path, required=True, help="Create a new evaluation directory")
    parser.add_argument("--dataset-root", type=Path, help="Use an explicit original nuScenes dataset root")
    parser.add_argument("--split", choices=tuple(SPLIT_BY_RELEASE.values()), help="Official validation split")
    args = parser.parse_args()
    try:
        print(json.dumps(score_recording(args.recording, args.submission, args.output.resolve(),
                                         args.dataset_root, args.split), allow_nan=False))
    except (AssertionError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"nuScenes official detection metrics: {error}\n")


if __name__ == "__main__":
    main()
