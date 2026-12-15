"""Review DriveMA two-turn outputs using the author's Waymo validation split and scorers."""

import argparse
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

if __package__:
    from .nuscenes_download import install_lock
    from .processing_queue import digest, write_json
else:
    from nuscenes_download import install_lock
    from processing_queue import digest, write_json


REVISION = "de20e6c64878bc3413d26d69362c3be9b3a91533"
DATA_REVISION = "3c802648a3b0930ea4af70c12e11520094cd449e"
DATA_SHA = "71b1cb36d0a24c2f93839e8e0124bdddc03630ad30ca04a91d53ab66473d0e77"
FILES = {
    "cal_ade.py": "9a85581b01038f148413c8c86290bb19b74c8a33ed1e8cb17ace33e373d7aa96",
    "cal_ade_rfs.py": "bc8130b64da0879e3bba79ced6f424949da870f3ee2820bcc5d6c43d7a63e687",
    "cal_consistency.py": "d2324ebbbd1735d84a2d1de68eaf297101ea2444b045c88e4a344d68c7caa0c3",
    "cal_meta_action_acc.py": "bffae9ed344004f302f7babba75a2cb860166e5be94e3e25df7a619ec39c9c7b",
    "rater_feedback_utils.py": "7380127888d83421978f8108e8f7c81a8e9c1e1babb0c076fb10610b7967d0ee",
}
DATA = {
    "data/train_data/meta_data/val_samples_479.jsonl": "49b348407080bc04f256048cfa9b79dee89e85efe8809a125d6a4bbddeaed7ac",
    "data/val_data_w_action_label/val_samples_479_meta_action_label.jsonl":
        "34f95050593bd691581406aa5c56a88d8bb0e1d7b9aceebdc09588810f4f1cec",
}


def get(url, file, max_bytes):
    subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "20", "--max-time", "180",
                    "--max-filesize", str(max_bytes), url, "-o", str(file)], check=True)
    if file.stat().st_size > max_bytes:
        raise ValueError(f"Download exceeds {max_bytes} bytes")


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    with install_lock(cache / ".prepare.lock"), TemporaryDirectory(prefix=".drivema-", dir=cache) as temp:
        temp = Path(temp)
        source = cache / "original" / REVISION
        source.mkdir(parents=True, exist_ok=True)
        for name, sha in FILES.items():
            target = source / name
            if target.is_file() and digest(target) == sha:
                continue
            print(f"Fetching DriveMA {name}", flush=True)
            partial = temp / name
            get(f"https://raw.githubusercontent.com/Tsinghua-MARS-Lab/DriveMA/{REVISION}/tools/eval/{name}", partial, 250_000)
            if digest(partial) != sha:
                raise ValueError(f"Author's scorer hash differs for {name}")
            partial.replace(target)
        data = cache / "validation" / DATA_REVISION
        data.mkdir(parents=True, exist_ok=True)
        records = {member: data / Path(member).name for member in DATA}
        if all(path.is_file() and digest(path) == DATA[member] for member, path in records.items()):
            return source, tuple(records.values())
        print("Downloading the official DriveMA validation annotations", flush=True)
        archive = temp / "annotations.zip"
        get(f"https://huggingface.co/datasets/zwc2003/DriveMA_Datasets/resolve/{DATA_REVISION}/DriveMA_Datasets.zip?download=true",
            archive, 153_000_000)
        if digest(archive) != DATA_SHA:
            raise ValueError("DriveMA annotation archive hash differs")
        with ZipFile(archive) as bundle:
            for member, dest in records.items():
                if bundle.getinfo(member).file_size > 25_000_000:
                    raise ValueError("Unexpected DriveMA validation file size")
                partial = temp / dest.name
                partial.write_bytes(bundle.read(member))
                if digest(partial) != DATA[member]:
                    raise ValueError(f"DriveMA validation file hash differs for {dest.name}")
                partial.replace(dest)
        return source, tuple(records.values())


def index_rows(file, repeat=None):
    if file.stat().st_size > 32_000_000:
        raise ValueError("Choose a DriveMA JSONL under 32 MB")
    result = {}
    with file.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if repeat is not None and row.get("repeat_idx", 0) != repeat:
                continue
            sid = row.get("sample_id")
            if not isinstance(sid, str) or not sid or sid in result:
                raise ValueError("Each DriveMA row needs a unique sample_id for the selected repeat")
            result[sid] = row
    return result


def trajectory(points, count):
    xy = np.asarray(points, dtype=float)
    if (xy.ndim != 2 or xy.shape[0] != count or xy.shape[1] not in (2, 3) or
            not np.isfinite(xy).all() or np.abs(xy).max() > 1_000):
        raise ValueError(f"Expected {count} finite waypoints")
    return xy[:, :2]


def answer(points):
    return "<answer>" + json.dumps({"future_trajectory": points.tolist()}, allow_nan=False) + "</answer>"


def errors(metrics, measured, predicted):
    return {f"{key}_{seconds}s_m": float(function(predicted, measured, seconds))
            for seconds in (3, 5) for key, function in (("ade", metrics.calculate_ade), ("fde", metrics.calculate_fde))}


def rater_scores(module, meta, inputs, stage, kind):
    pref, speeds = module._load_pref_and_initial_speed_maps_from_jsonl(str(meta))
    output = stage / f"{kind}-rfs.jsonl"
    args = module.build_argparser().parse_args(["--output-jsonl", str(output)])
    args.score_th = None
    result = module.run_rfs_evaluation(args, inputs, pref, speeds, None, module._try_import_rater_feedback_utils()[0])
    return {sid: row["RFS"] for sid, row in index_rows(output).items()} if result else {}


def summarize(rows, key):
    items = [row[key] for row in rows if row.get(key) is not None]
    values = {"count": len(items), "total": len(rows)}
    for name in ("ade_3s_m", "fde_3s_m", "ade_5s_m", "fde_5s_m", "rfs"):
        measured = [row[name] for row in items if row.get(name) is not None]
        values[name] = float(np.mean(measured)) if measured else None
    values["rfs_count"] = sum(row.get("rfs") is not None for row in items)
    return values


def review(cache, output, predictions, repeat, inference=None):
    if output.exists():
        raise FileExistsError("Choose a new DriveMA report directory")
    source, (meta_file, action_file) = prepare(cache)
    sys.path.insert(0, str(source))
    ade, rfs, consistency, action = (importlib.import_module(name) for name in
        ("cal_ade", "cal_ade_rfs", "cal_consistency", "cal_meta_action_acc"))
    meta, labels = index_rows(meta_file), index_rows(action_file)
    if len(meta) != 479 or meta.keys() != labels.keys():
        raise ValueError("DriveMA validation IDs differ from the official 479 pairs")
    submitted = index_rows(predictions, repeat) if predictions else {}
    if predictions and (not submitted or submitted.keys() - meta.keys()):
        raise ValueError("Prediction sample IDs must match the DriveMA validation split")

    rows, baseline_inputs, model_inputs = [], [], []
    for sid in sorted(submitted or meta):
        capture, label = meta[sid], labels[sid]
        if capture["future_traj"] != label["future_traj"]:
            raise ValueError(f"Conflicting DriveMA recorded trajectory for {sid}")
        measured = trajectory(capture["future_traj"], 20)[3::4]
        velocity = np.asarray(capture["current_vel"], dtype=float)
        if velocity.shape != (2,) or not np.isfinite(velocity).all():
            raise ValueError(f"Invalid current velocity for {sid}")
        baseline = np.arange(1, 6)[:, None] * velocity
        baseline_inputs.append({"sample_id": sid, "generation": answer(baseline)})
        long, lat = label["longitudinal_action"], label["lateral_action"]
        recorded = consistency.consistency_from_label_and_trajectory(answer(measured), long, lat)
        row = {"sample_id": sid, "intent": capture["intent"], "reference": {"longitudinal": long, "lateral": lat},
               "recorded_xy_m": measured.tolist(), "baseline": {"xy_m": baseline.tolist(), **errors(ade, measured, baseline)},
               "recorded_action_check": recorded, "prediction": None}
        if sid in submitted:
            s = submitted[sid]
            first, second = s.get("generation_turn1"), s.get("generation_turn2")
            if not isinstance(first, str) or not isinstance(second, str) or max(len(first), len(second)) > 50_000:
                raise ValueError(f"Expected the original two-turn DriveMA output for {sid}")
            combined = first + "\n\n" + second
            decision = action.parse_actions_from_generation(first)
            row["generated"] = {"turn1": first[:10000], "turn2": second[:10000],
                                "display_truncated": max(len(first), len(second)) > 10000,
                                "action_label_match": bool(action.longitudinal_match(decision[0], long) and
                                                           action.lateral_match(decision[1], lat)),
                                "trajectory_action_check": None}
            try:
                path = trajectory(ade.parse_trajectory(second), 5)
            except (TypeError, ValueError):
                row["prediction_status"] = "invalid_waypoints"
            else:
                row["prediction"] = {"xy_m": path.tolist(), **errors(ade, measured, path)}
                row["generated"]["trajectory_action_check"] = consistency.consistency_from_generation(combined)
                model_inputs.append({"sample_id": sid, "generation": answer(path)})
        rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".drivema-review-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for key, inputs in (("baseline", baseline_inputs), ("prediction", model_inputs)):
            if not inputs:
                continue
            ratings = rater_scores(rfs, meta_file, inputs, stage, key)
            for row in rows:
                if row[key] is not None:
                    row[key]["rfs"] = ratings.get(row["sample_id"])
        paired = [row for row in rows if row["prediction"] is not None]
        generations = [row["generated"] for row in rows if "generated" in row]
        checks = [result["trajectory_action_check"] for result in generations if result["trajectory_action_check"] is not None]
        report = {"schema_version": 1, "type": "DriveMAReview", "source_revision": REVISION,
                  "dataset_revision": DATA_REVISION, "dataset_sha256": DATA_SHA, "repeat": repeat,
                  "prediction_sha256": digest(predictions) if predictions else None, "samples": len(rows),
                  "summary": {"baseline": summarize(rows, "baseline"), "prediction": summarize(rows, "prediction"),
                              "paired_baseline": summarize(paired, "baseline"),
                              "model_action_matches": sum(result["action_label_match"] for result in generations),
                              "model_action_checks": len(checks), "model_action_consistent": sum(result["joint_ok"] for result in checks),
                              "recorded_action_matches": sum(row["recorded_action_check"]["joint_ok"] for row in rows)},
                  "rows": rows}
        if inference:
            report["inference"] = inference
            shutil.copyfile(predictions, stage / "predictions.jsonl")
        write_json(stage / "report.json", report)
        stage.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    print(review(args.cache, args.output, args.predictions, args.repeat), flush=True)
