"""Run the original DMPR-PS model in a separate process on the PS2.0 test split."""

import argparse
from collections import defaultdict
import importlib.util
import io
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

if __package__:
    from .parking_geometry import load_detector, score_angles
    from .parking_occupancy import load_classifier, evaluate_occupancy
    from .parking_data import acquire, dataset, REVISION
    from .nuscenes_download import install_lock
else:
    from parking_geometry import load_detector, score_angles
    from parking_occupancy import load_classifier, evaluate_occupancy
    from parking_data import acquire, dataset, REVISION
    from nuscenes_download import install_lock


def load_upstream(root, work, vps=False):
    import torch

    with ZipFile(acquire(root, "upstream.zip")) as src:
        src.extractall(work)  # Pinned archive verified before extraction.
    source = work / ("DMPR-PS-" + REVISION)
    sys.path.insert(0, str(source))
    # Import only upstream's timer utility, avoiding its optional training dashboard.
    spec = importlib.util.spec_from_file_location("util", source / "util/utils.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["util"] = mod
    import inference
    import ps_evaluate
    from data import match_slots, Slot

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    if vps:
        return None, ps_evaluate.get_ground_truths, match_slots, device
    model = inference.DirectionalPointDetector(3, 32, inference.config.NUM_FEATURE_MAP_CHANNEL)
    model.load_state_dict(torch.load(acquire(root, "dmpr-ps.pth"), map_location="cpu", weights_only=True))
    model.to(device).eval()

    @torch.inference_mode()
    def predict(img):
        marks = [p for _, p in inference.detect_marking_points(model, img, 0.5, device)]
        return [
            Slot(*map(float, (marks[a].x, marks[a].y, marks[b].x, marks[b].y)))
            for a, b in inference.inference_slots(marks)
        ]

    return predict, ps_evaluate.get_ground_truths, match_slots, device


def score(predicted, labels, match):
    if not predicted or not labels:
        return []
    valid = np.array([[match(p, g) for g in labels] for p in predicted])
    return [[int(i), int(j)] for i, j in zip(*linear_sum_assignment(~valid)) if valid[i, j]]


def sample_conditions(tests):
    groups = defaultdict(list)
    for entry in tests:
        groups[entry[1]].append(entry)
    return [entry for items in groups.values() for entry in (items[0], items[len(items) // 2])]


def run(root, output, quick=False, vps=False, slanted=False):
    root.mkdir(exist_ok=True, parents=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with install_lock(root / ".lock"), TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        result = work / "result"
        result.mkdir()
        images = root / "test-images"
        images.mkdir(exist_ok=True)
        predict, truths, match, device = load_upstream(root, work, vps)
        classify = load_classifier(root, work, device)
        if vps:
            predict = load_detector(root, work, device)
            from data import Slot
        rows, times = [], []
        stats = defaultdict(lambda: np.zeros(3, dtype=int))
        with dataset(root) as (archive, tests):
            if slanted:
                tests = [pair for pair in tests if pair[1] == "outdoor-slanted"]
            elif quick:
                tests = sample_conditions(tests)
            for idx, (name, group) in enumerate(tests):
                content = archive.read(name)
                img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                if img is None or img.shape != (600, 600, 3):
                    raise ValueError("Invalid PS2.0 image")
                start = perf_counter()
                if vps:
                    polygons, angles = predict(img)
                    predicted = [Slot(*((p[:2].flatten() + 0.5) / 600)) for p in polygons]
                    occupancy = classify(img, predicted, polygons)
                else:
                    predicted = predict(img)
                    angles = [90] * len(predicted)
                    occupancy = classify(img, predicted)
                times.append((perf_counter() - start) * 1000)
                label = loadmat(io.BytesIO(archive.read(name[:-4] + ".mat")))
                gt = truths(label)
                pairs = score(predicted, gt, match)
                for key in ("All", group):
                    stats[key] += [len(pairs), len(predicted), len(gt)]
                image = Path(name).name
                target = images / image
                if not target.exists() or target.read_bytes() != content:
                    temp = target.with_suffix(".tmp")
                    temp.write_bytes(content)
                    temp.replace(target)
                rows.append(
                    dict(
                        image=image,
                        group=group,
                        predicted=predicted,
                        truth=gt,
                        angles=angles,
                        truth_angles=[int(slot[3]) for slot in label["slots"]],
                        pairs=pairs,
                        occupancy=occupancy,
                    )
                )
                if quick or idx % 10 == 0:
                    print(f"Parking {idx+1}/{len(tests)}", flush=True)
        summary = {
            k: dict(
                matches=int(m),
                predictions=int(p),
                labels=int(g),
                precision=float(m / max(p, 1)),
                recall=float(m / max(g, 1)),
            )
            for k, (m, p, g) in stats.items()
        }
        report = dict(
            type="ParkingVision",
            schema_version=1,
            revision=REVISION,
            dataset="PS2.0",
            quick=quick,
            slanted=slanted,
            detector="VPS-Net" if vps else "DMPR-PS",
            threshold=0.9 if vps else 0.5,
            device=device,
            system=platform.system(),
            machine=platform.machine(),
            p50_ms=float(np.median(times)),
            p95_ms=float(np.percentile(times, 95)),
            metrics=summary,
            frames=rows,
        )
        score_angles(report)
        evaluate_occupancy(root, report)
        (result / "report.json").write_text(json.dumps(report, allow_nan=False))
        result.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vps", action="store_true")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--quick", action="store_true")
    subset.add_argument("--slanted", action="store_true")
    args = parser.parse_args()
    run(args.root, args.output, args.quick, args.vps, args.slanted)
