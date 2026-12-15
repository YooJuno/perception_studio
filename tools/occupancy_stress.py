"""Measure Occ3D forecast sensitivity using the original OccStress corruption and scoring code."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

if __package__:
    from .occupancy_forecast import FREE, UNKNOWN, MINI_VALIDATION, LabelSequence, grid_centers, grid_lookup, render, sample_lookup
    from .processing_queue import digest, read_json, write_json
    from .research_source import pinned_checkout
else:
    from occupancy_forecast import FREE, UNKNOWN, MINI_VALIDATION, LabelSequence, grid_centers, grid_lookup, render, sample_lookup
    from processing_queue import digest, read_json, write_json
    from research_source import pinned_checkout


REVISION = "2cd4a954acf0ee534e27ad5ff5b54d1fc437e28d"
MODES = {
    "clean": (None, None),
    "dropout_current_easy": ("current", "easy"),
    "dropout_current_mid": ("current", "mid"),
    "dropout_current_hard": ("current", "hard"),
    "dropout_recent_hard": ("history_k1", "hard"),
    "dropout_history_hard": ("all_frame", "hard"),
    "misalignment_mid": (None, "mid"),
    "misalignment_hard": (None, "hard"),
}


def upstream(root, checkout=None):
    checkout = pinned_checkout(root, "https://github.com/InSAI-Lab/OccStress.git", REVISION, ("occstress",), checkout)
    sys.path.insert(0, str(checkout))


class StressInputs:
    def __init__(self, sequence, staging):
        from occstress.corruptions import dropout, misalignment
        from occstress.datasets.construction import manual_output
        from occstress.protocols import temporal

        self.sequence = sequence
        self.dropout = dropout
        self.misalignment = misalignment
        self.manual_output = manual_output
        self.temporal = temporal
        self.args = SimpleNamespace(data_root=sequence.folder, output_root=staging, overwrite=False,
                                    realization_seed=None, save_previews=False)

    @lru_cache(maxsize=45)
    def dropped(self, scene, sample, severity):
        clean = self.sequence.label(scene, sample)
        self.args.severity = severity
        summary = dict(processed=0, changed_voxels_total=0, region_events_total=0)
        folder = self.manual_output(self.args.output_root, "occ", "dropout", severity, scene, sample)
        event = self.manual_output(self.args.output_root, "events", "dropout", severity, scene, sample + ".json")
        if not (folder / "labels.npz").is_file() or not event.is_file():
            generated = self.dropout.process_sample({"token": sample, "scene_token": scene},
                {"scene_by_token": {scene: {"name": scene}}}, self.args, summary)
            if not generated:
                return clean, 0, None
        with np.load(folder / "labels.npz", allow_pickle=False) as source:
            corrupted = np.where(source["mask_camera"], source["semantics"], UNKNOWN).astype(np.uint8)
        if not np.array_equal(corrupted == UNKNOWN, clean == UNKNOWN):
            raise ValueError("Dropout changed the source camera visibility mask")
        return corrupted, int(np.count_nonzero(corrupted != clean)), read_json(event)

    def variants(self, scene, frames, anchor_index, grid):
        context = frames[anchor_index-4:anchor_index+1]
        start = context[-1]
        history = context[:-1]
        clean_lookups = [grid_lookup(np.linalg.solve(row["pose"], start["pose"]), grid) for row in history]
        clean = [self.sequence.label(scene, row["sample"]) for row in context]
        clean_aligned = [sample_lookup(state, lookup) for state, lookup in zip(clean, clean_lookups)]
        predictions, changes = {}, {}
        for key, (protocol, severity) in MODES.items():
            states = clean_aligned + [clean[-1]]
            if protocol:
                mask = self.temporal.history_mask_for_protocol(len(history), protocol, 1)
                active = [*mask, self.temporal.target_active_for_protocol(protocol)]
                events = []
                for i, selected in enumerate(active):
                    if not selected:
                        continue
                    state, changed, event = self.dropped(scene, context[i]["sample"], severity)
                    states[i] = state if i == len(history) else sample_lookup(state, clean_lookups[i])
                    events.append({"slot": i - len(history), "visible_changed_voxels": changed, "event": event})
                changes[key] = {"dropout": events}
            elif severity:
                mask = self.misalignment.make_affected_mask(len(history), severity)
                offsets, dx, dy, yaw = self.misalignment.build_delta_series(start["sample"], severity, len(history), mask)
                for i in np.flatnonzero(mask):
                    relative = offsets[i] @ np.linalg.solve(start["pose"], history[i]["pose"])
                    states[i] = sample_lookup(clean[i], grid_lookup(np.linalg.inv(relative), grid))
                changes[key] = {"pose_offsets": [{"slot": int(i) - len(history), "x_m": float(dx[i]), "y_m": float(dy[i]),
                                                   "yaw_deg": float(yaw[i])} for i in np.flatnonzero(mask)]}
            composite = states[-1].copy()
            for old in reversed(states[:-1]):
                missing = (composite == UNKNOWN) & (old != UNKNOWN)
                composite[missing] = old[missing]
            predictions[key] = composite
        return predictions, changes


def binary_histograms(hist):
    binary = np.zeros((6, 2, 2), dtype=np.int64)
    binary[:, 0, 0] = hist[:, FREE, FREE]
    binary[:, 0, 1] = hist[:, FREE, :FREE].sum(1)
    binary[:, 1, 0] = hist[:, :FREE, FREE].sum(1)
    binary[:, 1, 1] = hist[:, :FREE, :FREE].sum((1, 2))
    return binary


def evaluate(labels, recording, cache, output, scenes, stride, checkout):
    if len(set(scenes)) != len(scenes):
        raise ValueError("Choose distinct Occ3D scenes")
    if output.exists():
        raise FileExistsError("Choose a new OccStress report directory")
    upstream(cache, checkout)
    from occstress.metrics.occupancy import confusion_from_labels, from_confusion, score_counts
    from occstress.protocols.temporal import HORIZONS

    sequence = LabelSequence(labels, recording, scenes)
    grid = grid_centers()
    histograms = defaultdict(lambda: np.zeros((6, 18, 18), dtype=np.int64))
    coverage = defaultdict(lambda: np.zeros((6, 2), dtype=np.int64))
    anchors, changes, exemplars = [], [], {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".occstress-", dir=output.parent) as scratch:
        scratch = Path(scratch)
        stress = StressInputs(sequence, scratch / "manual")
        stage = scratch / "result"
        stage.mkdir()
        for scene, frames in sequence.scenes.items():
            for index in range(4, len(frames) - 6, stride):
                anchor = frames[index]
                anchors.append({"scene": scene, "sample": anchor["sample"]})
                forecasts, evidence = stress.variants(scene, frames, index, grid)
                changes.append({**anchors[-1], "conditions": evidence})
                for step in range(6):
                    future = frames[index + step + 1]
                    lookup = grid_lookup(np.linalg.solve(anchor["pose"], future["pose"]), grid)
                    reference = sequence.label(scene, future["sample"])
                    measured = lookup[1] & (reference != UNKNOWN)
                    target = np.where(measured, reference, 255)
                    trial = {}
                    for key, forecast in forecasts.items():
                        prediction = sample_lookup(forecast, lookup)
                        counts = confusion_from_labels(np.minimum(prediction, FREE), target)
                        histograms[key][step] += counts
                        coverage[key][step, 0] += np.count_nonzero(measured & (prediction != UNKNOWN))
                        coverage[key][step, 1] += np.count_nonzero(measured)
                        if step == 5:
                            positive = counts[:FREE, :FREE].sum()
                            union = positive + counts[:FREE, FREE].sum() + counts[FREE, :FREE].sum()
                            trial[key] = positive / union if union else 0.
                            best = exemplars.get(key, {}).get("clean_minus_stress_iou", -np.inf)
                            if key != "clean" and trial["clean"] - trial[key] > best:
                                exemplars[key] = {**anchors[-1], "future": future["sample"], "preview": f"{key}.png",
                                    "clean_minus_stress_iou": float(trial["clean"] - trial[key]), "evidence": evidence[key]}
                                render(stage / f"{key}.png", reference, [sample_lookup(forecasts["clean"], lookup), prediction], lookup[1])
            print(f"Tested OccStress conditions on {scene}", flush=True)

        scores = {}
        for key, hist in histograms.items():
            counts = from_confusion(hist, binary_histograms(hist))
            visible = coverage[key][:, 0]
            tested = coverage[key][:, 1]
            scores[key] = {**score_counts(counts), "coverage": np.divide(visible, tested, out=np.zeros(6), where=tested > 0).tolist(),
                           "counts": {name: values.tolist() for name, values in counts.items()}}
        write_json(stage / "report.json", {"schema_version": 1, "type": "OccStressMiniForecast", "source_revision": REVISION,
            "label_source_sha256": digest(labels / "provenance.json"), "recording_sha256": digest(recording),
            "protocol": {"scenes": scenes, "history_states": 4, "current_states": 1, "future_seconds": HORIZONS,
                         "target_visibility": "mask_camera_and_anchor_grid_overlap", "unknown_prediction": "scored_as_free",
                         "future_pose_use": "evaluation_coordinate_transform_only", "anchor_stride_frames": stride},
            "anchors": anchors, "scores": scores, "examples": exemplars})
        write_json(stage / "events.json", changes)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--stride", type=int, choices=range(1, 31), default=4)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    evaluate(args.labels.resolve(), args.recording.resolve(), args.cache.resolve(), args.output.resolve(),
             args.scene or list(MINI_VALIDATION), args.stride, args.source.resolve() if args.source else None)
