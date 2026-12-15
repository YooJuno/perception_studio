"""Evaluate causal occupancy and ego-motion baselines on audited Occ3D sequences."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

if __package__:
    from .occ3d_inputs import SHAPE
    from .perception_data import nusc, rigid_transform
    from .processing_queue import digest, read_json, write_json
    from .research_results import OCC_CLASSES, records
    from .occupancy_track_motion import MOVABLE_CLASS, forecast as translate_tracks, movements
else:
    from occ3d_inputs import SHAPE
    from perception_data import nusc, rigid_transform
    from processing_queue import digest, read_json, write_json
    from research_results import OCC_CLASSES, records
    from occupancy_track_motion import MOVABLE_CLASS, forecast as translate_tracks, movements

ORIGIN = np.array([-40., -40., -1.], dtype=np.float32)
VOXEL = .4
FREE = 17
UNKNOWN = 18
HORIZONS = (1, 2, 3)
MINI_VALIDATION = ("scene-0103", "scene-0916")
MOVABLE = np.array(sorted(set(MOVABLE_CLASS.values())))


class LabelSequence:
    def __init__(self, folder, recording, scene_names):
        self.folder = folder
        provenance = read_json(folder / "provenance.json")
        if provenance.get("type") != "Occ3DMiniInputs" or provenance.get("schema_version") != 1:
            raise ValueError("Choose the audited Occ3D Mini label directory")
        self.checksums = provenance["artifacts"]
        annotations = read_json(self.original("annotations-mini.json"))["scene_infos"]
        self.scenes = {scene: [] for scene in scene_names}
        occupied_frames = set()
        for frame in records(recording):
            scene, sample = frame["scene"], frame.get("sample_token")
            if scene not in self.scenes:
                continue
            if frame["dataset"] != "nuscenes" or frame["timestamp_domain"] != "nuscenes_unix" or sample in occupied_frames:
                raise ValueError("Expected one original nuScenes keyframe per sample")
            entry = annotations[scene][sample]
            world = rigid_transform(frame["world_from_ego"])
            q = nusc._quaternion(entry["ego_pose"]["rotation"], "Occ3D ego rotation")
            pose = np.asarray(nusc._rotation_matrix(q)).reshape(3, 3)
            if (frame["timestamp_ns"] != entry["timestamp"] * 1000
                    or not np.allclose(world[:3, :3], pose, atol=1e-6, rtol=0)
                    or not np.allclose(world[:3, 3], entry["ego_pose"]["translation"], atol=1e-6, rtol=0)):
                raise ValueError("Frame and Occ3D scan pose do not match")
            occupied_frames.add(sample)
            self.scenes[scene].append({"time_ns": frame["timestamp_ns"], "sample": sample, "pose": world})
        for frames in self.scenes.values():
            frames.sort(key=lambda row: row["time_ns"])
            if len(frames) < 10:
                raise ValueError("Each requested scene needs at least ten recorded keyframes")
            if any(b["time_ns"] - a["time_ns"] not in range(350_000_000, 650_000_001)
                   for a, b in zip(frames, frames[1:])):
                raise ValueError("Each occupancy sequence must have consecutive 2 Hz keyframes")

    def original(self, member):
        path = self.folder / member
        if digest(path) != self.checksums[member]:
            raise ValueError(f"An audited Occ3D file changed: {member}")
        return path

    @lru_cache(maxsize=18)
    def label(self, scene, sample):
        if not all(value.isascii() and value.replace("-", "").isalnum() for value in (scene, sample)):
            raise ValueError("Invalid Occ3D scene or sample")
        with np.load(self.original(f"gts/{scene}/{sample}/labels.npz"), allow_pickle=False) as source:
            labels, mask = source["semantics"], source["mask_camera"]
        if (labels.shape != SHAPE or labels.dtype.kind not in "iu" or (labels < 0).any() or (labels > FREE).any()
                or mask.shape != SHAPE or np.any((mask != 0) & (mask != 1))):
            raise ValueError("Invalid Occ3D labels or camera visibility mask")
        return np.where(mask, labels, UNKNOWN).astype(np.uint8)


def grid_centers():
    grid = np.indices(SHAPE, dtype=np.float32).reshape(3, -1).T
    return (grid + .5) * VOXEL + ORIGIN


def grid_lookup(query_in_source, grid):
    rotation, translation = query_in_source[:3, :3], query_in_source[:3, 3]
    xyz = grid @ rotation.astype(np.float32).T + translation.astype(np.float32)
    nearest = np.floor((xyz - ORIGIN) / VOXEL).astype(np.int32)
    reachable = np.all((nearest >= 0) & (nearest < SHAPE), axis=1)
    return tuple(nearest[reachable].T), reachable.reshape(SHAPE)


def sample_lookup(source, lookup):
    nearest, reachable = lookup
    sampled = np.full(SHAPE, UNKNOWN, dtype=np.uint8)
    sampled[reachable] = source[nearest]
    return sampled


def sample_grid(source, query_in_source, grid):
    lookup = grid_lookup(query_in_source, grid)
    return sample_lookup(source, lookup), lookup[1]


def matrix(prediction, reference, sample):
    accepted = sample & (reference != UNKNOWN)
    pair = reference[accepted].astype(np.int32) * (UNKNOWN + 1) + prediction[accepted]
    return np.bincount(pair, minlength=(UNKNOWN + 1)**2).reshape(UNKNOWN + 1, UNKNOWN + 1)


def statistics(confusion):
    occupied = slice(0, FREE)
    true_occupied = int(confusion[occupied].sum())
    predicted_occupied = int(confusion[:, occupied].sum())
    positive = int(confusion[occupied, occupied].sum())
    total = int(confusion.sum())
    known = total - int(confusion[:, UNKNOWN].sum())
    semantic = {}
    for index, name in enumerate(OCC_CLASSES[:FREE]):
        intersection = int(confusion[index, index])
        union = int(confusion[index].sum() + confusion[:, index].sum() - intersection)
        if confusion[index].sum() and union:
            semantic[name] = intersection / union
    union = true_occupied + predicted_occupied - positive
    movable_intersection = int(confusion[np.ix_(MOVABLE, MOVABLE)].sum())
    movable_union = int(confusion[MOVABLE, :].sum() + confusion[:, MOVABLE].sum() - movable_intersection)
    return {"voxel_iou": positive / union if union else None,
            "movable_iou": movable_intersection / movable_union if movable_union else None,
            "semantic_miou": float(np.mean(list(semantic.values()))) if semantic else None,
            "coverage": known / total if total else None, "reference_occupied": true_occupied,
            "predicted_occupied": predicted_occupied, "observed_voxels": total, "classes": semantic}


def past_union(sequence, scene, frames, index, grid):
    anchor = frames[index]
    output = sequence.label(scene, anchor["sample"]).copy()
    for record in reversed(frames[index-3:index]):
        old = sequence.label(scene, record["sample"])
        aligned, _ = sample_grid(old, np.linalg.solve(record["pose"], anchor["pose"]), grid)
        missing = (output == UNKNOWN) & (aligned != UNKNOWN)
        output[missing] = aligned[missing]
    return output


def render(output, reference, predictions, reachable):
    import cv2
    from PIL import Image
    if __package__:
        from .occupancy_review import top_labels
    else:
        from occupancy_review import top_labels

    panels = []
    for label in (*predictions, reference):
        known = reachable & (reference != UNKNOWN) & (label != UNKNOWN)
        panels.append(cv2.resize(top_labels(np.minimum(label, FREE), known), (400, 400), interpolation=cv2.INTER_NEAREST))
    Image.fromarray(np.hstack(panels)).save(output)


def evaluate(folder, recording, scenes, output, stride, tracks=()):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty forecast report folder")
    sequence = LabelSequence(folder, recording, scenes)
    output.mkdir(parents=True, exist_ok=True)
    grid = grid_centers()
    motion = movements(tracks, (row for row in records(recording) if row["scene"] in scenes)) if tracks else {}
    confusion = defaultdict(lambda: np.zeros((UNKNOWN + 1, UNKNOWN + 1), dtype=np.int64))
    trials, path_error = [], defaultdict(list)
    for scene, frames in sequence.scenes.items():
        for index in range(3, len(frames) - 6, stride):
            anchor = frames[index]
            anchor_label = sequence.label(scene, anchor["sample"])
            past = past_union(sequence, scene, frames, index, grid)
            velocity_dt = (anchor["time_ns"] - frames[index - 2]["time_ns"]) / 1e9
            velocity = (anchor["pose"][:3, 3] - frames[index - 2]["pose"][:3, 3]) / velocity_dt
            for horizon in HORIZONS:
                target = frames[index + horizon * 2]
                query = np.linalg.solve(anchor["pose"], target["pose"])
                reference = sequence.label(scene, target["sample"])
                lookup = grid_lookup(query, grid)
                reachable = lookup[1]
                fixed = sample_lookup(anchor_label, lookup)
                history = sample_lookup(past, lookup)
                method_map = {"ego_persistence": anchor_label, "world_persistence": fixed, "history_fusion": history}
                elapsed = (target["time_ns"] - anchor["time_ns"]) / 1e9
                changed = 0
                if tracks:
                    translated, changed = translate_tracks(anchor_label, grid, motion.get((scene, anchor["sample"]), ()),
                                                           elapsed, ORIGIN, VOXEL, FREE)
                    method_map["track_motion"] = sample_lookup(translated, lookup)
                metrics = {}
                for method, prediction in method_map.items():
                    counts = matrix(prediction, reference, reachable)
                    confusion[(method, horizon)] += counts
                    metrics[method] = statistics(counts)
                difference = target["pose"][:2, 3] - anchor["pose"][:2, 3]
                path_error[("stationary", horizon)].append(float(np.linalg.norm(difference)))
                path_error[("constant_velocity", horizon)].append(float(np.linalg.norm(difference - elapsed * velocity[:2])))
                trials.append({"scene": scene, "anchor": anchor["sample"], "target": target["sample"], "horizon_s": horizon,
                               "measured_interval_s": elapsed, "translated_voxels": changed, "metrics": metrics})
        print(f"Evaluated {scene} on {sum(row['scene'] == scene for row in trials)} anchor–future pairs", flush=True)
    for horizon in HORIZONS:
        for scene in scenes:
            cases = [row for row in trials if row["scene"] == scene and row["horizon_s"] == horizon]
            if tracks:
                chosen = max(cases, key=lambda row: abs((row["metrics"]["track_motion"]["movable_iou"] or 0.)
                                                        - (row["metrics"]["world_persistence"]["movable_iou"] or 0.)))
            else:
                chosen = max(cases, key=lambda row: abs((row["metrics"]["history_fusion"]["voxel_iou"] or 0.)
                                                        - (row["metrics"]["world_persistence"]["voxel_iou"] or 0.)))
            frames = sequence.scenes[scene]
            index = next(i for i, row in enumerate(frames) if row["sample"] == chosen["anchor"])
            a, b = frames[index], frames[index + horizon * 2]
            query = np.linalg.solve(a["pose"], b["pose"])
            reference = sequence.label(scene, b["sample"])
            anchor_label = sequence.label(scene, a["sample"])
            fixed, reachable = sample_grid(anchor_label, query, grid)
            history, _ = sample_grid(past_union(sequence, scene, frames, index, grid), query, grid)
            methods = [fixed, history]
            if tracks:
                translated, _ = translate_tracks(anchor_label, grid, motion.get((scene, a["sample"]), ()),
                                                 chosen["measured_interval_s"], ORIGIN, VOXEL, FREE)
                moved, _ = sample_grid(translated, query, grid)
                methods.append(moved)
            name = f"{scene}-{horizon}-seconds.png"
            render(output / name, reference, methods, reachable)
            chosen["preview"] = name
    aggregate = {name: {str(horizon): statistics(confusion[name, horizon]) for horizon in HORIZONS} for name in method_map}
    ego = {mode: {str(horizon): float(np.mean(path_error[mode, horizon])) for horizon in HORIZONS}
           for mode in ("stationary", "constant_velocity")}
    write_json(output / "report.json", {"type": "Occ3DOccupancyForecast", "schema_version": 1,
               "audited_labels_sha256": digest(folder / "provenance.json"), "recording_sha256": digest(recording),
               "track_revisions": [{"file": file.name, "sha256": digest(file)} for file in tracks],
               "protocol": {"scene_split": scenes, "anchor_stride_frames": stride, "history_frames": 4,
                            "target_visibility": "mask_camera", "future_pose_use": "evaluation_coordinate_transform_only",
                            "unknown_label": UNKNOWN},
               "occupancy": aggregate, "ego_error_m": ego, "trials": trials})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--tracks", action="append", type=Path, default=[])
    parser.add_argument("--stride", type=int, choices=range(1, 31), default=2)
    args = parser.parse_args()
    scenes = args.scene or list(MINI_VALIDATION)
    if len(set(scenes)) != len(scenes):
        parser.error("Choose distinct scenes")
    try:
        evaluate(args.labels.resolve(), args.recording.resolve(), scenes, args.output.resolve(), args.stride, args.tracks)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Occupancy forecast: {error}\n")


if __name__ == "__main__":
    main()
