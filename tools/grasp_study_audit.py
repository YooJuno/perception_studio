"""Recheck a saved XYZ-IBD study against the upstream detector on uncropped scenes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

if __package__:
    from .grasp_review import GRASPNET_REVISION, cameras, read_image
    from .grasp_validation import POLICIES, summarize
    from .processing_queue import digest, read_json, write_json
    from .research_source import pinned_checkout
else:
    from grasp_review import GRASPNET_REVISION, cameras, read_image
    from grasp_validation import POLICIES, summarize
    from processing_queue import digest, read_json, write_json
    from research_source import pinned_checkout


def check(condition, message):
    if not condition:
        raise ValueError(message)


def replay(checker, batch):
    # Pass reported world poses through the camera extrinsic, with no scene
    # cropping and no access to the original rankings or internal caches.
    poses = np.stack([pose for pose, _, _ in batch])
    group = SimpleNamespace(translations=poses[:, :3, 3], rotation_matrices=poses[:, :3, :3],
                            heights=np.full(len(batch), .02), widths=np.array([c["width_m"] for _, c, _ in batch]),
                            depths=np.array([c["insertion_m"] for _, c, _ in batch]))
    hit, empty, scores = checker.detect(group, approach_dist=.05, collision_thresh=.01,
                                        return_empty_grasp=True, return_ious=True)
    for i, (_, _, saved) in enumerate(batch):
        check(hit[i] == saved["collision"] and empty[i] == saved["empty"], "Collision outcome changed")
        for k, metric in enumerate(("occupied_fraction", "left_finger", "right_finger", "palm", "approach")):
            check(np.isclose(scores[k][i], saved[metric], atol=1e-9), f"Mismatch in {metric}")


def audit(root, dataset, original):
    sys.path.insert(0, str(original / "utils"))
    from collision_detector import ModelFreeCollisionDetector

    study = read_json(root / "report.json")
    check(study["type"] == "RgbdGraspStudy" and study["scene"] == 30 and
          len(set(study["captures"])) == len(study["captures"]) > 0 and
          [p["instance"] for p in study["parts"]] == list(range(21)), "Expected the complete 21-part study")
    views = {v["id"]: v for v in cameras(dataset, original / "doc/example_data", study["captures"], 0)
             if "world_from_camera" in v}
    hashes = {key: digest(view["depth"]) for key, view in views.items()}
    batches = defaultdict(list)
    folds, object_ids = [], set()
    for part in study["parts"]:
        instance = part["instance"]
        path = root / f"part-{instance}" / "report.json"
        check(digest(path) == part["sha256"], "Part checksum mismatch")
        report = read_json(path)
        check(report["instance"] == instance and report["graspnet_revision"] == GRASPNET_REVISION,
              "GraspNet revision or part mismatch")
        table = {(v["id"], v["model"]): v for v in report["views"]}
        for name in views:
            mask = views[name]["mask"].with_name(f"{views[name]['capture']:06}_{instance:06}.png")
            mask_hash = digest(mask)
            for model in ("ggcnn", "ggcnn2"):
                recorded = table[name, model]
                check(recorded["input_sha256"]["depth"] == hashes[name] and
                      recorded["input_sha256"]["mask"] == mask_hash and
                      np.allclose(recorded["world_from_camera"], views[name]["world_from_camera"], atol=1e-9),
                      "Depth, target mask or calibration changed")
        rows = report["sensor_validation"]["folds"]
        check(len(rows) == len(views) * 4 and summarize(rows) == part["summary"], "Unexpected fold totals")
        identities = set()
        for fold in rows:
            model = fold["model"]
            roles = [fold[role] for role in ("source", "support", "test")]
            check(len(set(roles)) == 3 and all(views[r]["capture"] == fold["capture"] for r in roles),
                  "View reuse or different timestamps")
            key = (model, *roles)
            check(key not in identities, "Duplicate camera order")
            identities.add(key)
            source = table[fold["source"], model]
            object_ids.add(source["object_id"])
            for choice in [*(fold["policies"][policy] for policy in POLICIES), *fold.get("arm_alternatives", [])]:
                if choice["outcome"] == "no_selection":
                    continue
                candidate = source["proposals"][choice["candidate"]]
                world = np.asarray(choice["world_from_grasp"])
                expected = views[fold["source"]]["world_from_camera"] @ candidate["camera_from_grasp"]
                check(np.allclose(world, expected, atol=1e-9), "Changed proposal pose")
                for role in ("source", "support", "test"):
                    view = fold[role]
                    local = np.linalg.solve(views[view]["world_from_camera"], world)
                    batches[view].append((local, choice, choice["evidence"][role]))
        folds.extend(rows)
    check(summarize(folds) == study["summary"], "Study totals mismatch")
    for view, batch in batches.items():
        camera = views[view]
        check(digest(camera["depth"]) == hashes[view], "Depth capture changed")
        depth = read_image(camera["depth"]).astype(np.float32) * camera["scale_m"]
        y, x = np.nonzero(depth > 0)
        rays = np.linalg.solve(camera["intrinsics"], np.vstack((x, y, np.ones_like(x)))).T
        checker = ModelFreeCollisionDetector(rays * depth[y, x, None], voxel_size=.01)
        for start in range(0, len(batch), 24):
            replay(checker, batch[start:start+24])
    result = {"type": "GraspStudyAudit", "schema_version": 1, "scene": 30, "captures": study["captures"],
              "parts": len(study["parts"]), "object_ids": sorted(object_ids), "folds": len(folds),
              "graspnet_revision": GRASPNET_REVISION, "ggcnn_revision": report["ggcnn_revision"],
              "checkpoint_sha256": report["checkpoint_sha256"], "geometry": report["geometry"],
              "alternatives": sum(len(f.get("arm_alternatives", [])) for f in folds),
              "full_scene_checks": sum(map(len, batches.values())), "study_sha256": digest(root / "report.json"),
              "summary": summarize(folds), "models": {}, "changes_vs_source": {}}
    for model in ("ggcnn", "ggcnn2"):
        result["models"][model] = summarize([r for r in folds if r["model"] == model])
    check(result["models"] == study["models"], "Model totals mismatch")
    for method in POLICIES[1:]:
        pairs = Counter((f["policies"]["source"]["outcome"] == "clear",
                         f["policies"][method]["outcome"] == "clear") for f in folds)
        result["changes_vs_source"][method] = {"gained": pairs[False, True], "lost": pairs[True, False],
                                               "both_clear": pairs[True, True], "neither_clear": pairs[False, False]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = pinned_checkout(args.cache / "graspnet", "https://github.com/graspnet/graspnet-baseline.git",
                               GRASPNET_REVISION, ("utils", "doc/example_data"))
    write_json(args.output, audit(args.study, args.dataset, original))
