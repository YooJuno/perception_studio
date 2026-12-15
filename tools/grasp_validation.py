"""Select parallel-gripper geometry on two views, then score it in the third."""

from collections import Counter
import copy

import numpy as np


EXTRA_OPENING_M = (0., .01, .02)
TARGET_VOXEL_M = .005
MIN_TARGET_VOXELS = 3
POLICIES = ("source", "source_opening", "paired_depth", "paired_opening")
OUTCOMES = ("clear", "collision", "empty", "insufficient_target", "no_selection")


def validate_group(views):
    if len(views) != 3 or len({v["sensor"] for v in views}) != 3 or len({v["id"] for v in views}) != 3:
        raise ValueError("Three distinct calibrated views are required")
    if len({v["model"] for v in views}) != 1 or len({v["capture"] for v in views}) != 1:
        raise ValueError("Grasp comparison requires one capture and model")
    if len({v["input_sha256"]["depth"] for v in views}) != 3:
        raise ValueError("Repeated depth image in sensor comparison")
    for view in views:
        pose = np.asarray(view["world_from_camera"])
        if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
                not np.allclose(pose[3], [0., 0., 0., 1.], atol=1e-7) or
                not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5) or
                np.linalg.det(pose[:3, :3]) < 0.):
            raise ValueError("Expected a rigid camera pose for grasp comparison")


def options(proposals, depths, max_opening):
    for index, candidate in enumerate(proposals):
        for extra in EXTRA_OPENING_M:
            width = candidate["width_m"] + extra
            if width <= max_opening:
                for depth in depths:
                    yield {"candidate": index, "score": candidate["score"], "extra_m": extra,
                           "camera_from_grasp": candidate["camera_from_grasp"],
                           "width_m": width, "insertion_m": depth}


def clear(check):
    return not (check["collision"] or check["empty"])


def ranked(choices, source, support, nominal, allow_wider):
    # No test view, test mask or test scores enter ranking.
    eligible = [i for i, (choice, first, second) in enumerate(zip(choices, source, support, strict=True))
                if clear(first) and clear(second) and (allow_wider or choice["extra_m"] == 0.)]
    def rank(i):
        item = choices[i]
        return (-item["score"], item["candidate"], item["extra_m"],
                max(source[i]["occupied_fraction"], support[i]["occupied_fraction"]),
                abs(item["insertion_m"] - nominal), item["insertion_m"])
    return sorted(eligible, key=rank)


def select(choices, source, support, nominal, allow_wider):
    return next(iter(ranked(choices, source, support, nominal, allow_wider)), None)


def approach_order(choices, source, support, nominal):
    # A wider opening changes scene clearance, but not flange pose. Keep the
    # first feasible width per pose in the original two-sensor ranking.
    seen = set()
    for index in ranked(choices, source, support, nominal, True):
        option = choices[index]
        key = option["candidate"], option["insertion_m"]
        if key not in seen:
            yield index
            seen.add(key)


def target_count(target, pose, width, depth, height, length):
    local = (target - pose[:3, 3]) @ pose[:3, :3]
    inside = ((local[:, 0] > depth - length) & (local[:, 0] < depth)
              & (np.abs(local[:, 1]) <= width * .5) & (np.abs(local[:, 2]) < height * .5))
    return int(len(np.unique(np.floor(local[inside] / TARGET_VOXEL_M), axis=0)))


def project_jaws(pose, intrinsics, width, depth, length):
    # Polyline along the two fingers and the connecting palm, in image pixels.
    jaw = np.array([[depth, -width/2, 0.], [depth-length, -width/2, 0.],
                    [depth-length, width/2, 0.], [depth, width/2, 0.]])
    uvz = (jaw @ pose[:3, :3].T + pose[:3, 3]) @ np.asarray(intrinsics).T
    if not np.isfinite(uvz).all() or np.any(uvz[:, 2] <= 0.):
        return None
    return (uvz[:, :2] / uvz[:, 2:]).tolist()


def outcome(check, count):
    if check["collision"]:
        return "collision"
    if check["empty"]:
        return "empty"
    return "clear" if count >= MIN_TARGET_VOXELS else "insufficient_target"


def check_options(source, view, choices, collision):
    relative = np.linalg.solve(view["world_from_camera"], source["world_from_camera"])
    # Restrict the upstream check to a conservative world-space bounding box.
    # The downsampled scene and the upstream collision rules stay unchanged.
    checker = copy.copy(view["collision_detector"])
    if not choices:
        return []
    centers = (relative @ np.asarray([c["camera_from_grasp"] for c in choices]))[:, :3, 3]
    radius = .25
    points = checker.scene_points
    inside = ((points >= centers.min(0) - radius) & (points <= centers.max(0) + radius)).all(axis=1)
    checker.scene_points = points[inside]
    return collision(checker, choices, relative)


def evaluate_source(source, views, collision, depths, nominal, max_opening, height):
    validate_group(views)
    proposals = source["proposals"]
    choices = list(options(proposals, depths, max_opening))
    metrics = {v["id"]: check_options(source, v, choices, collision) for v in views}
    original = [i for i, choice in enumerate(choices) if choice["extra_m"] == 0.
                and choice["insertion_m"] == proposals[choice["candidate"]]["insertion_m"]
                and clear(proposals[choice["candidate"]]["self"])]
    for index in original:
        proposal = proposals[choices[index]["candidate"]]
        proposal["other_views"] = [{"view": v["id"], **metrics[v["id"]][index]} for v in views if v is not source]
    baseline = max(original, key=lambda i: choices[i]["score"], default=None)
    folds = []
    for support in views:
        if support is source:
            continue
        first, second = metrics[source["id"]], metrics[support["id"]]
        ordered = list(approach_order(choices, first, second, nominal))
        selected = {"source": baseline, "source_opening": select(choices, first, first, nominal, True),
                    "paired_depth": select(choices, first, second, nominal, False),
                    "paired_opening": ordered[0] if ordered else None}
        test, = (v for v in views if v is not source and v is not support)
        fold = {"source": source["id"], "support": support["id"], "test": test["id"],
                "model": source["model"], "capture": source["capture"]}

        def measure(index):
            if index is None:
                return {"outcome": "no_selection"}
            choice = choices[index]
            world = source["world_from_camera"] @ choice["camera_from_grasp"]
            evidence = {}
            for role, view in (("source", source), ("support", support), ("test", test)):
                pose = np.linalg.solve(view["world_from_camera"], world)
                length = view["collision_detector"].finger_length
                width, depth = choice["width_m"], choice["insertion_m"]
                count = target_count(view["target"], pose, width, depth, height, length)
                check = metrics[view["id"]][index]
                evidence[role] = {**check, "target_voxels": count, "outcome": outcome(check, count),
                                  "jaw_uv": project_jaws(pose, view["intrinsics"], width, depth, length)}
            return {"candidate": choice["candidate"], "width_m": choice["width_m"],
                "insertion_m": choice["insertion_m"], "world_from_grasp": world.tolist(), "evidence": evidence,
                "outcome": evidence["test"]["outcome"]}
        fold["policies"] = {policy: measure(index) for policy, index in selected.items()}
        fold["arm_alternatives"] = [measure(index) for index in ordered[1:]]
        folds.append(fold)
    return folds


def summarize(folds):
    result = {}
    for policy in POLICIES:
        counts = Counter(fold["policies"][policy]["outcome"] for fold in folds)
        if set(counts) - set(OUTCOMES):
            raise ValueError("Unknown grasp validation outcome")
        result[policy] = {key: counts[key] for key in OUTCOMES}
    return result


def report(folds):
    return {"protocol": "XYZ-IBD sensor holdout v1", "extra_opening_m": EXTRA_OPENING_M,
            "target_voxel_m": TARGET_VOXEL_M, "minimum_target_voxels": MIN_TARGET_VOXELS,
            "summary": summarize(folds), "folds": folds}
