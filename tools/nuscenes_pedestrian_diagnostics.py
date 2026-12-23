"""Join prepared pedestrian labels to the original nuScenes point counts and visibility."""

from collections import Counter, defaultdict

import numpy as np

if __package__:
    from .nuscenes_detection import read_scene as read_original_scene
    from .perception_data import nusc
else:
    from nuscenes_detection import read_scene as read_original_scene
    from perception_data import nusc


def scene_attributes(manifest, scene, frames):
    tables = {"category", "instance", "sample_annotation", "visibility"}
    root, release, original = read_original_scene(manifest.parent, scene, required_tables=tables)
    samples = [frame["sample_token"] for frame in frames]
    if samples != [frame["sample_token"] for frame in original]:
        raise ValueError("Prepared pedestrian evaluation frames differ from the imported keyframes.")
    metadata = root / release
    categories = nusc._index(nusc._records(metadata / "category.json"), "token", "category")
    annotations = nusc._load_annotations(metadata, set(samples), categories)
    return {sample: {box.instance_token: box for box in rows} for sample, rows in annotations.items()}


def attributes_by_target(frame, targets, annotations, native_matches):
    ego = frame["world_from_ego"][:2, 3]
    result = {}
    for target in targets:
        identity = target["id"]
        annotation = annotations[identity]
        if not np.allclose(annotation.translation[:2], target["xy"], atol=1.e-5, rtol=0.):
            raise ValueError("Prepared pedestrian center differs from its official annotation.")
        distance = np.linalg.norm(target["xy"] - ego)
        returns = annotation.num_lidar_pts
        density = "0" if returns == 0 else "1–3" if returns <= 3 else "4–9" if returns <= 9 else "10+"
        result[identity] = {"range_m": "0–15" if distance < 15. else "15–30",
                            "lidar_returns": density, "visibility": annotation.visibility or "unknown",
                            "raw_centerpoint": "matched" if identity in native_matches else "unmatched"}
    return result


class DetectionSlices:
    def __init__(self):
        self.counts = defaultdict(lambda: defaultdict(Counter))

    def add(self, attributes, matches):
        for identity, labels in attributes.items():
            for group, label in labels.items():
                counts = self.counts[group][label]
                counts["targets"] += 1
                counts["matched"] += identity in matches

    def summary(self):
        return {group: {label: dict(counts, missed=counts["targets"] - counts["matched"])
                        for label, counts in sorted(rows.items())}
                for group, rows in self.counts.items()}
