"""Measure semantic purity of saved nuScenes object clouds with official point labels."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .fusion_comparison import CATEGORY
    from .object_clouds import digest, write_json
    from .research_results import records
else:
    from fusion_comparison import CATEGORY
    from object_clouds import digest, write_json
    from research_results import records


PANOPTIC_URL = "https://www.nuscenes.org/data/nuScenes-panoptic-v1.0-mini.tar.gz"
PANOPTIC_SHA256 = "390d4208b4c67e8974bef5adfec5a9f2fb5d48ea77c6e53d7afd5d009602f616"
PANOPTIC_BYTES = 2_097_609
RAW_POINT_BYTES = 20


@dataclass
class Purity:
    matching: int = 0
    void: int = 0
    unknown: int = 0
    other: Counter = field(default_factory=Counter)

    def add(self, row):
        self.matching += row.matching
        self.void += row.void
        self.unknown += row.unknown
        self.other.update(row.other)

    def summary(self):
        other = sum(self.other.values())
        evaluated = self.matching + other
        ego = self.other.get("vehicle.ego", 0)
        return {
            "selected_points": evaluated + self.void + self.unknown,
            "evaluated_points": evaluated,
            "matching_points": self.matching,
            "other_category_points": other,
            "ego_points": ego,
            "void_points": self.void,
            "unknown_points": self.unknown,
            "semantic_purity": self.matching / evaluated if evaluated else None,
            "evaluated_points_without_ego": evaluated - ego,
            "semantic_purity_without_ego": self.matching / (evaluated - ego) if evaluated > ego else None,
            "other_categories": dict(self.other.most_common()),
        }


class PanopticMini:
    def __init__(self, archive):
        self.archive = archive
        self.files = {item.name.removeprefix("./"): item for item in archive.getmembers() if item.isfile()}
        categories = json.loads(self.read("v1.0-mini/category.json"))
        self.categories = {row["index"]: row["name"] for row in categories}
        if (len(categories) != 32 or self.categories.keys() != set(range(32)) or
                len(set(self.categories.values())) != 32 or self.categories[0] != "noise" or
                "vehicle.ego" not in self.categories.values()):
            raise ValueError("The Panoptic Mini category map is invalid")
        labels = json.loads(self.read("v1.0-mini/panoptic.json"))
        self.labels = {row["sample_data_token"]: row["filename"] for row in labels}
        if (len(labels) != 404 or len(self.labels) != 404 or
                any(row["token"] != row["sample_data_token"] for row in labels)):
            raise ValueError("The Panoptic Mini keyframe labels are invalid")

    def read(self, name):
        with self.archive.extractfile(self.files[name]) as stream:
            return stream.read()

    def instance_codes(self, token, point_count):
        if token not in self.labels:
            raise ValueError(f"No official Panoptic Mini labels for LiDAR keyframe {token}")
        with np.load(BytesIO(self.read(self.labels[token])), allow_pickle=False) as labels:
            codes = labels["data"]
        if codes.shape != (point_count,) or codes.dtype != np.dtype("<u2"):
            raise ValueError(f"Panoptic label shape or type differs from LiDAR keyframe {token}")
        return codes

    def semantic_labels(self, token, point_count):
        return self.instance_codes(token, point_count) // 1000


def frame_index(manifest):
    frames = {}
    for row in records(manifest):
        identity = row["scene"], row["frame"]
        if identity in frames:
            raise ValueError("The source manifest contains duplicate scene and frame identities")
        frames[identity] = row
    return frames


def source_scan(manifest, capture, row):
    if (capture["dataset"] != "nuscenes" or type(row["timestamp_ns"]) is not int or
            row["timestamp_ns"] != capture["timestamp_ns"] or not capture["timestamp_domain"] or
            row["timestamp_domain"] != capture["timestamp_domain"]):
        raise ValueError(f"Object observation does not match nuScenes LiDAR time: {row['frame']}")
    scan = (manifest.parent / capture["lidar"]).resolve(strict=True)
    if Path(row["source_scan"]).resolve(strict=True) != scan or scan.suffix.lower() != ".bin":
        raise ValueError(f"Object observation points to a different scan: {row['frame']}")
    return scan


def point_indices(bundle, filename, count, point_count):
    relative = Path(filename)
    path = (bundle / relative).resolve(strict=True)
    if (relative.is_absolute() or not path.is_relative_to(bundle.resolve(strict=True)) or path.suffix != ".npy" or
            count > point_count or path.stat().st_size > 8 * count + 1024):
        raise ValueError("Expected source point indices inside the object bundle")
    with path.open("rb") as stream:
        indices = np.load(stream, allow_pickle=False)
        if (not isinstance(indices, np.ndarray) or indices.shape != (count,) or indices.dtype.kind not in "iu" or
                np.any(indices < 0) or np.any(indices >= point_count) or np.unique(indices).size != count):
            raise ValueError("Source point indices must be unique integers within their LiDAR scan")
    return indices


def count_purity(labels, target, categories):
    matching_categories = [index for index, name in categories.items()
                           if index and (CATEGORY.get(name) == target or name == target)]
    if not matching_categories:
        raise ValueError(f"No comparable official semantic class for {target}")
    counts = np.bincount(labels, minlength=len(categories))
    matching = sum(int(counts[index]) for index in matching_categories)
    other = Counter({name: int(counts[index]) for index, name in categories.items()
                     if index and counts[index] and index not in matching_categories})
    unknown = sum(int(count) for index, count in enumerate(counts) if index not in categories)
    return Purity(matching, int(counts[0]), unknown, other)


def evaluate(bundle, panoptic_archive):
    bundle = bundle.resolve(strict=True)
    index = bundle / "objects/index.json"
    payload = index.read_bytes()
    original = json.loads(payload)
    if (original.get("type"), original.get("schema_version"), original.get("frame_id"), original.get("units")) != (
            "ObjectClouds", 1, "object", "meters"):
        raise ValueError("Choose an ObjectClouds bundle with saved source point indices")
    manifest = Path(original["source_recording"]).resolve(strict=True)
    manifest_hash = digest(manifest)
    if manifest_hash != original["source_manifest_sha256"]:
        raise ValueError("The source manifest differs from the object bundle")
    frames = frame_index(manifest)

    archive_path = panoptic_archive.resolve(strict=True)
    with archive_path.open("rb") as stream:
        archive_payload = stream.read(PANOPTIC_BYTES + 1)
    if len(archive_payload) != PANOPTIC_BYTES or sha256(archive_payload).hexdigest() != PANOPTIC_SHA256:
        raise ValueError("Choose an unmodified official nuScenes Panoptic Mini archive")

    total = Purity()
    scenes = defaultdict(lambda: defaultdict(Purity))
    tracks = []
    identities = set()
    scan_cache = {}
    with tarfile.open(fileobj=BytesIO(archive_payload), mode="r:gz") as archive:
        panoptic = PanopticMini(archive)
        for track in original["tracks"]:
            scene, profile, track_id = identity = (track["scene"], track["profile"], track["track_id"])
            if identity in identities or not all(isinstance(value, str) and value for value in identity):
                raise ValueError("Object tracks must have unique scene, profile and track IDs")
            identities.add(identity)
            totals = Purity()
            frame_ids = set()
            measured = 0
            for row in track["observations"]:
                token, count = row["frame"], row["points"]
                if type(count) is not int or count < 0 or token in frame_ids:
                    raise ValueError("Each object observation needs a unique frame and an integer point count")
                frame_ids.add(token)
                if not count:
                    continue
                if row["evidence"] != "observed" or row["status"] != "measured":
                    raise ValueError("Only measured observations can contribute source points")
                if (scene, token) not in frames:
                    raise ValueError(f"Object observation refers to an unknown frame: {scene} {token}")
                scan = source_scan(manifest, frames[scene, token], row)
                if token not in scan_cache:
                    size = scan.stat().st_size
                    if not size or size % RAW_POINT_BYTES:
                        raise ValueError(f"Invalid raw nuScenes point data: {scan}")
                    labels = panoptic.semantic_labels(token, size // RAW_POINT_BYTES)
                    scan_cache[token] = (scan, digest(scan), labels, np.zeros(len(labels), dtype=bool))
                original_scan, scan_hash, labels, used = scan_cache[token]
                if scan != original_scan or scan_hash != row["source_scan_sha256"]:
                    raise ValueError(f"The source scan differs from the object bundle: {token}")
                indices = point_indices(bundle, row["source_point_indices"], count, len(labels))
                if np.any(used[indices]):
                    raise ValueError(f"A source point belongs to multiple object observations: {token}")
                used[indices] = True
                target = row["class_name"]
                purity = count_purity(labels[indices], target, panoptic.categories)
                total.add(purity)
                totals.add(purity)
                scenes[scene][target].add(purity)
                measured += count
            if measured != track["measured_points"]:
                raise ValueError(f"Measured source counts differ for object track {track_id}")
            tracks.append({"scene": scene, "profile": profile, "track_id": track_id,
                           "class_names": track["class_names"], **totals.summary()})

    if not scan_cache:
        raise ValueError("The bundle contains no measured nuScenes keyframe points")
    if digest(manifest) != manifest_hash or digest(index) != sha256(payload).hexdigest():
        raise ValueError("The object bundle or source manifest changed during evaluation")
    scene_reports = {}
    for scene, by_class in sorted(scenes.items()):
        scene_total = Purity()
        for stats in by_class.values():
            scene_total.add(stats)
        scene_reports[scene] = {"summary": scene_total.summary(),
                                "by_class": {target: stats.summary() for target, stats in sorted(by_class.items())}}
    tracks.sort(key=lambda row: (-row["other_category_points"], row["scene"], row["profile"], row["track_id"]))
    return {
        "type": "ObjectCloudSemanticPurity", "schema_version": 1,
        "source": {"index": str(index), "index_sha256": sha256(payload).hexdigest(),
                   "manifest": str(manifest), "manifest_sha256": manifest_hash},
        "reference": {"dataset": "nuscenes", "release": "v1.0-mini", "archive": str(archive_path),
                      "archive_sha256": PANOPTIC_SHA256, "url": PANOPTIC_URL, "keyframes": len(scan_cache),
                      "denominator": "Saved source points with an official nonvoid semantic category."
                                     " Unknown and void points are counted separately.",
                      "ego_policy": "Vehicle ego remains in the main denominator. The optional exclusion is diagnostic.",
                      "scope": "Semantic class matching of source points before voxel accumulation."},
        "summary": total.summary(), "scenes": scene_reports, "tracks": tracks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="ObjectClouds result folder containing objects/index.json")
    parser.add_argument("--panoptic-archive", type=Path, required=True, help="Official Panoptic nuScenes Mini archive")
    parser.add_argument("--output", type=Path, required=True, help="New semantic purity report JSON")
    args = parser.parse_args()
    try:
        output = args.output.absolute()
        if output.exists():
            raise FileExistsError(f"Choose a new semantic purity report path: {output}")
        report = evaluate(args.bundle, args.panoptic_archive)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".object-cloud-purity-", dir=output.parent) as temporary:
            staged = Path(temporary) / "report.json"
            write_json(staged, report)
            os.link(staged, output)
        print(json.dumps({"output": str(output), **report["summary"]}, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"Object cloud semantic purity: {error}\n")


if __name__ == "__main__":
    main()
