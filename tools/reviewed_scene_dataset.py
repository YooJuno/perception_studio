"""Read the approved candidates and synchronized sensors in a Studio scene export."""

import argparse
import json
from pathlib import Path

import numpy as np


class ReviewedSceneDataset:
    """Map-style dataset with XYZI scans, 3D targets and calibrated camera targets."""

    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.info = self._json("bundle.json")
        if (self.info.get("type"), self.info.get("schema_version"), self.info.get("dataset"),
                self.info.get("coverage")) != ("ReviewedSceneBundle", 1, "nuscenes", "reviewed_candidates"):
            raise ValueError("Expected a nuScenes reviewed scene bundle")
        self.detector = self._json(self.info["detector"])
        if (self.detector["type"] != "NuScenesSceneDetection" or self.detector["scene"] != self.info["scene"]):
            raise ValueError("Detector run does not match the exported scene")
        with self._file("frames.jsonl").open(encoding="utf-8") as stream:
            self.frames = [json.loads(line) for line in stream if line.strip()]
        if not self.frames or len(self.frames) != self.info["frames"]:
            raise ValueError("Scene frame count differs from the export manifest")
        if len({row["frame"] for row in self.frames}) != len(self.frames):
            raise ValueError("Repeated LiDAR frame in the bundle")

    def _file(self, name):
        relative = Path(name)
        path = (self.root / relative).resolve(strict=True)
        if relative.is_absolute() or not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(f"Expected a file inside the scene bundle: {name}")
        return path

    def _json(self, name):
        return json.loads(self._file(name).read_text(encoding="utf-8"))

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        review = frame["review"]
        annotation = self._json(review["boxes_3d"])
        saved = self._json(review["receipt"])
        stamp = frame["timestamp_ns"], frame["timestamp_domain"]
        if (frame["scene"] != self.info["scene"] or frame["dataset"] != "nuscenes"
                or review["coverage"] != "reviewed_candidates" or annotation["scene_id"] != frame["frame"]
                or (annotation["timestamp_ns"], annotation["timestamp_domain"]) != stamp
                or (annotation["frame_id"], annotation["units"]) != ("lidar_flu", "meters")
                or annotation["provenance"]["model_id"] != self.detector["model"]
                or saved["version"] != review["revision"] or saved["source_snapshot"]["scene_id"] != frame["frame"]
                or (saved["source_snapshot"]["timestamp_ns"], saved["source_snapshot"]["timestamp_domain"]) != stamp):
            raise ValueError(f"Review and sensors disagree for {frame['frame']}")
        approved = {box["id"]: box for box in saved["decisions"] if box["review_state"] == "accepted"}
        boxes = annotation["boxes"]
        if not boxes or len(approved) != len(boxes) or len({box["id"] for box in boxes}) != len(boxes):
            raise ValueError(f"Incomplete approved box list for {frame['frame']}")
        for box in boxes:
            original = approved.get(box["id"])
            if original is None or any(
                box[key] != original[key] for key in ("class_name", "center", "size")
            ):
                raise ValueError(f"Box {box['id']} differs from its approved revision")
            rotation = np.asarray(box["orientation_xyzw"], dtype=float)
            saved_rotation = np.asarray(original["orientation_xyzw"], dtype=float)
            if min(np.linalg.norm(rotation - saved_rotation), np.linalg.norm(rotation + saved_rotation)) > 1e-5:
                raise ValueError(f"Box {box['id']} orientation differs from its approved revision")

        source = self._file(frame["lidar"])
        size = source.stat().st_size
        if size == 0 or size % 20 or size > 20 * 4_000_000:
            raise ValueError(f"Invalid nuScenes LiDAR scan: {source}")
        points = np.fromfile(source, dtype="<f4").reshape(-1, 5)
        if not np.isfinite(points).all():
            raise ValueError(f"Nonfinite nuScenes LiDAR points: {source}")

        projections = self._json(review["camera_labels"])
        streams = frame["cameras"]
        if len(projections) != len(streams) or len({camera["camera_id"] for camera in streams}) != len(streams):
            raise ValueError(f"Camera labels do not match the exported channels for {frame['frame']}")
        cameras = {}
        for camera, projection in zip(streams, projections):
            if (any(camera[key] != projection[key] for key in ("camera_id", "image", "image_size"))
                    or camera["timestamp_ns"] != projection["image_timestamp_ns"]
                    or camera["timestamp_domain"] != projection["image_timestamp_domain"]
                    or any(box["id"] not in approved for box in projection["boxes"])):
                raise ValueError(f"Camera label provenance differs for {camera['camera_id']}")
            cameras[camera["camera_id"]] = {**camera, "image": self._file(camera["image"]),
                                            "boxes_2d": projection["boxes"]}
        track_boxes = saved.get("track_boxes", {})
        track_targets = {box["id"]: track_boxes[box["id"]] for box in boxes} if track_boxes else {}
        return {"frame": frame, "lidar_xyzi": np.ascontiguousarray(points[:, :4]), "boxes_3d": boxes,
                "cameras": cameras, "coverage": review["coverage"], "camera_label_type": review["camera_label_type"],
                "track_targets": track_targets,
                "split_group": (frame["dataset"], frame["scene"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    data = ReviewedSceneDataset(args.bundle)
    counts = {"frames": len(data), "boxes": 0, "cameras": 0, "projected_boxes": 0}
    for index in range(len(data)):
        sample = data[index]
        counts["boxes"] += len(sample["boxes_3d"])
        counts["cameras"] += len(sample["cameras"])
        counts["projected_boxes"] += sum(len(camera["boxes_2d"]) for camera in sample["cameras"].values())
    if (counts["boxes"], counts["cameras"]) != (data.info["approved_boxes"], data.info["camera_images"]):
        parser.error("Bundle totals differ from its contents")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
