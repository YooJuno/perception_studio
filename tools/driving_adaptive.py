"""Interactive nuScenes fusion using the sensor-fault replay's Mini tracker and sparse recovery."""
from collections import deque
from dataclasses import asdict
from hashlib import sha256
from math import atan2

import numpy as np

if __package__:
    from .fusion_recovery import recover
    from .fusion_routing import SparseRouter, load_router, WEIGHTS as ROUTING_MODEL
    from .fusion_scores import load_weights, rescore, WEIGHTS
    from .fusion_tracker import FusionTracker, mini_policy, transform_box
    from .fusion_visibility import SweepVisibility
    from .perception_data import rotation_xyzw
else:
    from fusion_recovery import recover
    from fusion_routing import SparseRouter, load_router, WEIGHTS as ROUTING_MODEL
    from fusion_scores import load_weights, rescore, WEIGHTS
    from fusion_tracker import FusionTracker, mini_policy, transform_box
    from fusion_visibility import SweepVisibility
    from perception_data import rotation_xyzw


def compact_covariance(matrix):
    return [float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[1, 1])]


class AdaptiveSceneTracker:
    def __init__(self, camera_sha256):
        self.provenance = dict(yolox_sha256=camera_sha256, score_model_sha256=sha256(WEIGHTS.read_bytes()).hexdigest(),
                               routing_sha256=sha256(ROUTING_MODEL.read_bytes()).hexdigest())
        self.router = SparseRouter(load_router(provenance=self.provenance))
        self.weights = load_weights()
        self.tracker = FusionTracker(mini_policy())
        self.pending = []
        self.paths = {}
        self.scene = self.stamp = None

    def update(self, frame, boxes, cameras, detections, points):
        stamp = frame["timestamp_ns"]
        if self.scene is not None and (self.scene != frame["scene"] or stamp <= self.stamp):
            raise ValueError("Adaptive fusion requires one ordered scene")
        world = np.asarray(frame["world_from_lidar"])
        views = [dict(camera, detections=objects) for camera, objects in zip(cameras, detections, strict=True)]
        # A view can be paired with a LiDAR sweep while its bearing belongs
        # just after the scan. Defer the EKF event until the next update.
        events = self.pending + [(camera, world) for camera in views]
        self.pending = []
        for camera, pose in sorted(events, key=lambda event: event[0]["timestamp_ns"]):
            when = camera["timestamp_ns"]
            if when > stamp:
                self.pending.append((camera, pose))
            elif self.stamp is None or when >= self.stamp:
                self.tracker.camera(camera, pose)
        self.scene, self.stamp = frame["scene"], stamp
        candidates = [dict(b, id=f"lidar-{i}", camera_recovered=False, camera_evidence=[])
                      for i, b in enumerate(boxes)]
        if views:
            ego = np.linalg.solve(world, frame["world_from_ego"])[:2, 3]
            candidates, _ = rescore(candidates, views, self.weights, ego, global_assignment=True,
                                    include_evidence=True)
            candidates = recover(frame, candidates, views, ego, points=points, router=self.router)
        tracked, _ = self.tracker.scan(stamp, candidates, world)
        if points is not None and tracked:
            visibility = SweepVisibility(points, world)
            for track in tracked:
                track["ray_support"] = asdict(visibility.check(track))
        return self.for_display(frame, tracked)

    def for_display(self, frame, tracks):
        local = np.linalg.inv(frame["world_from_lidar"])
        ego = np.linalg.inv(frame["world_from_ego"])
        live = {t.identity: t for t in self.tracker.live}
        self.paths = {key: path for key, path in self.paths.items() if key in live}
        output = []
        for track in tracks:
            key = track["id"]
            state = live[key]
            box = transform_box(track, local)
            center = state.state[:3]
            position = ego[:3, :3] @ center + ego[:3, 3]
            path = self.paths.setdefault(key, deque(maxlen=10))
            path.append(center.copy())
            trail = [list(ego[:2, :3] @ p + ego[:2, 3]) for p in path]
            rotation = ego[:3, :3] @ rotation_xyzw(track["orientation_xyzw"])
            speed = ego[:2, :2] @ state.state[3:]
            cov = state.cov[:2, :2]
            local_cov = ego[:2, :2] @ cov @ ego[:2, :2].T
            # A predicted box must not show stale image evidence from another capture.
            if box["coasting"]:
                box["camera_evidence"] = []
            output.append(dict(box, id=key.removeprefix("track-"), ego_xy=position[:2].tolist(),
                               range_m=float(np.linalg.norm(position[:2])),
                               heading_rad=atan2(rotation[1, 0], rotation[0, 0]),
                               velocity_ego=speed.tolist() if state.hits >= 3 else None,
                               position_covariance_world=compact_covariance(cov),
                               position_covariance_ego=compact_covariance(local_cov), trail_ego=trail))
        return sorted(output, key=lambda box: (box["range_m"], int(box["id"])))
