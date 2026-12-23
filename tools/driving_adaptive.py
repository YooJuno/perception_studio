"""Interactive nuScenes fusion using the sensor-fault replay's Mini tracker and sparse recovery."""
from collections import deque
from dataclasses import asdict
from hashlib import sha256
from math import atan2
from pathlib import Path

import numpy as np

if __package__:
    from . import fusion_gaps, fusion_offline, fusion_static, fusion_surface, fusion_temporal
    from . import fusion_detail, fusion_pedestrian_motion, fusion_standing, fusion_vehicle_review
    from .fusion_alignment import AlignmentMonitor, correspondences
    from .fusion_recovery import recover
    from .fusion_routing import SparseRouter, load_router, WEIGHTS as ROUTING_MODEL
    from .fusion_scores import load_weights, rescore, WEIGHTS
    from .fusion_tracker import FusionTracker, mini_policy, transform_box
    from .fusion_visibility import SweepVisibility
    from . import fusion_stationary, fusion_vehicle_links, fusion_vehicle_signature, fusion_vehicle_surface
    from .perception_data import rotation_xyzw
else:
    import fusion_gaps
    import fusion_offline
    import fusion_static
    import fusion_surface
    import fusion_temporal
    import fusion_detail
    import fusion_pedestrian_motion
    import fusion_standing
    import fusion_vehicle_review
    from fusion_alignment import AlignmentMonitor, correspondences
    from fusion_recovery import recover
    from fusion_routing import SparseRouter, load_router, WEIGHTS as ROUTING_MODEL
    from fusion_scores import load_weights, rescore, WEIGHTS
    from fusion_tracker import FusionTracker, mini_policy, transform_box
    from fusion_visibility import SweepVisibility
    import fusion_stationary
    import fusion_vehicle_links
    import fusion_vehicle_signature
    import fusion_vehicle_surface
    from perception_data import rotation_xyzw


def compact_covariance(matrix):
    return [float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[1, 1])]


class AdaptiveSceneTracker:
    def __init__(self, camera_sha256, *, offline=False, two_sweeps=False, detail=None, vehicle_appearance=False):
        self.provenance = dict(yolox_sha256=camera_sha256, score_model_sha256=sha256(WEIGHTS.read_bytes()).hexdigest(),
                               routing_sha256=sha256(ROUTING_MODEL.read_bytes()).hexdigest())
        self.router = SparseRouter(load_router(provenance=self.provenance))
        self.weights = load_weights()
        stationary_recovery = not offline and not two_sweeps
        self.tracker = FusionTracker(mini_policy(pedestrian_motion=offline and two_sweeps,
                                                vehicle_appearance=vehicle_appearance,
                                                vehicle_projected_appearance=vehicle_appearance and stationary_recovery,
                                                vehicle_shape_recovery=vehicle_appearance and stationary_recovery,
                                                vehicle_shape_velocity=vehicle_appearance and stationary_recovery,
                                                clip_pedestrian_bearings=not offline,
                                                vehicle_elevation=not offline,
                                                stationary_vehicle_recovery=stationary_recovery,
                                                stationary_vehicle_consensus=stationary_recovery,
                                                stationary_vehicle_occluded_return=stationary_recovery,
                                                stationary_vehicle_time_history=stationary_recovery,
                                                stationary_vehicle_ownership_guard=stationary_recovery,
                                                stationary_vehicle_partial_support=stationary_recovery,
                                                stationary_vehicle_weak_return=stationary_recovery,
                                                stationary_vehicle_occlusion_confidence=stationary_recovery,
                                                vehicle_surface_update=stationary_recovery,
                                                vehicle_surface_motion=stationary_recovery,
                                                single_hit_vehicle_hold=stationary_recovery))
        if not offline:
            self.provenance.update(clip_pedestrian_bearings=True, vehicle_elevation=True)
        if self.tracker.stationary_memory is not None:
            self.provenance.update(stationary_vehicle_sha256=fusion_stationary.fingerprint(),
                                   stationary_vehicle_consensus=True, stationary_vehicle_occluded_return=True,
                                   stationary_vehicle_time_history=True, stationary_vehicle_ownership_guard=True,
                                   stationary_vehicle_partial_support=True, stationary_vehicle_weak_return=True,
                                   stationary_vehicle_occlusion_confidence=True)
        if vehicle_appearance:
            self.provenance.update(fusion_vehicle_links.provenance())
        if self.tracker.policy.vehicle_projected_appearance:
            self.provenance["vehicle_projected_appearance"] = True
        if self.tracker.policy.vehicle_shape_recovery:
            self.provenance.update(fusion_vehicle_signature.provenance())
        if self.tracker.policy.vehicle_shape_velocity:
            self.provenance["vehicle_shape_velocity"] = True
        if self.tracker.policy.vehicle_surface_update:
            self.provenance.update(fusion_vehicle_surface.provenance())
        if self.tracker.policy.vehicle_surface_motion:
            self.provenance["vehicle_surface_motion"] = True
        if self.tracker.policy.single_hit_vehicle_hold:
            self.provenance["single_hit_vehicle_hold"] = True
        self.offline = offline
        self.guard = fusion_static.StaticPedestrianGuard(self.tracker.policy.weak_score) if offline and two_sweeps else None
        self.detail = None
        if detail is not None:
            if self.guard is None:
                raise ValueError("Pedestrian detail requires two-scan offline tracking")
            self.detail = fusion_detail.DetailReview(detail)
            self.provenance.update(fusion_detail.provenance())
        if self.guard is not None:
            self.surface = fusion_surface.SurfaceReview()
            self.temporal = fusion_temporal.TemporalReview()
            self.vehicles = fusion_vehicle_review.VehicleReview()
            self.views = []
            self.provenance.update(fusion_vehicle_review.provenance())
            self.provenance["pedestrian_motion_sha256"] = sha256(Path(fusion_pedestrian_motion.__file__).read_bytes()).hexdigest()
            self.provenance["standing_sha256"] = sha256(Path(fusion_standing.__file__).read_bytes()).hexdigest()
            self.provenance["temporal_model_sha256"] = sha256(Path(fusion_temporal.__file__).read_bytes()).hexdigest()
            self.provenance["gap_model_sha256"] = sha256(Path(fusion_gaps.__file__).read_bytes()).hexdigest()
            self.provenance["surface_review_sha256"] = sha256(Path(fusion_surface.__file__).read_bytes()).hexdigest()
            self.provenance["static_guard_sha256"] = sha256(Path(fusion_static.__file__).read_bytes()).hexdigest()
        if offline:
            self.published, self.tentative = [], []
            self.provenance["refinement_sha256"] = sha256(Path(fusion_offline.__file__).read_bytes()).hexdigest()
        self.monitor = AlignmentMonitor()
        self.alignment = None
        self.pending = []
        self.paths = {}
        self.scene = self.stamp = None

    def update(self, frame, boxes, cameras, detections, points, *, paired=None, point_offsets=None):
        stamp = frame["timestamp_ns"]
        if self.scene is not None and (self.scene != frame["scene"] or stamp <= self.stamp):
            raise ValueError("Adaptive fusion requires one ordered scene")
        world = np.asarray(frame["world_from_lidar"])
        views = [dict(camera, detections=objects) for camera, objects in zip(cameras, detections, strict=True)]
        self.alignment = self.monitor.update(stamp, correspondences(boxes, views))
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
        ego = np.linalg.solve(world, frame["world_from_ego"])[:2, 3]
        if views:
            candidates, _ = rescore(candidates, views, self.weights, ego, global_assignment=True,
                                    include_evidence=True)
            candidates = recover(frame, candidates, views, ego, points=points, router=self.router)
        if paired:
            if __package__:
                from .fusion_sweeps import supplement
            else:
                from fusion_sweeps import supplement
            candidates = supplement(candidates, paired, views, self.weights, ego)
        if self.guard is not None:
            if self.detail is not None:
                self.detail.observe(candidates, boxes, paired or [], views, ego, points)
            candidates = self.guard.filter(stamp, candidates, views, world, ego)
        crops = fusion_vehicle_links.vehicle_crops(candidates, views) if self.tracker.vehicle_memory is not None else None
        projection = fusion_vehicle_links.ProjectedVehicleCrops(candidates, views, points, stamp) if (
            self.tracker.policy.vehicle_projected_appearance and points is not None and views and candidates) else None
        tracked, _ = self.tracker.scan(stamp, candidates, world, vehicle_views=crops, points=points,
                                      vehicle_projection=projection, point_offsets=point_offsets)
        if self.guard is not None:
            self.surface.observe(stamp, tracked, world, ego, views, points)
            self.views.append(views)
            self.temporal.observe(stamp, self.tracker.live)
            self.vehicles.observe(frame, self.tracker.live, views)
        if self.offline:
            self.published.append(tracked)
            self.tentative.append([t.output() for t in self.tracker.live if not t.confirmed and t.last_lidar == stamp])
            return None
        return self.for_display(frame, tracked, points)

    def refine(self, frames, read_points=None):
        if not self.offline:
            raise ValueError("Select offline tracking before analyzing the scene")
        if self.guard is not None:
            decisions = self.vehicles.review(self.published, self.tentative)
        scans = self.vehicles.scans if self.guard is not None else None
        tracks, stats = fusion_offline.refine([f["timestamp_ns"] for f in frames], self.published, self.tentative,
                                              vehicle_scans=scans)
        if self.guard is not None:
            stats["vehicle_review"] = decisions
            stats["static_candidates_rejected"] = self.guard.discarded
            self.surface.finish(tracks, stats, retain=True)
            additions = self.temporal.finish(frames, tracks)
            stats["temporal_detections"] = sum(map(len, additions))
            if read_points is None:
                raise ValueError("Two-scan offline tracking requires LiDAR returns for gap review")
            stats["pedestrian_gaps"] = fusion_gaps.bridge(frames, tracks, self.views, read_points)
            if self.detail is not None:
                self.extra, stats["detail"] = self.detail.finish(frames, tracks, additions, read_points=read_points,
                                                                gaps=stats["pedestrian_gaps"])
            stats.update(self.vehicles.refine(frames, tracks, read_points))
            stats["pedestrian_motion"] = fusion_pedestrian_motion.refine(frames, tracks)
            stats["standing"] = fusion_standing.refine(frames, tracks)
        return tracks, stats

    def untracked(self, index, frame):
        """Frame-local detail detections must never acquire an invented track ID."""
        ego = np.linalg.inv(frame["world_from_ego"])
        result = []
        for box in self.extra[index]:
            if "detail_track" in box:
                continue
            best = max(box["camera_evidence"], key=lambda h: h["iou"] * h["score"])
            position = ego[:2, :3] @ box["center"] + ego[:2, 3]
            record = dict(ego_xy=position.tolist(), evidence=best, returns=box["detail_returns"])
            if "pair_separation_m" in box:
                record.update(pair_separation_m=box["pair_separation_m"], partner=box["partner_evidence"])
            result.append(record)
        return result

    def for_display(self, frame, tracks, points):
        if points is not None and tracks:
            visibility = SweepVisibility(points, frame["world_from_lidar"])
            for track in tracks:
                track["ray_support"] = asdict(visibility.check(track))
        local = np.linalg.inv(frame["world_from_lidar"])
        ego = np.linalg.inv(frame["world_from_ego"])
        if not self.offline:
            live = {t.identity: t for t in self.tracker.live}
            self.paths = {key: path for key, path in self.paths.items() if key in live}
        output = []
        for track in tracks:
            key = track["id"]
            box = transform_box(track, local)
            center = np.asarray(track["center"])
            position = ego[:3, :3] @ center + ego[:3, 3]
            path = self.paths.setdefault(key, deque(maxlen=10))
            path.append(center.copy())
            trail = [list(ego[:2, :3] @ p + ego[:2, 3]) for p in path]
            rotation = ego[:3, :3] @ rotation_xyzw(track["orientation_xyzw"])
            speed = ego[:2, :2] @ track["velocity"]
            # Never attach the forward EKF covariance to a smoothed point.
            if self.offline:
                known_speed = (len(path) >= 3 or "standing_speed" in track or "vehicle_motion" in track or "detail_extension" in track or
                               track.get("pedestrian_motion", {}).get("velocity", False) or
                               track.get("vehicle_shape", {}).get("stationary", False))
            else:
                state = live[key]
                known_speed = state.motion_hits >= 3
                cov = state.cov[:2, :2]
                local_cov = ego[:2, :2] @ cov @ ego[:2, :2].T
                box.update(position_covariance_world=compact_covariance(cov),
                           position_covariance_ego=compact_covariance(local_cov))
            # A predicted box must not show stale image evidence from another capture.
            if box["coasting"]:
                box["camera_evidence"] = []
            output.append(dict(box, id=key.removeprefix("track-"), ego_xy=position[:2].tolist(),
                               range_m=float(np.linalg.norm(position[:2])),
                               heading_rad=atan2(rotation[1, 0], rotation[0, 0]),
                               velocity_ego=speed.tolist() if known_speed and not track.get("reanchored") else None,
                               trail_ego=trail))
        return sorted(output, key=lambda box: (box["range_m"], int(box["id"])))
