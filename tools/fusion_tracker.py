"""Causal 3D cuboid tracking with timestamped camera bearings and LiDAR positions."""
import json
import math
from collections import Counter, deque
from functools import cache
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .camera_confirmation import associate
    from .camera_cuboid_projection import image_box
    from .fusion_association import bev_iou, initial_vehicle_velocity, match_view, vehicle_axis
    from .fusion_identity import PedestrianMemory
    from .fusion_moving_surface import MAX_MOVING_SPEED_MPS, TimedSweep, capture_reference, measure as measure_moving
    from .fusion_stationary import StationaryVehicleMemory, direct_vehicle, footprint_blocked
    from .fusion_vehicle_surface import MAX_CAMERA_AGE_NS, MAX_SPEED_MPS, SurfaceView, measure as measure_surface
    from .fusion_vehicle_links import VehicleMemory
    from .fusion_vehicle_signature import VehicleShapeMemory
    from .fusion_visibility import SweepVisibility
    from .fusion_scores import category
    from .perception_data import _rotation_quaternion, rotation_xyzw
else:
    from camera_confirmation import associate
    from camera_cuboid_projection import image_box
    from fusion_association import bev_iou, initial_vehicle_velocity, match_view, vehicle_axis
    from fusion_identity import PedestrianMemory
    from fusion_moving_surface import MAX_MOVING_SPEED_MPS, TimedSweep, capture_reference, measure as measure_moving
    from fusion_stationary import StationaryVehicleMemory, direct_vehicle, footprint_blocked
    from fusion_vehicle_surface import MAX_CAMERA_AGE_NS, MAX_SPEED_MPS, SurfaceView, measure as measure_surface
    from fusion_vehicle_links import VehicleMemory
    from fusion_vehicle_signature import VehicleShapeMemory
    from fusion_visibility import SweepVisibility
    from fusion_scores import category
    from perception_data import _rotation_quaternion, rotation_xyzw


@dataclass(frozen=True)
class TrackerPolicy:
    """Motion and association parameters, shared unchanged by all variants of an A/B run."""
    birth_score: float = .70
    coast_s: float = .8
    retention_s: float = 3.5
    heading_cost: float = 0.
    lateral_sigma: float = 0.
    camera_scale: float = 1.
    weak_score: float = .15
    temporal_evidence: bool = False
    global_assignment: bool = False
    axial_velocity_prior: bool = False
    appearance_recovery: bool = False
    pedestrian_motion: bool = False
    young_vehicle_recovery: bool = False
    vehicle_appearance: bool = False
    vehicle_projected_appearance: bool = False
    vehicle_shape_recovery: bool = False
    vehicle_shape_velocity: bool = False
    clip_pedestrian_bearings: bool = False
    vehicle_elevation: bool = False
    stationary_vehicle_recovery: bool = False
    stationary_vehicle_consensus: bool = False
    stationary_vehicle_occluded_return: bool = False
    stationary_vehicle_time_history: bool = False
    stationary_vehicle_ownership_guard: bool = False
    stationary_vehicle_partial_support: bool = False
    stationary_vehicle_weak_return: bool = False
    stationary_vehicle_occlusion_confidence: bool = False
    vehicle_surface_update: bool = False
    vehicle_surface_motion: bool = False
    single_hit_vehicle_hold: bool = False

    def __post_init__(self):
        bounds = ((.35, self.birth_score, 1.), (.0, self.coast_s, 1.6), (1.6, self.retention_s, 6.),
                  (0., self.heading_cost, 8.), (0., self.lateral_sigma, 5.),
                  (.5, self.camera_scale, 5.), (.1, self.weak_score, .35))
        if any(type(flag) is not bool for flag in
               (self.temporal_evidence, self.global_assignment, self.axial_velocity_prior,
                self.appearance_recovery, self.pedestrian_motion, self.young_vehicle_recovery, self.vehicle_appearance,
                self.vehicle_projected_appearance, self.vehicle_shape_recovery, self.vehicle_shape_velocity,
                self.clip_pedestrian_bearings, self.vehicle_elevation, self.stationary_vehicle_recovery,
                self.stationary_vehicle_consensus, self.stationary_vehicle_occluded_return,
                self.stationary_vehicle_time_history, self.stationary_vehicle_ownership_guard,
                self.stationary_vehicle_partial_support, self.stationary_vehicle_weak_return,
                self.stationary_vehicle_occlusion_confidence, self.vehicle_surface_update, self.vehicle_surface_motion,
                self.single_hit_vehicle_hold)):
            raise ValueError("Tracker feature flags must be boolean")
        stationary_options = (self.stationary_vehicle_consensus, self.stationary_vehicle_occluded_return,
                              self.stationary_vehicle_time_history, self.stationary_vehicle_ownership_guard,
                              self.stationary_vehicle_partial_support, self.stationary_vehicle_weak_return,
                              self.stationary_vehicle_occlusion_confidence)
        if any(stationary_options) and not self.stationary_vehicle_recovery:
            raise ValueError("Stationary recovery options need stationary vehicle recovery")
        if self.stationary_vehicle_occlusion_confidence and not self.temporal_evidence:
            raise ValueError("Occlusion confidence needs temporal evidence")
        if self.vehicle_surface_motion and not self.vehicle_surface_update:
            raise ValueError("Moving surface updates need vehicle surface updates")
        if self.vehicle_projected_appearance and not self.vehicle_appearance:
            raise ValueError("Projected vehicle appearance needs vehicle appearance recovery")
        if self.vehicle_shape_velocity and not self.vehicle_shape_recovery:
            raise ValueError("Shape return velocity needs LiDAR body re-identification")
        if any(type(value) not in (int, float) or not low <= value <= high for low, value, high in bounds):
            raise ValueError("Invalid 3D tracker policy")


def mini_policy(*, pedestrian_motion=False, vehicle_appearance=False, vehicle_projected_appearance=False,
                vehicle_shape_recovery=False, vehicle_shape_velocity=False,
                clip_pedestrian_bearings=False,
                vehicle_elevation=False, stationary_vehicle_recovery=False, stationary_vehicle_consensus=False,
                stationary_vehicle_occluded_return=False, stationary_vehicle_time_history=False,
                stationary_vehicle_ownership_guard=False, stationary_vehicle_partial_support=False,
                stationary_vehicle_weak_return=False, stationary_vehicle_occlusion_confidence=False,
                vehicle_surface_update=False, vehicle_surface_motion=False, single_hit_vehicle_hold=False):
    path = Path(__file__).with_name("fusion_motion_mini.json")
    return TrackerPolicy(**json.loads(path.read_text()), pedestrian_motion=pedestrian_motion,
                         vehicle_appearance=vehicle_appearance, vehicle_projected_appearance=vehicle_projected_appearance,
                         vehicle_shape_recovery=vehicle_shape_recovery, vehicle_shape_velocity=vehicle_shape_velocity,
                         clip_pedestrian_bearings=clip_pedestrian_bearings,
                         vehicle_elevation=vehicle_elevation, stationary_vehicle_recovery=stationary_vehicle_recovery,
                         stationary_vehicle_consensus=stationary_vehicle_consensus,
                         stationary_vehicle_occluded_return=stationary_vehicle_occluded_return,
                         stationary_vehicle_time_history=stationary_vehicle_time_history,
                         stationary_vehicle_ownership_guard=stationary_vehicle_ownership_guard,
                         stationary_vehicle_partial_support=stationary_vehicle_partial_support,
                         stationary_vehicle_weak_return=stationary_vehicle_weak_return,
                         stationary_vehicle_occlusion_confidence=stationary_vehicle_occlusion_confidence,
                         vehicle_surface_update=vehicle_surface_update, vehicle_surface_motion=vehicle_surface_motion,
                         single_hit_vehicle_hold=single_hit_vehicle_hold)


def transform_box(box, transform):
    rotation = transform[:3, :3]
    center = rotation @ box["center"] + transform[:3, 3]
    return {**box, "center": center.tolist(), "class_name": category(box),
            "orientation_xyzw": _rotation_quaternion(rotation @ rotation_xyzw(box["orientation_xyzw"]))}


def center(rect):
    return (np.asarray(rect[:2]) + rect[2:]) * .5


class TrackEvidence:
    """Fusion-Poly score prediction and update (eqs. 2, 5, 6), using elapsed sensor time.

    The 3D proposal already contains the calibrated fusion score. Camera-only hits add
    limited evidence between scans. Keep only the strongest support across overlapping
    views so six images of one object do not count as six independent observations.
    """
    def __init__(self, score):
        self.score = score
        self.camera_support = 0.

    def predict(self, dt):
        self.score *= math.exp(-dt)

    def lidar(self, score):
        self.score += (1. - self.score) * score
        self.camera_support = 0.

    def camera(self, score, iou):
        support = .3 * score * iou
        if support > self.camera_support:
            # Replace the old factor in the complement (1 - s) instead of stacking votes.
            self.score += (1. - self.score) * (support - self.camera_support) / (1. - self.camera_support)
            self.camera_support = support


def lidar_sigma(box):
    return .16 + .35 * (1. - box["confidence"])


class PedestrianMotion:
    """History of measured world positions, independent of EKF predictions."""
    def __init__(self, stamp, box):
        self.samples = deque(maxlen=4)
        self.observe(stamp, box)

    def observe(self, stamp, box):
        self.samples.append((stamp, box["center"][:2], lidar_sigma(box)**2))

    def stationary(self):
        if len(self.samples) < 4 or self.samples[-1][0] - self.samples[0][0] > 2_500_000_000:
            return False
        # Taming Perception Jitter §III-B: treat each correlated pair as
        # one observation. Use the EKF measurement model as a noise proxy.
        a, b, c, d = self.samples
        scale = math.sqrt((a[2] + b[2] + c[2] + d[2]) * .5)
        shift = max(abs((a[1][k] + b[1][k]) - (c[1][k] + d[1][k])) * .5 for k in (0, 1))
        return shift <= scale

    def accepts(self, position, velocity, elapsed):
        if len(self.samples) < 2 or elapsed <= .02:
            return True
        dx = position[0] - self.samples[-1][1][0]
        dy = position[1] - self.samples[-1][1][1]
        step = math.hypot(dx, dy)
        # Permit fast motion when the measured step agrees with velocity.
        if (step > .4 + 2. * elapsed and
                math.hypot(dx - elapsed * velocity[0], dy - elapsed * velocity[1]) > .45 + 1.6 * elapsed):
            return False
        return step <= .45 + .75 * elapsed or not self.stationary()


class CuboidTrack:
    """World-frame [x, y, z, vx, vy]. Size and orientation come from measured cuboids."""
    def __init__(self, identity, box, stamp, policy=TrackerPolicy()):
        self.policy = policy
        self.identity = identity
        self.box = box
        self.state = np.r_[box["center"], 0., 0.]
        self.pedestrian = category(box) == "pedestrian"
        self.motion = PedestrianMotion(stamp, box) if self.pedestrian and policy.pedestrian_motion else None
        speed = 2. if self.pedestrian else 8.
        self.cov = np.diag([.25, .25, .16, speed**2, speed**2])
        if policy.axial_velocity_prior and (axis := vehicle_axis(box)) is not None:
            self.cov[3:, 3:] = initial_vehicle_velocity(axis, speed)
        self.stamp = self.last_lidar = stamp
        self.hits = 1
        self.motion_hits = 1
        self.reanchored_at = None
        self.vehicle_relink = None
        self.vehicle_shape_relink = None
        self.stationary_relink = None
        self.occlusion_confidence = None
        self.confirmed = box["confidence"] >= policy.birth_score
        self.anchor = self.state[:3].copy()
        self.last_camera = None
        self.surface_view = None
        self.surface_observation = None
        self.surface_reference = None
        self.held_until = None
        self.evidence = TrackEvidence(box["confidence"]) if policy.temporal_evidence else None
        self.elevation_samples = (deque(maxlen=5) if policy.vehicle_elevation and
                                  category(box) in ("car", "truck", "bus") else None)
        self.vertical_speed = 0.
        self.observe_elevation(box)

    def observe_elevation(self, box):
        history = self.elevation_samples
        if history is None or box.get("frustum") or box["confidence"] < .5:
            return
        if history and self.stamp - history[-1][0] > 1_300_000_000:
            history.clear()
        if not history or self.stamp > history[-1][0]:
            history.append((self.stamp, box["center"][2]))
        samples = tuple(history)
        # Median of pairwise slopes limits the influence of a single noisy box.
        rates = [(after_z - before_z) * 1.e9 / (after - before)
                 for i, (before, before_z) in enumerate(samples) for after, after_z in samples[i + 1:]
                 if 150_000_000 <= after - before <= 1_000_000_000]
        self.vertical_speed = 0.
        if len(rates) < 3:
            return
        speed = float(np.median(rates))
        if abs(speed) >= .3:
            limit = min(6., .6 + .25 * np.linalg.norm(self.state[3:]))
            self.vertical_speed = float(np.clip(speed, -limit, limit))

    def predict(self, stamp):
        dt = (stamp - self.stamp) * 1.e-9
        if dt < 0:
            raise ValueError("Sensor events must be ordered by acquisition time")
        if not dt:
            return
        if self.evidence:
            self.evidence.predict(dt)
        transition = np.eye(5)
        transition[0, 3] = transition[1, 4] = dt
        # Integrated white acceleration, invariant to splitting a prediction at camera times.
        noise = np.zeros((5, 5))
        for p, v in ((0, 3), (1, 4)):
            noise[p, p] = dt**3 / 3
            noise[p, v] = noise[v, p] = dt**2 / 2
            noise[v, v] = dt
        noise *= 1.5 if self.pedestrian else 3.
        noise[2, 2] = .08 * dt
        self.state = transition @ self.state
        self.cov = transition @ self.cov @ transition.T + noise
        if self.vertical_speed:
            last_elevation = self.elevation_samples[-1][0]
            before = min(1.2, (self.stamp - last_elevation) * 1.e-9)
            after = min(1.2, (stamp - last_elevation) * 1.e-9)
            self.state[2] += self.vertical_speed * (after - before)
            # Integrate rate uncertainty across the gap regardless of camera event frequency.
            self.cov[2, 2] += .64 * (after**2 - before**2)
        self.stamp = stamp

    def update(self, residual, jacobian, noise, *, horizontal_only=False):
        innovation = jacobian @ self.cov @ jacobian.T + noise
        gain = np.linalg.solve(innovation, jacobian @ self.cov).T
        if horizontal_only:
            gain[2:] = 0.
        self.state += gain @ residual
        remaining = np.eye(5) - gain @ jacobian
        self.cov = remaining @ self.cov @ remaining.T + gain @ noise @ gain.T

    def observe_camera(self, projection, footprint, match, image_size=None):
        # Update observable directions only. A pixel measurement cannot determine range.
        uvw = projection @ np.r_[self.state[:3], 1.]
        if uvw[2] <= .1:
            return False
        jac = np.zeros((2, 5))
        jac[:, :3] = (projection[:2, :3] - np.outer(uvw[:2] / uvw[2], projection[2, :3])) / uvw[2]
        residual = center(match["bounds"]) - center(footprint)
        scale = np.maximum(5., (footprint[2:] - footprint[:2]) * .18)
        if self.pedestrian and self.policy.clip_pedestrian_bearings and image_size is not None:
            bounds = np.asarray(match["bounds"])
            # A clipped edge can drag the 2D box center. Keep the bearing only on axes
            # where both the projected and detected extents fit in the image.
            visible = ((np.minimum(footprint[:2], bounds[:2]) > 2.) &
                       (np.maximum(footprint[2:], bounds[2:]) < np.asarray(image_size) - 2.))
            if not visible.all():
                if not visible.any():
                    return False
                residual, jac, scale = residual[visible], jac[visible], scale[visible]
        noise = np.diag((scale * self.policy.camera_scale)**2 / max(.1, match["score"]))
        cutoff = 6.63 if len(residual) == 1 else 9.21  # 99% chi-square gate
        if residual @ np.linalg.solve(jac @ self.cov @ jac.T + noise, residual) > cutoff:
            return False
        self.update(residual, jac, noise)
        if self.evidence:
            self.evidence.camera(match["score"], match["iou"])
        self.last_camera = self.stamp
        if self.policy.vehicle_surface_update and category(self.box) == "car":
            view = SurfaceView.from_match(self.stamp, projection, match, image_size)
            if view is not None:
                self.surface_view = view
        return True

    def observe_lidar(self, box):
        if self.motion is not None:
            self.motion.observe(self.stamp, box)
        sigma = lidar_sigma(box)
        self.update(box["center"] - self.state[:3], np.eye(3, 5), np.diag([sigma**2, sigma**2, .16]))
        if self.policy.lateral_sigma > 0 and (axis := vehicle_axis(box)) is not None:
            # Cars usually move along their length. Use a soft zero lateral velocity observation.
            # The residual is invariant to a 180 degree flip of the estimated heading.
            h = np.array([[0., 0., 0., -axis[1], axis[0]]])
            residual = -(h @ self.state)
            sigma = self.policy.lateral_sigma + .12 * np.linalg.norm(self.state[3:])
            if residual[0] ** 2 <= 9. * ((h @ self.cov @ h.T)[0, 0] + sigma ** 2):
                self.update(residual, h, np.array([[sigma ** 2]]))
        self.box = box
        self.last_lidar = self.stamp
        self.held_until = None
        if self.evidence:
            self.evidence.lidar(box["confidence"])
        self.hits += 1
        self.motion_hits += 1
        self.confirmed = True
        self.anchor = self.state[:3].copy()
        self.observe_elevation(box)

    def reanchor_lidar(self, box):
        # Retain the identity after an unsupported velocity sent the prediction away
        # from the last measured box. Start estimating motion from the new hit.
        self.state[:3] = box["center"]
        self.state[3:] = 0.
        self.cov[:3, 3:] = self.cov[3:, :3] = 0.
        self.cov[3:, 3:] = np.eye(2) * 4.
        self.motion_hits = 0
        self.last_camera = None
        self.observe_lidar(box)
        self.reanchored_at = self.stamp

    def observe_shape_return(self, box, measured_speed):
        last = self.last_lidar
        elapsed = (self.stamp - last) * 1.e-9
        sigma = None
        if measured_speed is not None and measured_speed[0] == last and 0. < elapsed <= 2.8:
            displacement = math.dist(self.box["center"][:2], box["center"][:2])
            center_noise = math.hypot(lidar_sigma(self.box), lidar_sigma(box))
            if displacement <= min(.52, 1.5 * center_noise) and measured_speed[1] <= .70:
                # A small center change is weak evidence for rest. A finite variance
                # lets the next direct observation change the velocity again.
                sigma = .19 + displacement / elapsed
        self.observe_lidar(box)
        if sigma is None:
            return None
        before = self.state[3:].copy()
        self.update(-before, np.eye(2, 5, k=3), np.eye(2) * sigma**2)
        return dict(displacement_m=displacement, prior_speed_mps=measured_speed[1],
                    before_mps=float(np.linalg.norm(before)), after_mps=float(np.linalg.norm(self.state[3:])))

    def awaits_direct_after_weak_return(self):
        return (self.stationary_relink is not None and self.stationary_relink[0] == self.last_lidar and
                "weak_support" in self.stationary_relink[1])

    def use_occlusion_prior(self, prior, coverage):
        before = self.evidence.score
        if prior > before:
            self.evidence.score = prior
            self.occlusion_confidence = self.stamp, dict(coverage_s=coverage, before=before, prior=prior)

    def moving_surface_ready(self, speed):
        return (MAX_SPEED_MPS < speed <= MAX_MOVING_SPEED_MPS and self.motion_hits >= 3 and
                np.max(np.diag(self.cov[3:, 3:])) <= 4.5**2)

    def surface_candidate(self, stamp, *, timed=False):
        speed = np.linalg.norm(self.state[3:])
        return (self.confirmed and self.hits >= 2 and category(self.box) == "car" and direct_vehicle(self.box) and
                350_000_000 <= stamp - self.last_lidar <= 1_600_000_000 and self.surface_view is not None and
                0 <= stamp - self.surface_view.stamp <= MAX_CAMERA_AGE_NS and
                (self.surface_observation is None or self.surface_observation[0] <= self.last_lidar) and
                (speed <= MAX_SPEED_MPS or
                 (timed and self.moving_surface_ready(speed) and self.surface_reference is not None and
                  self.surface_reference.stamp == self.last_lidar)))

    def can_hold_vehicle_id(self, stamp):
        return (self.policy.single_hit_vehicle_hold and self.confirmed and self.hits == 1 and
                850_000_000 <= stamp - self.last_lidar <= 1_600_000_000 and self.box["class_name"] == "car" and
                self.box["confidence"] >= .70 and direct_vehicle(self.box) and np.linalg.norm(self.state[3:]) <= 1.25)

    def can_end_vehicle_hold(self, box):
        return (direct_vehicle(box) and math.dist(box["center"][:2], self.box["center"][:2]) <= 1.25 and
                bev_iou(self.box, box) >= .15)

    def neighboring_vehicle(self, heading, new_heading, box):
        if new_heading is None or not direct_vehicle(box) or abs(heading @ new_heading) < .94:
            return False
        delta = np.subtract(box["center"][:2], self.box["center"][:2])
        width = max(self.box["size"][1], box["size"][1])
        transverse = np.array([-heading[1], heading[0]])
        return abs(delta @ transverse) >= .95 * width and abs(delta @ heading) <= width and bev_iou(self.box, box) <= .025

    def observe_surface(self, observation):
        axis = observation.axis
        timed = observation.point_age_ms is not None
        # A partial surface can improve range, but it cannot anchor a new velocity estimate.
        self.update(np.array([observation.residual]), np.array([[axis[0], axis[1], 0., 0., 0.]]),
                    np.array([[observation.sigma**2]]), horizontal_only=timed)
        view = self.surface_view
        self.surface_observation = (self.stamp, view.hit,
                                    dict(camera=view.hit["camera"], returns=observation.returns,
                                         residual_m=observation.residual, span_m=observation.span,
                                         camera_age_ms=(self.stamp - view.stamp) / 1.e6))
        if timed:
            self.surface_observation[2]["point_age_ms"] = observation.point_age_ms

    def output(self):
        age = (self.stamp - self.last_lidar) * 1.e-9
        box = {**self.box, "id": self.identity, "center": self.state[:3].tolist(),
               "velocity": self.state[3:].tolist(), "coasting": age > 0,
               "confidence": self.evidence.score if self.evidence else self.box["confidence"] * math.exp(-age)}
        if self.reanchored_at == self.stamp:
            box["reanchored"] = True
        if self.vehicle_relink is not None and self.vehicle_relink[0] == self.stamp:
            box["vehicle_relink"] = self.vehicle_relink[1]
        if self.vehicle_shape_relink is not None and self.vehicle_shape_relink[0] == self.stamp:
            box["vehicle_shape_relink"] = self.vehicle_shape_relink[1]
        if self.stationary_relink is not None and self.stationary_relink[0] == self.stamp:
            box["stationary_relink"] = self.stationary_relink[1]
        if self.occlusion_confidence is not None and self.occlusion_confidence[0] == self.stamp:
            box["occlusion_confidence"] = self.occlusion_confidence[1]
        if self.surface_observation is not None and self.surface_observation[0] == self.stamp:
            _, hit, observation = self.surface_observation
            box.update(coasting=False, camera_recovered=False, camera_evidence=[hit], vehicle_surface=observation)
        return box


class FusionTracker:
    def __init__(self, policy=TrackerPolicy()):
        self.policy = policy
        self.live = []
        self.next_id = 1
        self.camera_updates = 0
        self.young_vehicle_reconnections = 0
        self.single_hit_vehicle_links = 0
        self.previous_scan_pose = None
        self.memory = PedestrianMemory() if policy.appearance_recovery else None
        self.vehicle_memory = VehicleMemory() if policy.vehicle_appearance else None
        self.vehicle_shapes = (VehicleShapeMemory(stabilize_velocity=policy.vehicle_shape_velocity)
                               if policy.vehicle_shape_recovery else None)
        self.stationary_memory = (StationaryVehicleMemory(consensus=policy.stationary_vehicle_consensus,
                                                         occluded_return=policy.stationary_vehicle_occluded_return,
                                                         time_history=policy.stationary_vehicle_time_history,
                                                         ownership_guard=policy.stationary_vehicle_ownership_guard,
                                                         partial_support=policy.stationary_vehicle_partial_support,
                                                         weak_return=policy.stationary_vehicle_weak_return,
                                                         occlusion_confidence=policy.stationary_vehicle_occlusion_confidence)
                                  if policy.stationary_vehicle_recovery else None)

    def advance(self, stamp):
        # Keep mature tracks dormant through short occlusions. Dormant tracks neither
        # publish predictions nor consume camera observations without a fresh 3D hit.
        def lifetime(track):
            if not track.confirmed:
                return 800_000_000
            return self.policy.retention_s * 1.e9 if track.hits >= 3 else 1_600_000_000

        self.live = [t for t in self.live if stamp - t.last_lidar <= lifetime(t) or
                     (t.held_until is not None and stamp <= t.held_until)]
        for track in self.live:
            track.predict(stamp)

    def camera(self, camera, world_from_lidar):
        self.advance(camera["timestamp_ns"])
        if not self.live or not camera["detections"]:
            return
        transform = np.asarray(camera["T_camera_source"]) @ np.linalg.inv(world_from_lidar)
        view = {**camera, "T_camera_source": transform}
        projection = np.asarray(camera["K"]) @ transform[:3]
        active = [t for t in self.live if t.stamp - t.last_lidar <= 1_600_000_000 and
                  not t.awaits_direct_after_weak_return()]
        boxes = [track.output() for track in active]
        footprints = [image_box(box, view) for box in boxes]
        # Existing identities are distinct even when their projections overlap.
        matches = (match_view(boxes, view, footprints, [[i] for i in range(len(boxes))])
                   if self.policy.global_assignment else associate(boxes, view, view["detections"], footprints))
        for i, hit in matches.items():
            if active[i].observe_camera(projection, footprints[i], hit, camera["image_size"]):
                self.camera_updates += 1

    def associate_lidar(self, indices, boxes, weak=False, dormant=False, *, visibility=None):
        # Ordinary detections have first claim on an identity, even when a sparse
        # estimate is closer to its predicted position.
        sparse = [b for b in boxes if "sparse_probability" in b]
        if not sparse:
            return self.match_geometry(indices, boxes, weak, dormant, visibility=visibility)
        direct = [b for b in boxes if "sparse_probability" not in b]
        remaining, births = self.match_geometry(indices, direct, weak, dormant, visibility=visibility)
        remaining, extra = self.match_geometry(remaining, sparse, weak, dormant, visibility=visibility)
        return remaining, births + extra

    def match_geometry(self, indices, boxes, weak, dormant, *, visibility=None):
        costs = np.full((len(indices), len(boxes)), 1.e6)
        centers = np.asarray([box["center"] for box in boxes], dtype=float).reshape(-1, 3)
        categories = np.asarray([category(box) for box in boxes], dtype=object)
        axes = ([vehicle_axis(box) for box in boxes] if self.policy.heading_cost or
                self.policy.single_hit_vehicle_hold else None)
        memory = self.stationary_memory if visibility is not None and not weak and not dormant else None
        for row, i in enumerate(indices):
            track = self.live[i]
            heading = vehicle_axis(track.box) if axes is not None else None
            position = track.state[:3]
            if dormant and np.linalg.norm(track.state[3:]) < .5:
                position = track.anchor
            needs_direct = track.awaits_direct_after_weak_return()
            if weak and (track.hits < 2 or needs_direct):
                continue
            elapsed = (track.stamp - track.last_lidar) * 1.e-9
            gate = (1. if track.pedestrian else 2.) if dormant else 1. + (3. if track.pedestrian else 18.) * elapsed
            offsets = centers - position
            # Reject pairs outside the enclosing cube in one pass, then apply the
            # same Euclidean gate and costs to every remaining candidate.
            nearby = np.flatnonzero((categories == category(track.box)) &
                                    (np.max(np.abs(offsets), axis=1) <= np.nextafter(gate, np.inf)))
            if not len(nearby):
                continue
            innovation = track.cov[:3, :3] + np.diag([.25, .25, .36])
            log_det = np.linalg.slogdet(innovation)[1]
            envelope = memory.motion_envelope(track) if memory is not None else None
            blocked = None
            can_hold = (visibility is not None and not weak and heading is not None and
                        track.held_until is None and track.can_hold_vehicle_id(track.stamp))
            hold = False
            returns = None
            for j in nearby:
                box, delta = boxes[j], offsets[j]
                # Prevent a foreground observation from claiming a recently restored stationary ID.
                if needs_direct and (box.get("frustum") or "sparse_probability" in box or
                                     math.dist(box["center"][:2], track.anchor[:2]) > 1.35 or
                                     abs(box["center"][2] - track.anchor[2]) > .35):
                    continue
                if np.linalg.norm(delta) > gate:
                    continue
                if (track.motion is not None and not dormant and
                        not track.motion.accepts(box["center"], track.state[3:], elapsed)):
                    continue
                d2 = delta @ np.linalg.solve(innovation, delta)
                if d2 > (5.99 if weak else 11.35):
                    continue
                size_error = np.log(np.divide(box["size"], track.box["size"]))
                if dormant and np.max(np.abs(size_error)) > .35:
                    continue
                if track.held_until is not None and not track.can_end_vehicle_hold(box):
                    continue
                if envelope is not None:
                    footprint, radius = envelope
                    if math.dist(box["center"][:2], footprint["center"][:2]) > radius:
                        if blocked is None:
                            blocked = footprint_blocked(visibility(), footprint)
                        if blocked:
                            continue
                if can_hold and track.neighboring_vehicle(heading, axes[j], box):
                    if returns is None:
                        returns = visibility().check(track.box)
                    if returns.surface >= 8 and returns.blocked >= 3 and returns.through <= returns.surface // 2:
                        hold = True
                        continue
                costs[row, j] = d2 + 2. * (size_error @ size_error) + log_det
                if heading is not None and axes[j] is not None:
                    costs[row, j] += self.policy.heading_cost * (1. - (heading @ axes[j]) ** 2)
            if hold:
                track.held_until = track.last_lidar + 2_250_000_000
                # This scan supports the old footprint while a nearby detection
                # competes for its ID. Only a measurement at that footprint can close the gap.
                for j in np.flatnonzero(costs[row] < 1.e6):
                    if not track.can_end_vehicle_hold(boxes[j]):
                        costs[row, j] = 1.e6
        matched, used = set(), set()
        for row, j in zip(*linear_sum_assignment(costs)):
            if costs[row, j] < 1.e6:
                index = indices[row]
                track = self.live[index]
                if track.held_until is not None and track.stamp - track.last_lidar > 1_600_000_000:
                    self.single_hit_vehicle_links += 1
                track.observe_lidar(boxes[j])
                matched.add(index)
                used.add(j)
        remaining = [i for i in indices if i not in matched]
        births = [box for j, box in enumerate(boxes) if j not in used]
        if self.policy.young_vehicle_recovery and not weak and not dormant and remaining and births:
            return self.recover_young_vehicles(remaining, births)
        return remaining, births

    def recover_young_vehicles(self, indices, boxes):
        # Observation-centric recovery after ordinary associations. Require an
        # unambiguous direct detection near the last LiDAR box, never camera-only.
        candidates = []
        for i in indices:
            track = self.live[i]
            last = track.box
            axis = vehicle_axis(last)
            elapsed = (track.stamp - track.last_lidar) * 1.e-9
            if (axis is None or track.hits != 2 or not track.confirmed or not .10 <= elapsed <= .85 or
                    np.linalg.norm(track.state[3:]) < 4. or last["confidence"] < .35 or "sparse_probability" in last):
                continue
            for j, box in enumerate(boxes):
                if box["class_name"] != last["class_name"] or box["confidence"] < .50 or "sparse_probability" in box:
                    continue
                new_axis = vehicle_axis(box)
                delta = np.subtract(box["center"], last["center"])
                if (new_axis is None or abs(axis @ new_axis) < .84 or abs(delta[2]) > .45 or
                        np.linalg.norm(delta[:2]) > .95 or np.max(np.abs(np.log(np.divide(box["size"], last["size"])))) > .30):
                    continue
                if any(other.last_lidar == track.stamp and other.box["class_name"] == last["class_name"] and
                       np.linalg.norm(np.subtract(other.box["center"][:2], box["center"][:2])) < .95 for other in self.live):
                    continue
                candidates.append((i, j))
        tracks = Counter(i for i, _ in candidates)
        detections = Counter(j for _, j in candidates)
        used_tracks, used_boxes = set(), set()
        for i, j in candidates:
            if tracks[i] != 1 or detections[j] != 1:
                continue
            self.live[i].reanchor_lidar(boxes[j])
            self.young_vehicle_reconnections += 1
            used_tracks.add(i)
            used_boxes.add(j)
        return [i for i in indices if i not in used_tracks], [box for j, box in enumerate(boxes) if j not in used_boxes]

    def scan(self, stamp, boxes, world_from_lidar, *, allow_weak=True, features=None, vehicle_views=None,
             vehicle_projection=None, points=None, point_offsets=None):
        """Apply the same world-frame update to replay and interactive driving."""
        strong, weak = [], []
        for box in boxes:
            if box["confidence"] >= .35:
                strong.append(transform_box(box, world_from_lidar))
            elif allow_weak and box["confidence"] >= self.policy.weak_score:
                weak.append(transform_box(box, world_from_lidar))
        @cache
        def visibility():
            return SweepVisibility(points, world_from_lidar)

        previous = self.previous_scan_pose

        @cache
        def timed_sweep():
            return TimedSweep.from_poses(stamp, points, point_offsets, world_from_lidar, previous)

        if self.policy.vehicle_surface_motion:
            self.previous_scan_pose = stamp, world_from_lidar.copy()
        needs_visibility = (self.stationary_memory is not None or self.policy.vehicle_surface_update or
                            self.policy.single_hit_vehicle_hold or self.vehicle_shapes is not None)
        tracks = self.lidar(stamp, strong, weak, features=features, vehicle_views=vehicle_views,
                            vehicle_projection=vehicle_projection,
                            visibility=visibility if points is not None and needs_visibility else None,
                            timed_sweep=timed_sweep if self.policy.vehicle_surface_motion and point_offsets is not None
                            else None)
        velocities = {track.box["id"]: track.state[3:].tolist() for track in self.live
                      if track.last_lidar == stamp}
        for box in strong:
            box["velocity"] = velocities[box["id"]]
        return tracks, strong

    def lidar(self, stamp, strong, weak, *, features=None, vehicle_views=None, vehicle_projection=None,
              visibility=None, timed_sweep=None):
        self.advance(stamp)
        active, tentative, dormant = [], [], []
        for i, track in enumerate(self.live):
            if stamp - track.last_lidar > 1_600_000_000 and not track.awaits_direct_after_weak_return():
                dormant.append(i)
            elif track.confirmed:
                active.append(i)
            else:
                tentative.append(i)
        remaining, births = self.associate_lidar(active, strong, visibility=visibility)
        if remaining and weak:
            _, weak = self.associate_lidar(remaining, weak, weak=True)
        if dormant and births:
            _, births = self.associate_lidar(dormant, births, dormant=True)
        if tentative and births:
            _, births = self.associate_lidar(tentative, births)
        if self.memory is not None:
            births = self.memory.reconnect(self.live, stamp, births, features or {})
        if self.vehicle_memory is not None:
            births = self.vehicle_memory.reconnect(self.live, stamp, births, vehicle_views or {},
                                                   project=vehicle_projection if self.policy.vehicle_projected_appearance
                                                   else None)
        if self.stationary_memory is not None:
            births = self.stationary_memory.reconnect(self.live, stamp, births, visibility)
        if self.vehicle_shapes is not None and visibility is not None:
            births = self.vehicle_shapes.reconnect(self.live, stamp, births, visibility,
                                                   gallery=self.vehicle_memory.tracks if self.vehicle_memory else None,
                                                   crops=vehicle_views)
        for box in births:
            self.live.append(CuboidTrack(f"track-{self.next_id}", box, stamp, self.policy))
            self.next_id += 1
        if self.policy.stationary_vehicle_weak_return:
            self.stationary_memory.reconnect_weak(self.live, stamp, weak, visibility)
        if self.memory is not None:
            self.memory.remember(self.live, stamp, features or {})
        if self.vehicle_memory is not None:
            self.vehicle_memory.remember(self.live, stamp, vehicle_views or {})
        if self.stationary_memory is not None:
            self.stationary_memory.remember(self.live, stamp, visibility)
        if self.vehicle_shapes is not None and visibility is not None:
            self.vehicle_shapes.remember(self.live, stamp, visibility)
        if self.policy.vehicle_surface_update and visibility is not None:
            self.observe_vehicle_surfaces(stamp, visibility, timed_sweep)
        return [t.output() for t in self.live if t.confirmed and (t.last_lidar == stamp or
                (t.hits >= 2 and (stamp - t.last_lidar <= self.policy.coast_s * 1.e9 or
                                 (t.last_camera is not None and stamp - t.last_camera < 150_000_000))))]

    def observe_vehicle_surfaces(self, stamp, visibility, timed_sweep):
        measured = [track for track in self.live if track.confirmed and track.last_lidar == stamp]
        if timed_sweep is not None:
            for track in measured:
                if (track.box["confidence"] >= .50 and category(track.box) == "car" and direct_vehicle(track.box) and
                        track.moving_surface_ready(np.linalg.norm(track.state[3:])) and (sweep := timed_sweep()) is not None):
                    track.surface_reference = capture_reference(sweep, track.box, track.state[3:])
        candidates = [(track, track.output()) for track in self.live
                      if track.surface_candidate(stamp, timed=timed_sweep is not None)]
        if not candidates:
            return
        measured = [track.output() for track in measured]
        for track, box in candidates:
            if any(bev_iou(box, other) > .15 for other in measured):
                continue
            if any(other is not track and bev_iou(box, prediction) > .15 for other, prediction in candidates):
                continue
            if np.linalg.norm(track.state[3:]) <= MAX_SPEED_MPS:
                observation = measure_surface(visibility(), box, track.surface_view)
            elif (sweep := timed_sweep()) is not None:
                observation = measure_moving(sweep, box, track.surface_view, track.state[3:], track.cov[3:, 3:],
                                             track.surface_reference)
            else:
                continue
            if observation is not None:
                track.observe_surface(observation)
