"""Causal 3D cuboid tracking with timestamped camera bearings and LiDAR positions."""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .camera_confirmation import associate
    from .camera_cuboid_projection import image_box
    from .fusion_scores import category
    from .perception_data import _rotation_quaternion, rotation_xyzw
else:
    from camera_confirmation import associate
    from camera_cuboid_projection import image_box
    from fusion_scores import category
    from perception_data import _rotation_quaternion, rotation_xyzw


def transform_box(box, transform):
    rotation = transform[:3, :3]
    center = rotation @ box["center"] + transform[:3, 3]
    return {**box, "center": center.tolist(), "class_name": category(box),
            "orientation_xyzw": _rotation_quaternion(rotation @ rotation_xyzw(box["orientation_xyzw"]))}


def center(rect):
    return (np.asarray(rect[:2]) + rect[2:]) * .5


class CuboidTrack:
    """World-frame [x, y, z, vx, vy]. Size and orientation come from measured cuboids."""
    def __init__(self, identity, box, stamp):
        self.identity = identity
        self.box = box
        self.state = np.r_[box["center"], 0., 0.]
        self.pedestrian = category(box) == "pedestrian"
        speed = 2. if self.pedestrian else 8.
        self.cov = np.diag([.25, .25, .16, speed**2, speed**2])
        self.stamp = self.last_lidar = stamp
        self.hits = 1
        self.confirmed = box["confidence"] >= .7
        self.anchor = self.state[:3].copy()
        self.last_camera = None

    def predict(self, stamp):
        dt = (stamp - self.stamp) * 1.e-9
        if dt < 0:
            raise ValueError("Sensor events must be ordered by acquisition time")
        if not dt:
            return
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
        self.stamp = stamp

    def update(self, residual, jacobian, noise):
        innovation = jacobian @ self.cov @ jacobian.T + noise
        gain = np.linalg.solve(innovation, jacobian @ self.cov).T
        self.state += gain @ residual
        remaining = np.eye(5) - gain @ jacobian
        self.cov = remaining @ self.cov @ remaining.T + gain @ noise @ gain.T

    def observe_camera(self, projection, footprint, match):
        # Update observable directions only. A pixel measurement cannot determine range.
        uvw = projection @ np.r_[self.state[:3], 1.]
        if uvw[2] <= .1:
            return False
        jac = np.zeros((2, 5))
        jac[:, :3] = (projection[:2, :3] - np.outer(uvw[:2] / uvw[2], projection[2, :3])) / uvw[2]
        residual = center(match["bounds"]) - center(footprint)
        scale = np.maximum(5., (footprint[2:] - footprint[:2]) * .18)
        noise = np.diag(scale**2 / max(.1, match["score"]))
        if residual @ np.linalg.solve(jac @ self.cov @ jac.T + noise, residual) > 9.21:
            return False
        self.update(residual, jac, noise)
        self.last_camera = self.stamp
        return True

    def observe_lidar(self, box):
        sigma = .16 + .35 * (1. - box["confidence"])
        self.update(box["center"] - self.state[:3], np.eye(3, 5), np.diag([sigma**2, sigma**2, .16]))
        self.box = box
        self.last_lidar = self.stamp
        self.hits += 1
        self.confirmed = True
        self.anchor = self.state[:3].copy()

    def output(self):
        age = (self.stamp - self.last_lidar) * 1.e-9
        return {**self.box, "id": self.identity, "center": self.state[:3].tolist(),
                "velocity": self.state[3:].tolist(), "coasting": age > 0,
                "confidence": self.box["confidence"] * math.exp(-age)}


class FusionTracker:
    def __init__(self):
        self.live = []
        self.next_id = 1
        self.camera_updates = 0

    def advance(self, stamp):
        # Keep mature tracks dormant through short occlusions. Dormant tracks neither
        # publish predictions nor consume camera observations without a fresh 3D hit.
        def lifetime(track):
            if not track.confirmed:
                return 800_000_000
            return 3_500_000_000 if track.hits >= 3 else 1_600_000_000

        self.live = [t for t in self.live if stamp - t.last_lidar <= lifetime(t)]
        for track in self.live:
            track.predict(stamp)

    def camera(self, camera, world_from_lidar):
        self.advance(camera["timestamp_ns"])
        if not self.live or not camera["detections"]:
            return
        transform = np.asarray(camera["T_camera_source"]) @ np.linalg.inv(world_from_lidar)
        view = {**camera, "T_camera_source": transform}
        projection = np.asarray(camera["K"]) @ transform[:3]
        active = [t for t in self.live if t.stamp - t.last_lidar <= 1_600_000_000]
        boxes = [track.output() for track in active]
        footprints = [image_box(box, view) for box in boxes]
        for i, hit in associate(boxes, view, view["detections"], footprints).items():
            if active[i].observe_camera(projection, footprints[i], hit):
                self.camera_updates += 1

    def associate_lidar(self, indices, boxes, weak=False, dormant=False):
        costs = np.full((len(indices), len(boxes)), 1.e6)
        for row, i in enumerate(indices):
            track = self.live[i]
            position = track.state[:3]
            if dormant and np.linalg.norm(track.state[3:]) < .5:
                position = track.anchor
            if weak and track.hits < 2:
                continue
            for j, box in enumerate(boxes):
                if category(box) != category(track.box):
                    continue
                delta = box["center"] - position
                elapsed = (track.stamp - track.last_lidar) * 1.e-9
                gate = (1. if track.pedestrian else 2.) if dormant else 1. + (3. if track.pedestrian else 18.) * elapsed
                if np.linalg.norm(delta) > gate:
                    continue
                innovation = track.cov[:3, :3] + np.diag([.25, .25, .36])
                d2 = delta @ np.linalg.solve(innovation, delta)
                if d2 > (5.99 if weak else 11.35):
                    continue
                size_error = np.log(np.divide(box["size"], track.box["size"]))
                if dormant and np.max(np.abs(size_error)) > .35:
                    continue
                costs[row, j] = d2 + 2. * (size_error @ size_error) + np.linalg.slogdet(innovation)[1]
        matched, used = set(), set()
        for row, j in zip(*linear_sum_assignment(costs)):
            if costs[row, j] < 1.e6:
                index = indices[row]
                self.live[index].observe_lidar(boxes[j])
                matched.add(index)
                used.add(j)
        return [i for i in indices if i not in matched], [box for j, box in enumerate(boxes) if j not in used]

    def lidar(self, stamp, strong, weak):
        self.advance(stamp)
        active, tentative, dormant = [], [], []
        for i, track in enumerate(self.live):
            if stamp - track.last_lidar > 1_600_000_000:
                dormant.append(i)
            elif track.confirmed:
                active.append(i)
            else:
                tentative.append(i)
        remaining, births = self.associate_lidar(active, strong)
        if remaining and weak:
            self.associate_lidar(remaining, weak, weak=True)
        if dormant and births:
            _, births = self.associate_lidar(dormant, births, dormant=True)
        if tentative and births:
            _, births = self.associate_lidar(tentative, births)
        for box in births:
            self.live.append(CuboidTrack(f"track-{self.next_id}", box, stamp))
            self.next_id += 1
        return [t.output() for t in self.live if t.confirmed and (t.last_lidar == stamp or
                (t.hits >= 2 and (stamp - t.last_lidar <= 800_000_000 or
                                 (t.last_camera is not None and stamp - t.last_camera < 150_000_000))))]
