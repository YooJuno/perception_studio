"""Scene-local camera tracks with a CV Kalman or coordinated-turn extended Kalman filter."""
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


if __package__:
    from .surround_appearance import association_cost
else:
    from surround_appearance import association_cost


PEDESTRIAN_MOTION_MARGIN = .20
PEDESTRIAN_APPEARANCE_WEIGHT = 3.


def break_pedestrian_ties(costs, tracks, measurements):
    if not costs.size:
        return
    close_in_row = costs - costs.min(axis=1)[:, None] <= PEDESTRIAN_MOTION_MARGIN
    close_in_column = costs - costs.min(axis=0)[None, :] <= PEDESTRIAN_MOTION_MARGIN
    competing = ((close_in_row & (close_in_row.sum(axis=1)[:, None] > 1)) |
                 (close_in_column & (close_in_column.sum(axis=0)[None, :] > 1)))
    for i, j in zip(*np.nonzero((costs < 1.e6) & competing)):
        track = tracks[i]
        if track.kind == "person" and track.appearance:
            costs[i, j] += association_cost(track.appearance, measurements[j].get("appearance"),
                                            weight=PEDESTRIAN_APPEARANCE_WEIGHT)


def motion(state, dt):
    """Exact planar propagation and its Jacobian in Cartesian velocity coordinates."""
    x = state.copy()
    jac = np.eye(len(x))
    vx, vy = x[2:4]
    if len(x) == 4:
        jac[0, 2] = jac[1, 3] = dt
        return jac @ state, jac
    angle = x[4] * dt
    s, c = math.sin(angle), math.cos(angle)
    if abs(angle) < 1.e-4:
        a, b = 1. - angle**2 / 6., angle / 2. - angle**3 / 24.
        da, db = -angle / 3., .5 - angle**2 / 8.
    else:
        a, b = s / angle, (1. - c) / angle
        da, db = (c - a) / angle, (s - b) / angle
    jac[:2, 2:4] = np.array([[a, -b], [b, a]]) * dt
    jac[2:4, 2:4] = [[c, -s], [s, c]]
    x[:2] += jac[:2, 2:4] @ state[2:4]
    x[2:4] = jac[2:4, 2:4] @ state[2:4]
    jac[:2, 4] = [(da*vx - db*vy)*dt**2, (db*vx + da*vy)*dt**2]
    jac[2:4, 4] = [-x[3]*dt, x[2]*dt]
    return x, jac


class Track:
    def __init__(self, ident, obj, now, turning, stop_mode=False):
        self.id, self.kind = ident, obj["kind"]
        self.last = self.seen = now
        self.views = obj["views"]
        self.observation_id = obj.get("observation_id")
        self.appearance = obj.get("appearance")
        self.visual = obj.get("visual", {})
        self.trail = [obj["xy"].tolist()]
        self.hits = 1
        self.tentative_birth = obj.get("tentative_birth", False)
        self.birth_axis = obj.get("vehicle_axis")
        self.stop_mode = stop_mode and self.kind == "car"
        self.slow = False
        self.recent = [(now,obj["xy"])] if self.stop_mode else []
        self.acceleration = 2. if self.kind == "person" else 3.
        n = 5 if turning else 4
        self.kf = k = cv2.KalmanFilter(n, 2, 0, cv2.CV_64F)
        k.measurementMatrix = np.eye(2, n)
        k.statePost = np.r_[obj["xy"], np.zeros(n-2)].reshape(n, 1)
        vel = 2. if self.kind == "person" else 8.
        prior = np.diag([obj["sigma"]**2]*2 + [vel**2]*2 + ([.25] if turning else []))
        if "velocity_prior" in obj:
            prior[2:4, 2:4] = obj["velocity_prior"]
        k.errorCovPost = prior

    def within_gate(self, obj, delta, elapsed):
        distance = np.linalg.norm(delta)
        if distance <= 1. + (3. if self.kind == "person" else 14.) * elapsed:
            return True
        # A new vehicle has zero mean velocity. At 10 Hz its second observation
        # can be beyond the usual residual gate before velocity is observable.
        # Only extend along two consistent LiDAR axes, in either yaw direction.
        axis = obj.get("vehicle_axis")
        if (self.hits != 1 or elapsed > .2 or self.birth_axis is None or axis is None
                or self.tentative_birth or obj.get("tentative_birth")
                or distance > 1. + 24. * elapsed):
            return False
        return (abs(self.birth_axis @ axis) >= .95 and
                abs(self.birth_axis @ delta) >= .95 * distance and
                abs(axis @ delta) >= .95 * distance)

    def predict(self, now):
        k = self.kf
        dt = now - self.last
        x, f = motion(k.statePost[:, 0], dt)
        n = len(x)
        noise = np.zeros((n, 2))
        noise[:2] = np.eye(2) * (.5 * dt**2)
        noise[2:4] = np.eye(2) * dt
        q = (noise @ noise.T) * (.45 if self.slow else self.acceleration)**2
        if n == 5:
            q[4, 4] = .09 * dt
        k.transitionMatrix, k.processNoiseCov = f, q
        k.predict()
        # For an EKF the Jacobian propagates uncertainty, f(x) propagates the mean.
        k.statePre = x.reshape(n, 1)
        k.statePost = k.statePre.copy()
        self.views = []
        self.last = now

    def update(self, obj):
        k = self.kf
        if self.stop_mode:
            was_slow = self.slow
            self.recent = [(t,xy) for t,xy in self.recent if self.last-t <= 2.]
            self.recent.append((self.last,obj["xy"]))
            dt = self.last-self.recent[0][0]
            if len(self.recent) >= 3 and dt > .8:
                centers = np.array([xy for _,xy in self.recent])
                center = np.median(centers,axis=0)
                radius = np.linalg.norm(centers-center,axis=1).max()
                self.slow = radius < (.95 if self.slow else .65)
            else:
                self.slow = False
            if was_slow and not self.slow:
                # Restore a mobile velocity prior from the last two measurements.
                # A stationary covariance would reject the next observation at departure.
                previous_time, previous_center = self.recent[-2]
                elapsed = self.last - previous_time
                velocity = (obj["xy"] - previous_center) / elapsed
                prior = k.statePre.copy()
                prior[2:4,0] = velocity
                k.statePre = prior
                k.errorCovPre = np.diag([1.,1.,4.,4.])
            elif not self.slow:
                # Retain acceleration uncertainty when an object starts moving again.
                cov = k.errorCovPre.copy()
                cov[2:4,2:4] += np.eye(2)*.35
                k.errorCovPre = cov
        k.measurementNoiseCov = np.eye(2) * obj["sigma"]**2
        k.correct(obj["xy"].reshape(2, 1))
        if self.slow:
            # Soft zero-velocity observation, never a forced stop or a dataset motion label.
            cov = k.errorCovPost
            proj = np.eye(4)[2:]
            gain = np.linalg.solve(proj @ cov @ proj.T + np.eye(2)*.25**2, proj @ cov).T
            k.statePost = k.statePost - gain @ (proj @ k.statePost)
            k.errorCovPost = cov - gain @ proj @ cov
        self.seen = self.last
        self.views = obj["views"]
        self.observation_id = obj.get("observation_id")
        self.appearance = obj.get("appearance")
        self.visual = obj.get("visual", {})
        self.hits += 1
        self.trail = (self.trail + [k.statePost[:2, 0].tolist()])[-10:]

    def result(self, *, include_covariance=False):
        state = self.kf.statePost[:, 0]
        result = dict(id=self.id, kind=self.kind, xy=state[:2].tolist(), velocity=state[2:4].tolist(),
                      hits=self.hits, views=self.views, trail=self.trail, coasting=self.seen != self.last)
        if self.observation_id is not None and not result["coasting"]:
            result["observation_id"] = self.observation_id
        if include_covariance:
            cov = self.kf.errorCovPost
            result["position_covariance"] = [float(cov[0, 0]), float((cov[0, 1] + cov[1, 0]) / 2), float(cov[1, 1])]
        return result


class Tracker:
    def __init__(self, turning, stop_mode=False, *, pedestrian_tiebreak=False):
        if stop_mode and turning:
            raise ValueError("Stop mode requires the linear filter")
        self.stop_mode = stop_mode
        self.turning = turning
        self.pedestrian_tiebreak = pedestrian_tiebreak
        self.live = []
        self.next_id = 1
        self.last = None

    def step(self, now, measurements, *, include_covariance=False, association=None):
        if not math.isfinite(now) or (self.last is not None and now <= self.last):
            raise ValueError("Expected increasing camera group times")
        self.last = now
        self.live = [t for t in self.live if now - t.seen <= 1.2]
        costs = np.full((len(self.live), len(measurements)), 1.e6)
        for i, t in enumerate(self.live):
            t.predict(now)
            for j, obj in enumerate(measurements):
                if t.kind != obj["kind"] or obj.get("update_only", t.id) != t.id:
                    continue
                delta = obj["xy"] - t.kf.statePre[:2, 0]
                if not t.within_gate(obj, delta, now - t.seen):
                    continue
                cov = t.kf.errorCovPre[:2, :2] + np.eye(2)*obj["sigma"]**2
                d2 = delta @ np.linalg.solve(cov, delta)
                if d2 <= 9.21:
                    costs[i, j] = d2 + np.linalg.slogdet(cov)[1]
                    if t.appearance and not self.pedestrian_tiebreak:
                        costs[i, j] += association_cost(t.appearance, obj.get("appearance"))
        if self.pedestrian_tiebreak:
            break_pedestrian_ties(costs, self.live, measurements)
        if association is not None:
            association.adjust(costs, self.live, measurements)
        # Match direct detections first. A track-conditioned weak measurement
        # can only update its own still-unmatched track and can never start an ID.
        direct = [j for j, obj in enumerate(measurements) if "update_only" not in obj]
        used = set()
        matched = set()
        for i, column in zip(*linear_sum_assignment(costs[:, direct])):
            j = direct[column]
            if costs[i, j] < 1.e6:
                self.live[i].update(measurements[j])
                used.add(j)
                matched.add(i)
        for j, obj in enumerate(measurements):
            if "update_only" in obj:
                for i in np.flatnonzero(costs[:, j] < 1.e6):
                    if i not in matched:
                        self.live[i].update(obj)
                        matched.add(i)
            elif j not in used:
                self.live.append(Track(self.next_id, obj, now, self.turning, self.stop_mode))
                self.next_id += 1
        return [t.result(include_covariance=include_covariance) for t in self.live
                if t.hits >= 2 or (t.seen == now and not t.tentative_birth)]
