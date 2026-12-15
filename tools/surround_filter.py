"""Scene-local camera tracks with a CV Kalman or coordinated-turn extended Kalman filter."""
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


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
    def __init__(self, ident, obj, now, turning):
        self.id, self.kind = ident, obj["kind"]
        self.last = self.seen = now
        self.views = obj["views"]
        self.trail = [obj["xy"].tolist()]
        self.hits = 1
        self.acceleration = 2. if self.kind == "person" else 3.
        n = 5 if turning else 4
        self.kf = k = cv2.KalmanFilter(n, 2, 0, cv2.CV_64F)
        k.measurementMatrix = np.eye(2, n)
        k.statePost = np.r_[obj["xy"], np.zeros(n-2)].reshape(n, 1)
        vel = 2. if self.kind == "person" else 8.
        k.errorCovPost = np.diag([obj["sigma"]**2]*2 + [vel**2]*2 + ([.25] if turning else []))

    def predict(self, now):
        k = self.kf
        dt = now - self.last
        x, f = motion(k.statePost[:, 0], dt)
        n = len(x)
        noise = np.zeros((n, 2))
        noise[:2] = np.eye(2) * (.5 * dt**2)
        noise[2:4] = np.eye(2) * dt
        q = (noise @ noise.T) * self.acceleration**2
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
        k.measurementNoiseCov = np.eye(2) * obj["sigma"]**2
        k.correct(obj["xy"].reshape(2, 1))
        self.seen = self.last
        self.views = obj["views"]
        self.hits += 1
        self.trail = (self.trail + [k.statePost[:2, 0].tolist()])[-10:]

    def result(self):
        state = self.kf.statePost[:, 0]
        return dict(id=self.id, kind=self.kind, xy=state[:2].tolist(), velocity=state[2:4].tolist(),
                    hits=self.hits, views=self.views, trail=self.trail, coasting=not self.views)


class Tracker:
    def __init__(self, turning):
        self.turning = turning
        self.live = []
        self.next_id = 1
        self.last = None

    def step(self, now, measurements):
        if not math.isfinite(now) or (self.last is not None and now <= self.last):
            raise ValueError("Expected increasing camera group times")
        self.last = now
        self.live = [t for t in self.live if now - t.seen <= 1.2]
        costs = np.full((len(self.live), len(measurements)), 1.e6)
        for i, t in enumerate(self.live):
            t.predict(now)
            for j, obj in enumerate(measurements):
                if t.kind != obj["kind"]:
                    continue
                delta = obj["xy"] - t.kf.statePre[:2, 0]
                max_speed = 3. if t.kind == "person" else 14.
                if np.linalg.norm(delta) > 1. + max_speed * (now - t.seen):
                    continue
                cov = t.kf.errorCovPre[:2, :2] + np.eye(2)*obj["sigma"]**2
                d2 = delta @ np.linalg.solve(cov, delta)
                if d2 <= 9.21:
                    costs[i, j] = d2 + np.linalg.slogdet(cov)[1]
        used = set()
        for i, j in zip(*linear_sum_assignment(costs)):
            if costs[i, j] < 1.e6:
                self.live[i].update(measurements[j])
                used.add(j)
        for j, obj in enumerate(measurements):
            if j not in used:
                self.live.append(Track(self.next_id, obj, now, self.turning))
                self.next_id += 1
        return [t.result() for t in self.live if t.views or t.hits >= 2]
