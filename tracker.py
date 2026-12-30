"""Follows many jets at once from radar detections alone.

The recipe is the standard textbook one:
  1. predict  - a Kalman filter moves every track forward in time
  2. match    - each detection goes to at most one track, best total fit wins
  3. update   - matched tracks are corrected by their detection
  4. manage   - leftovers start new tracks, silent tracks are dropped
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import Scenario

NO_MATCH = 1e6


class Tracker:
    def __init__(self, sc: Scenario):
        self.sc = sc
        self.time = None
        self.next_id = 1
        self.x = np.empty((0, 6))  # x, y, z, vx, vy, vz
        self.P = np.empty((0, 6, 6))
        self.id = np.empty(0, int)
        self.hits = np.empty(0, int)
        self.last_hit = np.empty(0)
        self.confirmed = np.empty(0, bool)

    # -- the four steps --------------------------------------------------
    def predict(self, dt: float) -> None:
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        q = self.sc.accel_noise**2
        Q = q * np.block([[dt**4 / 4 * np.eye(3), dt**3 / 2 * np.eye(3)],
                          [dt**3 / 2 * np.eye(3), dt**2 * np.eye(3)]])
        self.x = self.x @ F.T
        self.P = F @ self.P @ F.T + Q

    def match(self, tracks, z, R):
        """Pair tracks with detections. Returns two equal-length index arrays."""
        if len(tracks) == 0 or len(z) == 0:
            return np.empty(0, int), np.empty(0, int)
        gap = z[None] - self.x[tracks, None, :3]
        S = self.P[tracks, None, :3, :3] + R[None]
        d2 = np.einsum("...i,...i", gap, np.linalg.solve(S, gap[..., None])[..., 0])
        cost = np.where(d2 < self.sc.gate, d2 + np.linalg.slogdet(S)[1], NO_MATCH)
        rows, cols = linear_sum_assignment(cost)
        ok = cost[rows, cols] < NO_MATCH
        return tracks[rows[ok]], cols[ok]

    def update(self, tracks, z, R):
        P = self.P[tracks]
        K = P[:, :, :3] @ np.linalg.inv(P[:, :3, :3] + R)
        self.x[tracks] += (K @ (z - self.x[tracks, :3])[..., None])[..., 0]
        P = P - K @ P[:, :3, :]
        self.P[tracks] = (P + P.transpose(0, 2, 1)) / 2
        self.hits[tracks] += 1
        self.last_hit[tracks] = self.time

    def manage(self, z, R):
        self.confirmed |= self.hits >= self.sc.confirm_hits
        limit = np.where(self.confirmed, self.sc.confirmed_timeout, self.sc.tentative_timeout)
        keep = self.time - self.last_hit <= limit
        m = len(z)
        P = np.zeros((m, 6, 6))
        P[:, :3, :3] = R
        P[:, 3:, 3:] = np.diag([350.0, 350.0, 80.0]) ** 2  # speed is unknown at first
        self.x = np.r_[self.x[keep], np.c_[z, np.zeros((m, 3))]]
        self.P = np.r_[self.P[keep], P]
        self.id = np.r_[self.id[keep], np.arange(self.next_id, self.next_id + m)]
        self.hits = np.r_[self.hits[keep], np.ones(m, int)]
        self.last_hit = np.r_[self.last_hit[keep], np.full(m, self.time)]
        self.confirmed = np.r_[self.confirmed[keep], np.zeros(m, bool)]
        self.next_id += m

    # --------------------------------------------------------------------
    def step(self, t: float, z: np.ndarray, R: np.ndarray) -> dict:
        """Take one radar look and return the confirmed tracks."""
        if self.time is not None and t > self.time:
            self.predict(t - self.time)
        self.time = t
        free = np.arange(len(z))
        # Confirmed tracks choose first, so a false start cannot steal a detection.
        for group in (np.flatnonzero(self.confirmed), np.flatnonzero(~self.confirmed)):
            tracks, dets = self.match(group, z[free], R[free])
            self.update(tracks, z[free[dets]], R[free[dets]])
            free = np.delete(free, dets)
        self.manage(z[free], R[free])
        c = self.confirmed
        return {"t": t, "id": self.id[c].copy(), "x": self.x[c].copy(),
                "sigma": np.sqrt(np.trace(self.P[c, :3, :3], axis1=1, axis2=2)),
                "coasting": self.last_hit[c] < t}


def run_tracker(looks: list[dict], sc: Scenario) -> list[dict]:
    """Feed every look to a new Tracker, in time order."""
    tracker = Tracker(sc)
    return [tracker.step(look["t"], look["xyz"], look["cov"]) for look in looks]
