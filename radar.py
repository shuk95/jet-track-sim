"""Turns the true motion into noisy dummy radar detections.

Each radar looks at the whole area every few seconds. A look can miss a jet,
puts random error on range and angles, and adds some false alarms.
The earth is treated as flat and nothing blocks the view.
"""
from __future__ import annotations

import numpy as np

from .config import Radar, Scenario


def to_polar(xyz, radar: Radar):
    dx, dy, dz = xyz[:, 0] - radar.x, xyz[:, 1] - radar.y, xyz[:, 2]
    rng = np.sqrt(dx**2 + dy**2 + dz**2)
    return rng, np.arctan2(dx, dy), np.arcsin(dz / np.maximum(rng, 1.0))


def to_xyz(rng, az, el, radar: Radar):
    flat = rng * np.cos(el)
    return np.stack([radar.x + flat * np.sin(az), radar.y + flat * np.cos(az), rng * np.sin(el)], axis=1)


def covariance(rng, az, el, radar: Radar):
    """Uncertainty of each detection as a 3x3 matrix in x, y, z."""
    se, ce, sa, ca = np.sin(el), np.cos(el), np.sin(az), np.cos(az)
    J = np.empty((len(rng), 3, 3))  # d(x, y, z) / d(range, azimuth, elevation)
    J[:, 0] = np.stack([ce * sa, rng * ce * ca, -rng * se * sa], axis=1)
    J[:, 1] = np.stack([ce * ca, -rng * ce * sa, -rng * se * ca], axis=1)
    J[:, 2] = np.stack([se, np.zeros_like(rng), rng * ce], axis=1)
    var = np.array([radar.sigma_range, np.radians(radar.sigma_azimuth), np.radians(radar.sigma_elevation)]) ** 2
    return (J * var) @ J.transpose(0, 2, 1)


def observe(truth: dict, sc: Scenario) -> list[dict]:
    """Return a time-ordered list of looks.

    A look is a dict: t, radar, range, azimuth, elevation (radians), xyz,
    cov, and `source` (index of the jet, or -1 for a false alarm). `source`
    is only for scoring. The tracker never reads it.
    """
    rng = np.random.default_rng(sc.seed + 1)
    looks = []
    for i, t in enumerate(truth["t"]):
        for radar in sc.radars:
            if t < radar.offset or (t - radar.offset) % radar.period > 1e-9:
                continue
            xyz = truth["pos"][i]
            present = np.flatnonzero(np.isfinite(xyz[:, 0]))
            r, az, el = to_polar(xyz[present], radar)
            seen = (r < radar.max_range) & (rng.random(len(present)) < sc.p_detect)
            source, r, az, el = present[seen], r[seen], az[seen], el[seen]
            m = len(source)  # add random error
            r = r + rng.normal(0, radar.sigma_range, m)
            az = az + rng.normal(0, np.radians(radar.sigma_azimuth), m)
            el = el + rng.normal(0, np.radians(radar.sigma_elevation), m)

            k = rng.poisson(sc.false_alarms)
            ghosts = np.column_stack([rng.uniform(-sc.half_size, sc.half_size, (k, 2)), rng.uniform(500, 14e3, k)])
            gr, ga, ge = to_polar(ghosts, radar)
            keep = gr < radar.max_range
            r, az, el = np.r_[r, gr[keep]], np.r_[az, ga[keep]], np.r_[el, ge[keep]]
            source = np.r_[source, np.full(keep.sum(), -1)]

            order = rng.permutation(len(r))  # so the order gives nothing away
            r, az, el, source = r[order], az[order], el[order], source[order]
            looks.append({"t": float(t), "radar": radar.name, "range": r, "azimuth": az, "elevation": el,
                          "xyz": to_xyz(r, az, el, radar), "cov": covariance(r, az, el, radar),
                          "source": source.astype(int)})
    return looks
