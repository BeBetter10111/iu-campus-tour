"""Vectorised 2D helpers on edge arrays of shape (N, 4) = [x0, z0, x1, z1]."""

import numpy as np


def rings_to_edges(rings):
    """Stack the closed edges of every ring into one (N, 4) array."""
    edges = [np.hstack([r, np.roll(r, -1, axis=0)])
             for r in (np.asarray(ring, dtype=np.float64) for ring in rings) if len(r) >= 2]
    return np.vstack(edges) if edges else np.zeros((0, 4))


def point_in_edges(px, pz, edges):
    """Even-odd point-in-polygon test."""
    if len(edges) == 0:
        return False
    x0, z0, x1, z1 = edges.T
    crosses = (z0 > pz) != (z1 > pz)
    dz = np.where(z1 != z0, z1 - z0, 1.0)
    x_at = x0 + (pz - z0) * (x1 - x0) / dz
    return bool(np.count_nonzero(crosses & (px < x_at)) % 2)


def nearest_on_edges(px, pz, edges):
    """Return (distance, x, z) of the closest point on any edge."""
    if len(edges) == 0:
        return np.inf, px, pz
    x0, z0, x1, z1 = edges.T
    abx, abz = x1 - x0, z1 - z0
    denom = np.maximum(abx * abx + abz * abz, 1e-12)
    t = np.clip(((px - x0) * abx + (pz - z0) * abz) / denom, 0.0, 1.0)
    cx, cz = x0 + t * abx, z0 + t * abz
    d2 = (px - cx) ** 2 + (pz - cz) ** 2
    k = int(np.argmin(d2))
    return float(np.sqrt(d2[k])), float(cx[k]), float(cz[k])


def dist_to_edges(px, pz, edges):
    return nearest_on_edges(px, pz, edges)[0]


def circle_hits_rings(px, pz, radius, edges):
    """True if a circle overlaps the polygon (inside it or closer than radius to an edge)."""
    return point_in_edges(px, pz, edges) or dist_to_edges(px, pz, edges) < radius


def points_in_edges(pts, edges):
    """Vectorized point-in-polygon test: ``pts`` (n, 2) against one ring's edges."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(edges) == 0 or len(pts) == 0:
        return np.zeros(len(pts), bool)
    x0, z0, x1, z1 = edges.T
    px, pz = pts[:, 0:1], pts[:, 1:2]
    crosses = (z0[None, :] > pz) != (z1[None, :] > pz)
    dz = np.where(z1 != z0, z1 - z0, 1.0)
    x_at = x0[None, :] + (pz - z0[None, :]) * (x1 - x0)[None, :] / dz[None, :]
    return (np.count_nonzero(crosses & (px < x_at), axis=1) % 2).astype(bool)


def dist_points_edges(pts, edges):
    """Vectorized distance from points (n, 2) to the nearest edge (n,)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(edges) == 0 or len(pts) == 0:
        return np.full(len(pts), np.inf)
    x0, z0, x1, z1 = edges.T
    abx, abz = x1 - x0, z1 - z0
    denom = np.maximum(abx * abx + abz * abz, 1e-12)
    px, pz = pts[:, 0:1], pts[:, 1:2]
    t = np.clip(((px - x0) * abx + (pz - z0) * abz) / denom, 0.0, 1.0)
    cx, cz = x0 + t * abx, z0 + t * abz
    return np.sqrt(((px - cx) ** 2 + (pz - cz) ** 2).min(axis=1))


def densify(points, step):
    """Polyline with extra points so no segment is longer than ``step``."""
    pts = np.asarray(points, dtype=np.float64)
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(int(np.ceil(np.hypot(*(b - a)) / step)), 1)
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)
