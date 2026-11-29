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
