import numpy as np


def rings_to_edges(rings):
    edges = []
    for ring in rings:
        points = np.asarray(ring, dtype=np.float64)
        if len(points) >= 2:
            edges.append(np.hstack([points, np.roll(points, -1, axis=0)]))
    return np.vstack(edges) if edges else np.zeros((0, 4))


def point_in_edges(px, pz, edges):
    if len(edges) == 0:
        return False
    x0, z0, x1, z1 = edges.T
    crosses = (z0 > pz) != (z1 > pz)
    dz = np.where(z1 != z0, z1 - z0, 1.0)
    x_at = x0 + (pz - z0) * (x1 - x0) / dz
    return bool(np.count_nonzero(crosses & (px < x_at)) % 2)


def nearest_on_edges(px, pz, edges):
    if len(edges) == 0:
        return np.inf, px, pz
    x0, z0, x1, z1 = edges.T
    abx, abz = x1 - x0, z1 - z0
    length_sq = np.maximum(abx * abx + abz * abz, 1e-12)
    t = np.clip(((px - x0) * abx + (pz - z0) * abz) / length_sq, 0.0, 1.0)
    cx, cz = x0 + t * abx, z0 + t * abz
    dist_sq = (px - cx) ** 2 + (pz - cz) ** 2
    k = int(np.argmin(dist_sq))
    return float(np.sqrt(dist_sq[k])), float(cx[k]), float(cz[k])


def dist_to_edges(px, pz, edges):
    return nearest_on_edges(px, pz, edges)[0]


def circle_hits_rings(px, pz, radius, edges):
    return point_in_edges(px, pz, edges) or dist_to_edges(px, pz, edges) < radius


def rect_edges(x0, z0, x1, z1):
    return rings_to_edges([[(x0, z0), (x1, z0), (x1, z1), (x0, z1)]])


# Smallest move (nx, nz, depth) that takes the circle out of the shape, or None if they don't touch.
def circle_push(px, pz, radius, edges):
    dist, cx, cz = nearest_on_edges(px, pz, edges)
    inside = point_in_edges(px, pz, edges)
    if not inside and dist >= radius:
        return None
    if dist < 1e-9:
        return None
    nx, nz = (px - cx) / dist, (pz - cz) / dist
    if inside:
        return -nx, -nz, dist + radius
    return nx, nz, radius - dist


def points_in_edges(pts, edges):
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
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(edges) == 0 or len(pts) == 0:
        return np.full(len(pts), np.inf)
    x0, z0, x1, z1 = edges.T
    abx, abz = x1 - x0, z1 - z0
    length_sq = np.maximum(abx * abx + abz * abz, 1e-12)
    px, pz = pts[:, 0:1], pts[:, 1:2]
    t = np.clip(((px - x0) * abx + (pz - z0) * abz) / length_sq, 0.0, 1.0)
    cx, cz = x0 + t * abx, z0 + t * abz
    return np.sqrt(((px - cx) ** 2 + (pz - cz) ** 2).min(axis=1))


def densify(points, step):
    pts = np.asarray(points, dtype=np.float64)
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(int(np.ceil(np.hypot(*(b - a)) / step)), 1)
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)
