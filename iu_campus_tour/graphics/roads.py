"""Flat ground meshes (road strips, filled polygons) and small mesh utilities."""

import numpy as np

from graphics.extrude import dedupe, flat_polygon

MITER_LIMIT = 2.0


def orient_outward(verts, idx):
    """Flip triangle winding if most triangles disagree with the vertex normals."""
    tri = verts[idx.reshape(-1, 3)]
    geo = np.cross(tri[:, 1, :3] - tri[:, 0, :3], tri[:, 2, :3] - tri[:, 0, :3])
    if len(geo) and np.median((geo * tri[:, 0, 3:6]).sum(axis=1)) < 0:
        idx = idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
    return verts, idx


def _drop_closing_point(P):
    return P[:-1] if len(P) > 2 and np.hypot(*(P[0] - P[-1])) < 0.05 else P


def polyline_strip(points, width, y, tile, full_width=False, closed=False):
    """Build a flat strip of `width` along a polyline (mitred corners)."""
    P = dedupe(points, 0.05)
    if closed:
        P = _drop_closing_point(P)
    n = len(P)
    if n < 2:
        return None

    seg = (np.roll(P, -1, axis=0) - P) if closed else (P[1:] - P[:-1])
    length = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-9)
    d = seg / length[:, None]
    nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)

    miter = np.zeros((n, 2))
    for i in range(n):
        if closed:
            n0, n1 = nrm[i - 1], nrm[i]
        else:
            n0, n1 = nrm[max(i - 1, 0)], nrm[min(i, n - 2)]
        denom = 1.0 + float(n0 @ n1)
        m = n1 if denom < 1e-6 else (n0 + n1) / denom   # U-turn: no miter
        ln = float(np.hypot(*m))
        miter[i] = m * (MITER_LIMIT / ln) if ln > MITER_LIMIT else m

    left, right = P + miter * width / 2, P - miter * width / 2
    if closed:  # repeat the first column so the texture wraps around the ring
        left, right = np.vstack([left, left[:1]]), np.vstack([right, right[:1]])
    cum = np.concatenate([[0.0], np.cumsum(length)])
    u_l, u_r = (0.0, 1.0) if full_width else (0.5 + width / 2 / tile, 0.5 - width / 2 / tile)

    verts = []
    for i in range(len(left)):
        v = cum[i] / tile
        verts.append([left[i, 0], y, left[i, 1], 0, 1, 0, u_l, v])
        verts.append([right[i, 0], y, right[i, 1], 0, 1, 0, u_r, v])
    idx = []
    for i in range(len(left) - 1):
        a, b, c, e = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3   # L_i, R_i, L_i+1, R_i+1
        idx += [a, b, c, b, e, c]
    return orient_outward(np.array(verts, np.float32), np.array(idx, np.uint32))


def polygon_flat(ring, y, tile):
    """Upward-facing filled polygon (parking lots, paved areas)."""
    ring = _drop_closing_point(dedupe(ring, 0.05))
    if len(ring) < 3:
        return None
    return flat_polygon(ring, y, tile)


def merge_meshes(parts):
    """Concatenate (verts, idx) pairs into one mesh; None entries are skipped."""
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    verts, idx, offset = [], [], 0
    for v, i in parts:
        verts.append(v)
        idx.append(i + offset)
        offset += len(v)
    return np.vstack(verts).astype(np.float32), np.concatenate(idx).astype(np.uint32)


def quad_flat(corners, y):
    """Flat upward-facing quad from 4 corners ``(x, z, u, v)`` given in order around the quad."""
    verts = np.array([[x, y, z, 0, 1, 0, u, v] for x, z, u, v in corners], np.float32)
    return orient_outward(verts, np.array([0, 1, 2, 0, 2, 3], np.uint32))
