import numpy as np

from graphics.extrude import dedupe, flat_polygon

MITER_LIMIT = 2.0
DEDUPE_TOLERANCE = 0.05
UP_NORMAL = (0, 1, 0)


def orient_outward(verts, idx):
    tri = verts[idx.reshape(-1, 3)]
    geometric_normals = np.cross(tri[:, 1, :3] - tri[:, 0, :3], tri[:, 2, :3] - tri[:, 0, :3])
    if len(geometric_normals) and np.median((geometric_normals * tri[:, 0, 3:6]).sum(axis=1)) < 0:
        idx = idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
    return verts, idx


def _drop_closing_point(P):
    return P[:-1] if len(P) > 2 and np.hypot(*(P[0] - P[-1])) < 0.05 else P


def polyline_strip(points, width, y, tile, full_width=False, closed=False):
    P = dedupe(points, DEDUPE_TOLERANCE)
    if closed:
        P = _drop_closing_point(P)
    n = len(P)
    if n < 2:
        return None

    seg = (np.roll(P, -1, axis=0) - P) if closed else (P[1:] - P[:-1])
    length = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-9)
    direction = seg / length[:, None]
    normals = np.stack([-direction[:, 1], direction[:, 0]], axis=1)

    miter = np.zeros((n, 2))
    for i in range(n):
        if closed:
            n0, n1 = normals[i - 1], normals[i]
        else:
            n0, n1 = normals[max(i - 1, 0)], normals[min(i, n - 2)]
        denom = 1.0 + float(n0 @ n1)
        m = n1 if denom < 1e-6 else (n0 + n1) / denom
        m_len = float(np.hypot(*m))
        miter[i] = m * (MITER_LIMIT / m_len) if m_len > MITER_LIMIT else m

    left, right = P + miter * width / 2, P - miter * width / 2
    if closed:
        left, right = np.vstack([left, left[:1]]), np.vstack([right, right[:1]])
    cum = np.concatenate([[0.0], np.cumsum(length)])
    if full_width:
        u_left, u_right = 0.0, 1.0
    else:
        u_left, u_right = 0.5 + width / 2 / tile, 0.5 - width / 2 / tile

    verts = []
    for i in range(len(left)):
        v = cum[i] / tile
        verts.append([left[i, 0], y, left[i, 1], *UP_NORMAL, u_left, v])
        verts.append([right[i, 0], y, right[i, 1], *UP_NORMAL, u_right, v])
    idx = []
    for i in range(len(left) - 1):
        a, b, c, e = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        idx += [a, b, c, b, e, c]
    return orient_outward(np.array(verts, np.float32), np.array(idx, np.uint32))


def polygon_flat(ring, y, tile):
    ring = _drop_closing_point(dedupe(ring, DEDUPE_TOLERANCE))
    if len(ring) < 3:
        return None
    return flat_polygon(ring, y, tile)


def merge_meshes(parts):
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
    verts = np.array([[x, y, z, *UP_NORMAL, u, v] for x, z, u, v in corners], np.float32)
    return orient_outward(verts, np.array([0, 1, 2, 0, 2, 3], np.uint32))
