import numpy as np

from graphics.extrude import _clockwise, _face, clean_ring, nearest_edge, ring_edges

SNAP_MAX = 2.0
SIDE_INSET = 0.01


def snap_to_wall(outer, at):
    edges = ring_edges(_clockwise(clean_ring(outer)))
    best = nearest_edge(np.asarray(at, dtype=np.float64), edges)
    if best is None:
        return None
    dist, i, t = best
    p0, _, _, d, n = edges[i]
    return p0 + d * t, np.asarray(n, dtype=np.float64), dist


def facade_panel(outer, at, width, y0, y1, depth=0.12, uv_size=None, v_base=0.0):
    snap = snap_to_wall(outer, at)
    if snap is None or snap[2] > SNAP_MAX:
        raise ValueError(f"no wall within {SNAP_MAX} m of {tuple(at)}")
    center, normal, _ = snap
    right = np.array([normal[1], -normal[0]])

    def P(s, y, off):
        q = center + right * s + normal * off
        return np.array([q[0], y, q[1]])

    half_width = width / 2
    if uv_size is None:
        def uv(s, y):
            return ((s + half_width) / width, (y - y0) / (y1 - y0))
    else:
        def uv(s, y):
            return ((s + half_width) / uv_size[0], (y - v_base) / uv_size[1])

    v, idx = [], []
    n3 = np.array([normal[0], 0, normal[1]])
    r3 = np.array([right[0], 0, right[1]])
    up = np.array([0.0, 1.0, 0.0])
    back, front = SIDE_INSET, depth
    hw = half_width

    _face(v, idx, [P(-hw, y0, front), P(hw, y0, front), P(hw, y1, front), P(-hw, y1, front)], n3,
          [uv(-hw, y0), uv(hw, y0), uv(hw, y1), uv(-hw, y1)])
    edge_uv = [(0, 0), (0.001, 0), (0.001, 0.001), (0, 0.001)]
    for s, side_normal in ((-hw, -r3), (hw, r3)):
        _face(v, idx, [P(s, y0, back), P(s, y0, front), P(s, y1, front), P(s, y1, back)], side_normal, edge_uv)
    for y, cap_normal in ((y1, up), (y0, -up)):
        _face(v, idx, [P(-hw, y, back), P(hw, y, back), P(hw, y, front), P(-hw, y, front)], cap_normal, edge_uv)
    return np.array(v, np.float32), np.array(idx, np.uint32)
