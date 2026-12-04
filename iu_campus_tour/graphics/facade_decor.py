import numpy as np

from graphics.extrude import _clockwise, _face, clean_ring, nearest_edge, ring_edges

SNAP_MAX = 2.0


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
    c, n, _ = snap
    r = np.array([n[1], -n[0]])              # viewer's right when facing the wall

    def P(s, y, off):
        q = c + r * s + n * off
        return np.array([q[0], y, q[1]])

    hw = width / 2
    if uv_size is None:
        def uv(s, y):
            return ((s + hw) / width, (y - y0) / (y1 - y0))
    else:
        def uv(s, y):
            return ((s + hw) / uv_size[0], (y - v_base) / uv_size[1])

    v, idx = [], []
    n3, r3, up = np.array([n[0], 0, n[1]]), np.array([r[0], 0, r[1]]), np.array([0.0, 1.0, 0.0])
    b, f = 0.01, depth
    _face(v, idx, [P(-hw, y0, f), P(hw, y0, f), P(hw, y1, f), P(-hw, y1, f)], n3,
          [uv(-hw, y0), uv(hw, y0), uv(hw, y1), uv(-hw, y1)])
    edge_uv = [(0, 0), (0.001, 0), (0.001, 0.001), (0, 0.001)]
    for s, nn in ((-hw, -r3), (hw, r3)):
        _face(v, idx, [P(s, y0, b), P(s, y0, f), P(s, y1, f), P(s, y1, b)], nn, edge_uv)
    for y, nn in ((y1, up), (y0, -up)):
        _face(v, idx, [P(-hw, y, b), P(hw, y, b), P(hw, y, f), P(-hw, y, f)], nn, edge_uv)
    return np.array(v, np.float32), np.array(idx, np.uint32)
