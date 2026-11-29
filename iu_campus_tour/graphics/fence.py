"""Low fence meshes and collision boxes."""

import numpy as np

from graphics.extrude import nearest_edge, ring_edges, solid_pieces
from graphics.roads import merge_meshes, orient_outward

FENCE_HEIGHT = 0.45
POST = 0.07
RAIL = 0.05
POST_SPACING = 2.0
GATE_SNAP_MAX = 8.0


def oriented_box(cx, cz, y0, y1, length, width, ang):
    """Build a box centred at (cx, cz), spanning y0..y1, rotated `ang` around Y."""
    c, s = np.cos(ang), np.sin(ang)
    ax, az = c, s      # length axis
    bx, bz = -s, c     # width axis
    hl, hw = length / 2, width / 2
    corners = [(cx + sl * hl * ax + sw * hw * bx, cz + sl * hl * az + sw * hw * bz)
               for sl, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    verts, idx = [], []
    for k in range(4):  # side faces
        p, q = corners[k], corners[(k + 1) % 4]
        dx, dz = q[0] - p[0], q[1] - p[1]
        L = np.hypot(dx, dz)
        n = (dz / L, 0.0, -dx / L)
        st = len(verts)
        verts += [[p[0], y0, p[1], *n, 0, 0], [q[0], y0, q[1], *n, 1, 0],
                  [q[0], y1, q[1], *n, 1, 1], [p[0], y1, p[1], *n, 0, 1]]
        idx += [st, st + 1, st + 2, st, st + 2, st + 3]
    st = len(verts)  # top
    verts += [[x, y1, z, 0, 1, 0, 0, 0] for x, z in corners]
    idx += [st, st + 1, st + 2, st, st + 2, st + 3]
    st = len(verts)  # bottom
    verts += [[x, y0, z, 0, -1, 0, 0, 0] for x, z in corners]
    idx += [st, st + 2, st + 1, st, st + 3, st + 2]
    return orient_outward(np.array(verts, np.float32), np.array(idx, np.uint32))


def fence_for_polygon(ring, gates=None, height=FENCE_HEIGHT):
    """Build a fence around a polygon with gate openings.

    Returns ((verts, idx), collision boxes, gate report)."""
    edges = ring_edges(ring)
    gaps = {i: [] for i in range(len(edges))}
    report = []
    for g in gates or []:
        at = np.asarray(g["at"], float)
        dist, i, t = nearest_edge(at, edges)
        if dist > GATE_SNAP_MAX:
            report.append({"at": tuple(at), "ok": False})
            continue
        w = float(g.get("width", 4.0))
        gaps[i].append((max(0.0, t - w / 2), min(edges[i][2], t + w / 2)))
        report.append({"at": tuple(edges[i][0] + edges[i][3] * t), "ok": True})

    parts, boxes = [], []
    for i, (p0, _, L, d, _) in enumerate(edges):
        ang = float(np.arctan2(d[1], d[0]))
        for a, b in solid_pieces(gaps[i], L, 0.05):
            seg = b - a
            mid = p0 + d * (a + seg / 2)
            parts.append(oriented_box(mid[0], mid[1], 0.36, 0.36 + RAIL, seg, RAIL, ang))  # top rail
            parts.append(oriented_box(mid[0], mid[1], 0.16, 0.16 + RAIL, seg, RAIL, ang))  # bottom rail
            k = max(int(np.ceil(seg / POST_SPACING)), 1)
            for j in range(k + 1):
                c = p0 + d * (a + seg * j / k)
                parts.append(oriented_box(c[0], c[1], 0.0, height, POST, POST, ang))
            m = max(int(np.ceil(seg / 3.0)), 1)  # collision in ~3 m chunks
            for j in range(m):
                q0, q1 = p0 + d * (a + seg * j / m), p0 + d * (a + seg * (j + 1) / m)
                boxes.append([min(q0[0], q1[0]) - 0.05, 0.0, min(q0[1], q1[1]) - 0.05,
                              max(q0[0], q1[0]) + 0.05, height, max(q0[1], q1[1]) + 0.05])
    return merge_meshes(parts), np.array(boxes, np.float32).reshape(-1, 6), report
