"""Fences: low parking-lot fences and the campus perimeter fence (meshes + collision boxes)."""

import numpy as np

from graphics.extrude import nearest_edge, ring_edges, solid_pieces
from graphics.roads import merge_meshes, orient_outward

FENCE_HEIGHT = 0.45
POST = 0.07
RAIL = 0.05
POST_SPACING = 2.0
GATE_SNAP_MAX = 8.0

# Campus perimeter: masonry plinth + pillars + iron pickets, with gates.
PERIMETER_HEIGHT = 2.0
PLINTH_H = 0.55
PILLAR = 0.34
PILLAR_SPACING = 4.0
PICKET = 0.03
PICKET_SPACING = 0.22
GATE_PILLAR_EXTRA = 0.3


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


def _snap_gates(edges, gates, max_dist=GATE_SNAP_MAX):
    """Snap each gate to the nearest ring edge. Returns (gaps per edge, report)."""
    gaps = {i: [] for i in range(len(edges))}
    report = []
    for g in gates or []:
        at = np.asarray(g["at"], float)
        dist, i, t = nearest_edge(at, edges)
        if dist > max_dist:
            report.append({"at": tuple(at), "ok": False})
            continue
        w = float(g.get("width", 4.0))
        gaps[i].append((max(0.0, t - w / 2), min(edges[i][2], t + w / 2)))
        report.append({"at": tuple(edges[i][0] + edges[i][3] * t), "ok": True})
    return gaps, report


def _boxes_along(p0, d, a, seg, height, pad):
    """Collision boxes covering wall piece [a, a+seg] of an edge, in ~3 m chunks."""
    boxes = []
    m = max(int(np.ceil(seg / 3.0)), 1)
    for j in range(m):
        q0, q1 = p0 + d * (a + seg * j / m), p0 + d * (a + seg * (j + 1) / m)
        boxes.append([min(q0[0], q1[0]) - pad, 0.0, min(q0[1], q1[1]) - pad,
                      max(q0[0], q1[0]) + pad, height, max(q0[1], q1[1]) + pad])
    return boxes


def fence_for_polygon(ring, gates=None, height=FENCE_HEIGHT):
    """Low fence (two rails on posts) around a polygon with gate openings.

    Returns ((verts, idx), collision boxes, gate report)."""
    edges = ring_edges(ring)
    gaps, report = _snap_gates(edges, gates)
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
            boxes += _boxes_along(p0, d, a, seg, height, 0.05)
    return merge_meshes(parts), np.array(boxes, np.float32).reshape(-1, 6), report


def gates_from_roads(ring, roads, styles, extra_width=1.5, min_width=3.0, kinds=None):
    """Find places where roads cross the ring and return gate dicts sized to the road."""
    edges = ring_edges(ring)
    gates = []
    for r in roads:
        st = styles.get(r.get("kind"))
        if st is None or (kinds is not None and r.get("kind") not in kinds):
            continue
        width = max(float(st[1]) + extra_width, min_width)
        pts = np.asarray(r["points"], float)
        for a, b in zip(pts[:-1], pts[1:]):
            r_vec = b - a
            for p0, p1, _, _, _ in edges:
                s_vec = p1 - p0
                den = r_vec[0] * s_vec[1] - r_vec[1] * s_vec[0]
                if abs(den) < 1e-9:
                    continue
                w = p0 - a
                t = (w[0] * s_vec[1] - w[1] * s_vec[0]) / den     # along the road segment
                u = (w[0] * r_vec[1] - w[1] * r_vec[0]) / den     # along the fence edge
                if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                    at = p0 + s_vec * u
                    if not any(np.hypot(*(np.asarray(g["at"]) - at)) < 2.0 for g in gates):
                        gates.append({"at": [float(at[0]), float(at[1])], "width": float(width), "auto": True})
    return gates


def perimeter_fence(ring, gates=None, height=PERIMETER_HEIGHT):
    """Build a campus boundary fence.

    Returns ``(solid_mesh, bars_mesh), collider_boxes, report`` where ``solid`` is the plinth and
    pillars (stone texture) and ``bars`` the rails and pickets (metal texture).
    """
    edges = ring_edges(ring)
    gaps, report = _snap_gates(edges, gates)
    solid, bars, boxes = [], [], []
    for i, (p0, _, L, d, _) in enumerate(edges):
        ang = float(np.arctan2(d[1], d[0]))
        for a, b in solid_pieces(gaps[i], L, 0.05):
            seg = b - a
            mid = p0 + d * (a + seg / 2)
            solid.append(oriented_box(mid[0], mid[1], 0.0, PLINTH_H, seg, 0.28, ang))            # plinth
            for y0 in (height - 0.22, PLINTH_H + 0.12):                                        # rails
                bars.append(oriented_box(mid[0], mid[1], y0, y0 + 0.06, seg, 0.05, ang))
            k = max(int(np.ceil(seg / PILLAR_SPACING)), 1)
            for j in range(k + 1):                                                             # pillars
                c = p0 + d * (a + seg * j / k)
                gate_end = (j == 0 and a > 0.05) or (j == k and b < L - 0.05)                  # taller at gates
                top = height + (GATE_PILLAR_EXTRA if gate_end else 0.0)
                solid.append(oriented_box(c[0], c[1], 0.0, top, PILLAR, PILLAR, ang))
            m = max(int(seg / PICKET_SPACING), 1)
            for j in range(1, m):                                                              # pickets
                c = p0 + d * (a + seg * j / m)
                bars.append(oriented_box(c[0], c[1], PLINTH_H, height - 0.1, PICKET, PICKET, ang))
            boxes += _boxes_along(p0, d, a, seg, height, 0.15)
    return (merge_meshes(solid), merge_meshes(bars)), np.array(boxes, np.float32).reshape(-1, 6), report
