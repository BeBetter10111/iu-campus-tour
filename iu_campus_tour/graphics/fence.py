import numpy as np

from graphics.extrude import nearest_edge, ring_edges, solid_pieces
from graphics.roads import merge_meshes, orient_outward

FENCE_HEIGHT = 0.45
POST = 0.07
RAIL = 0.05
POST_SPACING = 2.0
GATE_SNAP_MAX = 8.0
UPPER_RAIL_Y = 0.36
LOWER_RAIL_Y = 0.16

PERIMETER_HEIGHT = 2.0
PLINTH_H = 0.55
PLINTH_THICKNESS = 0.28
PILLAR = 0.34
PILLAR_SPACING = 4.0
PICKET = 0.03
PICKET_SPACING = 0.22
GATE_PILLAR_EXTRA = 0.3

GAP_TOLERANCE = 0.05
# Collider padding on each side of a fence, in metres.
FENCE_PAD = 0.05
PERIMETER_PAD = 0.15


def oriented_rect(cx, cz, length, width, ang):
    ax, az = np.cos(ang), np.sin(ang)
    bx, bz = -az, ax
    half_length, half_width = length / 2, width / 2
    return [(float(cx + sl * half_length * ax + sw * half_width * bx),
             float(cz + sl * half_length * az + sw * half_width * bz))
            for sl, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def oriented_box(cx, cz, y0, y1, length, width, ang):
    corners = oriented_rect(cx, cz, length, width, ang)
    verts, idx = [], []

    for k in range(4):
        p, q = corners[k], corners[(k + 1) % 4]
        dx, dz = q[0] - p[0], q[1] - p[1]
        side_len = np.hypot(dx, dz)
        n = (dz / side_len, 0.0, -dx / side_len)
        start = len(verts)
        verts += [[p[0], y0, p[1], *n, 0, 0], [q[0], y0, q[1], *n, 1, 0],
                  [q[0], y1, q[1], *n, 1, 1], [p[0], y1, p[1], *n, 0, 1]]
        idx += [start, start + 1, start + 2, start, start + 2, start + 3]

    start = len(verts)
    verts += [[x, y1, z, 0, 1, 0, 0, 0] for x, z in corners]
    idx += [start, start + 1, start + 2, start, start + 2, start + 3]
    start = len(verts)
    verts += [[x, y0, z, 0, -1, 0, 0, 0] for x, z in corners]
    idx += [start, start + 2, start + 1, start, start + 3, start + 2]
    return orient_outward(np.array(verts, np.float32), np.array(idx, np.uint32))


def _snap_gates(edges, gates, max_dist=GATE_SNAP_MAX):
    gaps = {i: [] for i in range(len(edges))}
    report = []
    for gate in gates or []:
        at = np.asarray(gate["at"], float)
        dist, i, t = nearest_edge(at, edges)
        if dist > max_dist:
            report.append({"at": tuple(at), "ok": False})
            continue
        width = float(gate.get("width", 4.0))
        gaps[i].append((max(0.0, t - width / 2), min(edges[i][2], t + width / 2)))
        report.append({"at": tuple(edges[i][0] + edges[i][3] * t), "ok": True})
    return gaps, report


# One collider prism (ring, y0, y1) hugging a straight fence piece, padded on every side.
def _shape_along(mid, seg, ang, thickness, height, pad):
    return oriented_rect(mid[0], mid[1], seg + 2 * pad, thickness + 2 * pad, ang), 0.0, height


def fence_for_polygon(ring, gates=None, height=FENCE_HEIGHT):
    edges = ring_edges(ring)
    gaps, report = _snap_gates(edges, gates)
    parts, shapes = [], []
    for i, (p0, _, edge_len, d, _) in enumerate(edges):
        ang = float(np.arctan2(d[1], d[0]))
        for a, b in solid_pieces(gaps[i], edge_len, GAP_TOLERANCE):
            seg = b - a
            mid = p0 + d * (a + seg / 2)
            parts.append(oriented_box(mid[0], mid[1], UPPER_RAIL_Y, UPPER_RAIL_Y + RAIL, seg, RAIL, ang))
            parts.append(oriented_box(mid[0], mid[1], LOWER_RAIL_Y, LOWER_RAIL_Y + RAIL, seg, RAIL, ang))
            k = max(int(np.ceil(seg / POST_SPACING)), 1)
            for j in range(k + 1):
                c = p0 + d * (a + seg * j / k)
                parts.append(oriented_box(c[0], c[1], 0.0, height, POST, POST, ang))
            shapes.append(_shape_along(mid, seg, ang, RAIL, height, FENCE_PAD))
    return merge_meshes(parts), shapes, report


def gates_from_roads(ring, roads, styles, extra_width=1.5, min_width=3.0, kinds=None):
    edges = ring_edges(ring)
    gates = []
    for road in roads:
        style = styles.get(road.get("kind"))
        if style is None or (kinds is not None and road.get("kind") not in kinds):
            continue
        width = max(float(style[1]) + extra_width, min_width)
        pts = np.asarray(road["points"], float)
        for a, b in zip(pts[:-1], pts[1:]):
            r_vec = b - a
            for p0, p1, _, _, _ in edges:
                s_vec = p1 - p0
                denom = r_vec[0] * s_vec[1] - r_vec[1] * s_vec[0]
                if abs(denom) < 1e-9:
                    continue
                w = p0 - a
                t = (w[0] * s_vec[1] - w[1] * s_vec[0]) / denom
                u = (w[0] * r_vec[1] - w[1] * r_vec[0]) / denom
                if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                    at = p0 + s_vec * u
                    if not any(np.hypot(*(np.asarray(g["at"]) - at)) < 2.0 for g in gates):
                        gates.append({"at": [float(at[0]), float(at[1])], "width": float(width), "auto": True})
    return gates


def perimeter_fence(ring, gates=None, height=PERIMETER_HEIGHT):
    edges = ring_edges(ring)
    gaps, report = _snap_gates(edges, gates)
    solid, bars, shapes = [], [], []
    for i, (p0, _, edge_len, d, _) in enumerate(edges):
        ang = float(np.arctan2(d[1], d[0]))
        for a, b in solid_pieces(gaps[i], edge_len, GAP_TOLERANCE):
            seg = b - a
            mid = p0 + d * (a + seg / 2)
            solid.append(oriented_box(mid[0], mid[1], 0.0, PLINTH_H, seg, PLINTH_THICKNESS, ang))

            for y0 in (height - 0.22, PLINTH_H + 0.12):
                bars.append(oriented_box(mid[0], mid[1], y0, y0 + 0.06, seg, 0.05, ang))

            k = max(int(np.ceil(seg / PILLAR_SPACING)), 1)
            for j in range(k + 1):
                c = p0 + d * (a + seg * j / k)
                beside_gate = (j == 0 and a > 0.05) or (j == k and b < edge_len - 0.05)
                top = height + (GATE_PILLAR_EXTRA if beside_gate else 0.0)
                solid.append(oriented_box(c[0], c[1], 0.0, top, PILLAR, PILLAR, ang))

            m = max(int(seg / PICKET_SPACING), 1)
            for j in range(1, m):
                c = p0 + d * (a + seg * j / m)
                bars.append(oriented_box(c[0], c[1], PLINTH_H, height - 0.1, PICKET, PICKET, ang))
            shapes.append(_shape_along(mid, seg, ang, PLINTH_THICKNESS, height, PERIMETER_PAD))
    return (merge_meshes(solid), merge_meshes(bars)), shapes, report
