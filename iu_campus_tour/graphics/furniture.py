import math

import numpy as np

from graphics.fence import oriented_box, oriented_rect
from graphics.roads import merge_meshes

BENCH_LENGTH = 2.0
BENCH_DEPTH = 0.55
SEAT_HEIGHT = 0.40
SEAT_TOP = 0.48
BACKREST_TOP = 0.95


def bench_parts(cx, cz, ang, back_sign=1, length=BENCH_LENGTH, depth=BENCH_DEPTH):
    along = np.array([math.cos(ang), math.sin(ang)])
    across = np.array([-math.sin(ang), math.cos(ang)])
    seat_depth = depth * 0.8
    parts = [oriented_box(cx, cz, SEAT_HEIGHT, SEAT_TOP, length, seat_depth, ang)]
    for side in (-1, 1):
        leg = np.array([cx, cz]) + along * side * (length / 2 - 0.22)
        parts.append(oriented_box(leg[0], leg[1], 0.0, SEAT_HEIGHT, 0.24, seat_depth, ang))
    back = np.array([cx, cz]) + across * back_sign * (seat_depth / 2 - 0.03)
    parts.append(oriented_box(back[0], back[1], SEAT_TOP, BACKREST_TOP, length, 0.10, ang))
    return parts


# Two collider prisms: the seat (low enough to jump onto) and the thin backrest strip.
def bench_shapes(cx, cz, ang, back_sign=1, length=BENCH_LENGTH, depth=BENCH_DEPTH):
    across = np.array([-math.sin(ang), math.cos(ang)])
    back = np.array([cx, cz]) + across * back_sign * (depth / 2 - 0.08)
    return [(oriented_rect(cx, cz, length, depth, ang), 0.0, SEAT_TOP),
            (oriented_rect(back[0], back[1], length, 0.16, ang), 0.0, BACKREST_TOP)]


def place_benches(polygon, count, min_spacing, avoid, rng, edge_offset=0.6):
    poly = np.asarray(polygon, float)
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    center = (lo + hi) / 2
    along_x = (hi[0] - lo[0]) >= (hi[1] - lo[1])
    ang = 0.0 if along_x else math.pi / 2
    across = np.array([-math.sin(ang), math.cos(ang)])
    chosen = []
    for _ in range(4000):
        if len(chosen) >= count:
            break
        side = int(rng.integers(0, 2))
        if along_x:
            p = np.array([rng.uniform(lo[0] + 3.0, hi[0] - 3.0),
                          lo[1] + edge_offset if side == 0 else hi[1] - edge_offset])
        else:
            p = np.array([lo[0] + edge_offset if side == 0 else hi[0] - edge_offset,
                          rng.uniform(lo[1] + 3.0, hi[1] - 3.0)])
        if any(np.hypot(*(p - np.array([ax, az]))) < r for ax, az, r in avoid):
            continue
        if any(np.hypot(*(p - np.array([q[0], q[1]]))) < min_spacing for q in chosen):
            continue
        back_sign = 1 if float((p - center) @ across) >= 0 else -1
        chosen.append((float(p[0]), float(p[1]), ang, back_sign))
    return chosen


def benches_mesh(placements):
    parts = [part for cx, cz, ang, back_sign in placements for part in bench_parts(cx, cz, ang, back_sign)]
    shapes = [shape for cx, cz, ang, back_sign in placements for shape in bench_shapes(cx, cz, ang, back_sign)]
    return merge_meshes(parts), shapes


def pergola_parts(cx, cz, ang, width=3.0, depth=2.2, height=2.8, post=0.16):
    along = np.array([math.cos(ang), math.sin(ang)])
    across = np.array([-math.sin(ang), math.cos(ang)])
    center = np.array([cx, cz])
    parts, boxes = [], []
    for sign_along in (-1, 1):
        for sign_across in (-1, 1):
            p = center + along * sign_along * depth / 2 + across * sign_across * width / 2
            parts.append(oriented_box(p[0], p[1], 0.0, height, post, post, ang))
            boxes.append([p[0] - post, 0.0, p[1] - post, p[0] + post, height, p[1] + post])
        beam = center + along * sign_along * depth / 2
        parts.append(oriented_box(beam[0], beam[1], height, height + 0.16, 0.12, width + 0.5, ang))
    for k in range(6):
        slat = center + across * (-width / 2 - 0.2 + k * (width + 0.4) / 5)
        parts.append(oriented_box(slat[0], slat[1], height + 0.16, height + 0.24, depth + 0.5, 0.07, ang))
    return parts, boxes


def pergolas_mesh(placements, **kw):
    parts, boxes = [], []
    for cx, cz, ang in placements:
        p, b = pergola_parts(cx, cz, ang, **kw)
        parts += p
        boxes += b
    return merge_meshes(parts), np.array(boxes, np.float32).reshape(-1, 6)
