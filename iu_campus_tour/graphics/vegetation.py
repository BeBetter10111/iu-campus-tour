import math

import numpy as np

from graphics.roads import merge_meshes, orient_outward

NSHADES = 8
TREE_TRUNK_HEIGHT = 2.2
TREE_CROWN_RADIUS = 1.8
TREE_SHADE = 3
TRUNK_BOX_HALF = 0.22
TRUNK_BOX_HEIGHT = 3.0


def _shade_u(shade):
    return (shade % NSHADES + 0.5) / NSHADES


def sphere_part(cx, cy, cz, r, sy=1.0, shade=0, seg=9, rings=6):
    verts = []
    u = _shade_u(shade)
    for i in range(rings + 1):
        theta = math.pi * i / rings
        y, ring_radius = math.cos(theta), math.sin(theta)
        for j in range(seg + 1):
            phi = 2 * math.pi * j / seg
            x, z = ring_radius * math.cos(phi), ring_radius * math.sin(phi)
            n = np.array([x, y / max(sy, 1e-6), z])
            n /= np.linalg.norm(n) + 1e-12
            v = 0.10 + 0.85 * (0.5 + 0.5 * y)
            verts.append([cx + r * x, cy + r * sy * y, cz + r * z, n[0], n[1], n[2], u, v])
    idx = []
    for i in range(rings):
        for j in range(seg):
            a = i * (seg + 1) + j
            b, c, d = a + 1, a + seg + 1, a + seg + 2
            idx += [a, c, b, b, c, d]
    return orient_outward(np.array(verts, np.float32), np.array(idx, np.uint32))


def trunk_part(cx, cz, h, r0, r1, sides=6):
    verts, idx = [], []
    for j in range(sides):
        a0, a1 = 2 * math.pi * j / sides, 2 * math.pi * (j + 1) / sides
        mid_angle = (a0 + a1) / 2
        n = (math.cos(mid_angle), 0.0, math.sin(mid_angle))
        start = len(verts)
        verts += [[cx + r0 * math.cos(a0), 0.0, cz + r0 * math.sin(a0), *n, 0.5, 0.0],
                  [cx + r0 * math.cos(a1), 0.0, cz + r0 * math.sin(a1), *n, 0.5, 0.0],
                  [cx + r1 * math.cos(a1), h, cz + r1 * math.sin(a1), *n, 0.5, 1.0],
                  [cx + r1 * math.cos(a0), h, cz + r1 * math.sin(a0), *n, 0.5, 1.0]]
        idx += [start, start + 1, start + 2, start, start + 2, start + 3]
    return orient_outward(np.array(verts, np.float32), np.array(idx, np.uint32))


def _trunk_box(x, z):
    return np.array([x - TRUNK_BOX_HALF, 0.0, z - TRUNK_BOX_HALF,
                     x + TRUNK_BOX_HALF, TRUNK_BOX_HEIGHT, z + TRUNK_BOX_HALF])


def make_plant(x, z):
    trunk = trunk_part(x, z, TREE_TRUNK_HEIGHT + 0.5 * TREE_CROWN_RADIUS, 0.14, 0.09)
    crown = sphere_part(x, TREE_TRUNK_HEIGHT + TREE_CROWN_RADIUS, z, TREE_CROWN_RADIUS, sy=0.85, shade=TREE_SHADE)
    return trunk, crown, _trunk_box(x, z)


def build_plants(placements):
    trunks, crowns, boxes = [], [], []
    for x, z, *_ in placements:
        trunk, crown, box = make_plant(x, z)
        trunks.append(trunk)
        crowns.append(crown)
        boxes.append(box)
    return (merge_meshes(trunks), merge_meshes(crowns),
            np.array(boxes, dtype=np.float32).reshape(-1, 6))
