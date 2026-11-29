import math

import numpy as np

from graphics.roads import merge_meshes, orient_outward

NSHADES = 8
TREE_KINDS = {"tree": (5.5, 9.0), "small": (3.0, 4.5), "shrub": (0.8, 1.6), "palm": (6.0, 9.0)}
TRUNK_BOX_HALF = 0.22
TRUNK_BOX_HEIGHT = 3.0


def sphere_part(cx, cy, cz, r, sy=1.0, shade=0, seg=9, rings=6):
    """Low-poly (squashed) sphere; u picks one of the NSHADES foliage colours."""
    verts = []
    u = (shade % NSHADES + 0.5) / NSHADES
    for i in range(rings + 1):
        th = math.pi * i / rings
        y, rr = math.cos(th), math.sin(th)
        for j in range(seg + 1):
            ph = 2 * math.pi * j / seg
            x, z = rr * math.cos(ph), rr * math.sin(ph)
            n = np.array([x, y / max(sy, 1e-6), z])
            n /= np.linalg.norm(n) + 1e-12
            verts.append([cx + r * x, cy + r * sy * y, cz + r * z, n[0], n[1], n[2], u, 0.10 + 0.85 * (0.5 + 0.5 * y)])
    idx = []
    for i in range(rings):
        for j in range(seg):
            a = i * (seg + 1) + j
            b, c, d = a + 1, a + seg + 1, a + seg + 2
            idx += [a, c, b, b, c, d]
    return orient_outward(np.array(verts, np.float32), np.array(idx, np.uint32))


def trunk_part(cx, cz, h, r0, r1, sides=6):
    """Tapered prism from radius r0 at the ground to r1 at height h."""
    verts, idx = [], []
    for j in range(sides):
        a0, a1 = 2 * math.pi * j / sides, 2 * math.pi * (j + 1) / sides
        am = (a0 + a1) / 2
        n = (math.cos(am), 0.0, math.sin(am))
        s = len(verts)
        verts += [[cx + r0 * math.cos(a0), 0.0, cz + r0 * math.sin(a0), *n, 0.5, 0.0],
                  [cx + r0 * math.cos(a1), 0.0, cz + r0 * math.sin(a1), *n, 0.5, 0.0],
                  [cx + r1 * math.cos(a1), h, cz + r1 * math.sin(a1), *n, 0.5, 1.0],
                  [cx + r1 * math.cos(a0), h, cz + r1 * math.sin(a0), *n, 0.5, 1.0]]
        idx += [s, s + 1, s + 2, s, s + 2, s + 3]
    return orient_outward(np.array(verts, np.float32), np.array(idx, np.uint32))


def frond_part(x, y, z, ang, length, width, droop, shade, segs=6):
    """One palm leaf: a tapered, drooping double-sided strip."""
    u = (shade % NSHADES + 0.5) / NSHADES
    d = np.array([math.cos(ang), 0.0, math.sin(ang)])
    side = np.array([-math.sin(ang), 0.0, math.cos(ang)])
    verts = []
    for k in range(segs + 1):
        t = k / segs
        c = np.array([x, y, z]) + d * (length * t) + np.array([0.0, 0.35 * length * t - droop * length * t * t, 0.0])
        w = width * math.sin(math.pi * min(t * 1.15, 1.0)) + 0.02
        for sgn in (-1, 1):
            p = c + side * sgn * w
            verts.append([*p, 0.0, 1.0, 0.0, u, 0.35 + 0.55 * t])
    idx = []
    for k in range(segs):
        a = 2 * k
        idx += [a, a + 2, a + 1, a + 1, a + 2, a + 3,      # top face
                a, a + 1, a + 2, a + 1, a + 3, a + 2]      # bottom face (no culling gaps)
    return np.array(verts, np.float32), np.array(idx, np.uint32)


def _trunk_box(x, z):
    """Collision box around a trunk (canopies are not solid)."""
    return np.array([x - TRUNK_BOX_HALF, 0.0, z - TRUNK_BOX_HALF, x + TRUNK_BOX_HALF, TRUNK_BOX_HEIGHT, z + TRUNK_BOX_HALF])


def make_plant(x, z, kind, rng):
    """Tropical-looking plant: trunk + a loose cluster of foliage clumps (max reach ~1.15 R).

    Returns (trunk mesh, canopy mesh, trunk collision box); shrubs have no trunk."""
    lo, hi = TREE_KINDS[kind]
    H = float(rng.uniform(lo, hi))
    shade = int(rng.integers(0, NSHADES))
    if kind == "shrub":
        R = H * 0.5
        parts = [sphere_part(x, 0.5 * R, z, 0.8 * R, sy=0.75, shade=shade)]
        for _ in range(int(rng.integers(2, 4))):
            a = float(rng.uniform(0, 2 * math.pi))
            parts.append(sphere_part(x + 0.3 * R * math.cos(a), 0.45 * R, z + 0.3 * R * math.sin(a),
                                     0.6 * R, sy=0.8, shade=shade + int(rng.integers(-1, 2))))
        return None, merge_meshes(parts), None

    if kind == "palm":
        top = H
        lean = float(rng.uniform(0, 2 * math.pi))
        trunk = trunk_part(x, z, top + 0.2, 0.16, 0.12, sides=7)
        L = 0.33 * H
        parts = [sphere_part(x, top, z, 0.35, sy=1.0, shade=shade)]
        n = int(rng.integers(9, 13))
        for k in range(n):
            a = lean + 2 * math.pi * k / n + float(rng.uniform(-0.15, 0.15))
            parts.append(frond_part(x, top, z, a, L * float(rng.uniform(0.8, 1.0)), 0.35,
                                    float(rng.uniform(0.7, 1.1)), shade + int(rng.integers(-1, 2))))
        return trunk, merge_meshes(parts), _trunk_box(x, z)

    trunk_h = float(rng.uniform(0.32, 0.44)) * H
    R = 0.32 * H
    trunk = trunk_part(x, z, trunk_h + 0.5 * R, 0.10 + 0.015 * H, 0.06 + 0.008 * H)
    parts = [sphere_part(x, trunk_h + 0.55 * R, z, 0.72 * R, sy=0.78, shade=shade)]
    for _ in range(int(rng.integers(4, 8))):
        a = float(rng.uniform(0, 2 * math.pi))
        d = float(rng.uniform(0.25, 0.55)) * R
        parts.append(sphere_part(x + d * math.cos(a), trunk_h + float(rng.uniform(0.15, 0.95)) * R,
                                 z + d * math.sin(a), float(rng.uniform(0.4, 0.6)) * R, sy=0.8,
                                 shade=shade + int(rng.integers(-2, 3))))
    return trunk, merge_meshes(parts), _trunk_box(x, z)


def build_plants(placements, seed=1):
    """Merge all plants into (trunks mesh, canopies mesh, trunk boxes)."""
    rng = np.random.default_rng(seed)
    trunks, canopies, boxes = [], [], []
    for x, z, kind in placements:
        tr, ca, bx = make_plant(x, z, kind, rng)
        if tr is not None:
            trunks.append(tr)
        canopies.append(ca)
        if bx is not None:
            boxes.append(bx)
    return (merge_meshes(trunks), merge_meshes(canopies),
            np.array(boxes, dtype=np.float32).reshape(-1, 6))
