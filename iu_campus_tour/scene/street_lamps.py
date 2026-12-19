import math

import numpy as np

from graphics.fence import oriented_box
from graphics.mesh import Mesh
from graphics.roads import merge_meshes
from graphics.texture import Texture
from scene.geometry2d import circle_hits_rings
from scene.scene import SceneObject

LAMP_HEIGHT = 6.0
LAMP_ARM = 1.3
LAMP_SPACING = 32.0
LAMP_MIN_GAP = 14.0
LAMP_MAX = 200
LAMP_KINDS = frozenset({"tertiary", "tertiary_link", "residential", "unclassified", "service",
                        "pedestrian", "footway"})
LAMP_ROAD_GAP = 0.8
LAMP_WALL_CLEARANCE = 1.5
DEFAULT_ROAD_WIDTH = 4.0
LAMP_COLOR = (62, 66, 72)


def place_lamps(roads, widths, obstacle_edges, bounds, kinds=LAMP_KINDS):
    x0, z0, x1, z1 = bounds
    lamps = []
    for road in roads:
        if road.get("kind") not in kinds:
            continue
        side_offset = widths.get(road["kind"], DEFAULT_ROAD_WIDTH) / 2 + LAMP_ROAD_GAP
        P = np.asarray(road["points"], dtype=np.float64)
        carry = LAMP_SPACING / 2
        for a, b in zip(P, P[1:]):
            seg = b - a
            seg_len = float(np.hypot(*seg))
            if seg_len < 1e-6:
                continue
            direction = seg / seg_len
            normal = np.array([-direction[1], direction[0]])
            t = carry
            while t < seg_len:
                base = a + direction * t + normal * side_offset
                t += LAMP_SPACING
                x, z = float(base[0]), float(base[1])
                if not (x0 <= x <= x1 and z0 <= z <= z1):
                    continue
                if any(math.hypot(x - q[0], z - q[1]) < LAMP_MIN_GAP for q in lamps):
                    continue
                if any(circle_hits_rings(x, z, LAMP_WALL_CLEARANCE, e) for e in obstacle_edges):
                    continue
                lamps.append((x, z, float(-normal[0]), float(-normal[1])))
                if len(lamps) >= LAMP_MAX:
                    return lamps
            carry = t - seg_len
    return lamps


def add_street_lamps(scene, lamps):
    if not lamps:
        scene.lamps = np.zeros((0, 3), np.float32)
        return
    parts, boxes, heads = [], [], []
    for x, z, dx, dz in lamps:
        angle = math.atan2(dz, dx)
        parts.append(oriented_box(x, z, 0.0, LAMP_HEIGHT, 0.18, 0.18, angle))
        parts.append(oriented_box(x, z, 0.0, 0.4, 0.34, 0.34, angle))
        arm_x, arm_z = x + dx * LAMP_ARM / 2, z + dz * LAMP_ARM / 2
        parts.append(oriented_box(arm_x, arm_z, LAMP_HEIGHT - 0.12, LAMP_HEIGHT, LAMP_ARM, 0.10, angle))
        head_x, head_z = x + dx * LAMP_ARM, z + dz * LAMP_ARM
        parts.append(oriented_box(head_x, head_z, LAMP_HEIGHT - 0.2, LAMP_HEIGHT, 0.55, 0.55, angle))
        heads.append((head_x, LAMP_HEIGHT - 0.2, head_z))
        boxes.append([x - 0.2, 0.0, z - 0.2, x + 0.2, LAMP_HEIGHT, z + 0.2])
    obj = SceneObject(Mesh(*merge_meshes(parts)), Texture.solid(LAMP_COLOR), specular=0.35,
                      shininess=48.0, collidable=False)
    obj.collider_boxes = np.array(boxes, np.float32)
    scene.add(obj)
    scene.lamps = np.array(heads, np.float32)
