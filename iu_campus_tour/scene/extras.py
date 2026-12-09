import math

import numpy as np
from PIL import Image, ImageDraw

import config
from graphics.fence import oriented_box
from graphics.mesh import Mesh, box_arrays
from graphics.roads import merge_meshes
from graphics.texture import Texture
from scene.geometry2d import circle_hits_rings
from scene.scene import DynamicObject, SceneObject

LAMP_HEIGHT = 6.0
LAMP_ARM = 1.3
LAMP_SPACING = 32.0
LAMP_MIN_GAP = 14.0
LAMP_MAX = 200
LAMP_KINDS = {"tertiary", "tertiary_link", "residential", "unclassified", "service", "pedestrian", "footway"}
LAMP_ROAD_GAP = 0.8
LAMP_WALL_CLEARANCE = 1.5
DEFAULT_ROAD_WIDTH = 4.0
LAMP_COLOR = (62, 66, 72)


def _solid(rgb):
    return Texture(np.array([[[*rgb, 255]]], dtype=np.uint8))


def place_lamps(roads, widths, obstacle_edges, bounds):
    x0, z0, x1, z1 = bounds
    lamps = []
    for road in roads:
        if road.get("kind") not in LAMP_KINDS:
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
    obj = SceneObject(Mesh(*merge_meshes(parts)), _solid(LAMP_COLOR), specular=0.35,
                      shininess=48.0, collidable=False)
    obj.collider_boxes = np.array(boxes, np.float32)
    scene.add(obj)
    scene.lamps = np.array(heads, np.float32)


def _airplane_mesh():
    box = box_arrays
    parts = [
        box((28.0, 3.2, 3.2)),
        box((3.0, 2.2, 2.2), (15.5, -0.2, 0.0)),
        box((5.0, 0.45, 30.0), (1.0, -0.6, 0.0)),
        box((4.0, 1.5, 1.5), (2.5, -1.6, 6.0)),
        box((4.0, 1.5, 1.5), (2.5, -1.6, -6.0)),
        box((3.5, 5.0, 0.4), (-12.0, 3.6, 0.0)),
        box((3.0, 0.3, 10.0), (-12.5, 1.2, 0.0)),
    ]
    return Mesh(*merge_meshes(parts))


class Airplane:
    ALTITUDE = 60.0
    SPEED = 30.0
    HALF_PATH = 900.0
    TURN_PER_PASS = 137.0
    SIDE_JITTER = 80.0
    PASSES_PER_DAY = (2, 3)

    def __init__(self, center=(0.0, 0.0), start_phase=0.0):
        self.obj = DynamicObject(_airplane_mesh(), _solid((235, 238, 242)), specular=0.5, shininess=64.0)
        self.center = np.asarray(center, np.float64)
        self.rng = np.random.default_rng()
        self.heading = float(self.rng.uniform(0, 2 * math.pi))
        self.flying = False
        self.obj.visible = False
        self.last_phase = start_phase
        self._plan_day(start_phase)

    @property
    def _pass_phase(self):
        day_seconds = max(1.0, float(config.DAY_NIGHT_DURATION))
        return 2 * self.HALF_PATH / self.SPEED / day_seconds

    def _plan_day(self, from_phase):
        count = int(self.rng.integers(self.PASSES_PER_DAY[0], self.PASSES_PER_DAY[1] + 1))
        length = self._pass_phase
        count = min(count, int((1.0 - from_phase) // length))
        slack = (1.0 - from_phase) - count * length
        offsets = np.sort(self.rng.uniform(0.0, slack, count))
        self.schedule = [from_phase + offset + i * length for i, offset in enumerate(offsets)]

    def _new_pass(self):
        self.heading += math.radians(self.TURN_PER_PASS)
        self.dir = np.array([math.cos(self.heading), math.sin(self.heading)])
        side = np.array([-self.dir[1], self.dir[0]])
        jitter = self.rng.uniform(-self.SIDE_JITTER, self.SIDE_JITTER)
        self.start = self.center + side * jitter - self.dir * self.HALF_PATH
        self.s = 0.0
        self.flying = True
        self.obj.visible = True

    @property
    def xz(self):
        return self.start + self.dir * self.s

    def update(self, dt, day_phase):
        if day_phase < self.last_phase:
            self._plan_day(0.0)
        self.last_phase = day_phase

        if not self.flying:
            if not self.schedule or day_phase < self.schedule[0]:
                return
            self.schedule.pop(0)
            self._new_pass()

        self.s += self.SPEED * dt
        if self.s > 2 * self.HALF_PATH:
            self.flying = False
            self.obj.visible = False
            return
        x, z = self.xz
        yaw = math.degrees(math.atan2(-self.dir[1], self.dir[0]))
        self.obj.set_pose(float(x), self.ALTITUDE, float(z), yaw)


MINIMAP_BG = (34, 58, 38, 200)
MINIMAP_ROAD = (150, 150, 150, 255)
MINIMAP_BUILDING = (214, 196, 160, 255)
MINIMAP_BUILDING_OUTLINE = (90, 80, 60, 255)
MINIMAP_BORDER = (255, 255, 255, 200)


class Minimap:

    def __init__(self, buildings, roads, widths, bounds, asphalt=(), size=220):
        x0, z0, x1, z1 = bounds
        span = max(x1 - x0, z1 - z0, 1.0)
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        self.x0, self.z0, self.span, self.size = cx - span / 2, cz - span / 2, span, size

        img = Image.new("RGBA", (size, size), MINIMAP_BG)
        draw = ImageDraw.Draw(img)
        pixels_per_metre = size / span
        for road in roads:
            points = [self.to_px(x, z) for x, z in road["points"]]
            if len(points) >= 2:
                line_width = max(1, int(widths.get(road.get("kind"), 3.0) * pixels_per_metre))
                draw.line(points, fill=MINIMAP_ROAD, width=line_width)
        for ring in asphalt:
            draw.polygon([self.to_px(x, z) for x, z in ring], fill=MINIMAP_ROAD)
        for ring in buildings:
            points = [self.to_px(x, z) for x, z in ring]
            if len(points) >= 3:
                draw.polygon(points, fill=MINIMAP_BUILDING, outline=MINIMAP_BUILDING_OUTLINE)
        draw.rectangle([0, 0, size - 1, size - 1], outline=MINIMAP_BORDER, width=2)
        self.texture = Texture(np.asarray(img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)))

    def to_px(self, x, z):
        pixels_per_metre = self.size / self.span
        return (float(x) - self.x0) * pixels_per_metre, (float(z) - self.z0) * pixels_per_metre

    def draw(self, overlay, w, h, pos, front, plane_xz=None, margin=20):
        left, top, _, _ = overlay.draw_at(self.texture, w, h, anchor="topleft", margin=margin)
        size = self.size

        def dot(px, py, radius, color):
            if 0 <= px <= size and 0 <= py <= size:
                overlay.fill_rect(left + px - radius, top + py - radius, 2 * radius, 2 * radius, color, w, h)

        if plane_xz is not None:
            dot(*self.to_px(*plane_xz), 3, (1.0, 1.0, 1.0, 0.95))

        px, py = (min(max(v, 0.0), size) for v in self.to_px(pos[0], pos[2]))
        fx, fz = float(front[0]), float(front[2])
        front_len = math.hypot(fx, fz) or 1.0
        for i in range(1, 5):
            dot(px + fx / front_len * 4 * i, py + fz / front_len * 4 * i, 1.5, (1.0, 0.9, 0.2, 0.95))
        dot(px, py, 4, (0, 0, 0, 0.8))
        dot(px, py, 3, (1.0, 0.25, 0.2, 1.0))
        return size + margin
