import math

import numpy as np

import config
from graphics.body_shapes import ellipsoid_arrays, limb_arrays, merge
from scene.scene import NO_CIRCLES

# The body faces +X with +Y up, so its right side is +Z. Swing turns a bone about Z (positive moves a
# hanging limb forward), splay about X (positive moves it toward -Z, the left), twist about Y.
SWING, SPLAY, TWIST = 0, 1, 2

COLOR_NAMES = ("skin", "hair", "shirt", "jeans", "belt", "shoe", "sole", "eye")
# Outfit 0 is the player; the rest dress the pedestrians. Colours follow COLOR_NAMES.
OUTFITS = [
    ((222, 178, 146), (48, 34, 26), (38, 92, 160), (46, 60, 92), (32, 26, 22), (36, 36, 40), (225, 225, 220), (25, 25, 30)),
    ((236, 196, 164), (22, 18, 16), (235, 235, 232), (40, 44, 58), (30, 28, 26), (240, 240, 240), (200, 200, 196), (25, 25, 30)),
    ((198, 150, 112), (30, 24, 20), (190, 50, 55), (70, 70, 76), (28, 24, 20), (52, 44, 38), (210, 205, 195), (25, 25, 30)),
    ((228, 186, 152), (90, 60, 36), (60, 140, 90), (170, 150, 115), (60, 42, 30), (90, 62, 40), (60, 50, 40), (25, 25, 30)),
    ((176, 128, 92), (18, 16, 14), (240, 200, 70), (35, 38, 48), (25, 25, 25), (230, 230, 230), (230, 230, 225), (25, 25, 30)),
    ((232, 190, 158), (12, 12, 14), (120, 80, 160), (28, 30, 36), (20, 20, 20), (28, 28, 30), (180, 180, 176), (25, 25, 30)),
    ((214, 168, 130), (60, 40, 28), (30, 40, 70), (150, 155, 165), (40, 34, 28), (120, 40, 40), (225, 220, 210), (25, 25, 30)),
]
PALETTE_CELL = 8

HIP_HEIGHT = 0.95
THIGH, SHIN = 0.44, 0.42
UPPER_ARM, FOREARM = 0.28, 0.25
# Sole corners (heel, toe) in foot-bone space, used to plant the feet on the ground.
SOLE_POINTS = np.array([[-0.07, -0.07, 0.0, 1.0], [0.17, -0.07, 0.0, 1.0]], np.float32)
MAX_PLANT_RAISE = 0.1
MAX_PLANT_DROP = 0.3


# Palette rows are outfits, columns are COLOR_NAMES.
def color_uv(name, outfit=0):
    return (COLOR_NAMES.index(name) + 0.5) / len(COLOR_NAMES), (outfit + 0.5) / len(OUTFITS)


def palette_image():
    img = np.zeros((PALETTE_CELL * len(OUTFITS), PALETTE_CELL * len(COLOR_NAMES), 4), np.uint8)
    for row, colors in enumerate(OUTFITS):
        for col, color in enumerate(colors):
            img[row * PALETTE_CELL:(row + 1) * PALETTE_CELL, col * PALETTE_CELL:(col + 1) * PALETTE_CELL] = (*color, 255)
    return img


def _ell(radii, center, color, outfit):
    return ellipsoid_arrays(radii, center, color_uv(color, outfit))


def _limb(length, r_top, r_bottom, color, outfit, top=0.0):
    return limb_arrays(length, r_top, r_bottom, color_uv(color, outfit), top=top)


def _pelvis(o):
    return merge([_ell((0.11, 0.10, 0.165), (0, 0, 0), "jeans", o),
                  _ell((0.115, 0.03, 0.17), (0, 0.07, 0), "belt", o)])


def _torso(o):
    return merge([_ell((0.105, 0.17, 0.145), (0, 0.14, 0), "shirt", o),
                  _ell((0.11, 0.16, 0.185), (0, 0.30, 0), "shirt", o),
                  _ell((0.06, 0.06, 0.065), (0, 0.39, -0.18), "shirt", o),
                  _ell((0.06, 0.06, 0.065), (0, 0.39, 0.18), "shirt", o)])


def _head(o):
    parts = [_limb(0.09, 0.052, 0.048, "skin", o, top=0.09),
             _ell((0.10, 0.125, 0.09), (0.01, 0.2, 0), "skin", o),
             _ell((0.105, 0.085, 0.097), (-0.012, 0.25, 0), "hair", o),
             _ell((0.07, 0.10, 0.088), (-0.045, 0.2, 0), "hair", o),
             _ell((0.03, 0.035, 0.02), (0.10, 0.18, 0), "skin", o)]
    for z in (-1.0, 1.0):
        parts.append(_ell((0.012, 0.014, 0.014), (0.093, 0.215, 0.035 * z), "eye", o))
        parts.append(_ell((0.02, 0.035, 0.015), (0.0, 0.195, 0.09 * z), "skin", o))
    return merge(parts)


def _upper_arm(o):
    return merge([_limb(UPPER_ARM, 0.048, 0.04, "skin", o), _limb(0.13, 0.062, 0.056, "shirt", o)])


def _forearm(o):
    return merge([_limb(FOREARM, 0.04, 0.031, "skin", o), _ell((0.045, 0.085, 0.024), (0, -0.32, 0), "skin", o)])


def _thigh(o):
    return _limb(THIGH, 0.085, 0.06, "jeans", o)


def _shin(o):
    return _limb(SHIN, 0.058, 0.045, "jeans", o)


def _foot(o):
    return merge([_ell((0.13, 0.05, 0.055), (0.05, -0.02, 0), "shoe", o),
                  _ell((0.135, 0.015, 0.057), (0.05, -0.055, 0), "sole", o)])


# name, parent, joint offset from the parent joint, mesh builder.
SKELETON = [
    ("pelvis", -1, (0, HIP_HEIGHT, 0), _pelvis),
    ("spine", 0, (0, 0.05, 0), _torso),
    ("head", 1, (0, 0.46, 0), _head),
    ("upper_arm_l", 1, (0, 0.39, -0.20), _upper_arm),
    ("forearm_l", 3, (0, -UPPER_ARM, 0), _forearm),
    ("upper_arm_r", 1, (0, 0.39, 0.20), _upper_arm),
    ("forearm_r", 5, (0, -UPPER_ARM, 0), _forearm),
    ("thigh_l", 0, (0, -0.03, -0.095), _thigh),
    ("shin_l", 7, (0, -THIGH, 0), _shin),
    ("foot_l", 8, (0, -SHIN, 0), _foot),
    ("thigh_r", 0, (0, -0.03, 0.095), _thigh),
    ("shin_r", 10, (0, -THIGH, 0), _shin),
    ("foot_r", 11, (0, -SHIN, 0), _foot),
]
BONE = {name: i for i, (name, *_rest) in enumerate(SKELETON)}
FEET = (BONE["foot_l"], BONE["foot_r"])
# Side sign: +1 for left limbs, -1 for right, so "outward" splay is positive * side.
SIDES = (("l", 1.0), ("r", -1.0))


def body_arrays(outfit=0):
    return [build(outfit) for _name, _parent, _offset, build in SKELETON]


def zero_pose():
    return np.zeros((len(SKELETON), 3), np.float32)


BONE_OFFSETS = np.array([offset for _name, _parent, offset, _build in SKELETON], np.float32)
BONE_PARENTS = [parent for _name, parent, _offset, _build in SKELETON]


def _rotations(axis, radians):
    c, s = np.cos(radians), np.sin(radians)
    m = np.zeros(radians.shape + (4, 4), np.float32)
    m[..., 3, 3] = 1.0
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    keep = 3 - a - b
    m[..., keep, keep] = 1.0
    m[..., a, a], m[..., a, b] = c, -s
    m[..., b, a], m[..., b, b] = s, c
    return m


# Every bone of every body at once: feet (N, 3), yaw_deg (N,), angles (N, bones, 3) -> (N, bones, 4, 4).
# Each bone is offset @ twist(Y) @ swing(Z) @ splay(X), chained onto its parent.
def pose_matrices_batch(feet, yaw_deg, angles, plant=False):
    feet = np.asarray(feet, np.float32).reshape(-1, 3)
    radians = np.radians(np.asarray(angles, np.float32).reshape(len(feet), len(SKELETON), 3))
    local = (_rotations("y", radians[..., 2]) @ _rotations("z", radians[..., 0])
             @ _rotations("x", radians[..., 1]))
    local[..., :3, 3] = BONE_OFFSETS
    root = _rotations("y", np.radians(np.asarray(yaw_deg, np.float32).reshape(-1)))
    root[:, :3, 3] = feet
    world = np.empty_like(local)
    for i, parent in enumerate(BONE_PARENTS):
        world[:, i] = (root if parent < 0 else world[:, parent]) @ local[:, i]
    if plant:
        sole_y = np.einsum("nfj,pj->nfp", world[:, list(FEET), 1, :], SOLE_POINTS)
        shift = np.clip(feet[:, 1] - sole_y.reshape(len(feet), -1).min(axis=1), -MAX_PLANT_DROP, MAX_PLANT_RAISE)
        world[:, :, 1, 3] += shift[:, None]
    return world


# World matrices for every bone. plant moves the body up or down so the lowest sole touches feet_y.
def pose_matrices(feet, yaw_deg, angles, plant=False):
    return list(pose_matrices_batch([feet], [yaw_deg], [angles], plant)[0])


def apply_pose(parts, matrices):
    for part, model in zip(parts, matrices):
        part.model = np.ascontiguousarray(model, np.float32)
        part.normal_matrix = np.ascontiguousarray(model[:3, :3], np.float32)


# The whole body in the idle pose as one mesh, feet at y=0: the cheap stand-in for distant figures.
def standing_arrays(outfit=0):
    matrices = pose_matrices((0.0, 0.0, 0.0), 0.0, locomotion_pose(0.0, 0.0, 0.0, 0.0), plant=True)
    parts = []
    for model, (vertices, indices) in zip(matrices, body_arrays(outfit)):
        moved = vertices.copy()
        moved[:, :3] = vertices[:, :3] @ model[:3, :3].T + model[:3, 3]
        moved[:, 3:6] = vertices[:, 3:6] @ model[:3, :3].T
        parts.append((moved, indices))
    return merge(parts)


def _lerp(a, b, t):
    return a + (b - a) * t


def _set(pose, name, swing=0.0, splay=0.0, twist=0.0):
    pose[BONE[name]] = (swing, splay, twist)


def locomotion_pose(phase, move, run, breath):
    pose = zero_pose()
    rest = 1.0 - move
    for side, sign in SIDES:
        leg_phase = phase if side == "l" else phase + math.pi
        stride = math.sin(leg_phase)
        thigh = _lerp(26.0, 50.0, run) * stride * move
        # The knee folds while the leg swings forward (cos > 0) and stays nearly straight in stance.
        knee = -(_lerp(4.0, 12.0, run) + _lerp(45.0, 95.0, run) * max(0.0, math.cos(leg_phase))) * move - 3.0 * rest
        foot = -(thigh + knee) * 0.75 + 3.0 * rest
        _set(pose, f"thigh_{side}", thigh, 2.0 * sign)
        _set(pose, f"shin_{side}", knee)
        _set(pose, f"foot_{side}", foot)

        arm = -_lerp(18.0, 50.0, run) * stride * move + 1.5 * breath * rest
        splay = (_lerp(5.0, 10.0, run) * move + (6.0 + 1.0 * breath) * rest) * sign
        elbow = _lerp(12.0, 85.0, run) * move + 8.0 * rest
        _set(pose, f"upper_arm_{side}", arm, splay)
        _set(pose, f"forearm_{side}", elbow)

    twist = _lerp(5.0, 9.0, run) * math.sin(phase) * move
    _set(pose, "pelvis", 0.0, 0.0, -0.5 * twist)
    _set(pose, "spine", -_lerp(4.0, 14.0, run) * move + 0.8 * breath * rest, 0.0, twist)
    _set(pose, "head", _lerp(2.0, 9.0, run) * move, 0.0, -0.5 * twist)
    return pose


def airborne_pose():
    pose = zero_pose()
    _set(pose, "thigh_l", 40.0, 3.0)
    _set(pose, "shin_l", -70.0)
    _set(pose, "foot_l", 25.0)
    _set(pose, "thigh_r", -15.0, -3.0)
    _set(pose, "shin_r", -40.0)
    _set(pose, "foot_r", 30.0)
    _set(pose, "upper_arm_l", -25.0, 25.0)
    _set(pose, "forearm_l", 50.0)
    _set(pose, "upper_arm_r", 20.0, -25.0)
    _set(pose, "forearm_r", 50.0)
    _set(pose, "spine", -6.0)
    return pose


def flying_pose(t):
    pose = zero_pose()
    drift = math.sin(t * 1.5)
    for side, sign in SIDES:
        _set(pose, f"thigh_{side}", -8.0 + 3.0 * drift * sign, 4.0 * sign)
        _set(pose, f"shin_{side}", -25.0)
        _set(pose, f"foot_{side}", 30.0)
        _set(pose, f"upper_arm_{side}", 5.0, (35.0 + 4.0 * drift) * sign)
        _set(pose, f"forearm_{side}", 20.0)
    _set(pose, "spine", -4.0)
    return pose


def heading_of(dx, dz):
    return math.degrees(math.atan2(-dz, dx))


def turn_toward(current, target, max_step):
    diff = (target - current + 180.0) % 360.0 - 180.0
    return current + max(-max_step, min(max_step, diff))


class Gait:
    SPEED_SMOOTH = 12.0
    BLEND_RATE = 8.0
    # Speeds (m/s): below MOVE_FULL the legs are still blending in; run blending spans RUN_FROM..RUN_SPEED.
    MOVE_FULL = 1.5
    RUN_FROM = 3.0
    STRIDE_WALK, STRIDE_RUN = 1.6, 4.6
    FACE_MIN_SPEED = 0.5
    BREATH_PERIOD = 4.0

    def __init__(self, heading=0.0):
        self.heading = heading
        self.phase = 0.0
        self.speed = 0.0
        self.air = 0.0
        self.fly = 0.0
        self.t = 0.0

    # heading (degrees) overrides turning toward the velocity, for bodies that steer themselves.
    def step(self, dt, velocity_xz, airborne, flying, heading=None):
        vx, vz = velocity_xz
        raw_speed = math.hypot(vx, vz)
        blend = min(1.0, self.BLEND_RATE * dt)
        self.t += dt
        self.speed += (raw_speed - self.speed) * min(1.0, self.SPEED_SMOOTH * dt)
        self.air += ((1.0 if airborne and not flying else 0.0) - self.air) * blend
        self.fly += ((1.0 if flying else 0.0) - self.fly) * blend

        if heading is not None:
            self.heading = heading
        elif raw_speed > self.FACE_MIN_SPEED:
            self.heading = turn_toward(self.heading, heading_of(vx, vz), config.AVATAR_TURN_RATE * dt)

        move = min(1.0, self.speed / self.MOVE_FULL)
        run_top = max(self.RUN_FROM + 1.0, float(config.RUN_SPEED))
        run = float(np.clip((self.speed - self.RUN_FROM) / (run_top - self.RUN_FROM), 0.0, 1.0))
        if not airborne and not flying:
            stride = _lerp(self.STRIDE_WALK, self.STRIDE_RUN, run)
            self.phase = (self.phase + 2.0 * math.pi * self.speed * dt / stride) % (2.0 * math.pi)

        breath = math.sin(2.0 * math.pi * self.t / self.BREATH_PERIOD)
        pose = locomotion_pose(self.phase, move, run, breath)
        # Blends below this weight are skipped: walkers never jump or fly, and this runs for every one.
        if self.air > 1e-4:
            pose = _lerp(pose, airborne_pose(), self.air)
        if self.fly > 1e-4:
            pose = _lerp(pose, flying_pose(self.t), self.fly)
        return pose


# palette and mesh_cache let many bodies share one texture and one Mesh per (outfit, bone).
def build_parts(outfit=0, palette=None, mesh_cache=None):
    from graphics.mesh import Mesh
    from graphics.texture import Texture
    from scene.scene import DynamicObject

    palette = palette or Texture(palette_image())
    cache = mesh_cache if mesh_cache is not None else {}
    if (outfit, "bones") not in cache:
        cache[(outfit, "bones")] = [Mesh(*arrays) for arrays in body_arrays(outfit)]
    return [DynamicObject(mesh, palette, specular=0.08, shininess=16.0) for mesh in cache[(outfit, "bones")]]


# An Entity (see scene.scene.Entity): the player's body, shown in the third-person view.
class Avatar:
    culled = False
    # Position jumps longer than this in one frame (respawn, teleport) don't count as walking.
    TELEPORT_DISTANCE = 3.0

    def __init__(self, camera, player, parts=None):
        self.camera, self.player = camera, player
        self.parts = list(parts) if parts is not None else build_parts()
        self.gait = Gait()
        self._last = None
        self._visible = True
        self.visible = False

    @property
    def visible(self):
        return self._visible

    @visible.setter
    def visible(self, value):
        value = bool(value)
        if value and not self._visible:
            self._last = None
            front = self.camera.front
            self.gait.heading = heading_of(float(front[0]), float(front[2]))
        self._visible = value
        for part in self.parts:
            part.visible = value

    @property
    def moving(self):
        return self._visible

    def drawables(self):
        return self.parts

    def map_marker(self):
        return None

    # The body follows the player, so it must never block the player's own collision checks.
    def circles(self):
        return NO_CIRCLES

    def update(self, dt, tick):
        if not self._visible:
            return
        pos = np.asarray(self.camera.position, np.float32)
        velocity = (0.0, 0.0)
        if self._last is not None and dt > 0.0:
            dx, dz = float(pos[0] - self._last[0]), float(pos[2] - self._last[2])
            if math.hypot(dx, dz) < self.TELEPORT_DISTANCE:
                velocity = (dx / dt, dz / dt)
        self._last = pos.copy()

        flying = bool(getattr(self.camera, "fly_mode", False))
        airborne = getattr(self.player, "jump_velocity", 0.0) != 0.0
        angles = self.gait.step(dt, velocity, airborne, flying)
        feet = (float(pos[0]), float(pos[1]) - config.EYE_HEIGHT, float(pos[2]))
        apply_pose(self.parts, pose_matrices(feet, self.gait.heading, angles, plant=not airborne and not flying))
