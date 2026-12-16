import math

import numpy as np

import config
from graphics import math3d as m3d
from graphics.body_shapes import ellipsoid_arrays, limb_arrays, merge
from scene.scene import NO_CIRCLES

# The body faces +X with +Y up, so its right side is +Z. Swing turns a bone about Z (positive moves a
# hanging limb forward), splay about X (positive moves it toward -Z, the left), twist about Y.
SWING, SPLAY, TWIST = 0, 1, 2

OUTFIT = {
    "skin": (222, 178, 146),
    "hair": (48, 34, 26),
    "shirt": (38, 92, 160),
    "jeans": (46, 60, 92),
    "belt": (32, 26, 22),
    "shoe": (36, 36, 40),
    "sole": (225, 225, 220),
    "eye": (25, 25, 30),
}
COLOR_NAMES = tuple(OUTFIT)
PALETTE_CELL = 8

HIP_HEIGHT = 0.95
THIGH, SHIN = 0.44, 0.42
UPPER_ARM, FOREARM = 0.28, 0.25
# Sole corners (heel, toe) in foot-bone space, used to plant the feet on the ground.
SOLE_POINTS = np.array([[-0.07, -0.07, 0.0, 1.0], [0.17, -0.07, 0.0, 1.0]], np.float32)
MAX_PLANT_RAISE = 0.1
MAX_PLANT_DROP = 0.3


def color_uv(name):
    return (COLOR_NAMES.index(name) + 0.5) / len(COLOR_NAMES), 0.5


def palette_image():
    img = np.zeros((PALETTE_CELL, PALETTE_CELL * len(COLOR_NAMES), 4), np.uint8)
    for i, name in enumerate(COLOR_NAMES):
        img[:, i * PALETTE_CELL:(i + 1) * PALETTE_CELL] = (*OUTFIT[name], 255)
    return img


def _ell(radii, center, color):
    return ellipsoid_arrays(radii, center, color_uv(color))


def _limb(length, r_top, r_bottom, color, top=0.0):
    return limb_arrays(length, r_top, r_bottom, color_uv(color), top=top)


def _pelvis():
    return merge([_ell((0.11, 0.10, 0.165), (0, 0, 0), "jeans"),
                  _ell((0.115, 0.03, 0.17), (0, 0.07, 0), "belt")])


def _torso():
    return merge([_ell((0.105, 0.17, 0.145), (0, 0.14, 0), "shirt"),
                  _ell((0.11, 0.16, 0.185), (0, 0.30, 0), "shirt"),
                  _ell((0.06, 0.06, 0.065), (0, 0.39, -0.18), "shirt"),
                  _ell((0.06, 0.06, 0.065), (0, 0.39, 0.18), "shirt")])


def _head():
    parts = [_limb(0.09, 0.052, 0.048, "skin", top=0.09),
             _ell((0.10, 0.125, 0.09), (0.01, 0.2, 0), "skin"),
             _ell((0.105, 0.085, 0.097), (-0.012, 0.25, 0), "hair"),
             _ell((0.07, 0.10, 0.088), (-0.045, 0.2, 0), "hair"),
             _ell((0.03, 0.035, 0.02), (0.10, 0.18, 0), "skin")]
    for z in (-1.0, 1.0):
        parts.append(_ell((0.012, 0.014, 0.014), (0.093, 0.215, 0.035 * z), "eye"))
        parts.append(_ell((0.02, 0.035, 0.015), (0.0, 0.195, 0.09 * z), "skin"))
    return merge(parts)


def _upper_arm():
    return merge([_limb(UPPER_ARM, 0.048, 0.04, "skin"), _limb(0.13, 0.062, 0.056, "shirt")])


def _forearm():
    return merge([_limb(FOREARM, 0.04, 0.031, "skin"), _ell((0.045, 0.085, 0.024), (0, -0.32, 0), "skin")])


def _thigh():
    return _limb(THIGH, 0.085, 0.06, "jeans")


def _shin():
    return _limb(SHIN, 0.058, 0.045, "jeans")


def _foot():
    return merge([_ell((0.13, 0.05, 0.055), (0.05, -0.02, 0), "shoe"),
                  _ell((0.135, 0.015, 0.057), (0.05, -0.055, 0), "sole")])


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


def body_arrays():
    return [build() for _name, _parent, _offset, build in SKELETON]


def zero_pose():
    return np.zeros((len(SKELETON), 3), np.float32)


def _bone_local(i, angles):
    swing, splay, twist = np.radians(angles[i])
    local = m3d.translate(*SKELETON[i][2])
    if twist:
        local = local @ m3d.rotate_y(twist)
    return local @ m3d.rotate_z(swing) @ m3d.rotate_x(splay)


# World matrices for every bone. plant moves the body up or down so the lowest sole touches feet_y.
def pose_matrices(feet, yaw_deg, angles, plant=False):
    root = m3d.translate(*feet) @ m3d.rotate_y(math.radians(yaw_deg))
    world = []
    for i, (_name, parent, _offset, _build) in enumerate(SKELETON):
        world.append((root if parent < 0 else world[parent]) @ _bone_local(i, angles))
    if plant:
        lowest = min(float((world[f] @ SOLE_POINTS.T)[1].min()) for f in FEET)
        shift = float(np.clip(feet[1] - lowest, -MAX_PLANT_DROP, MAX_PLANT_RAISE))
        for m in world:
            m[1, 3] += shift
    return world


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

    def step(self, dt, velocity_xz, airborne, flying):
        vx, vz = velocity_xz
        raw_speed = math.hypot(vx, vz)
        blend = min(1.0, self.BLEND_RATE * dt)
        self.t += dt
        self.speed += (raw_speed - self.speed) * min(1.0, self.SPEED_SMOOTH * dt)
        self.air += ((1.0 if airborne and not flying else 0.0) - self.air) * blend
        self.fly += ((1.0 if flying else 0.0) - self.fly) * blend

        if raw_speed > self.FACE_MIN_SPEED:
            self.heading = turn_toward(self.heading, heading_of(vx, vz), config.AVATAR_TURN_RATE * dt)

        move = min(1.0, self.speed / self.MOVE_FULL)
        run_top = max(self.RUN_FROM + 1.0, float(config.RUN_SPEED))
        run = float(np.clip((self.speed - self.RUN_FROM) / (run_top - self.RUN_FROM), 0.0, 1.0))
        if not airborne and not flying:
            stride = _lerp(self.STRIDE_WALK, self.STRIDE_RUN, run)
            self.phase = (self.phase + 2.0 * math.pi * self.speed * dt / stride) % (2.0 * math.pi)

        breath = math.sin(2.0 * math.pi * self.t / self.BREATH_PERIOD)
        pose = locomotion_pose(self.phase, move, run, breath)
        pose = _lerp(pose, airborne_pose(), self.air)
        return _lerp(pose, flying_pose(self.t), self.fly)


def build_parts():
    from graphics.mesh import Mesh
    from graphics.texture import Texture
    from scene.scene import DynamicObject

    palette = Texture(palette_image())
    return [DynamicObject(Mesh(*arrays), palette, specular=0.08, shininess=16.0) for arrays in body_arrays()]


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
        for part, model in zip(self.parts, pose_matrices(feet, self.gait.heading, angles,
                                                         plant=not airborne and not flying)):
            part.model = np.ascontiguousarray(model, np.float32)
            part.normal_matrix = np.ascontiguousarray(model[:3, :3], np.float32)
