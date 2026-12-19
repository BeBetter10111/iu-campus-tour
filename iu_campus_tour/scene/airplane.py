import math

import numpy as np

import config
from graphics.mesh import Mesh, box_arrays
from graphics.roads import merge_meshes
from graphics.texture import Texture
from scene.scene import NO_CIRCLES, DynamicObject, MapMarker

AIRPLANE_COLOR = (235, 238, 242)
MARKER_COLOR = (1.0, 1.0, 1.0, 0.95)
MARKER_RADIUS = 3


def airplane_mesh():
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


# An Entity (see scene.scene.Entity): flies a few straight passes over the campus each day.
class Airplane:
    ALTITUDE = 60.0
    SPEED = 30.0
    HALF_PATH = 900.0
    TURN_PER_PASS = 137.0
    SIDE_JITTER = 80.0
    PASSES_PER_DAY = (2, 3)

    culled = False

    def __init__(self, center=(0.0, 0.0), start_phase=0.0, obj=None, rng=None):
        self.obj = obj or DynamicObject(airplane_mesh(), Texture.solid(AIRPLANE_COLOR),
                                        specular=0.5, shininess=64.0)
        self.center = np.asarray(center, np.float64)
        self.rng = rng or np.random.default_rng()
        self.heading = float(self.rng.uniform(0, 2 * math.pi))
        self.flying = False
        self.obj.visible = False
        self.last_phase = start_phase
        self.day_seconds = config.DAY_NIGHT_DURATION
        self._plan_day(start_phase)

    @property
    def moving(self):
        return self.flying

    def drawables(self):
        return [self.obj]

    def map_marker(self):
        if not self.flying:
            return None
        x, z = self.xz
        return MapMarker(float(x), float(z), MARKER_RADIUS, MARKER_COLOR)

    def circles(self):
        return NO_CIRCLES

    @property
    def _pass_phase(self):
        return 2 * self.HALF_PATH / self.SPEED / max(1.0, float(self.day_seconds))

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

    def update(self, dt, tick):
        day_phase = tick.day_phase
        if tick.day_seconds != self.day_seconds:
            # The clock switched between real time and the fast cycle: re-plan from where the sun is now.
            self.day_seconds = tick.day_seconds
            self._plan_day(day_phase)
        elif day_phase < self.last_phase:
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
