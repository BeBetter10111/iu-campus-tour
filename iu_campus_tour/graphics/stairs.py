import math

import numpy as np

from graphics.fence import oriented_box
from graphics.roads import merge_meshes

RISER = 0.15
TREAD = 0.35
LANDING = 0.9


class Stair:

    def __init__(self, center, normal, width, lift):
        self.c = np.asarray(center, dtype=np.float64)
        self.n = np.asarray(normal, dtype=np.float64)
        self.d = np.array([self.n[1], -self.n[0]])
        self.width = float(width)
        self.lift = float(lift)
        self.steps = max(1, int(round(lift / RISER)))
        self.riser = lift / self.steps
        self.depth = LANDING + (self.steps - 1) * TREAD

    def _bounds(self, j):
        if j == 0:
            return -0.02, LANDING
        return LANDING + (j - 1) * TREAD, LANDING + j * TREAD

    def height_at(self, x, z):
        rel = np.array([x, z]) - self.c
        a, s = float(rel @ self.d), float(rel @ self.n)
        if abs(a) > self.width / 2 or s < 0.0 or s > self.depth:
            return 0.0
        step = 0 if s < LANDING else 1 + int((s - LANDING) / TREAD)
        return self.lift - min(step, self.steps - 1) * self.riser

    def footprint(self):
        half_width, depth = self.width / 2, self.depth
        corners = ((-half_width, 0), (half_width, 0), (half_width, depth), (-half_width, depth))
        return [tuple(self.c + self.d * a + self.n * s) for a, s in corners]

    def parts(self):
        angle = math.atan2(self.d[1], self.d[0])
        out = []
        for j in range(self.steps):
            s0, s1 = self._bounds(j)
            center = self.c + self.n * (s0 + s1) / 2
            out.append(oriented_box(center[0], center[1], 0.0, self.lift - j * self.riser,
                                    self.width, s1 - s0, angle))
        return out


def stairs_mesh(stairs):
    parts = [p for s in stairs for p in s.parts()]
    return merge_meshes(parts)
