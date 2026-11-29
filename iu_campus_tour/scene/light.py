import numpy as np

import config
from graphics import math3d as m3d

WORLD_UP = np.array([0.0, 1.0, 0.0], dtype=np.float32)


class DirectionalLight:
    """The sun, with an orthographic shadow frustum that follows the camera."""

    def __init__(self):
        self.color = np.array(config.SUN_COLOR, dtype=np.float32) * config.SUN_INTENSITY
        self.ambient = np.array(config.AMBIENT_COLOR, dtype=np.float32)

        R = config.SHADOW_RADIUS
        self.texel_world = 2.0 * R / config.SHADOW_MAP_SIZE
        self.normal_offset = config.SHADOW_NORMAL_OFFSET * self.texel_world
        self.projection = m3d.orthographic(-R, R, -R, R, 0.1, 2.0 * config.SHADOW_DISTANCE)
        self.light_space = np.identity(4, dtype=np.float32)
        self.set_angles(config.SUN_AZIMUTH, config.SUN_ELEVATION)

    def set_angles(self, azimuth, elevation):
        """Point the sun (degrees); elevation is kept between 5 and 89 degrees."""
        self.azimuth = azimuth % 360.0
        self.elevation = min(max(elevation, 5.0), 89.0)
        az, el = np.radians(self.azimuth), np.radians(self.elevation)
        self.direction = m3d.normalize([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)])
        f = -self.direction
        self._right = m3d.normalize(np.cross(f, WORLD_UP))
        self._up = np.cross(self._right, f)
        self._key = None          # force the shadow frustum to be rebuilt

    def update(self, focus):
        """Re-centre the shadow frustum on `focus`; returns True if it moved.

        The centre snaps to whole shadow-map texels so shadows do not shimmer."""
        focus = np.asarray(focus, dtype=np.float32)
        t = self.texel_world
        cr, cu = float(focus @ self._right), float(focus @ self._up)
        sr, su = np.floor(cr / t) * t, np.floor(cu / t) * t
        if (sr, su) == self._key:
            return False
        self._key = (sr, su)

        center = focus + self._right * (sr - cr) + self._up * (su - cu)
        eye = center + self.direction * config.SHADOW_DISTANCE
        self.light_space = self.projection @ m3d.look_at(eye, center, WORLD_UP)
        return True
