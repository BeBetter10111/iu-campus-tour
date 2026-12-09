import numpy as np

import config
from graphics import math3d as m3d

WORLD_UP = np.array([0.0, 1.0, 0.0], dtype=np.float32)

MIN_LIGHT_ELEVATION = 16.0
SUNSET_COLOR = np.array((1.0, 0.55, 0.30), dtype=np.float32)
MOON_COLOR = np.array((0.30, 0.36, 0.50), dtype=np.float32)
NIGHT_AMBIENT = np.array((0.24, 0.27, 0.38), dtype=np.float32)

SUN_ARC = 52.0
SUN_ARC_OFFSET = 8.0
SHADOW_NEAR = 0.1


def _smoothstep(e0, e1, x):
    t = float(np.clip((x - e0) / (e1 - e0), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _sun_elevation(phase):
    angle = 2.0 * np.pi * phase
    return float(SUN_ARC * np.sin(angle - 0.5 * np.pi) + SUN_ARC_OFFSET)


def _daylight(sun_elevation):
    return _smoothstep(-6.0, 14.0, sun_elevation)


def _dir(azimuth, elevation):
    az, el = np.radians(azimuth), np.radians(elevation)
    return m3d.normalize([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)])


class DirectionalLight:

    def __init__(self):
        self.phase = float(getattr(config, "DAY_NIGHT_START_PHASE", 0.30)) % 1.0
        self.paused = False
        self.advance(0.0)

        radius = config.SHADOW_RADIUS
        self.texel_world = 2.0 * radius / config.SHADOW_MAP_SIZE
        self.normal_offset = config.SHADOW_NORMAL_OFFSET * self.texel_world
        self.projection = m3d.orthographic(-radius, radius, -radius, radius,
                                           SHADOW_NEAR, 2.0 * config.SHADOW_DISTANCE)
        self.light_space = np.identity(4, dtype=np.float32)
        self._key = None

    def daylight_in(self, seconds):
        if self.paused:
            return self.daylight
        duration = max(1.0, float(getattr(config, "DAY_NIGHT_DURATION", 240.0)))
        return _daylight(_sun_elevation((self.phase + float(seconds) / duration) % 1.0))

    def _update_direction(self):
        self.direction = _dir(self.azimuth, self.elevation)
        forward = -self.direction
        self._right = m3d.normalize(np.cross(forward, WORLD_UP))
        self._up = np.cross(self._right, forward)

    def advance(self, dt):
        if not self.paused:
            duration = max(1.0, float(getattr(config, "DAY_NIGHT_DURATION", 240.0)))
            self.phase = (self.phase + float(dt) / duration) % 1.0

        angle = 2.0 * np.pi * self.phase
        sun_azimuth = float(np.degrees(angle) - 90.0) % 360.0
        sun_elevation = _sun_elevation(self.phase)
        self.sun_elevation = sun_elevation
        self.sun_direction = _dir(sun_azimuth, sun_elevation)

        day = _daylight(sun_elevation)
        low_sun = 1.0 - _smoothstep(2.0, 22.0, sun_elevation)
        self.daylight = day

        if sun_elevation > 0.0:
            brightness = 0.55 + 0.45 * _smoothstep(0.0, 25.0, sun_elevation)
            self.azimuth, self.elevation = sun_azimuth, max(sun_elevation, MIN_LIGHT_ELEVATION)
            color = np.array(config.SUN_COLOR, dtype=np.float32) * config.SUN_INTENSITY * brightness
            color = color * (1.0 - 0.45 * low_sun) + SUNSET_COLOR * (0.30 * low_sun)
        else:
            self.azimuth = (sun_azimuth + 180.0) % 360.0
            self.elevation = float(np.clip(-sun_elevation + 15.0, 25.0, 60.0))
            color = MOON_COLOR.copy()
        self.color = color.astype(np.float32)
        day_ambient = np.array(config.AMBIENT_COLOR, dtype=np.float32)
        self.ambient = (NIGHT_AMBIENT * (1.0 - day) + day_ambient * day).astype(np.float32)

        previous = getattr(self, "direction", None)
        self._update_direction()
        if previous is None or not np.array_equal(previous, self.direction):
            self._key = None

    def update(self, focus):
        focus = np.asarray(focus, dtype=np.float32)
        texel = self.texel_world
        along_right, along_up = float(focus @ self._right), float(focus @ self._up)
        snapped_right = np.floor(along_right / texel) * texel
        snapped_up = np.floor(along_up / texel) * texel
        if (snapped_right, snapped_up) == self._key:
            return False
        self._key = (snapped_right, snapped_up)

        center = (focus + self._right * (snapped_right - along_right)
                  + self._up * (snapped_up - along_up))
        eye = center + self.direction * config.SHADOW_DISTANCE
        self.light_space = self.projection @ m3d.look_at(eye, center, WORLD_UP)
        return True
