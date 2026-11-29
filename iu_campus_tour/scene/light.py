import numpy as np

import config
from graphics import math3d as m3d

WORLD_UP = np.array([0.0, 1.0, 0.0], dtype=np.float32)

MIN_LIGHT_ELEVATION = 16.0                                        # degrees
SUNSET_COLOR = np.array((1.0, 0.55, 0.30), dtype=np.float32)
MOON_COLOR = np.array((0.30, 0.36, 0.50), dtype=np.float32)
NIGHT_AMBIENT = np.array((0.24, 0.27, 0.38), dtype=np.float32)


def _smoothstep(e0, e1, x):
    t = float(np.clip((x - e0) / (e1 - e0), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _dir(azimuth, elevation):
    az, el = np.radians(azimuth), np.radians(elevation)
    return m3d.normalize([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)])


class DirectionalLight:
    def __init__(self):
        self.phase = float(getattr(config, "DAY_NIGHT_START_PHASE", 0.30)) % 1.0
        self.paused = False             # T key: freeze the day/night clock
        self.daylight = 1.0
        self.sun_elevation = float(config.SUN_ELEVATION)
        self.azimuth = float(config.SUN_AZIMUTH)
        self.elevation = float(config.SUN_ELEVATION)
        self.direction = np.zeros(3, dtype=np.float32)
        self.sun_direction = _dir(self.azimuth, self.elevation)   # real sun (may be below the horizon)
        self._right = self._up = None
        self._update_direction()
        self.color = np.array(config.SUN_COLOR, dtype=np.float32) * config.SUN_INTENSITY
        self.ambient = np.array(config.AMBIENT_COLOR, dtype=np.float32)
        self.advance(0.0)

        R = config.SHADOW_RADIUS
        self.texel_world = 2.0 * R / config.SHADOW_MAP_SIZE
        self.normal_offset = config.SHADOW_NORMAL_OFFSET * self.texel_world
        self.projection = m3d.orthographic(-R, R, -R, R, 0.1, 2.0 * config.SHADOW_DISTANCE)

        self.light_space = np.identity(4, dtype=np.float32)    
        self._key = None

    def _update_direction(self):
        self.direction = _dir(self.azimuth, self.elevation)
        f = -self.direction
        self._right = m3d.normalize(np.cross(f, WORLD_UP))
        self._up = np.cross(self._right, f)

    def set_angles(self, azimuth, elevation):
        """Move the sun; the shadow map is rebuilt on the next update()."""
        self.azimuth = float(azimuth) % 360.0
        self.elevation = float(np.clip(elevation, 5.0, 89.0))   # keep the sun above the horizon
        self._update_direction()
        self.sun_direction = self.direction.copy()
        self._key = None

    def advance(self, dt):
        """Move the day/night clock by ``dt`` seconds and update light direction and colours.

        Day: the sun lights the scene (kept at least MIN_LIGHT_ELEVATION above the horizon so
        shadows never stretch to infinity). Night: a dim bluish moon high in the opposite sky
        takes over, so the campus stays readable instead of turning black; the swap happens
        while both lights are faded out around sunset/sunrise, so there is no visible jump.
        """
        if not self.paused:
            duration = max(1.0, float(getattr(config, "DAY_NIGHT_DURATION", 240.0)))
            self.phase = (self.phase + float(dt) / duration) % 1.0

        angle = 2.0 * np.pi * self.phase
        sun_az = float(config.SUN_AZIMUTH + np.degrees(angle)) % 360.0
        sun_el = float(52.0 * np.sin(angle - 0.5 * np.pi) + 8.0)    # -44 deg (midnight) .. 60 deg (noon)
        self.sun_elevation = sun_el
        self.sun_direction = _dir(sun_az, sun_el)

        day = _smoothstep(-6.0, 14.0, sun_el)                      # 0 = night, 1 = full day
        low_sun = 1.0 - _smoothstep(2.0, 22.0, sun_el)             # warm light near the horizon
        self.daylight = day

        if sun_el > 0.0:
            # Twilight sun is about as bright as the moon, so the hand-over at the horizon is soft.
            k = 0.55 + 0.45 * _smoothstep(0.0, 25.0, sun_el)
            self.azimuth, self.elevation = sun_az, max(sun_el, MIN_LIGHT_ELEVATION)
            color = np.array(config.SUN_COLOR, dtype=np.float32) * config.SUN_INTENSITY * k
            color = color * (1.0 - 0.45 * low_sun) + SUNSET_COLOR * (0.30 * low_sun)
        else:
            self.azimuth = (sun_az + 180.0) % 360.0
            self.elevation = float(np.clip(-sun_el + 15.0, 25.0, 60.0))
            color = MOON_COLOR.copy()
        self.color = color.astype(np.float32)
        self.ambient = (NIGHT_AMBIENT * (1.0 - day)
                        + np.array(config.AMBIENT_COLOR, dtype=np.float32) * day).astype(np.float32)

        self._update_direction()
        self._key = None

    @property
    def time_label(self):
        hours = int((self.phase * 24.0) % 24.0)
        minutes = int(((self.phase * 24.0) % 1.0) * 60.0)
        return f"{hours:02d}:{minutes:02d}"

    def update(self, focus):
        focus = np.asarray(focus, dtype=np.float32)
        t = self.texel_world
        cr = float(focus @ self._right)   
        cu = float(focus @ self._up)      
        sr, su = np.floor(cr / t) * t, np.floor(cu / t) * t   

        key = (sr, su)
        if key == self._key:              
            return False
        self._key = key

        center = focus + self._right * (sr - cr) + self._up * (su - cu)
        eye = center + self.direction * config.SHADOW_DISTANCE   
        view = m3d.look_at(eye, center, WORLD_UP)
        self.light_space = self.projection @ view
        return True