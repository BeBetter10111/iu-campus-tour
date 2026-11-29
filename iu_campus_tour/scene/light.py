import numpy as np

import config
from graphics import math3d as m3d

WORLD_UP = np.array([0.0, 1.0, 0.0], dtype=np.float32)


class DirectionalLight:
    def __init__(self):
        self.phase = float(getattr(config, "DAY_NIGHT_START_PHASE", 0.30)) % 1.0
        self.azimuth = float(config.SUN_AZIMUTH)
        self.elevation = float(config.SUN_ELEVATION)
        self.direction = np.zeros(3, dtype=np.float32)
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
        az, el = np.radians(self.azimuth), np.radians(self.elevation)
        self.direction = m3d.normalize([np.cos(el) * np.cos(az),
                                        np.sin(el),
                                        np.cos(el) * np.sin(az)])
        f = -self.direction
        self._right = m3d.normalize(np.cross(f, WORLD_UP))
        self._up = np.cross(self._right, f)

    def set_angles(self, azimuth, elevation):
        """Move the sun; the shadow map is rebuilt on the next update()."""
        self.azimuth = float(azimuth) % 360.0
        self.elevation = float(np.clip(elevation, 5.0, 89.0))   # keep the sun above the horizon
        self._update_direction()
        self._key = None

    def advance(self, dt):
        duration = max(1.0, float(getattr(config, "DAY_NIGHT_DURATION", 240.0)))
        self.phase = (self.phase + float(dt) / duration) % 1.0

        angle = 2.0 * np.pi * self.phase
        self.azimuth = float(config.SUN_AZIMUTH + np.degrees(angle)) % 360.0
        self.elevation = float(52.0 * np.sin(angle - 0.5 * np.pi) + 8.0)

        daylight = float(np.clip((np.sin(angle - 0.5 * np.pi) + 0.15) / 1.15, 0.0, 1.0))
        dawn_dusk = float(np.clip(1.0 - abs(np.sin(angle - 0.5 * np.pi)) * 1.8, 0.0, 1.0))
        self.color = np.array(config.SUN_COLOR, dtype=np.float32)
        self.color *= config.SUN_INTENSITY * (0.08 + 0.92 * daylight)
        if dawn_dusk > 0.0:
            sunset = np.array((1.0, 0.52, 0.28), dtype=np.float32)
            self.color = self.color * (1.0 - dawn_dusk * 0.35) + sunset * dawn_dusk * 0.25
        night = np.array((0.10, 0.13, 0.22), dtype=np.float32)
        self.ambient = night * (1.0 - daylight) + np.array(config.AMBIENT_COLOR, dtype=np.float32) * daylight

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