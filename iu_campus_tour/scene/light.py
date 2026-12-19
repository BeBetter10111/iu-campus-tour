from datetime import datetime

import numpy as np

import config
from graphics import math3d as m3d


MIN_LIGHT_ELEVATION = 16.0
SUNSET_COLOR = np.array((1.0, 0.55, 0.30), dtype=np.float32)
MOON_COLOR = np.array((0.30, 0.36, 0.50), dtype=np.float32)
NIGHT_AMBIENT = np.array((0.24, 0.27, 0.38), dtype=np.float32)

SECONDS_PER_DAY = 86400.0

SUN_ARC = 52.0
SUN_ARC_OFFSET = 8.0


def _smoothstep(e0, e1, x):
    t = float(np.clip((x - e0) / (e1 - e0), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _sun_elevation(phase):
    angle = 2.0 * np.pi * phase
    return float(SUN_ARC * np.sin(angle - 0.5 * np.pi) + SUN_ARC_OFFSET)


def _daylight(sun_elevation):
    return _smoothstep(-6.0, 14.0, sun_elevation)


def clock_phase(moment):
    seconds = moment.hour * 3600 + moment.minute * 60 + moment.second + moment.microsecond / 1e6
    return seconds / SECONDS_PER_DAY


# Phase 0 is midnight and 0.5 is noon.
def clock_text(phase):
    minutes = int(round((phase % 1.0) * 24 * 60)) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _dir(azimuth, elevation):
    az, el = np.radians(azimuth), np.radians(elevation)
    return m3d.normalize([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)])


class DirectionalLight:

    # now: returns the local time; tests pass a fixed one.
    def __init__(self, real_clock=None, now=datetime.now):
        self.now = now
        self.phase = float(getattr(config, "DAY_NIGHT_START_PHASE", 0.30)) % 1.0
        self.real_clock = getattr(config, "DAY_NIGHT_REAL_CLOCK", False) if real_clock is None else real_clock
        self.paused = False
        self.advance(0.0)

    @property
    def day_seconds(self):
        if self.real_clock:
            return SECONDS_PER_DAY
        return max(1.0, float(getattr(config, "DAY_NIGHT_DURATION", 240.0)))

    @property
    def clock(self):
        return clock_text(self.phase)

    # Switching to real time jumps the sun to the clock; switching back runs fast from where it is.
    def toggle_real_clock(self):
        self.real_clock = not self.real_clock
        if self.real_clock:
            self.phase = clock_phase(self.now())
        self.advance(0.0)
        return self.real_clock

    def daylight_in(self, seconds):
        if self.paused:
            return self.daylight
        return _daylight(_sun_elevation((self.phase + float(seconds) / self.day_seconds) % 1.0))

    def advance(self, dt):
        if not self.paused:
            if self.real_clock:
                self.phase = clock_phase(self.now())
            else:
                self.phase = (self.phase + float(dt) / self.day_seconds) % 1.0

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
        # Shadow maps follow the camera (graphics.cascades); the light only supplies the direction.
        self.direction = _dir(self.azimuth, self.elevation)

