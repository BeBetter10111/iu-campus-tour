import math
from typing import NamedTuple

import numpy as np

import config
from scene.skybox import sky_tint


class WeatherParams(NamedTuple):
    cloud: float        # 0..1: how much the sky and sunlight are dimmed and greyed
    fog_density: float  # per metre, for exp(-(density * distance)^2)
    rain: float         # 0..1 share of the rain drops drawn
    snow: float         # 0..1 share of the snowflakes drawn
    wetness: float      # 0..1 sheen on upward-facing surfaces
    storm: float        # 0..1 lightning rate


WEATHERS = {
    "clear": WeatherParams(0.0, 0.0015, 0.0, 0.0, 0.0, 0.0),
    "rain": WeatherParams(0.6, 0.008, 0.6, 0.0, 0.8, 0.0),
    "storm": WeatherParams(0.85, 0.012, 1.0, 0.0, 1.0, 1.0),
    "fog": WeatherParams(0.45, 0.035, 0.0, 0.0, 0.2, 0.0),
    "snow": WeatherParams(0.55, 0.012, 0.0, 1.0, 0.0, 0.0),
}
LABELS = {"clear": "Clear", "rain": "Rain", "storm": "Thunderstorm", "fog": "Fog", "snow": "Snow"}
# Y steps through these; "auto" hands the choice back to the timer.
CYCLE = ("clear", "rain", "storm", "fog", "snow", "auto")

# Lightning: seconds between strikes at full storm, and the flicker shape (time, brightness).
STRIKE_GAP = (4.0, 12.0)
FLASH_KEYS = ((0.0, 0.0), (0.03, 1.0), (0.09, 0.25), (0.15, 0.85), (0.42, 0.0))
FLASH_LIGHT = np.array((0.75, 0.8, 1.0), np.float32)

CLOUD_LIGHT_LOSS = 0.7
CLOUD_SHADOW_LOSS = 0.9
OVERCAST_AMBIENT = np.array((0.42, 0.44, 0.47), np.float32)
FOG_DAY = np.array((0.68, 0.71, 0.74), np.float32)
FOG_NIGHT = np.array((0.05, 0.06, 0.09), np.float32)

# Ground memory, per second at full strength: rain soaks in fast and dries slowly; snow builds up
# and melts slower still, faster under rain. Melting snow leaves the ground wet (slush).
WET_RATE = 1.0 / 20.0
DRY_RATE = 1.0 / 90.0
SNOW_RATE = 1.0 / 60.0
MELT_RATE = 1.0 / 150.0
RAIN_MELT_BOOST = 3.0
MELT_WETNESS = 0.6
FALLING = 0.05


def _blend(a, b, t):
    return WeatherParams(*(x + (y - x) * t for x, y in zip(a, b)))


def flash_envelope(age):
    for (t0, v0), (t1, v1) in zip(FLASH_KEYS, FLASH_KEYS[1:]):
        if t0 <= age < t1:
            return v0 + (v1 - v0) * (age - t0) / (t1 - t0)
    return 0.0


class Weather:

    def __init__(self, kind=None, auto=None, rng=None):
        kind = kind or getattr(config, "WEATHER_START", "clear")
        self.kind = kind
        self.auto = getattr(config, "WEATHER_AUTO", True) if auto is None else auto
        self.rng = rng or np.random.default_rng(getattr(config, "WEATHER_SEED", 7))
        self.current = self._start = self.target = WEATHERS[kind]
        self.blend = 1.0
        self.wetness = self.current.wetness
        self.snow_cover = self.current.snow
        self.t = 0.0
        self.flash = 0.0
        self.strikes = 0
        self._strike_age = None
        self._next_strike = self._strike_gap()
        self._next_change = self._change_gap()

    @property
    def label(self):
        return LABELS[self.kind] + (" (auto)" if self.auto else "")

    def _change_gap(self):
        return float(self.rng.uniform(config.WEATHER_AUTO_MIN_SECONDS, config.WEATHER_AUTO_MAX_SECONDS))

    def _strike_gap(self):
        return float(self.rng.uniform(*STRIKE_GAP))

    def set_kind(self, kind):
        if kind == self.kind:
            return
        self.kind = kind
        self._start, self.target, self.blend = self.current, WEATHERS[kind], 0.0

    def cycle(self):
        position = "auto" if self.auto else self.kind
        step = CYCLE[(CYCLE.index(position) + 1) % len(CYCLE)]
        if step == "auto":
            self.auto = True
            self._next_change = self._change_gap()
        else:
            self.auto = False
            self.set_kind(step)
        return self.label

    def _pick_next(self):
        weights = dict(config.WEATHER_WEIGHTS)
        weights.pop(self.kind, None)
        kinds = list(weights)
        p = np.array([weights[k] for k in kinds], float)
        return kinds[int(self.rng.choice(len(kinds), p=p / p.sum()))]

    def update(self, dt):
        self.t += dt
        if self.auto:
            self._next_change -= dt
            if self._next_change <= 0.0:
                self.set_kind(self._pick_next())
                self._next_change = self._change_gap()
        if self.blend < 1.0:
            self.blend = min(1.0, self.blend + dt / max(config.WEATHER_TRANSITION_SECONDS, 1e-6))
            self.current = _blend(self._start, self.target, self.blend)
        self._update_ground(dt)
        self._update_lightning(dt)

    def _update_ground(self, dt):
        p = self.current
        if p.snow > FALLING:
            self.snow_cover = min(1.0, self.snow_cover + dt * SNOW_RATE * p.snow)
            melted = 0.0
        else:
            melt = MELT_RATE * (1.0 + RAIN_MELT_BOOST * p.rain)
            melted = min(self.snow_cover, dt * melt)
            self.snow_cover -= melted

        if p.rain > FALLING and self.wetness < p.wetness:
            self.wetness = min(p.wetness, self.wetness + dt * WET_RATE * p.rain)
        else:
            # Dries toward the rain's own level, or bone dry once it stops.
            floor = p.wetness if p.rain > FALLING else 0.0
            self.wetness = max(floor, self.wetness - dt * DRY_RATE)
        # Melt water keeps the ground this wet until the last of the snow is gone.
        if melted > 0.0:
            self.wetness = max(self.wetness, MELT_WETNESS)

    def _update_lightning(self, dt):
        if self._strike_age is not None:
            self._strike_age += dt
            if self._strike_age >= FLASH_KEYS[-1][0]:
                self._strike_age = None
        storm = self.current.storm
        if storm > 0.05:
            # Lighter storms strike less often.
            self._next_strike -= dt * storm
            if self._next_strike <= 0.0 and self._strike_age is None:
                self._strike_age = 0.0
                self.strikes += 1
                self._next_strike = self._strike_gap()
        self.flash = flash_envelope(self._strike_age) * storm if self._strike_age is not None else 0.0


# Sunlight colour, ambient colour and a shadow-strength multiplier as the weather leaves them.
def apply_to_light(light, weather):
    color = np.asarray(light.color, np.float32)
    ambient = np.asarray(light.ambient, np.float32)
    if weather is None:
        return color, ambient, 1.0
    p = weather.current
    color = color * (1.0 - CLOUD_LIGHT_LOSS * p.cloud) + FLASH_LIGHT * (0.8 * weather.flash)
    overcast = OVERCAST_AMBIENT * light.daylight + ambient * (1.0 - light.daylight)
    ambient = ambient + (overcast - ambient) * p.cloud + FLASH_LIGHT * (0.3 * weather.flash)
    return color.astype(np.float32), ambient.astype(np.float32), 1.0 - CLOUD_SHADOW_LOSS * p.cloud


def fog_color(light, weather):
    tint, _dusk = sky_tint(light.sun_direction)
    day = float(np.clip(light.daylight, 0.0, 1.0))
    color = (FOG_NIGHT + (FOG_DAY - FOG_NIGHT) * day) * (0.6 + 0.4 * np.asarray(tint, np.float32))
    if weather is not None:
        color = color * (1.0 - 0.35 * weather.current.cloud * day) + FLASH_LIGHT * (0.3 * weather.flash)
    return color.astype(np.float32)


def fog_density(weather):
    return float(weather.current.fog_density) if weather is not None else 0.0


def ground_params(weather):
    if weather is None:
        return {"wetness": 0.0, "snow_cover": 0.0}
    return {"wetness": float(weather.wetness), "snow_cover": float(weather.snow_cover)}


def sky_params(light, weather):
    if weather is None:
        return {"cloud": 0.0, "fog_color": fog_color(light, None), "fog_amount": 0.0, "flash": 0.0}
    # Horizon haze grows with fog density; 0.035 (thick fog) hides the horizon fully.
    return {"cloud": float(weather.current.cloud),
            "fog_color": fog_color(light, weather),
            "fog_amount": float(min(1.0, math.sqrt(weather.current.fog_density / 0.035))),
            "flash": float(weather.flash)}
