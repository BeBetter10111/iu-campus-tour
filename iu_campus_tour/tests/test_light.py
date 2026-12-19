from datetime import datetime

import numpy as np

import config
from scene.light import SECONDS_PER_DAY, DirectionalLight, clock_text


def test_light_advances_automatically():
    light = DirectionalLight()
    start_phase = light.phase
    start_direction = light.direction.copy()

    light.advance(10.0)

    assert light.phase != start_phase
    assert not np.allclose(light.direction, start_direction)


def _fixed(hour, minute=0):
    return lambda: datetime(2026, 12, 16, hour, minute)


def test_real_clock_puts_the_sun_where_the_clock_says():
    noon = DirectionalLight(real_clock=True, now=_fixed(12))
    assert abs(noon.phase - 0.5) < 1e-9 and noon.daylight == 1.0
    midnight = DirectionalLight(real_clock=True, now=_fixed(0))
    assert midnight.daylight == 0.0
    assert midnight.clock == "00:00"


def test_toggle_switches_day_length_and_snaps_to_the_clock():
    light = DirectionalLight(real_clock=False, now=_fixed(18, 30))
    assert light.day_seconds == config.DAY_NIGHT_DURATION
    assert light.toggle_real_clock()
    assert light.day_seconds == SECONDS_PER_DAY and light.clock == "18:30"
    assert not light.toggle_real_clock()
    light.advance(config.DAY_NIGHT_DURATION / 4)
    assert light.clock == "00:30"


def test_paused_real_clock_stays_frozen():
    times = iter([datetime(2026, 12, 16, 9), datetime(2026, 12, 16, 15)])
    light = DirectionalLight(real_clock=True, now=lambda: next(times))
    light.paused = True
    light.advance(1.0)
    assert light.clock == "09:00"


def test_clock_text():
    assert clock_text(0.5) == "12:00"
    assert clock_text(0.0) == clock_text(1.0) == "00:00"
    assert clock_text(0.75) == "18:00"
