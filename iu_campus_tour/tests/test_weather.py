import os
import sys
from types import SimpleNamespace

import numpy as np
import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.app import App, Mode
from graphics.precipitation import drop_seeds
from scene.weather import WEATHERS, Weather, apply_to_light, fog_color, ground_params, sky_params


def _weather(kind="clear", auto=False, seed=1):
    return Weather(kind, auto=auto, rng=np.random.default_rng(seed))


def _light(daylight=1.0):
    return SimpleNamespace(color=np.array([1.0, 0.95, 0.8], np.float32),
                           ambient=np.array([0.25, 0.28, 0.35], np.float32),
                           daylight=daylight, sun_direction=np.array([0.3, 0.8, 0.2], np.float32))


def test_weather_blends_gradually_and_lands_on_the_target():
    weather = _weather("clear")
    weather.set_kind("rain")
    weather.update(config.WEATHER_TRANSITION_SECONDS / 2)
    assert 0.0 < weather.current.rain < WEATHERS["rain"].rain
    weather.update(config.WEATHER_TRANSITION_SECONDS)
    assert weather.current == WEATHERS["rain"]


def test_cycle_steps_through_every_kind_then_auto():
    weather = _weather("clear", auto=True)
    labels = [weather.cycle() for _ in range(6)]
    assert labels == ["Clear", "Rain", "Thunderstorm", "Fog", "Snow", "Snow (auto)"]
    assert weather.auto


def test_auto_mode_changes_to_a_different_kind():
    weather = _weather("rain", auto=True)
    weather.update(config.WEATHER_AUTO_MAX_SECONDS + 1.0)
    assert weather.kind != "rain" and weather.kind in WEATHERS

    manual = _weather("rain", auto=False)
    manual.update(config.WEATHER_AUTO_MAX_SECONDS * 3)
    assert manual.kind == "rain"


def test_storms_flash_and_the_flash_fades():
    storm, clear = _weather("storm"), _weather("clear")
    flashes = []
    for _ in range(60 * 30):
        storm.update(1 / 60)
        clear.update(1 / 60)
        flashes.append(storm.flash)
        assert clear.flash == 0.0
    assert max(flashes) > 0.5
    assert min(flashes) == 0.0


def test_overcast_dims_light_and_shadows():
    light = _light()
    color, ambient, shadow_scale = apply_to_light(light, None)
    assert np.allclose(color, light.color) and np.allclose(ambient, light.ambient) and shadow_scale == 1.0

    rainy_color, _ambient, rainy_shadow = apply_to_light(light, _weather("rain"))
    assert np.all(rainy_color < light.color) and rainy_shadow < 0.5
    assert fog_color(_light(0.0), None).max() < fog_color(_light(1.0), None).min()


def test_sky_haze_grows_with_fog():
    light = _light()
    assert sky_params(light, None)["fog_amount"] == 0.0
    assert sky_params(light, _weather("fog"))["fog_amount"] > sky_params(light, _weather("rain"))["fog_amount"]


def test_drop_seeds_are_unit_box_points_with_streak_tails():
    rng = np.random.default_rng(0)
    rain = drop_seeds(100, rng, streaks=True)
    assert rain.shape == (200, 5) and rain.dtype == np.float32
    assert np.all((rain[:, :4] >= 0.0) & (rain[:, :4] < 1.0))
    assert np.array_equal(rain[0::2, :4], rain[1::2, :4])
    assert rain[0::2, 4].max() == 0.0 and rain[1::2, 4].min() == 1.0
    assert drop_seeds(50, rng, streaks=False).shape == (50, 5)


def test_y_key_cycles_the_weather_in_any_mode():
    app = App.__new__(App)
    app.mode = Mode.TOUR
    app.weather = _weather("clear")
    toasts = []
    app._toast = toasts.append
    app.tour = SimpleNamespace(skip_stop=lambda: False)
    app.renderer = SimpleNamespace()
    app._on_key_down(pygame.K_y)
    assert app.weather.kind == "rain" and toasts == ["Weather: Rain"]


def _run(weather, seconds, step=0.25):
    for _ in range(int(seconds / step)):
        weather.update(step)


def test_rain_soaks_in_gradually_and_dries_slowly():
    weather = _weather("clear")
    weather.set_kind("rain")
    _run(weather, 10.0)
    assert 0.0 < weather.wetness < WEATHERS["rain"].wetness
    _run(weather, 60.0)
    assert weather.wetness == WEATHERS["rain"].wetness

    weather.set_kind("clear")
    _run(weather, 20.0)
    assert weather.wetness > 0.5
    _run(weather, 120.0)
    assert weather.wetness == 0.0


def test_snow_settles_and_outlasts_the_snowfall():
    weather = _weather("clear")
    weather.set_kind("snow")
    _run(weather, 120.0)
    assert weather.snow_cover > 0.9

    weather.set_kind("clear")
    _run(weather, 60.0)
    assert 0.3 < weather.snow_cover < 0.9
    assert weather.wetness > 0.5
    _run(weather, 300.0)
    assert weather.snow_cover == 0.0


def test_rain_melts_snow_faster_than_clear_skies():
    left = {}
    for kind in ("clear", "rain"):
        weather = _weather("snow")
        weather.set_kind(kind)
        _run(weather, 60.0)
        left[kind] = weather.snow_cover
    assert left["rain"] < left["clear"]


def test_ground_params_follow_the_ground_state():
    assert ground_params(None) == {"wetness": 0.0, "snow_cover": 0.0}
    assert ground_params(_weather("rain"))["wetness"] == WEATHERS["rain"].wetness
    assert ground_params(_weather("snow"))["snow_cover"] == 1.0
