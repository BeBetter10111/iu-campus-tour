import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.settings import build_settings


class FakeAudio:
    muted = False

    def toggle_mute(self):
        self.muted = not self.muted
        return not self.muted


class FakeWeather:
    labels = ["Clear (auto)", "Rain", "Storm"]

    def __init__(self):
        self.i = 0

    @property
    def label(self):
        return self.labels[self.i]

    def cycle(self):
        self.i = (self.i + 1) % len(self.labels)
        return self.label


class FakeLight:
    real_clock = False
    paused = False

    def toggle_real_clock(self):
        self.real_clock = not self.real_clock
        return self.real_clock


@pytest.fixture
def settings(monkeypatch):
    for attr in ("AUDIO_VOLUME", "AMBIENCE_VOLUME", "SFX_VOLUME", "MOUSE_SENSITIVITY", "FOV", "SHOW_CROSSHAIR", "SOUND_3D"):
        monkeypatch.setattr(config, attr, getattr(config, attr))
    app = SimpleNamespace(audio=FakeAudio(), weather=FakeWeather(), light=FakeLight())
    return app, {setting.id: setting for setting in build_settings(app)}


def test_volume_slider_clamps_and_stays_on_the_step_grid(settings):
    _, rows = settings
    config.AUDIO_VOLUME = 0.8
    for _ in range(5):
        rows["master"].step(1)
    assert config.AUDIO_VOLUME == 1.0
    for _ in range(3):
        rows["master"].step(-1)
    assert config.AUDIO_VOLUME == 0.7
    assert rows["master"].text == "Master volume: 70%"
    for _ in range(20):
        rows["master"].step(-1)
    assert config.AUDIO_VOLUME == 0.0


def test_fov_and_sensitivity_sliders_write_config(settings):
    _, rows = settings
    config.FOV, config.MOUSE_SENSITIVITY = 60.0, 0.1
    rows["fov"].step(1)
    rows["sensitivity"].step(-1)
    assert config.FOV == 65.0
    assert config.MOUSE_SENSITIVITY == 0.08
    assert rows["fov"].text == "Field of view: 65°"


def test_toggles_flip_their_targets(settings):
    app, rows = settings
    crosshair = config.SHOW_CROSSHAIR
    rows["crosshair"].step(1)
    assert config.SHOW_CROSSHAIR is (not crosshair)

    rows["sound"].step(-1)
    assert app.audio.muted and rows["sound"].text == "Sound: OFF"

    rows["time"].step(1)
    assert app.light.real_clock and rows["time"].text == "Time: Real clock"

    rows["day_night"].step(1)
    assert app.light.paused and rows["day_night"].text == "Day/night cycle: Paused"


def test_weather_row_cycles_the_weather(settings):
    _, rows = settings
    rows["weather"].step(1)
    assert rows["weather"].text == "Weather: Rain"


def test_back_row_has_no_value(settings):
    _, rows = settings
    assert rows["back"].text == "Back"


def test_3d_sound_toggle_flips_the_config_value(settings):
    _, rows = settings
    config.SOUND_3D = True
    assert rows["sound3d"].text == "3D sound: ON"
    rows["sound3d"].step(1)
    assert config.SOUND_3D is False and rows["sound3d"].text == "3D sound: OFF"
