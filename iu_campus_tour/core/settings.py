import config

VOLUME_RANGE = (0.0, 1.0, 0.1)
SENSITIVITY_RANGE = (0.02, 0.30, 0.02)
FOV_RANGE = (50.0, 100.0, 5.0)


class Setting:

    def __init__(self, id, label, value_text, step):
        self.id = id
        self.label = label
        self.value_text = value_text
        self.step = step

    @property
    def text(self):
        value = self.value_text()
        return f"{self.label}: {value}" if value else self.label


# Writes config.<attr> at runtime; a restart brings back the config.py default.
def slider(id, label, attr, lo, hi, step, fmt):
    def change(direction):
        value = getattr(config, attr) + step * direction
        # Snap to the step grid so float drift never shows up as 0.30000000000000004.
        value = lo + round((value - lo) / step) * step
        setattr(config, attr, round(min(hi, max(lo, value)), 6))

    return Setting(id, label, lambda: fmt(getattr(config, attr)), change)


def toggle(id, label, read, flip, on="ON", off="OFF"):
    return Setting(id, label, lambda: on if read() else off, lambda direction: flip())


def config_toggle(id, label, attr):
    return toggle(id, label, lambda: getattr(config, attr),
                  lambda: setattr(config, attr, not getattr(config, attr)))


def _percent(value):
    return f"{value * 100:.0f}%"


def _flip_day_night(light):
    light.paused = not light.paused


def build_settings(app):
    audio, weather, light = app.audio, app.weather, app.light
    return [
        toggle("sound", "Sound", lambda: not audio.muted, audio.toggle_mute),
        slider("master", "Master volume", "AUDIO_VOLUME", *VOLUME_RANGE, _percent),
        slider("ambience", "Ambience volume", "AMBIENCE_VOLUME", *VOLUME_RANGE, _percent),
        slider("effects", "Effects volume", "SFX_VOLUME", *VOLUME_RANGE, _percent),
        config_toggle("sound3d", "3D sound", "SOUND_3D"),
        slider("sensitivity", "Mouse sensitivity", "MOUSE_SENSITIVITY", *SENSITIVITY_RANGE,
               lambda value: f"{value:.2f}"),
        slider("fov", "Field of view", "FOV", *FOV_RANGE, lambda value: f"{value:.0f}°"),
        config_toggle("crosshair", "Crosshair", "SHOW_CROSSHAIR"),
        Setting("weather", "Weather", lambda: weather.label, lambda direction: weather.cycle()),
        toggle("time", "Time", lambda: light.real_clock, light.toggle_real_clock,
               on="Real clock", off="Fast day"),
        toggle("day_night", "Day/night cycle", lambda: not light.paused, lambda: _flip_day_night(light),
               on="Running", off="Paused"),
        Setting("back", "Back", lambda: "", lambda direction: None),
    ]
