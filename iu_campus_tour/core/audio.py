import numpy as np
import pygame

import config
from sound import synth

LOOPS = ("rain", "wind", "birds", "crickets")
ONE_SHOT_CHANNELS = 12
MIXER_BUFFER = 512
# How fast loop volumes follow their targets (1/s), so weather and dusk fade in smoothly.
VOLUME_EASE = 0.8
# Thunder trails the flash by the time sound takes to arrive; nearer strikes are louder.
THUNDER_DELAY = (0.3, 2.5)
THICK_FOG_DENSITY = 0.035
WIND_GAIN = 0.7
UI_SOUNDS = {"click", "blip", "chime"}


def ambience_targets(weather, light):
    p = weather.current
    day = float(np.clip(light.daylight, 0.0, 1.0))
    quiet = 1.0 - p.rain
    return {
        "rain": p.rain,
        "wind": min(1.0, max(p.snow, p.fog_density / THICK_FOG_DENSITY, p.storm)) * WIND_GAIN,
        "birds": day * (1.0 - p.cloud) * quiet,
        "crickets": (1.0 - day) * quiet,
    }


class Audio:

    def __init__(self, enabled=None, rng=None):
        self.enabled = config.AUDIO_ENABLED if enabled is None else enabled
        self.muted = False
        self.rng = rng or np.random.default_rng()
        self.sounds = {}
        self.loop_channels = {}
        self.levels = dict.fromkeys(LOOPS, 0.0)
        self._strikes_seen = None
        self._thunder_queue = []
        self._stride = 0.0
        self._step = 0
        if self.enabled:
            self.enabled = self._open()

    def _open(self):
        try:
            pygame.mixer.quit()  # pygame.init() may have opened it in another format
            pygame.mixer.init(synth.SAMPLE_RATE, -16, 1, MIXER_BUFFER, allowedchanges=0)
            channels = pygame.mixer.get_init()[2]
            pygame.mixer.set_num_channels(len(LOOPS) + ONE_SHOT_CHANNELS)
            pygame.mixer.set_reserved(len(LOOPS))
            for name, samples in synth.build_all().items():
                if channels > 1:
                    samples = np.repeat(samples[:, None], channels, axis=1)
                self.sounds[name] = pygame.sndarray.make_sound(np.ascontiguousarray(samples))
            for i, name in enumerate(LOOPS):
                channel = pygame.mixer.Channel(i)
                channel.set_volume(0.0)
                channel.play(self.sounds[name], loops=-1)
                self.loop_channels[name] = channel
        except (pygame.error, NotImplementedError, ImportError) as error:
            print(f"Audio disabled: {error}")
            return False
        return True

    @property
    def master(self):
        return 0.0 if self.muted else config.AUDIO_VOLUME

    def toggle_mute(self):
        self.muted = not self.muted
        self._apply_levels()
        return not self.muted

    def pause(self):
        if self.enabled:
            pygame.mixer.pause()

    def resume(self):
        if self.enabled:
            pygame.mixer.unpause()

    def play(self, name, volume=1.0):
        if not self.enabled or self.muted or name not in self.sounds:
            return
        group = config.UI_VOLUME if name in UI_SOUNDS else config.SFX_VOLUME
        channel = self.sounds[name].play()
        if channel is not None:
            channel.set_volume(min(1.0, volume * group * self.master))

    def update(self, dt, weather, light):
        if not self.enabled:
            return
        ease = min(1.0, VOLUME_EASE * dt)
        for name, target in ambience_targets(weather, light).items():
            self.levels[name] += (target - self.levels[name]) * ease
        self._apply_levels()
        self._update_thunder(dt, weather)

    def _apply_levels(self):
        for name, channel in self.loop_channels.items():
            channel.set_volume(self.levels[name] * config.AMBIENCE_VOLUME * self.master)

    def _update_thunder(self, dt, weather):
        strikes = weather.strikes
        if self._strikes_seen is not None and strikes > self._strikes_seen:
            low, high = THUNDER_DELAY
            delay = float(self.rng.uniform(low, high))
            nearness = 1.0 - 0.5 * (delay - low) / (high - low)
            self._thunder_queue.append([delay, weather.current.storm * nearness])
        self._strikes_seen = strikes
        for item in self._thunder_queue:
            item[0] -= dt
            if item[0] <= 0.0:
                self.play("thunder", item[1])
        self._thunder_queue = [item for item in self._thunder_queue if item[0] > 0.0]

    # moved: horizontal metres covered this frame.
    def footsteps(self, moved, running, grounded):
        if not grounded or moved <= 1e-4:
            self._stride = 0.0
            return
        stride = config.STEP_LENGTH_RUN if running else config.STEP_LENGTH_WALK
        self._stride += moved
        while self._stride >= stride:
            self._stride -= stride
            # Never the same variant twice in a row.
            self._step = (self._step + int(self.rng.integers(1, synth.FOOTSTEP_VARIANTS))) % synth.FOOTSTEP_VARIANTS
            self.play(f"step{self._step}")
