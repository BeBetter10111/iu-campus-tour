import math

import numpy as np
import pygame

import config
from sound import library

LOOPS = ("rain", "storm", "wind", "birds", "crickets", "car")
MIXER_RATE = 44100
MIXER_CHANNELS = 2
ONE_SHOT_CHANNELS = 16
MIXER_BUFFER = 512
# How fast loop volumes follow their targets (1/s), so weather and dusk fade in smoothly.
VOLUME_EASE = 0.8
# Thunder trails the flash by the time sound takes to arrive; nearer strikes are louder.
THUNDER_DELAY = (0.3, 2.5)
THICK_FOG_DENSITY = 0.035
WIND_GAIN = 0.7
UI_SOUNDS = {"click", "blip", "chime"}
# Engine noise fades out with distance to the nearest moving car (metres).
CAR_HEAR_DISTANCE = 40.0
# Pedestrians slower than this (m/s) are standing, and make no steps.
PED_MIN_SPEED = 0.2


def ambience_targets(weather, light):
    p = weather.current
    day = float(np.clip(light.daylight, 0.0, 1.0))
    quiet = 1.0 - p.rain
    return {
        # The storm recording carries its own rain, so plain rain fades out as the storm builds.
        "rain": p.rain * (1.0 - p.storm),
        "storm": p.storm,
        "wind": min(1.0, max(p.snow, p.fog_density / THICK_FOG_DENSITY, p.storm)) * WIND_GAIN,
        "birds": day * (1.0 - p.cloud) * quiet,
        "crickets": (1.0 - day) * quiet,
    }


def car_level(distance):
    if distance is None:
        return 0.0
    return float(np.clip(1.0 - distance / CAR_HEAR_DISTANCE, 0.0, 1.0)) ** 2


def ped_level(distance):
    return float(np.clip(1.0 - distance / config.PED_HEAR_DISTANCE, 0.0, 1.0)) ** 2


# -1 = fully left, 1 = fully right, from where the sound is relative to the listener's right vector.
def listener_pan(dx, dz, right_x, right_z):
    length = math.hypot(dx, dz)
    if length < 1e-6:
        return 0.0
    return float(np.clip((dx * right_x + dz * right_z) / length, -1.0, 1.0))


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
        self._last_step = None
        self._last_ped_step = None
        self._ped_strides = {}
        if self.enabled:
            self.enabled = self._open()
        self.step_names = library.step_names(self.sounds)

    def _open(self):
        try:
            pygame.mixer.quit()  # pygame.init() may have opened it in another format
            pygame.mixer.init(MIXER_RATE, -16, MIXER_CHANNELS, MIXER_BUFFER, allowedchanges=0)
            self._rate, _, self._channels = pygame.mixer.get_init()
            pygame.mixer.set_num_channels(len(LOOPS) + ONE_SHOT_CHANNELS)
            pygame.mixer.set_reserved(len(LOOPS))
            self.sounds = library.load_sounds(self._read_file, self._make_sound, self._rate)
            for i, name in enumerate(LOOPS):
                if name not in self.sounds:
                    continue
                channel = pygame.mixer.Channel(i)
                channel.set_volume(0.0)
                channel.play(self.sounds[name], loops=-1)
                self.loop_channels[name] = channel
        except (pygame.error, NotImplementedError, ImportError) as error:
            print(f"Audio disabled: {error}")
            return False
        return True

    # Any format pygame can open, as mono int16 at the mixer rate.
    def _read_file(self, path):
        samples = pygame.sndarray.array(pygame.mixer.Sound(str(path)))
        if samples.ndim > 1:
            samples = samples.astype(np.int32).mean(axis=1)
        return samples.astype(np.int16)

    def _make_sound(self, samples, rate):
        if rate != self._rate:
            n = int(len(samples) * self._rate / rate)
            samples = np.interp(np.arange(n) * rate / self._rate, np.arange(len(samples)), samples)
            samples = samples.astype(np.int16)
        if self._channels > 1:
            samples = np.repeat(samples[:, None], self._channels, axis=1)
        return pygame.sndarray.make_sound(np.ascontiguousarray(samples))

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

    def play(self, name, volume=1.0, pan=0.0):
        if not self.enabled or self.muted or name not in self.sounds:
            return
        group = config.UI_VOLUME if name in UI_SOUNDS else config.SFX_VOLUME
        channel = self.sounds[name].play()
        if channel is None:
            return
        gain = min(1.0, volume * group * self.master)
        if pan:
            # Equal-power panning keeps the loudness steady as the sound moves across.
            angle = (pan + 1.0) * math.pi / 4
            channel.set_volume(gain * math.cos(angle), gain * math.sin(angle))
        else:
            channel.set_volume(gain)

    # car_distance: metres to the nearest moving car, or None when there is none.
    def update(self, dt, weather, light, car_distance=None):
        if not self.enabled:
            return
        ease = min(1.0, VOLUME_EASE * dt)
        targets = ambience_targets(weather, light)
        targets["car"] = car_level(car_distance)
        for name, target in targets.items():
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

    # moved: horizontal metres covered this frame; surface_fn() -> "road", "grass" or "snow",
    # asked only when a step sounds.
    def footsteps(self, moved, running, grounded, surface_fn=None):
        if not grounded or moved <= 1e-4:
            self._stride = 0.0
            return
        stride = config.STEP_LENGTH_RUN if running else config.STEP_LENGTH_WALK
        self._stride += moved
        while self._stride >= stride:
            self._stride -= stride
            surface = surface_fn() if surface_fn else "road"
            self.play(self._pick_step(self.step_names.get(surface) or self.step_names["road"]))

    # Never the same recording twice in a row (tracked separately for the player and pedestrians).
    def _pick_step(self, names, last_attr="_last_step"):
        choices = [n for n in names if n != getattr(self, last_attr)] or names
        pick = choices[int(self.rng.integers(len(choices)))]
        setattr(self, last_attr, pick)
        return pick

    # Steps of the nearest walking pedestrians, quieter with distance and panned toward them.
    # right_xz: the listener's right vector on the ground; surface_fn(x, z) -> step surface.
    def ped_footsteps(self, dt, agents, listener_xz, right_xz, surface_fn=None):
        lx, lz = listener_xz
        walkers = []
        for agent in agents:
            if agent.kind != "ped" or agent.hidden or agent.speed < PED_MIN_SPEED:
                continue
            distance = math.hypot(agent.x - lx, agent.z - lz)
            if distance < config.PED_HEAR_DISTANCE:
                walkers.append((distance, agent))
        walkers.sort(key=lambda item: item[0])
        walkers = walkers[:config.PED_STEP_MAX]

        strides = {}
        for distance, agent in walkers:
            key = id(agent)
            # A walker just heard starts mid-stride, so a group doesn't step in unison.
            stride = self._ped_strides.get(key)
            if stride is None:
                stride = float(self.rng.uniform(0.0, config.PED_STEP_LENGTH))
            stride += agent.speed * dt
            if stride >= config.PED_STEP_LENGTH:
                stride %= config.PED_STEP_LENGTH
                surface = surface_fn(agent.x, agent.z) if surface_fn else "road"
                names = self.step_names.get(surface) or self.step_names["road"]
                pan = listener_pan(agent.x - lx, agent.z - lz, *right_xz)
                self.play(self._pick_step(names, "_last_ped_step"),
                          config.PED_STEP_VOLUME * ped_level(distance), pan)
            strides[key] = stride
        self._ped_strides = strides
