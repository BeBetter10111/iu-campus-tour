import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core import acoustics
from core.acoustics import Surroundings, build_walls, occlusion
from core.audio import Audio, listener_pan, spatial_gains
from scene.collision import CollisionWorld
from sound import library


def _box(x0, z0, x1, z1, height=10.0):
    return SimpleNamespace(collidable=False, collider_boxes=[[x0, 0.0, z0, x1, height, z1]])


def _walls(*boxes):
    return build_walls(CollisionWorld(list(boxes)))


# Three building sides around the origin, open towards +z.
def _courtyard():
    return _walls(_box(-12.0, -14.0, 12.0, -12.0), _box(-14.0, -12.0, -12.0, 12.0), _box(12.0, -12.0, 14.0, 12.0))


def test_a_building_between_blocks_sound_but_not_one_beside_the_line():
    walls = _walls(_box(-2.0, 5.0, 2.0, 7.0))
    assert occlusion(walls, (0.0, 0.0), (0.0, 12.0)) == 1.0
    assert occlusion(walls, (5.0, 0.0), (5.0, 12.0)) == 0.0


def test_low_and_raised_colliders_let_sound_through():
    kerb = _box(-5.0, 5.0, 5.0, 6.0, height=0.2)
    bridge = SimpleNamespace(collidable=False, collider_boxes=[[-5.0, 8.0, 8.0, 5.0, 12.0, 9.0]])
    walls = _walls(kerb, bridge)
    assert len(walls) == 0
    assert occlusion(walls, (0.0, 0.0), (0.0, 12.0)) == 0.0


def test_a_source_against_the_wall_face_is_not_behind_it():
    walls = _walls(_box(-5.0, 5.0, 5.0, 7.0))
    assert occlusion(walls, (0.0, 0.0), (0.0, 4.9)) == 0.0
    assert occlusion(walls, (0.0, 0.0), (0.0, 5.1)) == 0.0
    assert occlusion(walls, (0.0, 0.0), (0.0, 7.5)) == 1.0


def test_a_courtyard_is_enclosed_and_echoes_while_open_ground_is_dry():
    open_ground = Surroundings(_walls())
    open_ground.measure(0.0, 0.0)
    assert open_ground.enclosure == 0.0 and open_ground.taps == []

    yard = Surroundings(_courtyard())
    yard.measure(0.0, 0.0)
    assert yard.enclosure > 0.4
    assert yard.taps and len(yard.taps) <= config.ECHO_MAX_TAPS
    delays = [tap[0] for tap in yard.taps]
    assert delays == sorted(delays)
    distances = [tap[3] for tap in yard.taps]
    assert all(b - a >= acoustics.TAP_SEPARATION for a, b in zip(distances, distances[1:]))
    delay, gain, _, distance = yard.taps[0]
    assert math.isclose(delay, 2.0 * distance / config.SPEED_OF_SOUND)
    assert gain <= config.ECHO_GAIN


def test_walls_too_close_to_echo_apart_give_no_tap():
    s = Surroundings(_walls(_box(1.5, -20.0, 3.0, 20.0)))
    s.measure(0.0, 0.0)
    assert s.enclosure > 0.0
    assert all(tap[0] >= config.ECHO_MIN_DELAY for tap in s.taps)


def test_surroundings_are_remeasured_only_after_the_interval_or_a_move(monkeypatch):
    s = Surroundings(_courtyard())
    calls = []
    monkeypatch.setattr(s, "measure", lambda x, z: calls.append((x, z)))
    s.update(0.0, (0.0, 0.0))
    s.update(config.ACOUSTICS_UPDATE / 3, (0.5, 0.0))
    assert len(calls) == 1
    s.update(0.01, (acoustics.REMEASURE_MOVE + 1.0, 0.0))
    assert len(calls) == 2
    s.update(config.ACOUSTICS_UPDATE + 0.01, (acoustics.REMEASURE_MOVE + 1.0, 0.0))
    assert len(calls) == 3


def test_sounds_behind_are_quieter_and_pan_as_before():
    right = (1.0, 0.0)  # facing -z
    pan, ahead = spatial_gains(0.0, -5.0, *right)
    assert pan == 0.0 and ahead == 1.0
    _, behind = spatial_gains(0.0, 5.0, *right)
    assert math.isclose(behind, config.SOUND_BEHIND_GAIN)
    pan, side = spatial_gains(4.0, 0.0, *right)
    assert pan == listener_pan(4.0, 0.0, *right) and side == 1.0


def test_muffled_copy_keeps_its_length_and_loses_the_highs():
    rate = 22050
    noise = (np.random.default_rng(0).standard_normal(rate) * 8000).astype(np.int16)
    out = library.muffled(noise, rate)
    assert len(out) == len(noise) and out.dtype == np.int16

    def high_energy(x):
        spectrum = np.abs(np.fft.rfft(np.asarray(x, float))) ** 2
        return spectrum[np.fft.rfftfreq(len(x), 1.0 / rate) > 2000.0].sum()

    assert high_energy(out) < 0.1 * high_energy(noise)


def test_reverb_tail_is_longer_than_the_sound_and_dies_away():
    rate = 22050
    click = np.zeros(rate // 10, np.int16)
    click[:50] = 20000
    tail = library.reverb_tail(click, rate)
    assert len(tail) > len(click) + int(0.9 * config.REVERB_SECONDS * rate)
    tenth = len(tail) // 10
    early = np.abs(tail[:tenth].astype(float)).mean()
    late = np.abs(tail[-tenth:].astype(float)).mean()
    assert late < 0.1 * early


def test_world_sounds_get_muffled_and_reverb_copies(tmp_path):
    sounds = library.load_sounds(lambda path: None, lambda samples, rate: samples, 44100, sound_dir=tmp_path)
    for name in ("step0", "jump", "land"):
        assert f"{name}_muffled" in sounds and f"{name}_wet" in sounds
    assert "thunder_wet" in sounds and "click_muffled" not in sounds
    assert library.step_names(sounds)["road"] == [f"step{v}" for v in range(4)]


class FakeChannel:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def set_volume(self, *volumes):
        self.log.append((self.name, volumes))


class FakeSound:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def play(self):
        return FakeChannel(self.log, self.name)


def _spatial_audio(walls, sounds=("step0", "step0_muffled", "step0_wet")):
    audio = Audio(enabled=False, rng=np.random.default_rng(0))
    audio.enabled = True
    audio.log = []
    audio.sounds = {name: FakeSound(audio.log, name) for name in sounds}
    surroundings = Surroundings(walls)
    surroundings.measure(0.0, 0.0)
    audio.set_listener((0.0, 0.0), (1.0, 0.0), surroundings)
    return audio


def _played(audio):
    return [name for name, _ in audio.log]


def _volume(volumes):
    return max(volumes)


@pytest.fixture
def sound_3d(monkeypatch):
    monkeypatch.setattr(config, "SOUND_3D", True)


def test_a_sound_behind_a_building_is_muffled_and_quieter(sound_3d):
    clear = _spatial_audio(_walls())
    clear.play_at("step0", 1.0, (0.0, -12.0))
    blocked = _spatial_audio(_walls(_box(-3.0, -7.0, 3.0, -5.0)))
    blocked.play_at("step0", 1.0, (0.0, -12.0))
    assert _played(clear)[0] == "step0" and _played(blocked)[0] == "step0_muffled"
    assert _volume(blocked.log[0][1]) < _volume(clear.log[0][1])


def test_echoes_in_a_courtyard_arrive_after_their_delay(sound_3d):
    audio = _spatial_audio(_courtyard())
    audio.play_at("step0", 1.0)
    assert _played(audio) == ["step0", "step0_wet"]
    taps = audio.surroundings.taps
    first = taps[0][0]
    audio._update_echoes(first * 0.5)
    assert len(audio.log) == 2
    audio._update_echoes(first * 0.6)
    assert _played(audio)[2] == "step0_muffled"
    audio._update_echoes(1.0)
    assert _played(audio).count("step0_muffled") == len(taps)


def test_with_3d_sound_off_only_the_plain_sound_plays(monkeypatch):
    monkeypatch.setattr(config, "SOUND_3D", False)
    audio = _spatial_audio(_courtyard())
    audio.play_at("step0", 1.0, (0.0, 12.0))
    audio._update_echoes(1.0)
    assert _played(audio) == ["step0"]
    # Straight behind, but no behind-the-head drop: exactly the plain effects volume.
    assert audio.log[0][1] == (min(1.0, config.SFX_VOLUME * config.AUDIO_VOLUME),)
