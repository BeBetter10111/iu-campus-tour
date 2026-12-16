import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.audio import Audio, ambience_targets
from core.player import PlayerController
from scene.weather import WEATHERS, Weather
from sound import synth


def test_every_synthesized_sound_is_audible_int16():
    sounds = synth.build_all()
    assert {"rain", "wind", "birds", "crickets", "thunder", "chime"} <= set(sounds)
    for name, samples in sounds.items():
        assert samples.dtype == np.int16 and samples.ndim == 1, name
        assert len(samples) > synth.SAMPLE_RATE * 0.03, name
        assert np.max(np.abs(samples.astype(np.int32))) > 3000, name


def test_wrapped_bursts_continue_at_the_start():
    buffer = np.zeros(10)
    synth._add_wrapped(buffer, np.ones(4), 8)
    assert buffer.tolist() == [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]


def test_storm_counts_lightning_strikes():
    weather = Weather("storm", auto=False, rng=np.random.default_rng(1))
    for _ in range(600):
        weather.update(0.05)
    assert weather.strikes >= 2


def _light(daylight):
    return SimpleNamespace(daylight=daylight)


def test_ambience_follows_weather_and_time_of_day():
    clear_day = ambience_targets(SimpleNamespace(current=WEATHERS["clear"]), _light(1.0))
    assert clear_day["birds"] == 1.0 and clear_day["crickets"] == 0.0 and clear_day["rain"] == 0.0

    clear_night = ambience_targets(SimpleNamespace(current=WEATHERS["clear"]), _light(0.0))
    assert clear_night["birds"] == 0.0 and clear_night["crickets"] == 1.0

    storm = ambience_targets(SimpleNamespace(current=WEATHERS["storm"]), _light(1.0))
    assert storm["rain"] == 1.0 and storm["birds"] == 0.0 and storm["wind"] > 0.0


def _recording_audio():
    audio = Audio(enabled=False, rng=np.random.default_rng(0))
    audio.played = []
    audio.play = lambda name, volume=1.0: audio.played.append(name)
    return audio


def _walk(audio, metres, running=False, grounded=True, step=0.05):
    for _ in range(int(round(metres / step)) + 1):  # one extra step absorbs float rounding
        audio.footsteps(step, running, grounded)


def test_footsteps_follow_stride_length():
    audio = _recording_audio()
    _walk(audio, config.STEP_LENGTH_WALK * 10)
    assert len(audio.played) == 10
    assert all(name.startswith("step") for name in audio.played)
    assert all(a != b for a, b in zip(audio.played, audio.played[1:]))

    audio = _recording_audio()
    _walk(audio, config.STEP_LENGTH_RUN * 5, running=True)
    assert len(audio.played) == 5


def test_no_footsteps_in_the_air():
    audio = _recording_audio()
    _walk(audio, 20.0, grounded=False)
    assert audio.played == []


def test_disabled_audio_is_silent():
    audio = Audio(enabled=False)
    audio.play("click")
    audio.update(0.1, Weather("storm", auto=False), _light(1.0))
    assert audio.toggle_mute() is False and audio.toggle_mute() is True


def test_jump_reports_start_and_landing():
    camera = SimpleNamespace(fly_mode=False, position=np.array([0.0, config.EYE_HEIGHT, 0.0], np.float32),
                             process_mouse=lambda *a: None, get_move_delta=lambda keys, dt: (0.0, 0.0, 0.0))
    collision = SimpleNamespace(move=lambda pos, delta: pos)
    player = PlayerController(camera, collision, ground_at=lambda x, z: 0.0)
    assert player.try_jump() is True
    assert player.try_jump() is False
    landed = False
    for _ in range(200):
        player.update(None, None, 0.02)
        landed = landed or player.just_landed
    assert landed and player.grounded
