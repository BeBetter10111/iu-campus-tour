import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.audio import CAR_HEAR_DISTANCE, Audio, ambience_targets, car_level, ped_level
from core.player import PlayerController
from scene.weather import WEATHERS, Weather
from scene.geometry2d import rings_to_edges
from scene.surface import nearest_car, nearest_car_distance, surface_at
from sound import library, synth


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
    assert storm["storm"] == 1.0 and storm["birds"] == 0.0 and storm["wind"] > 0.0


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
    collision = SimpleNamespace(move=lambda pos, delta: pos, support_height=lambda x, z, feet: 0.0)
    player = PlayerController(camera, collision, ground_at=lambda x, z: 0.0)
    assert player.try_jump() is True
    assert player.try_jump() is False
    landed = False
    for _ in range(200):
        player.update(None, None, 0.02)
        landed = landed or player.just_landed
    assert landed and player.grounded


def _bursts(rate, times, seconds=2.0):
    x = np.zeros(int(seconds * rate))
    for t in times:
        start = int(t * rate)
        x[start:start + int(0.1 * rate)] = 20000 * np.sin(np.arange(int(0.1 * rate)) * 0.3)
    return x.astype(np.int16)


def test_split_steps_cuts_one_slice_per_step():
    rate = 8000
    steps = library.split_steps(_bursts(rate, (0.2, 0.8, 1.4)), rate)
    assert len(steps) == 3
    assert all(s.dtype == np.int16 and len(s) <= library.MAX_STEP_SECONDS * rate for s in steps)
    assert library.split_steps(np.zeros(rate, np.int16), rate) == []


def test_loop_slice_has_the_requested_length():
    rate = 1000
    out = library.loop_slice(np.arange(5000, dtype=np.int16), rate, 1.0, 3.0, fade=0.2)
    assert len(out) == 2000 and out.dtype == np.int16


def test_clip_cuts_the_stretch_and_fades_both_ends():
    rate = 1000
    out = library.clip(np.full(10000, 20000, np.int16), rate, 2.0, 5.0, fade=0.1)
    assert len(out) == 3000 and out.dtype == np.int16
    assert abs(int(out[0])) < 500 and abs(int(out[-1])) < 500 and out[1500] == 20000


def test_brake_and_hit_recordings_load_when_present(tmp_path):
    (tmp_path / "originals").mkdir()
    for name in (library.BRAKE_FILE, library.HIT_FILE):
        (tmp_path / name).write_bytes(b"")
    rate = 1000
    sounds = library.load_sounds(lambda path: np.full(12 * rate, 1000, np.int16), lambda samples, r: samples,
                                 rate, sound_dir=tmp_path)
    assert len(sounds["brake"]) == 12 * rate
    start, end = library.HIT_CLIP
    assert len(sounds["car_hit"]) == int(end * rate) - int(start * rate)


def test_missing_files_fall_back_to_synth(tmp_path):
    sounds = library.load_sounds(lambda path: None, lambda samples, rate: samples, 44100, sound_dir=tmp_path)
    assert {"rain", "storm", "wind", "birds", "crickets", "thunder"} <= set(sounds)
    assert "car" not in sounds and "brake" not in sounds and "car_hit" not in sounds
    assert library.step_names(sounds)["grass"] == [f"step{v}" for v in range(synth.FOOTSTEP_VARIANTS)]


def test_surfaces_without_recordings_borrow_road_steps():
    names = library.step_names({"step_road0": 1, "step_road1": 1, "step_snow0": 1})
    assert names == {"road": ["step_road0", "step_road1"], "snow": ["step_snow0"],
                     "grass": ["step_road0", "step_road1"]}


def test_footsteps_use_the_surface_under_the_player():
    audio = _recording_audio()
    audio.step_names = {"road": ["step_road0"], "grass": ["step_grass0", "step_grass1"], "snow": ["step_snow0"]}
    for _ in range(int(config.STEP_LENGTH_WALK * 3 / 0.05) + 1):
        audio.footsteps(0.05, False, True, lambda: "grass")
    assert audio.played == ["step_grass0", "step_grass1", "step_grass0"] or \
        audio.played == ["step_grass1", "step_grass0", "step_grass1"]


def test_storm_recording_replaces_plain_rain():
    storm = ambience_targets(SimpleNamespace(current=WEATHERS["storm"]), _light(1.0))
    rain = ambience_targets(SimpleNamespace(current=WEATHERS["rain"]), _light(1.0))
    assert storm["storm"] == 1.0 and storm["rain"] == 0.0
    assert rain["rain"] == WEATHERS["rain"].rain and rain["storm"] == 0.0


def test_car_level_fades_with_distance():
    assert car_level(0.0) == 1.0
    assert car_level(CAR_HEAR_DISTANCE + 1.0) == 0.0
    assert 0.0 < car_level(CAR_HEAR_DISTANCE / 2) < 1.0
    assert car_level(None) == 0.0


def test_surface_at_tells_road_from_grass():
    roads = np.array([[0.0, 0.0, 10.0, 0.0, 2.0]])
    square = rings_to_edges([[(20.0, 20.0), (30.0, 20.0), (30.0, 30.0), (20.0, 30.0)]])
    areas = (roads, [square])
    assert surface_at(areas, 5.0, 1.5) == "road"
    assert surface_at(areas, 5.0, 10.0) == "grass"
    assert surface_at(areas, 25.0, 25.0) == "road"
    assert surface_at(None, 5.0, 10.0) == "road"


def _car(x, z, speed=5.0, kind="car", hidden=False):
    return SimpleNamespace(x=x, z=z, speed=speed, kind=kind, hidden=hidden)


def test_nearest_car_ignores_parked_hidden_and_people():
    traffic = SimpleNamespace(agents=[_car(3, 4), _car(1, 0, speed=0.0), _car(0, 1, hidden=True),
                                      _car(0, 2, kind="ped")])
    assert nearest_car_distance(traffic, 0.0, 0.0) == 5.0
    assert nearest_car_distance(None, 0.0, 0.0) is None
    assert nearest_car(traffic, 0.0, 0.0) == (5.0, 3.0, 4.0)


def _ped_audio():
    audio = Audio(enabled=False, rng=np.random.default_rng(0))
    audio.played = []
    audio.play = lambda name, volume=1.0, pan=0.0: audio.played.append((name, volume, pan))
    return audio


def _ped(x, z, speed=1.4, kind="ped", hidden=False):
    return SimpleNamespace(kind=kind, x=x, z=z, speed=speed, hidden=hidden)


# Listener at the origin facing -z, so its right is +x.
def _listen(audio, agents, seconds, surface_fn=None, dt=0.05):
    for _ in range(int(round(seconds / dt))):
        audio.ped_footsteps(dt, agents, (0.0, 0.0), (1.0, 0.0), surface_fn)


def test_nearby_pedestrian_steps_follow_their_stride():
    audio = _ped_audio()
    _listen(audio, [_ped(0.0, -3.0)], 10.0)
    expected = 1.4 * 10.0 / config.PED_STEP_LENGTH
    assert abs(len(audio.played) - expected) <= 1
    assert all(name.startswith("step") and volume > 0 for name, volume, _ in audio.played)


def test_far_hidden_standing_and_cars_make_no_steps():
    audio = _ped_audio()
    agents = [_ped(config.PED_HEAR_DISTANCE + 1.0, 0.0), _ped(2.0, 0.0, hidden=True),
              _ped(0.0, 2.0, speed=0.0), _ped(-2.0, 0.0, kind="car", speed=6.0)]
    _listen(audio, agents, 5.0)
    assert audio.played == []


def test_only_the_nearest_walkers_are_heard():
    audio = _ped_audio()
    near = [_ped(1.0 + i * 0.1, 0.0) for i in range(config.PED_STEP_MAX)]
    far = [_ped(10.0 + i, 0.0) for i in range(4)]
    _listen(audio, near + far, 5.0)
    loudest_far = config.PED_STEP_VOLUME * ped_level(10.0)
    assert audio.played and all(volume > loudest_far for _, volume, _ in audio.played)


def test_nearer_walkers_are_louder_and_panned_toward_their_side():
    audio = _ped_audio()
    _listen(audio, [_ped(3.0, 0.0)], 2.0)
    near_right = audio.played[0]
    audio = _ped_audio()
    _listen(audio, [_ped(-10.0, 0.0)], 2.0)
    far_left = audio.played[0]
    assert near_right[1] > far_left[1]
    assert near_right[2] > 0.9 and far_left[2] < -0.9


def test_pedestrian_steps_use_the_surface_under_them():
    audio = _ped_audio()
    audio.step_names = {"road": ["step_road0"], "grass": ["step_grass0", "step_grass1"], "snow": ["step_snow0"]}
    _listen(audio, [_ped(0.0, -3.0)], 3.0, surface_fn=lambda x, z: "grass")
    assert audio.played and all(name.startswith("step_grass") for name, _, _ in audio.played)


class _LoopChannel:
    def __init__(self):
        self.volumes = None

    def set_volume(self, *volumes):
        self.volumes = volumes


def test_a_car_behind_a_building_moves_to_the_muffled_loop_and_pans(monkeypatch):
    from core.acoustics import Surroundings, build_walls
    from scene.collision import CollisionWorld
    monkeypatch.setattr(config, "SOUND_3D", True)
    wall = SimpleNamespace(collidable=False, collider_boxes=[[8.0, 0.0, -5.0, 10.0, 10.0, 5.0]])
    audio = Audio(enabled=False, rng=np.random.default_rng(0))
    audio.enabled = True
    audio.loop_channels = {"car": _LoopChannel(), "car_muffled": _LoopChannel()}
    audio.set_listener((0.0, 0.0), (1.0, 0.0), Surroundings(build_walls(CollisionWorld([wall]))))
    weather, light = Weather("clear", auto=False), _light(1.0)
    for _ in range(100):
        audio.update(0.1, weather, light, 15.0, (15.0, 0.0))
    assert audio.levels["car"] < 0.01 < audio.levels["car_muffled"]
    left, right = audio.loop_channels["car_muffled"].volumes
    assert right > left
    for _ in range(100):
        audio.update(0.1, weather, light, 15.0, (0.0, -15.0))
    assert audio.levels["car_muffled"] < 0.01 < audio.levels["car"]
