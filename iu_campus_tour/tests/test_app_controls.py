import os
import sys
from types import SimpleNamespace

import numpy as np
import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.app import App, Mode
from core.player import PlayerController


def _grounded_player(fly_mode=False):
    camera = SimpleNamespace(
        fly_mode=fly_mode,
        position=np.array([0.0, config.EYE_HEIGHT, 0.0], dtype=np.float32),
    )
    return PlayerController(camera, collision=None, ground_at=lambda x, z: 0.0)


def test_space_starts_a_grounded_free_mode_jump_only_once():
    app = App.__new__(App)
    app.mode = Mode.FREE
    app.player = _grounded_player()

    app._free_key(pygame.K_SPACE)
    assert app.player.jump_velocity == config.JUMP_SPEED

    app._free_key(pygame.K_SPACE)
    assert app.player.jump_velocity == config.JUMP_SPEED


def test_no_jump_while_flying():
    player = _grounded_player(fly_mode=True)
    player.try_jump()
    assert player.jump_velocity == 0.0


def _menu_app(last):
    app = App.__new__(App)
    app.mode = Mode.MENU
    app._last_active_mode = last
    app.running = True
    app.calls = []
    app.set_mode = lambda m: app.calls.append(m)
    return app


def test_escape_in_menu_resumes_the_last_mode_instead_of_quitting():
    for last in (Mode.FREE, Mode.TOUR):
        app = _menu_app(last)
        app._on_key_down(pygame.K_ESCAPE)
        assert app.running and app.calls == [last]


def test_escape_in_menu_quits_when_nothing_to_resume():
    app = _menu_app(None)
    app._on_key_down(pygame.K_ESCAPE)
    assert not app.running


def test_q_in_menu_always_quits():
    app = _menu_app(Mode.FREE)
    app._on_key_down(pygame.K_q)
    assert not app.running


def _settings_app():
    app = _menu_app(Mode.FREE)
    app.settings_index = 0
    app.settings = [SimpleNamespace(id=name, values=[], step=None) for name in ("a", "b", "back")]
    for setting in app.settings:
        setting.step = setting.values.append
    return app


def test_3_in_menu_opens_settings():
    app = _settings_app()
    app._on_key_down(pygame.K_3)
    assert app.menu_page == "settings" and app.calls == []


def test_escape_in_settings_returns_to_the_main_menu():
    app = _settings_app()
    app.menu_page = "settings"
    app._on_key_down(pygame.K_ESCAPE)
    assert app.menu_page == "main" and app.running and app.calls == []


def test_settings_keys_move_the_selection_and_change_values():
    app = _settings_app()
    app.menu_page = "settings"
    app._on_key_down(pygame.K_UP)
    assert app.settings_index == 2
    app._on_key_down(pygame.K_DOWN)
    app._on_key_down(pygame.K_DOWN)
    app._on_key_down(pygame.K_RIGHT)
    app._on_key_down(pygame.K_LEFT)
    assert app.settings[1].values == [1, -1]


def test_choosing_back_closes_settings():
    app = _settings_app()
    app.menu_page, app.settings_index = "settings", 2
    app._on_key_down(pygame.K_RETURN)
    assert app.menu_page == "main" and app.settings[2].values == []


def _tour_app(stops):
    app = App.__new__(App)
    app.mode = Mode.TOUR
    app.camera = object()
    app.toasts, app.jumps = [], []
    app._toast = app.toasts.append
    app._sfx = lambda name: None

    def jump(i, camera):
        app.jumps.append(i)
        return i < len(stops)

    app.tour = SimpleNamespace(stops=stops, jump_to_stop=jump)
    return app


def test_number_keys_in_the_tour_jump_to_that_stop():
    app = _tour_app([("A", 0.0), ("B", 0.3), ("C", 0.6)])
    app._tour_key(pygame.K_3)
    app._tour_key(pygame.K_KP1)
    assert app.jumps == [2, 0]
    assert app.toasts == ["Stop 3/3: C", "Stop 1/3: A"]
    app._tour_key(pygame.K_9)
    assert app.toasts[-1] == "Only 3 stops"
