import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from scene.camera import FirstPersonCamera, ThirdPersonCamera
from scene.collision import CollisionWorld


def _box(lo, hi):
    return SimpleNamespace(collidable=True, aabb_min=np.array(lo, np.float32), aabb_max=np.array(hi, np.float32))


# Player standing at the origin looking toward -Z (yaw -90), so "behind" is +Z and "right" is +X.
def _player():
    return FirstPersonCamera(position=(0.0, config.EYE_HEIGHT, 0.0), yaw=-90.0)


def test_clear_distance_stops_before_a_box():
    world = CollisionWorld([_box((-5, 0, 4), (5, 5, 5))])
    assert abs(world.clear_distance((0, 1, 0), (0, 1, 10), radius=0.2) - 3.6) < 0.21
    assert CollisionWorld([]).clear_distance((0, 0, 0), (0, 0, 7)) == 7.0


def test_camera_sits_behind_and_right_of_the_player():
    cam = ThirdPersonCamera(_player())
    cam.snap()
    x, y, z = cam.position
    assert abs(z - config.TP_DISTANCE) < 1e-4
    assert abs(x - config.TP_SHOULDER_OFFSET) < 1e-4
    assert abs(y - (config.EYE_HEIGHT - config.TP_PIVOT_DROP)) < 1e-4
    assert np.allclose(cam.front, (0.0, 0.0, -1.0), atol=1e-6)


def test_camera_pulls_in_at_a_wall_and_eases_back_out():
    wall = CollisionWorld([_box((-5, 0, 2), (5, 5, 3))])
    cam = ThirdPersonCamera(_player(), wall)
    cam.snap()
    assert cam.position[2] < 2.0 - 0.2 + 1e-3
    cam.collision = CollisionWorld([])
    cam.update(1 / 60)
    first = cam.position[2]
    for _ in range(240):
        cam.update(1 / 60)
    assert cam.position[2] > first
    assert abs(cam.position[2] - config.TP_DISTANCE) < 0.01


def test_camera_stays_above_the_ground_and_hides_body_when_very_close():
    # Looking steeply up swings the camera down behind the player, into the ground without the clamp.
    player = _player()
    player.set_front((0.0, 0.9, -0.44))
    cam = ThirdPersonCamera(player, ground_at=lambda x, z: 1.0)
    cam.snap()
    assert cam.position[1] >= 1.3 - 1e-5

    boxed_in = ThirdPersonCamera(_player(), CollisionWorld([_box((-5, 0, 0.25), (5, 5, 1))]))
    boxed_in.snap()
    assert boxed_in.too_close


def test_zoom_is_clamped():
    cam = ThirdPersonCamera(_player())
    cam.zoom(-100)
    assert cam.distance == config.TP_MIN_DISTANCE
    cam.zoom(100)
    assert cam.distance == config.TP_MAX_DISTANCE
