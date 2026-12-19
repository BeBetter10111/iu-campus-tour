import math
import os
import sys
from types import SimpleNamespace

import numpy as np
from pytest import approx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.player import PlayerController
from graphics.fence import fence_for_polygon, oriented_rect
from scene.collision import CollisionWorld
from scene.geometry2d import point_in_edges, rings_to_edges

Y = config.EYE_HEIGHT
R = config.PLAYER_RADIUS
# Distance past a ledge's edge where the player no longer stands on it.
SUPPORT_GAP = 0.2


def _shape(ring, height):
    return SimpleNamespace(collidable=False, collider_shapes=[(ring, 0.0, height)])


def _box(x0, z0, x1, z1, height):
    return SimpleNamespace(collidable=False, collider_boxes=np.array([[x0, 0.0, z0, x1, height, z1]], np.float32))


# A 20 m wall at 45°, 1 m thick, its near face passing through the origin.
DIAGONAL_WALL = oriented_rect(math.sqrt(0.5) * 0.5, -math.sqrt(0.5) * 0.5, 20.0, 1.0, math.radians(45))


def test_walking_at_an_angle_into_a_diagonal_wall_slides_along_it():
    world = CollisionWorld([_shape(DIAGONAL_WALL, 10.0)])
    edges = rings_to_edges([DIAGONAL_WALL])
    start = np.array([-1.0, Y, 1.0], np.float32)
    # Heading +x, 45° into the wall: the old per-axis move stopped dead here.
    pos = start
    for _ in range(40):
        pos = world.move(pos, np.array([0.1, 0.0, 0.0], np.float32))
        assert not world.collides(pos) and not point_in_edges(pos[0], pos[2], edges)
    along = np.dot(pos[[0, 2]] - start[[0, 2]], (math.sqrt(0.5), math.sqrt(0.5)))
    assert along > 0.5 * 4.0 * math.sqrt(0.5)


def test_walking_straight_into_a_wall_stops_one_radius_away():
    world = CollisionWorld([_box(-5, 2, 5, 3, 5)])
    pos = np.array([0.0, Y, 0.0], np.float32)
    for _ in range(30):
        pos = world.move(pos, np.array([0.0, 0.0, 0.2], np.float32))
    assert 2.0 - R - 0.05 < pos[2] < 2.0 - R + 1e-3 and abs(pos[0]) < 1e-3


def test_diagonal_fence_collider_hugs_the_fence():
    _, shapes, _ = fence_for_polygon([(0, 0), (30, 30), (0, 30)])
    world = CollisionWorld([SimpleNamespace(collidable=False, collider_shapes=shapes)])
    # 0.45 m off the diagonal: inside the old axis-aligned pieces, clear of the real fence.
    off = 0.45 + R
    assert not world.collides(np.array([10 + off * math.sqrt(0.5), Y, 10 - off * math.sqrt(0.5)]))
    assert world.collides(np.array([10.0, Y, 10.0]))


def test_low_ledges_are_walkable_and_higher_ones_block():
    low = CollisionWorld([_box(0, 0, 4, 4, 0.3)])
    assert not low.collides(np.array([2.0, Y, 2.0]))
    assert low.support_height(2.0, 2.0, 0.0) == approx(0.3)
    assert low.support_height(4.0 + SUPPORT_GAP, 2.0, 0.0) == 0.0
    walked = low.move(np.array([-1.0, Y, 2.0], np.float32), np.array([2.0, 0.0, 0.0], np.float32))
    assert walked[0] > 0.9

    high = CollisionWorld([_box(0, 0, 4, 4, 0.5)])
    assert high.collides(np.array([0.1, Y, 2.0]))
    assert high.support_height(2.0, 2.0, 0.0) == 0.0


def test_standing_on_top_of_a_box():
    world = CollisionWorld([_box(0, 0, 4, 4, 0.8)])
    on_top = np.array([2.0, 0.8 + Y, 2.0], np.float32)
    assert not world.collides(on_top)
    assert world.support_height(2.0, 2.0, 0.8) == approx(0.8)


def test_player_ground_follows_a_ledge():
    world = CollisionWorld([_box(0, 0, 4, 4, 0.3)])
    camera = SimpleNamespace(fly_mode=False, position=np.array([2.0, Y, 2.0], np.float32))
    player = PlayerController(camera, world, ground_at=lambda x, z: 0.0)
    assert abs(player.eye_height_here() - (0.3 + Y)) < 1e-6
    camera.position[0] = 6.0
    assert abs(player.eye_height_here() - Y) < 1e-6
