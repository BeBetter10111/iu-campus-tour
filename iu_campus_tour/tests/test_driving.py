import math
import os
import sys
import types
from collections import defaultdict

import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.driving import CarDriver
from scene.collision import CollisionWorld
from scene.parked_cars import CAR_CIRCLE_OFFSET, CAR_CIRCLE_RADIUS

DT = 1 / 60


def _keys(*pressed):
    return defaultdict(bool, {key: True for key in pressed})


def _drive(driver, keys, seconds, collision=None, obstacles=None):
    for _ in range(int(seconds / DT)):
        driver.update(keys, None, DT, collision, obstacles)


def test_w_accelerates_along_the_heading_up_to_top_speed():
    driver = CarDriver(0.0, 0.0, math.pi / 2)
    _drive(driver, _keys(pygame.K_w), 1.0)
    assert 0.0 < driver.speed < config.CAR_MAX_SPEED
    _drive(driver, _keys(pygame.K_w), 20.0)
    assert 0.9 * config.CAR_MAX_SPEED < driver.speed <= config.CAR_MAX_SPEED
    assert abs(driver.x) < 1e-6 and driver.z > 50.0


def test_a_turns_left_with_the_bicycle_model_radius():
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 2.0)
    _drive(driver, _keys(pygame.K_w, pygame.K_a), 1.0)
    assert driver.steer < 0.0 and driver.yaw < 0.0
    yaw0, x0, z0 = driver.yaw, driver.x, driver.z
    speed = driver.speed
    driver.update(_keys(pygame.K_w, pygame.K_a), None, DT)
    travelled = math.hypot(driver.x - x0, driver.z - z0)
    turn_per_metre = (driver.yaw - yaw0) / travelled
    assert math.isclose(turn_per_metre, math.tan(driver.steer) / config.CAR_WHEELBASE, rel_tol=0.05)
    assert speed > 0.0


def test_s_brakes_then_reverses():
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 2.0)
    _drive(driver, _keys(pygame.K_s), 4.0)
    assert -config.CAR_REVERSE_SPEED <= driver.speed < 0.0


def test_idle_car_rolls_to_a_stop():
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 2.0)
    _drive(driver, _keys(), 30.0)
    assert driver.speed == 0.0


def test_a_wall_stops_the_car():
    wall = types.SimpleNamespace(collidable=False, collider_boxes=[[10.0, 0.0, -5.0, 11.0, 3.0, 5.0]])
    collision = CollisionWorld([wall])
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 6.0, collision)
    assert driver.x + CAR_CIRCLE_OFFSET + CAR_CIRCLE_RADIUS <= 10.0 + 1e-3
    assert abs(driver.speed) < 2.0


def test_a_low_kerb_does_not_stop_the_car():
    kerb = types.SimpleNamespace(collidable=False, collider_boxes=[[10.0, 0.0, -5.0, 11.0, 0.15, 5.0]])
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 6.0, CollisionWorld([kerb]))
    assert driver.x > 15.0


def test_the_hit_names_the_obstacle_circle_but_not_a_wall():
    driver = CarDriver(0.0, 0.0, 0.0)
    obstacles = [(10.0, 0.0, 0.3, 1.8), (-30.0, 0.0, 0.9, 1.5)]
    impact = 0.0
    while not impact:
        impact = driver.update(_keys(pygame.K_w), None, DT, None, obstacles)
    assert driver.hit == (10.0, 0.0)

    wall = types.SimpleNamespace(collidable=False, collider_boxes=[[10.0, 0.0, -5.0, 11.0, 3.0, 5.0]])
    driver, impact = CarDriver(0.0, 0.0, 0.0), 0.0
    while not impact:
        impact = driver.update(_keys(pygame.K_w), None, DT, CollisionWorld([wall]))
    assert driver.hit is None


def test_an_obstacle_circle_stops_the_car():
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 6.0, obstacles=[(10.0, 0.0, 0.9, 1.5)])
    front = driver.x + CAR_CIRCLE_OFFSET
    assert math.hypot(front - 10.0, driver.z) >= CAR_CIRCLE_RADIUS + 0.9 - 1e-3


def test_exit_spot_falls_back_to_the_other_side():
    driver = CarDriver(0.0, 0.0, 0.0)
    assert driver.exit_spot(lambda x, z: True) == (0.0, -1.8)
    x, z = driver.exit_spot(lambda x, z: z > 0.0)
    assert math.isclose(x, 0.0, abs_tol=1e-9) and math.isclose(z, 1.8)
    assert driver.exit_spot(lambda x, z: False) is None


def test_seat_camera_follows_the_car_heading():
    from scene.camera import FirstPersonCamera
    driver = CarDriver(5.0, 5.0, math.pi / 2)
    driver.seat_view = True
    camera = FirstPersonCamera()
    driver.seat_camera(camera)
    assert math.isclose(camera.yaw, 90.0)
    assert abs(float(camera.front[2]) - 1.0) < 1e-6
    assert math.isclose(float(camera.position[1]), config.CAR_SEAT[1])
