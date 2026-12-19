import math
import os
import sys
import types
from collections import defaultdict

import numpy as np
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


def test_a_turns_left_with_the_bicycle_model_radius_below_the_grip_limit():
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 1.0)
    _drive(driver, _keys(pygame.K_a), 1.0)
    assert driver.steer < 0.0 and driver.yaw < 0.0
    assert driver.speed ** 2 / config.CAR_WHEELBASE * abs(math.tan(driver.steer)) < config.CAR_GRIP
    yaw0, x0, z0 = driver.yaw, driver.x, driver.z
    speed = driver.speed
    driver.update(_keys(pygame.K_a), None, DT)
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


def _wall_at(x):
    wall = types.SimpleNamespace(collidable=False, collider_boxes=[[x, 0.0, -5.0, x + 1.0, 3.0, 5.0]])
    return CollisionWorld([wall])


def test_the_automatic_gearbox_climbs_through_every_gear_below_the_redline():
    driver = CarDriver(0.0, 0.0, 0.0)
    gears = []
    for _ in range(int(15.0 / DT)):
        driver.update(_keys(pygame.K_w), None, DT)
        assert driver.rpm <= config.CAR_REDLINE_RPM
        if not gears or gears[-1] != driver.gear:
            gears.append(driver.gear)
    assert gears == list(range(1, len(config.CAR_GEAR_RATIOS) + 1))


def test_a_gear_change_briefly_cuts_the_drive():
    driver = CarDriver(0.0, 0.0, 0.0)
    while driver.gear < 2:
        driver.update(_keys(pygame.K_w), None, DT)
    assert driver.shift_timer > 0.0
    speed = driver.speed
    driver.update(_keys(pygame.K_w), None, DT)
    assert driver.speed <= speed


def test_the_gear_reads_neutral_standing_and_reverse_backing_up():
    driver = CarDriver(0.0, 0.0, 0.0)
    driver.update(_keys(), None, DT)
    assert driver.gear_text == "N"
    _drive(driver, _keys(pygame.K_s), 1.0)
    assert driver.speed < 0.0 and driver.gear_text == "R"


def test_braking_dips_the_nose_and_it_settles_once_stopped():
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 4.0)
    _drive(driver, _keys(pygame.K_SPACE), 0.3)
    assert driver.pitch > 1.0
    _drive(driver, _keys(pygame.K_SPACE), 1.5)
    _drive(driver, _keys(), 3.0)
    assert driver.speed == 0.0 and abs(driver.pitch) < 0.05


def test_a_right_turn_rolls_the_body_left_and_it_settles_going_straight():
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 4.0)
    _drive(driver, _keys(pygame.K_w, pygame.K_d), 1.0)
    assert driver.roll < -1.0
    _drive(driver, _keys(pygame.K_w), 3.0)
    assert abs(driver.roll) < 0.1
    assert abs(driver.pitch) <= config.CAR_MAX_LEAN and abs(driver.roll) <= config.CAR_MAX_LEAN


def test_a_fast_full_lock_turn_runs_wide_of_the_bicycle_model():
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 12.0)
    _drive(driver, _keys(pygame.K_w, pygame.K_d), 1.0)
    yaw0, x0, z0 = driver.yaw, driver.x, driver.z
    driver.update(_keys(pygame.K_w, pygame.K_d), None, DT)
    turn_per_metre = (driver.yaw - yaw0) / math.hypot(driver.x - x0, driver.z - z0)
    assert 0.0 < turn_per_metre < 0.8 * math.tan(driver.steer) / config.CAR_WHEELBASE
    assert abs(driver.speed * driver.speed * turn_per_metre) <= config.CAR_GRIP * 1.01


def test_the_handbrake_in_a_turn_slides_the_rear_out():
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 8.0)
    _drive(driver, _keys(pygame.K_w, pygame.K_d), 0.4)
    assert abs(driver.slip) < 0.01
    _drive(driver, _keys(pygame.K_SPACE, pygame.K_d), 0.4)
    assert driver.slip < -0.1
    assert abs(driver.slip) <= config.CAR_MAX_SLIP


def test_a_hard_crash_damages_the_car_but_a_slow_bump_does_not():
    driver = CarDriver(0.0, 0.0, 0.0)
    _drive(driver, _keys(pygame.K_w), 0.6, _wall_at(4.0))
    _drive(driver, _keys(), 3.0, _wall_at(4.0))
    assert driver.health == 1.0

    driver = CarDriver(0.0, 0.0, 0.0)
    impact = 0.0
    while not impact:
        impact = driver.update(_keys(pygame.K_w), None, DT, _wall_at(60.0))
    assert impact > config.CAR_DAMAGE_SPEED
    assert driver.last_damage > 0.0
    assert math.isclose(driver.health, 1.0 - (impact - config.CAR_DAMAGE_SPEED) * config.CAR_DAMAGE_PER_MS)


def test_a_wrecked_car_is_slower_and_pulls_to_one_side_until_repaired():
    driver = CarDriver(0.0, 0.0, 0.0)
    driver.health = 0.0
    _drive(driver, _keys(pygame.K_w), 25.0)
    assert driver.speed <= config.CAR_MAX_SPEED * config.CAR_DAMAGED_TOP_SPEED + 1e-6
    assert driver.yaw > 0.1
    driver.repair()
    assert driver.health_percent == 100
    _drive(driver, _keys(pygame.K_w), 25.0)
    assert driver.speed > 0.9 * config.CAR_MAX_SPEED


def test_set_pose_matches_the_matrix_product():
    from scene.scene import DynamicObject

    def rot(axis, deg):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        return {"x": np.array(((1, 0, 0), (0, c, -s), (0, s, c))),
                "y": np.array(((c, 0, s), (0, 1, 0), (-s, 0, c))),
                "z": np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))}[axis]

    obj = DynamicObject(None, None)
    obj.set_pose(1.0, 2.0, 3.0, 40.0, roll_deg=-3.0, pitch_deg=2.0)
    expected = rot("y", 40.0) @ rot("z", 2.0) @ rot("x", -3.0)
    assert np.allclose(obj.model[:3, :3], expected, atol=1e-6)
    assert np.allclose(obj.model[:3, 3], (1.0, 2.0, 3.0))
