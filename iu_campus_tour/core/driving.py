import math

import numpy as np
import pygame

import config
from scene.collision import SUBSTEP
from scene.parked_cars import CAR_TOP, car_circles

LOOK_YAW_LIMIT = 150.0
LOOK_PITCH_LIMITS = (-60.0, 40.0)
# Below this speed (m/s) an idle car rolls to a stop instead of creeping.
ROLL_STOP_SPEED = 0.3
ROLL_FRICTION = 1.0
# Getting out: how far from the car's centre to the side, and to the front or back.
EXIT_SIDE = 1.8
EXIT_END = 3.2
# The chase view looks this many degrees down at the car.
CHASE_PITCH = -8.0


def _obstacle_rows(obstacles):
    rows = np.asarray(obstacles if obstacles is not None else [], np.float32)
    return rows.reshape(-1, rows.shape[1] if rows.ndim == 2 and rows.shape[1] >= 3 else 3)[:, :3]


# The player's car: simple bicycle-model driving with collisions. yaw uses the traffic Agent
# convention, heading (cos yaw, sin yaw); D steers right, towards a larger yaw.
class CarDriver:

    def __init__(self, x, z, yaw, ground_at=None):
        self.x, self.z, self.yaw = float(x), float(z), float(yaw)
        self.ground_at = ground_at or (lambda x, z: 0.0)
        self.speed = 0.0
        self.steer = 0.0
        self.look_yaw = 0.0
        self.look_pitch = 0.0
        self.seat_view = False
        # Centre of the obstacle circle the last update ran into; None if nothing, or a wall.
        self.hit = None

    def circles(self):
        return car_circles(self.x, self.z, self.yaw)

    def _new_speed(self, keys, dt):
        forward, back = keys[pygame.K_w], keys[pygame.K_s]
        speed = self.speed
        if forward and not back:
            speed += (config.CAR_BRAKE if speed < 0.0 else config.CAR_ACCEL) * dt
        elif back and not forward:
            speed -= (config.CAR_BRAKE if speed > 0.0 else config.CAR_ACCEL) * dt
        elif abs(speed) < ROLL_STOP_SPEED:
            speed = 0.0
        else:
            speed -= math.copysign(min(abs(speed), ROLL_FRICTION * dt), speed)
        speed -= speed * min(1.0, config.CAR_DRAG * dt) * abs(speed) / config.CAR_MAX_SPEED
        if keys[pygame.K_SPACE]:
            speed -= math.copysign(min(abs(speed), config.CAR_HANDBRAKE * dt), speed)
        return max(-config.CAR_REVERSE_SPEED, min(config.CAR_MAX_SPEED, speed))

    def _steer(self, keys, dt):
        wanted = (1.0 if keys[pygame.K_d] else 0.0) - (1.0 if keys[pygame.K_a] else 0.0)
        share = min(1.0, abs(self.speed) / config.CAR_MAX_SPEED)
        lock = config.CAR_MAX_STEER * (1.0 - (1.0 - config.CAR_STEER_AT_SPEED) * share)
        step = config.CAR_STEER_RATE * dt
        self.steer += max(-step, min(step, wanted * lock - self.steer))

    def _look(self, mouse_delta, dt):
        dx, dy = mouse_delta if mouse_delta is not None else (0.0, 0.0)
        if dx or dy:
            self.look_yaw = max(-LOOK_YAW_LIMIT, min(LOOK_YAW_LIMIT, self.look_yaw + dx * config.MOUSE_SENSITIVITY))
            low, high = LOOK_PITCH_LIMITS
            self.look_pitch = max(low, min(high, self.look_pitch - dy * config.MOUSE_SENSITIVITY))
        elif abs(self.speed) > 1.0:
            self.look_yaw -= self.look_yaw * min(1.0, config.CAR_LOOK_RETURN * dt)

    # What the car's circles newly touch: "static" for a collider, the (x, z) centre of an obstacle
    # circle they move further into, or None.
    def _blocked(self, collision, rows, before, after):
        for (bx, bz, _r), (ax, az, r) in zip(before, after):
            if collision is not None:
                ground = float(self.ground_at(ax, az))
                bottom, top = ground + config.STEP_HEIGHT, ground + CAR_TOP
                if (collision.circle_blocked(ax, az, r, bottom, top)
                        and not collision.circle_blocked(bx, bz, r, bottom, top)):
                    return "static"
            if len(rows):
                gap = r + rows[:, 2]
                now = np.hypot(rows[:, 0] - ax, rows[:, 1] - az)
                was = np.hypot(rows[:, 0] - bx, rows[:, 1] - bz)
                hits = np.flatnonzero((now < gap) & (now < was - 1e-4))
                if len(hits):
                    k = hits[int(np.argmin(now[hits] - gap[hits]))]
                    return float(rows[k, 0]), float(rows[k, 1])
        return None

    # obstacles: (x, z, r, ...) rows of things the car must not drive into.
    # Returns the speed it hit something at, or 0.0.
    def update(self, keys, mouse_delta, dt, collision=None, obstacles=None):
        self.hit = None
        self._look(mouse_delta, dt)
        self._steer(keys, dt)
        self.speed = self._new_speed(keys, dt)
        distance = abs(self.speed) * dt
        if distance < 1e-6:
            return 0.0
        rows = _obstacle_rows(obstacles)
        steps = max(1, int(math.ceil(distance / SUBSTEP)))
        sub_dt = dt / steps
        for _ in range(steps):
            yaw = self.yaw + self.speed / config.CAR_WHEELBASE * math.tan(self.steer) * sub_dt
            x = self.x + math.cos(yaw) * self.speed * sub_dt
            z = self.z + math.sin(yaw) * self.speed * sub_dt
            blocked = self._blocked(collision, rows, self.circles(), car_circles(x, z, yaw))
            if blocked is not None:
                self.hit = None if blocked == "static" else blocked
                impact = abs(self.speed)
                self.speed = -self.speed * config.CAR_BUMP
                return impact
            self.x, self.z, self.yaw = x, z, yaw
        return 0.0

    def eye(self):
        forward, height, left = config.CAR_SEAT
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        x = self.x + c * forward + s * left
        z = self.z + s * forward - c * left
        return x, float(self.ground_at(self.x, self.z)) + height, z

    # Puts the player's first-person camera in the driver's seat, looking ahead plus the look-around.
    def seat_camera(self, camera):
        camera.position = np.array(self.eye(), np.float32)
        camera.yaw = math.degrees(self.yaw) + self.look_yaw
        camera.pitch = self.look_pitch + (0.0 if self.seat_view else CHASE_PITCH)
        camera._update_vectors()

    # Where the player can stand after getting out: driver side, other side, back, front; or None.
    def exit_spot(self, spot_is_clear, obstacles=None):
        rows = _obstacle_rows(obstacles)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        offsets = ((0.0, EXIT_SIDE), (0.0, -EXIT_SIDE), (-EXIT_END, 0.0), (EXIT_END, 0.0))
        for forward, left in offsets:
            x = self.x + c * forward + s * left
            z = self.z + s * forward - c * left
            if len(rows) and np.any(np.hypot(rows[:, 0] - x, rows[:, 1] - z)
                                    < rows[:, 2] + config.PLAYER_RADIUS):
                continue
            if spot_is_clear(x, z):
                return x, z
        return None

    @property
    def km_h(self):
        return abs(self.speed) * 3.6

