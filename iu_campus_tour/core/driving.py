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
GRAVITY = 9.81
# Slower than this (m/s) the car counts as standing still for the gearbox.
STANDSTILL = 0.05
# Rev range below the redline over which drive fades out.
REDLINE_FADE = 400.0
# Torque left at idle and at the redline, as a share of the peak.
TORQUE_AT_ENDS = 0.6
# Longest step (s) the suspension springs take, so a frame hitch cannot make them blow up.
SPRING_MAX_DT = 1.0 / 30.0


def _obstacle_rows(obstacles):
    rows = np.asarray(obstacles if obstacles is not None else [], np.float32)
    return rows.reshape(-1, rows.shape[1] if rows.ndim == 2 and rows.shape[1] >= 3 else 3)[:, :3]


def _spring(angle, rate, target, stiffness, dt):
    rate += (stiffness * (target - angle) - config.CAR_SUSPENSION_DAMPING * rate) * dt
    return angle + rate * dt, rate


def _torque_share(rpm):
    peak, idle, redline = config.CAR_PEAK_TORQUE_RPM, config.CAR_IDLE_RPM, config.CAR_REDLINE_RPM
    span = (peak - idle) if rpm < peak else (redline - peak)
    share = 1.0 - (1.0 - TORQUE_AT_ENDS) * min(1.0, abs(rpm - peak) / span) ** 2
    return share * max(0.0, min(1.0, (redline - rpm) / REDLINE_FADE))


# The player's car: bicycle-model steering with a tyre grip limit, a 5-speed automatic gearbox,
# body pitch/roll on springs, damage, and collisions. yaw uses the traffic Agent convention,
# heading (cos yaw, sin yaw); D steers right, towards a larger yaw.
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
        # Gear: -1 reverse, 0 neutral, 1.. forward.
        self.gear = 0
        self.rpm = config.CAR_IDLE_RPM
        self.shift_timer = 0.0
        # Body lean in degrees: pitch nose down, roll towards the car's right side.
        self.pitch = self.roll = 0.0
        self.pitch_rate = self.roll_rate = 0.0
        # Angle (radians) between where the car travels and where it points; non-zero in a slide.
        self.slip = 0.0
        self.health = 1.0
        # Which way a damaged car pulls: 1 right, -1 left.
        self.pull_side = 1.0
        # Health the last update took off.
        self.last_damage = 0.0

    def circles(self):
        return car_circles(self.x, self.z, self.yaw)

    def _rpm_in(self, gear):
        ratio = config.CAR_GEAR_RATIOS[max(1, gear) - 1] * config.CAR_FINAL_DRIVE
        return abs(self.speed) / config.CAR_WHEEL_RADIUS * ratio * 60.0 / (2.0 * math.pi)

    def _gearbox(self, keys, dt):
        self.shift_timer = max(0.0, self.shift_timer - dt)
        forward, back = keys[pygame.K_w], keys[pygame.K_s]
        if self.speed < -STANDSTILL or (back and not forward and self.speed <= STANDSTILL):
            self.gear = -1
        elif self.speed <= STANDSTILL and not forward:
            self.gear = 0
        else:
            self.gear = max(1, self.gear)
            rpm = self._rpm_in(self.gear)
            if rpm > config.CAR_SHIFT_UP_RPM and self.gear < len(config.CAR_GEAR_RATIOS):
                self.gear += 1
                self.shift_timer = config.CAR_SHIFT_TIME
            elif rpm < config.CAR_SHIFT_DOWN_RPM and self.gear > 1:
                self.gear -= 1
                self.shift_timer = config.CAR_SHIFT_TIME
        self.rpm = config.CAR_IDLE_RPM if self.gear == 0 else max(config.CAR_IDLE_RPM, self._rpm_in(self.gear))

    def _drive_accel(self):
        if self.shift_timer > 0.0:
            return 0.0
        first = config.CAR_GEAR_RATIOS[0]
        ratio = config.CAR_GEAR_RATIOS[max(1, self.gear) - 1]
        return config.CAR_ACCEL * _torque_share(self.rpm) * (ratio / first) ** config.CAR_GEAR_PULL

    @property
    def top_speed(self):
        return config.CAR_MAX_SPEED * (1.0 - (1.0 - config.CAR_DAMAGED_TOP_SPEED) * (1.0 - self.health))

    def _new_speed(self, keys, dt):
        forward, back = keys[pygame.K_w], keys[pygame.K_s]
        speed = self.speed
        if forward and not back:
            speed += (config.CAR_BRAKE if speed < 0.0 else self._drive_accel()) * dt
        elif back and not forward:
            speed -= (config.CAR_BRAKE if speed > 0.0 else config.CAR_ACCEL) * dt
        elif abs(speed) < ROLL_STOP_SPEED:
            speed = 0.0
        else:
            speed -= math.copysign(min(abs(speed), ROLL_FRICTION * dt), speed)
        speed -= speed * min(1.0, config.CAR_DRAG * dt) * abs(speed) / config.CAR_MAX_SPEED
        if keys[pygame.K_SPACE]:
            speed -= math.copysign(min(abs(speed), config.CAR_HANDBRAKE * dt), speed)
        return max(-config.CAR_REVERSE_SPEED, min(self.top_speed, speed))

    def _steer(self, keys, dt):
        wanted = (1.0 if keys[pygame.K_d] else 0.0) - (1.0 if keys[pygame.K_a] else 0.0)
        share = min(1.0, abs(self.speed) / config.CAR_MAX_SPEED)
        lock = config.CAR_MAX_STEER * (1.0 - (1.0 - config.CAR_STEER_AT_SPEED) * share)
        step = config.CAR_STEER_RATE * dt
        pull = self.pull_side * config.CAR_DAMAGED_PULL * (1.0 - self.health)
        self.steer += max(-step, min(step, wanted * lock + pull - self.steer))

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

    # Turn rates (rad/s) of the path and of the body: the bicycle model, with the path held to the
    # tyres' grip. On the handbrake the body keeps turning while the path cannot: the rear slides.
    def _turn_rates(self, handbrake):
        geometric = self.speed / config.CAR_WHEELBASE * math.tan(self.steer)
        grip = config.CAR_GRIP * (config.CAR_HANDBRAKE_GRIP if handbrake else 1.0)
        sideways = abs(self.speed * geometric)
        path = geometric * min(1.0, grip / sideways) if sideways > 1e-9 else geometric
        return path, geometric if handbrake else path

    def _suspension(self, dt, long_accel, lat_accel):
        dt = min(dt, SPRING_MAX_DT)
        lean = config.CAR_MAX_LEAN
        pitch_target = max(-lean, min(lean, -long_accel / GRAVITY * config.CAR_PITCH_PER_G))
        roll_target = max(-lean, min(lean, -lat_accel / GRAVITY * config.CAR_ROLL_PER_G))
        self.pitch, self.pitch_rate = _spring(self.pitch, self.pitch_rate, pitch_target,
                                              config.CAR_PITCH_STIFFNESS, dt)
        self.roll, self.roll_rate = _spring(self.roll, self.roll_rate, roll_target,
                                            config.CAR_ROLL_STIFFNESS, dt)

    def _take_damage(self, impact):
        damage = max(0.0, impact - config.CAR_DAMAGE_SPEED) * config.CAR_DAMAGE_PER_MS
        if damage <= 0.0 or self.health <= 0.0:
            return
        if self.health == 1.0:
            self.pull_side = -1.0 if self.steer < 0.0 else 1.0
        self.last_damage = min(self.health, damage)
        self.health -= self.last_damage

    def repair(self):
        self.health, self.pull_side = 1.0, 1.0

    # Moves the car along its path in collision-checked substeps. Returns the speed it hit
    # something at, or 0.0.
    def _move(self, dt, handbrake, collision, obstacles):
        distance = abs(self.speed) * dt
        if distance < 1e-6:
            self.slip = 0.0
            return 0.0
        rows = _obstacle_rows(obstacles)
        steps = max(1, int(math.ceil(distance / SUBSTEP)))
        sub_dt = dt / steps
        path_rate, body_rate = self._turn_rates(handbrake)
        recover = min(1.0, config.CAR_SLIP_RECOVERY * sub_dt)
        for _ in range(steps):
            yaw = self.yaw + body_rate * sub_dt
            slip = self.slip + (path_rate - body_rate) * sub_dt
            slip = max(-config.CAR_MAX_SLIP, min(config.CAR_MAX_SLIP, slip - slip * recover))
            x = self.x + math.cos(yaw + slip) * self.speed * sub_dt
            z = self.z + math.sin(yaw + slip) * self.speed * sub_dt
            blocked = self._blocked(collision, rows, self.circles(), car_circles(x, z, yaw))
            if blocked is not None:
                self.hit = None if blocked == "static" else blocked
                impact = abs(self.speed)
                self.speed = -self.speed * config.CAR_BUMP
                self.slip = 0.0
                return impact
            self.x, self.z, self.yaw, self.slip = x, z, yaw, slip
        return 0.0

    # obstacles: (x, z, r, ...) rows of things the car must not drive into.
    # Returns the speed it hit something at, or 0.0.
    def update(self, keys, mouse_delta, dt, collision=None, obstacles=None):
        self.hit = None
        self.last_damage = 0.0
        self._look(mouse_delta, dt)
        self._steer(keys, dt)
        self._gearbox(keys, dt)
        before = self.speed
        self.speed = self._new_speed(keys, dt)
        handbrake = bool(keys[pygame.K_SPACE])
        impact = self._move(dt, handbrake, collision, obstacles)
        self._take_damage(impact)
        if dt > 0.0:
            lateral = self.speed * self._turn_rates(handbrake)[0]
            self._suspension(dt, (self.speed - before) / dt, lateral)
        return impact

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
        camera.pitch = self.look_pitch - self.pitch + (0.0 if self.seat_view else CHASE_PITCH)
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

    @property
    def gear_text(self):
        return {-1: "R", 0: "N"}.get(self.gear, str(self.gear))

    @property
    def health_percent(self):
        return round(self.health * 100.0)

