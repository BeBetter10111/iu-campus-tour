import numpy as np
import pygame

import config
from graphics import math3d as m3d

WORLD_UP = np.array([0.0, 1.0, 0.0], dtype=np.float32)
PITCH_LIMIT = 89.0
DEFAULT_FLY_SPEED_MULT = 2.0


class FirstPersonCamera:

    def __init__(self, position=(0.0, config.EYE_HEIGHT, 8.0), yaw=-90.0, pitch=0.0):
        self.position = np.array(position, dtype=np.float32)
        self.yaw = yaw
        self.pitch = pitch
        self.fly_mode = False
        self._update_vectors()

    def _update_vectors(self):
        yaw, pitch = np.radians(self.yaw), np.radians(self.pitch)
        self.front = m3d.normalize([
            np.cos(yaw) * np.cos(pitch),
            np.sin(pitch),
            np.sin(yaw) * np.cos(pitch),
        ])
        self.right = m3d.normalize(np.cross(self.front, WORLD_UP))

    def process_mouse(self, dx, dy):
        self.yaw += dx * config.MOUSE_SENSITIVITY
        self.pitch = max(-PITCH_LIMIT, min(PITCH_LIMIT, self.pitch - dy * config.MOUSE_SENSITIVITY))
        self._update_vectors()

    def _move(self, keys, dt, flying):
        speed = config.RUN_SPEED if keys[pygame.K_LSHIFT] else config.WALK_SPEED
        if self.fly_mode:
            forward = self.front
        else:
            forward = m3d.normalize([self.front[0], 0.0, self.front[2]])

        move = np.zeros(3, dtype=np.float32)
        if keys[pygame.K_w]:
            move += forward
        if keys[pygame.K_s]:
            move -= forward
        if keys[pygame.K_d]:
            move += self.right
        if keys[pygame.K_a]:
            move -= self.right
        if flying:
            if keys[pygame.K_e] or keys[pygame.K_SPACE]:
                move[1] += 1.0
            if keys[pygame.K_q] or keys[pygame.K_LCTRL]:
                move[1] -= 1.0
            speed *= getattr(config, "FLY_SPEED_MULT", DEFAULT_FLY_SPEED_MULT)

        length = np.linalg.norm(move)
        return move / length * speed * dt if length > 0 else move

    def get_move_delta(self, keys, dt):
        return self._move(keys, dt, flying=self.fly_mode)

    def get_view_matrix(self):
        return m3d.look_at(self.position, self.position + self.front, WORLD_UP)

    def get_projection_matrix(self, aspect):
        return m3d.perspective(config.FOV, aspect, config.NEAR_PLANE, config.FAR_PLANE)

    def set_front(self, direction):
        d = m3d.normalize(direction)
        self.pitch = np.degrees(np.arcsin(d[1]))
        self.yaw = np.degrees(np.arctan2(d[2], d[0]))
        self._update_vectors()


GROUND_CLEARANCE = 0.3
WALL_MARGIN = 0.2
PROBE_RADIUS = 0.2


# Over-the-shoulder view of a FirstPersonCamera (the player). It only renders: the player keeps
# its own position, yaw and pitch, so movement and the mouse work as in first person.
class ThirdPersonCamera:

    def __init__(self, target, collision=None, ground_at=None, shoulder=None, pivot_drop=None,
                 distance=None, min_distance=None, max_distance=None):
        self.target = target
        self.collision = collision
        self.ground_at = ground_at or (lambda x, z: 0.0)
        self.shoulder = config.TP_SHOULDER_OFFSET if shoulder is None else shoulder
        self.pivot_drop = config.TP_PIVOT_DROP if pivot_drop is None else pivot_drop
        self.distance = config.TP_DISTANCE if distance is None else distance
        self.min_distance = config.TP_MIN_DISTANCE if min_distance is None else min_distance
        self.max_distance = config.TP_MAX_DISTANCE if max_distance is None else max_distance
        self.boom = self.distance
        self.position = np.array(target.position, dtype=np.float32)
        self.front = target.front

    @property
    def too_close(self):
        return self.boom < config.TP_HIDE_DISTANCE

    def zoom(self, steps):
        self.distance = float(np.clip(self.distance + steps * config.TP_ZOOM_STEP,
                                      self.min_distance, self.max_distance))

    def snap(self):
        self.boom = self.distance
        self.update(0.0)

    def update(self, dt):
        target = self.target
        self.front = target.front
        eye = np.asarray(target.position, dtype=np.float32)
        pivot = eye + target.right * self.shoulder
        pivot[1] -= self.pivot_drop
        # Probe from the eye so the shoulder offset can't poke through a wall beside the player.
        wanted = pivot - self.front * self.distance
        direction = wanted - eye
        reach = float(np.linalg.norm(direction))
        clear = reach
        if self.collision is not None:
            clear = self.collision.clear_distance(eye, wanted, PROBE_RADIUS)
            if clear < reach:
                clear = max(0.0, clear - WALL_MARGIN)

        if clear < self.boom or dt <= 0.0:
            self.boom = clear
        else:
            self.boom += (clear - self.boom) * min(1.0, config.TP_RETURN_RATE * dt)
        self.boom = min(self.boom, reach)

        position = eye + direction / max(reach, 1e-6) * self.boom
        floor = float(self.ground_at(float(position[0]), float(position[2]))) + GROUND_CLEARANCE
        position[1] = max(position[1], floor)
        self.position = position

    def get_view_matrix(self):
        return m3d.look_at(self.position, self.position + self.front, WORLD_UP)

    def get_projection_matrix(self, aspect):
        return m3d.perspective(config.FOV, aspect, config.NEAR_PLANE, config.FAR_PLANE)
