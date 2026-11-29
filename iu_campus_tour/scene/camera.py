import numpy as np
import pygame

import config
from graphics import math3d as m3d

WORLD_UP = np.array([0.0, 1.0, 0.0], dtype=np.float32)


class FirstPersonCamera:
    def __init__(self, position=(0.0, config.EYE_HEIGHT, 8.0), yaw=-90.0, pitch=0.0):
        self.position = np.array(position, dtype=np.float32)
        self.yaw = yaw          # degrees, 0 = +X, -90 = -Z
        self.pitch = pitch      # degrees, clamped to +-89
        self.fly_mode = False   # free flight (E/SPACE up, Q/Ctrl down)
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
        self.pitch = max(-89.0, min(89.0, self.pitch - dy * config.MOUSE_SENSITIVITY))
        self._update_vectors()

    def _move(self, keys, dt, flying):
        """Movement for one frame from WASD; when `flying`, also up/down and faster."""
        speed = config.RUN_SPEED if keys[pygame.K_LSHIFT] else config.WALK_SPEED
        forward = self.front if self.fly_mode else m3d.normalize([self.front[0], 0.0, self.front[2]])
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
            speed *= getattr(config, "FLY_SPEED_MULT", 2.0)
        length = np.linalg.norm(move)
        return move / length * speed * dt if length > 0 else move

    def get_move_delta(self, keys, dt):
        """Desired displacement this frame (collision is applied by the caller)."""
        return self._move(keys, dt, flying=self.fly_mode)

    def process_keyboard(self, keys, dt):
        """Move directly without collision, staying at eye height unless flying."""
        self.position += self._move(keys, dt, flying=False)
        if not self.fly_mode:
            self.position[1] = config.EYE_HEIGHT

    def get_view_matrix(self):
        return m3d.look_at(self.position, self.position + self.front, WORLD_UP)

    def get_projection_matrix(self, aspect):
        return m3d.perspective(config.FOV, aspect, config.NEAR_PLANE, config.FAR_PLANE)

    def set_front(self, direction):
        d = m3d.normalize(direction)
        self.pitch = np.degrees(np.arcsin(d[1]))
        self.yaw = np.degrees(np.arctan2(d[2], d[0]))
        self._update_vectors()
