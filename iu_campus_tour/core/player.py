import numpy as np

import config

GROUNDED_TOLERANCE = 0.05
GROUND_FOLLOW_RATE = 14.0
FLY_MIN_HEIGHT = 0.3

DEFAULT_SPAWN_POS = (0.0, config.EYE_HEIGHT, 15.0)
DEFAULT_SPAWN_YAW = -90.0


class PlayerController:

    def __init__(self, camera, collision, ground_at,
                 spawn_pos=DEFAULT_SPAWN_POS, spawn_yaw=DEFAULT_SPAWN_YAW):
        self.camera = camera
        self.collision = collision
        self.ground_at = ground_at
        self.spawn_pos = spawn_pos
        self.spawn_yaw = spawn_yaw
        self.jump_velocity = 0.0
        self.just_landed = False

    @property
    def grounded(self):
        return not self.camera.fly_mode and self.jump_velocity == 0.0

    # Ground is the terrain (stairs) or a low ledge the player can stand on, whichever is higher.
    def eye_height_here(self):
        position = self.camera.position
        x, z = float(position[0]), float(position[2])
        ground = self.ground_at(x, z)
        if self.collision is not None:
            feet = float(position[1]) - config.EYE_HEIGHT
            ground = max(ground, self.collision.support_height(x, z, feet))
        return ground + config.EYE_HEIGHT

    def spot_is_clear(self, x, z):
        y = self.ground_at(x, z) + config.EYE_HEIGHT
        return not self.collision.collides(np.array([x, y, z], dtype=np.float32))

    def respawn(self):
        self.jump_velocity = 0.0
        self.camera.position[:] = self.spawn_pos
        self.camera.yaw, self.camera.pitch = self.spawn_yaw, 0.0
        self.camera._update_vectors()

    def snap_to_ground(self):
        self.camera.position[1] = self.eye_height_here()

    # Returns True when the player was stuck inside an obstacle and got respawned.
    def drop_to_ground(self):
        self.snap_to_ground()
        if self.collision.collides(self.camera.position):
            self.respawn()
            return True
        return False

    def land(self):
        self.jump_velocity = 0.0
        self.drop_to_ground()

    # Returns True when a jump started.
    def try_jump(self):
        if self.camera.fly_mode:
            return False
        on_ground = self.camera.position[1] <= self.eye_height_here() + GROUNDED_TOLERANCE
        if self.jump_velocity == 0.0 and on_ground:
            self.jump_velocity = config.JUMP_SPEED
            return True
        return False

    def toggle_fly(self):
        self.camera.fly_mode = not self.camera.fly_mode
        return self.camera.fly_mode

    # mouse_delta is None while the mouse is released.
    def update(self, keys, mouse_delta, dt):
        camera = self.camera
        self.just_landed = False
        if mouse_delta is not None:
            camera.process_mouse(*mouse_delta)

        delta = camera.get_move_delta(keys, dt)
        if camera.fly_mode:
            camera.position = camera.position + np.asarray(delta, dtype=np.float32)
            camera.position[1] = max(camera.position[1], FLY_MIN_HEIGHT)
            return
        camera.position = self.collision.move(camera.position, delta)

        ground_y = self.eye_height_here()
        if self.jump_velocity != 0.0:
            self.jump_velocity -= config.GRAVITY * dt
            camera.position[1] += self.jump_velocity * dt
            if camera.position[1] <= ground_y:
                camera.position[1] = ground_y
                self.jump_velocity = 0.0
                self.just_landed = True
        else:
            camera.position[1] += (ground_y - camera.position[1]) * min(1.0, GROUND_FOLLOW_RATE * dt)
