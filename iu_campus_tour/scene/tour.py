import numpy as np

import config


class TourController:
    """Moves the camera along a path at constant speed, looking ahead along it."""

    def __init__(self, path):
        self.path = path
        self.s = 0.0                 # distance travelled along the path (m)
        self.paused = False
        self.speed = config.TOUR_SPEED

    def _place(self, camera):
        """Put the camera at the current distance; return the direction to the look-ahead point."""
        camera.position = self.path.point_at_distance(self.s)
        return self.path.point_at_distance(self.s + config.TOUR_LOOK_AHEAD) - camera.position

    def start(self, camera):
        self.s = 0.0
        desired = self._place(camera)
        if np.linalg.norm(desired) > 1e-6:
            camera.set_front(desired)

    def update(self, camera, dt):
        if not self.paused:
            self.s += self.speed * dt
            desired = self._place(camera)
            if np.linalg.norm(desired) > 1e-6:
                desired /= np.linalg.norm(desired)
            # Turn smoothly towards the look-ahead direction.
            k = 1 - np.exp(-config.TOUR_LOOK_SMOOTH * dt)
            front = camera.front * (1 - k) + desired * k
            if np.linalg.norm(front) > 1e-6:
                camera.set_front(front)
        if self.path.closed:
            self.s %= self.path.total_length

    def progress(self):
        """Return tour progress from 0 to 1."""
        s = self.s % self.path.total_length if self.path.closed else self.s
        return min(max(s / self.path.total_length, 0.0), 1.0)
