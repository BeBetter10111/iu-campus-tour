import numpy as np

import config

YIELD_DISTANCE = 4.0
YIELD_MAX_WAIT = 2.0
YIELD_IGNORE = 2.0
ACCEL = 4.0
CAR_RADIUS_MIN = 0.6
CAR_LOOKAHEAD = 9.0

SIDESTEP_MAX = 3.2
SIDESTEP_SPEED = 1.8
SIDESTEP_GAP = {False: 0.35, True: 0.6}
SIDESTEP_SAMPLE = 0.4

STOP_APPROACH_MIN = 0.8
STOP_APPROACH_RATE = 0.9
HEIGHT_FOLLOW_RATE = 8.0
DEFAULT_STOP_SECONDS = 7.0


class TourController:

    def __init__(self, path, height_fn=None, clear_fn=None, stops=None, dwell_seconds=None, stop_looks=None):
        self.path = path
        total = max(float(path.total_length), 1e-9)
        self.stops = [float(s) % total for s in (stops or [])]
        looks = list(stop_looks or [])
        self.stop_looks = [looks[i] if i < len(looks) else None for i in range(len(self.stops))]
        if dwell_seconds is None:
            dwell_seconds = getattr(config, "TOUR_STOP_SECONDS", DEFAULT_STOP_SECONDS)
        self.dwell_seconds = float(dwell_seconds)

        self.at_stop = False
        self.stop_index = None
        self.dwell_remaining = 0.0
        self.height_fn = height_fn
        self.clear_fn = clear_fn
        self.offset = 0.0
        self._offset_target = 0.0
        self._lift = 0.0
        self.s = 0.0
        self.paused = False
        self.speed = config.TOUR_SPEED
        self.velocity = 0.0
        self.waiting = False
        self._wait = 0.0
        self._ignore = 0.0

    def start(self, camera):
        self.s = 0.0
        self._lift = 0.0
        self.velocity = 0.0
        self.waiting, self._wait, self._ignore = False, 0.0, 0.0
        self.offset = self._offset_target = 0.0
        self.at_stop, self.stop_index, self.dwell_remaining = False, None, 0.0

        camera.position = self.path.point_at_distance(self.s)
        desired = self.path.point_at_distance(self.s + config.TOUR_LOOK_AHEAD) - camera.position
        if np.linalg.norm(desired) > 1e-6:
            camera.set_front(desired)

        if self._stops_enabled():
            total = self.path.total_length
            for i, stop_s in enumerate(self.stops):
                if min(stop_s, total - stop_s) < 1e-6:
                    self._arrive(i)
                    break

    def _stops_enabled(self):
        return bool(self.stops) and self.dwell_seconds > 0.0

    def _arrive(self, i):
        self.at_stop, self.stop_index = True, i
        self.dwell_remaining = self.dwell_seconds
        self.s, self.velocity = self.stops[i], 0.0

    # Puts the camera straight at stop i, facing what it shows, and restarts the stop's wait.
    def jump_to_stop(self, i, camera):
        self.offset = self._offset_target = 0.0
        self.waiting, self._wait, self._ignore = False, 0.0, 0.0
        self._arrive(i)
        self._lift = 0.0
        if self.height_fn is not None:
            here = self.path.point_at_distance(self.s)
            self._lift = float(self.height_fn(float(here[0]), float(here[2])))
        self._place_camera(camera, 0.0)
        look = self._look_target()
        if look is not None:
            desired = np.array([float(look[0]) - float(camera.position[0]), 0.0,
                                float(look[1]) - float(camera.position[2])], dtype=np.float32)
        else:
            desired = (self.path.point_at_distance(self.s + config.TOUR_LOOK_AHEAD)
                       - self.path.point_at_distance(self.s))
        if np.linalg.norm(desired) > 1e-6:
            camera.set_front(desired)

    def skip_stop(self):
        if self.at_stop:
            self.at_stop, self.dwell_remaining = False, 0.0

    def _crossed_stop(self, s_old, s_new):
        if not self._stops_enabled() or s_new <= s_old:
            return None
        total = self.path.total_length
        best, best_s = None, None
        for i, stop_s in enumerate(self.stops):
            for candidate in (stop_s, stop_s + total):
                if s_old < candidate <= s_new and (best_s is None or candidate < best_s):
                    best, best_s = i, candidate
        return best

    def _distance_to_next_stop(self):
        if not self._stops_enabled():
            return None
        total = self.path.total_length
        s = self.s % total
        return min(((stop_s - s) % total) or total for stop_s in self.stops)

    def _look_target(self):
        if self.at_stop and self.stop_index is not None:
            return self.stop_looks[self.stop_index]
        return None

    def _frame(self):
        here = self.path.point_at_distance(self.s)
        ahead = self.path.point_at_distance(self.s + 1.0) - here
        tx, tz = float(ahead[0]), float(ahead[2])
        length = (tx * tx + tz * tz) ** 0.5
        if length < 1e-6:
            return here, None, None
        tx, tz = tx / length, tz / length
        return here, (tx, tz), (-tz, tx)

    def _local(self, obstacles):
        here, tangent, normal = self._frame()
        if tangent is None or obstacles is None or len(obstacles) == 0:
            return None
        obs = np.asarray(obstacles, dtype=np.float32)
        dx, dz, radius = obs[:, 0] - here[0], obs[:, 1] - here[2], obs[:, 2]
        forward = dx * tangent[0] + dz * tangent[1]
        lateral = dx * normal[0] + dz * normal[1]
        return forward, lateral, radius, radius >= CAR_RADIUS_MIN

    def _blocker(self, local):
        if local is None:
            return None
        forward, lateral, radius, is_car = local
        reach = np.where(is_car, CAR_LOOKAHEAD, YIELD_DISTANCE) + radius
        in_lane = np.abs(lateral - self.offset) < config.PLAYER_RADIUS + radius
        hit = (forward > 0.0) & (forward < reach) & in_lane
        if not hit.any():
            return None
        candidates = np.flatnonzero(hit)
        return int(candidates[np.argmin(forward[candidates])])

    def _is_clear(self, offset):
        if abs(offset) > SIDESTEP_MAX:
            return False
        if self.clear_fn is None:
            return True
        here, tangent, normal = self._frame()
        if tangent is None:
            return False
        steps = max(2, int(abs(offset - self.offset) / SIDESTEP_SAMPLE) + 1)
        for k in np.linspace(0.0, 1.0, steps)[1:]:
            sample_offset = self.offset + (offset - self.offset) * k
            for ahead in (0.0, 2.0):
                x = here[0] + normal[0] * sample_offset + tangent[0] * ahead
                z = here[2] + normal[1] * sample_offset + tangent[1] * ahead
                if not self.clear_fn(float(x), float(z)):
                    return False
        return True

    def _sidestep_for(self, local, i):
        forward, lateral, radius, is_car = local
        gap = float(radius[i]) + config.PLAYER_RADIUS + SIDESTEP_GAP[bool(is_car[i])]
        options = sorted((float(lateral[i]) - gap, float(lateral[i]) + gap), key=abs)
        for option in options:
            others = ((np.abs(lateral - option) < config.PLAYER_RADIUS + radius)
                      & (forward > -1.0) & (forward < YIELD_DISTANCE + radius))
            if not others.any() and self._is_clear(option):
                return option
        return None

    def _path_free(self, local):
        if local is None:
            return True
        forward, lateral, radius, _ = local
        low, high = min(0.0, self.offset), max(0.0, self.offset)
        band = ((lateral > low - radius - config.PLAYER_RADIUS - 0.3)
                & (lateral < high + radius + config.PLAYER_RADIUS + 0.3))
        return not np.any(band & (np.abs(forward) < 6.0 + radius))

    def _target_speed(self, obstacles, dt):
        target = self.speed
        self.waiting = False
        local = self._local(obstacles)
        blocker = self._blocker(local) if self._ignore <= 0.0 else None
        if blocker is not None:
            offset = self._sidestep_for(local, blocker)
            if offset is not None:
                self._offset_target, self._wait = offset, 0.0
                target = self.speed * 0.5
            else:
                self._wait += dt
                if self._wait > YIELD_MAX_WAIT:
                    self._ignore, self._wait = YIELD_IGNORE, 0.0
                else:
                    target, self.waiting = 0.0, True
        else:
            self._wait = 0.0
            if self._offset_target != 0.0 and self._path_free(local) and self._is_clear(0.0):
                self._offset_target = 0.0
        self._ignore = max(0.0, self._ignore - dt)
        return target

    def update(self, camera, dt, obstacles=None):
        if not self.paused:
            if self.at_stop:
                self._update_dwell(dt)
            else:
                self._advance(dt, obstacles)
            self._place_camera(camera, dt)
            self._turn_camera(camera, dt)
        if self.path.closed:
            self.s %= self.path.total_length

    def _update_dwell(self, dt):
        self.dwell_remaining = max(0.0, self.dwell_remaining - dt)
        if self.dwell_remaining <= 0.0:
            self.at_stop = False
        self.velocity = 0.0

    def _advance(self, dt, obstacles):
        target = self._target_speed(obstacles, dt)

        max_step = SIDESTEP_SPEED * dt
        self.offset += max(-max_step, min(max_step, self._offset_target - self.offset))
        if self.offset != self._offset_target:
            target = min(target, self.speed * 0.5)

        to_stop = self._distance_to_next_stop()
        if to_stop is not None:
            target = min(target, STOP_APPROACH_MIN + STOP_APPROACH_RATE * to_stop)

        self.velocity += (target - self.velocity) * min(1.0, ACCEL * dt)
        s_old = self.s
        self.s += self.velocity * dt
        i = self._crossed_stop(s_old, self.s)
        if i is not None:
            self._arrive(i)

    def _place_camera(self, camera, dt):
        camera.position = self.path.point_at_distance(self.s)
        if self.offset != 0.0:
            _, _, normal = self._frame()
            if normal is not None:
                camera.position[0] += normal[0] * self.offset
                camera.position[2] += normal[1] * self.offset
        if self.height_fn is not None:
            ground = float(self.height_fn(float(camera.position[0]), float(camera.position[2])))
            self._lift += (ground - self._lift) * (1 - np.exp(-HEIGHT_FOLLOW_RATE * dt))
            camera.position[1] += self._lift

    def _turn_camera(self, camera, dt):
        look = self._look_target()
        if look is not None:
            desired = np.array([float(look[0]) - float(camera.position[0]), 0.0,
                                float(look[1]) - float(camera.position[2])], dtype=np.float32)
        else:
            desired = (self.path.point_at_distance(self.s + config.TOUR_LOOK_AHEAD)
                       - self.path.point_at_distance(self.s))
        if np.linalg.norm(desired) > 1e-6:
            desired /= np.linalg.norm(desired)

        k = 1 - np.exp(-config.TOUR_LOOK_SMOOTH * dt)
        front = camera.front * (1 - k) + desired * k
        if np.linalg.norm(front) > 1e-6:
            camera.set_front(front)

    def progress(self):
        s = self.s % self.path.total_length if self.path.closed else self.s
        return min(max(s / self.path.total_length, 0.0), 1.0)
