import numpy as np

import config

YIELD_DISTANCE = 2.2      # m: stop when a person / car is this close in front of the camera
YIELD_MAX_WAIT = 4.0      # s: then carry on anyway (the other agent may be waiting for us too)
YIELD_IGNORE = 2.0        # s: how long to ignore the blocker after giving up waiting
ACCEL = 4.0               # 1/s: how quickly the walking speed follows its target
CAR_RADIUS_MIN = 0.6      # obstacle circles at least this big are cars
CAR_LOOKAHEAD = 9.0       # m: an oncoming car is noticed this far ahead
SIDESTEP_MAX = 3.2        # m: furthest the tour leaves its path to let someone pass
SIDESTEP_SPEED = 1.8      # m/s sideways
SIDESTEP_GAP = {False: 0.35, True: 0.6}   # extra lateral space kept from a pedestrian / car


class TourController:
    """Walks the camera along the tour path at ``speed``, letting cars and pedestrians pass."""

    def __init__(self, path, height_fn=None, clear_fn=None, stops=None, dwell_seconds=None, stop_looks=None):
        """stops: distances along the path (m) where the tour halts for ``dwell_seconds``
        (default config.TOUR_STOP_SECONDS; 0 disables halting). stop_looks: optional (x, z)
        per stop that the camera turns to while halted (None = keep looking ahead)."""
        self.path = path
        total = max(float(path.total_length), 1e-9)
        self.stops = [float(s) % total for s in (stops or [])]
        looks = list(stop_looks or [])
        self.stop_looks = [looks[i] if i < len(looks) else None for i in range(len(self.stops))]
        self.dwell_seconds = float(getattr(config, "TOUR_STOP_SECONDS", 8.0)
                                   if dwell_seconds is None else dwell_seconds)
        self.at_stop = False            # True while halted at a stop
        self.stop_index = None          # last stop reached (index into ``stops``)
        self.dwell_remaining = 0.0      # seconds left at the current stop
        self.height_fn = height_fn      # (x, z) -> ground height (stairs, raised floors)
        self.clear_fn = clear_fn        # (x, z) -> True if the camera may stand there (no wall/tree)
        self.offset = 0.0               # sideways step away from the path (m), to let someone pass
        self._offset_target = 0.0
        self._lift = 0.0
        self.s = 0.0
        self.paused = False
        self.speed = config.TOUR_SPEED
        self.velocity = 0.0             # actual walking speed (eases in/out, 0 while yielding)
        self.waiting = False            # True while letting a pedestrian / car pass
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
            for i, st in enumerate(self.stops):
                if min(st, total - st) < 1e-6:      # a stop right at the start
                    self._arrive(i)
                    break

    # ------------------------------------------------------------------ stops

    def _stops_enabled(self):
        return bool(self.stops) and self.dwell_seconds > 0.0

    def _arrive(self, i):
        self.at_stop, self.stop_index = True, i
        self.dwell_remaining = self.dwell_seconds
        self.s, self.velocity = self.stops[i], 0.0

    def skip_stop(self):
        """Leave the current stop now (ENTER)."""
        if self.at_stop:
            self.at_stop, self.dwell_remaining = False, 0.0

    def _crossed_stop(self, s_old, s_new):
        """Index of the first stop in (s_old, s_new], also across the loop seam; else None."""
        if not self._stops_enabled() or s_new <= s_old:
            return None
        total = self.path.total_length
        best, best_c = None, None
        for i, st in enumerate(self.stops):
            for c in (st, st + total):
                if s_old < c <= s_new and (best_c is None or c < best_c):
                    best, best_c = i, c
        return best

    def _distance_to_next_stop(self):
        if not self._stops_enabled():
            return None
        total = self.path.total_length
        s = self.s % total
        return min(((st - s) % total) or total for st in self.stops)

    def _look_target(self):
        """(x, z) to face while halted at a stop, or None."""
        if self.at_stop and self.stop_index is not None:
            return self.stop_looks[self.stop_index]
        return None

    def _frame(self):
        """Path point, unit tangent (tx, tz) and unit side normal (nx, nz) at the current ``s``."""
        here = self.path.point_at_distance(self.s)
        ahead = self.path.point_at_distance(self.s + 1.0) - here
        tx, tz = float(ahead[0]), float(ahead[2])
        n = (tx * tx + tz * tz) ** 0.5
        if n < 1e-6:
            return here, None, None
        tx, tz = tx / n, tz / n
        return here, (tx, tz), (-tz, tx)

    def _local(self, obstacles):
        """Obstacles in the path frame: arrays fwd, lat (from the path centre line), r, is_car."""
        here, t, n = self._frame()
        if t is None or obstacles is None or len(obstacles) == 0:
            return None
        obs = np.asarray(obstacles, dtype=np.float32)
        dx, dz, r = obs[:, 0] - here[0], obs[:, 1] - here[2], obs[:, 2]
        return dx * t[0] + dz * t[1], dx * n[0] + dz * n[1], r, r >= CAR_RADIUS_MIN

    def _blocker(self, local):
        """Index of the nearest obstacle standing in front of the camera (at its current offset)."""
        if local is None:
            return None
        fwd, lat, r, car = local
        reach = np.where(car, CAR_LOOKAHEAD, YIELD_DISTANCE) + r
        hit = (fwd > 0.0) & (fwd < reach) & (np.abs(lat - self.offset) < config.PLAYER_RADIUS + r)
        if not hit.any():
            return None
        idx = np.flatnonzero(hit)
        return int(idx[np.argmin(fwd[idx])])

    def _is_clear(self, offset):
        """Can the camera stand at ``offset`` beside the path (now and 2 m further on)?"""
        if abs(offset) > SIDESTEP_MAX:
            return False
        if self.clear_fn is None:
            return True
        here, t, n = self._frame()
        if t is None:
            return False
        steps = max(2, int(abs(offset - self.offset) / 0.4) + 1)
        for k in np.linspace(0.0, 1.0, steps)[1:]:
            off = self.offset + (offset - self.offset) * k
            for ahead in (0.0, 2.0):
                x = here[0] + n[0] * off + t[0] * ahead
                z = here[2] + n[1] * off + t[1] * ahead
                if not self.clear_fn(float(x), float(z)):
                    return False
        return True

    def _sidestep_for(self, local, i):
        """Offset that puts the camera beside obstacle ``i`` (closest side first), or None."""
        fwd, lat, r, car = local
        gap = float(r[i]) + config.PLAYER_RADIUS + SIDESTEP_GAP[bool(car[i])]
        options = sorted((float(lat[i]) - gap, float(lat[i]) + gap), key=abs)
        for off in options:
            others = (np.abs(lat - off) < config.PLAYER_RADIUS + r) & (fwd > -1.0) & (fwd < YIELD_DISTANCE + r)
            if not others.any() and self._is_clear(off):
                return off
        return None

    def _path_free(self, local):
        """True if nobody is between the current offset and the path, close by."""
        if local is None:
            return True
        fwd, lat, r, _ = local
        lo, hi = min(0.0, self.offset), max(0.0, self.offset)
        band = (lat > lo - r - config.PLAYER_RADIUS - 0.3) & (lat < hi + r + config.PLAYER_RADIUS + 0.3)
        return not np.any(band & (np.abs(fwd) < 6.0 + r))

    def _target_speed(self, obstacles, dt):
        """Walking speed wanted this frame; steps aside or waits for cars / pedestrians ahead."""
        target = self.speed
        self.waiting = False
        local = self._local(obstacles)
        i = self._blocker(local) if self._ignore <= 0.0 else None
        if i is not None:
            off = self._sidestep_for(local, i)
            if off is not None:
                # step aside (like a pedestrian on the road) and walk on slowly
                self._offset_target, self._wait = off, 0.0
                target = self.speed * 0.5
            else:
                self._wait += dt
                if self._wait > YIELD_MAX_WAIT:          # give up waiting, ignore the blocker a while
                    self._ignore, self._wait = YIELD_IGNORE, 0.0
                else:
                    target, self.waiting = 0.0, True
        else:
            self._wait = 0.0
            if self._offset_target != 0.0 and self._path_free(local) and self._is_clear(0.0):
                self._offset_target = 0.0                # way is free again: back onto the path
        self._ignore = max(0.0, self._ignore - dt)
        return target

    def update(self, camera, dt, obstacles=None):
        """Advance along the path. ``obstacles`` = (n, >=3) array of x, z, radius circles
        (moving cars / pedestrians) the tour should not walk through."""
        if not self.paused:
            if self.at_stop:
                # Halted at a stop: count down, stay in place (the info panel is shown).
                self.dwell_remaining = max(0.0, self.dwell_remaining - dt)
                if self.dwell_remaining <= 0.0:
                    self.at_stop = False
                self.velocity = 0.0
            else:
                target = self._target_speed(obstacles, dt)
                step = SIDESTEP_SPEED * dt
                self.offset += max(-step, min(step, self._offset_target - self.offset))
                if self.offset != self._offset_target:
                    target = min(target, self.speed * 0.5)
                to_stop = self._distance_to_next_stop()
                if to_stop is not None:      # slow down gently before the next stop
                    target = min(target, 0.8 + 0.9 * to_stop)
                self.velocity += (target - self.velocity) * min(1.0, ACCEL * dt)
                s_old = self.s
                self.s += self.velocity * dt
                i = self._crossed_stop(s_old, self.s)
                if i is not None:
                    self._arrive(i)

            # Position: on the path, shifted sideways by the offset, lifted onto stairs/floors.
            camera.position = self.path.point_at_distance(self.s)
            if self.offset != 0.0:
                _, t, n = self._frame()
                if n is not None:
                    camera.position[0] += n[0] * self.offset
                    camera.position[2] += n[1] * self.offset
            if self.height_fn is not None:
                target_h = float(self.height_fn(float(camera.position[0]), float(camera.position[2])))
                self._lift += (target_h - self._lift) * (1 - np.exp(-8.0 * dt))
                camera.position[1] += self._lift

            # View: turn smoothly towards a point further along the path,
            # or towards the described building while halted at a stop.
            look = self._look_target()
            if look is not None:
                desired = np.array([float(look[0]) - float(camera.position[0]), 0.0,
                                    float(look[1]) - float(camera.position[2])], dtype=np.float32)
            else:
                desired = self.path.point_at_distance(self.s + config.TOUR_LOOK_AHEAD) - self.path.point_at_distance(self.s)
            if np.linalg.norm(desired) > 1e-6:
                desired /= np.linalg.norm(desired)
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
