import math

import numpy as np

import config

NO_WALLS = np.zeros((0, 4))
# A source or listener this close (m) to a wall it stands against is not behind it.
WALL_SKIN = 0.3
# Moving this far (m) re-measures the surroundings before the timer runs out.
REMEASURE_MOVE = 2.0
# Echoes from walls closer than this (m) in distance arrive together, so only one is kept.
TAP_SEPARATION = 3.0
# Distance (m) at which an echo has its full ECHO_GAIN.
ECHO_REFERENCE = 10.0


# Edges (x0, z0, x1, z1) of colliders tall enough, and low enough, to stand between ears and a sound.
def build_walls(collision):
    if collision is None or len(collision.aabb_mins) == 0:
        return NO_WALLS
    bottoms, tops = collision.aabb_mins[:, 1], collision.aabb_maxs[:, 1]
    tall = (bottoms < config.EYE_HEIGHT) & (tops - np.maximum(bottoms, 0.0) >= config.SOUND_WALL_HEIGHT)
    edges = [np.asarray(collision.edges[i], np.float64).reshape(-1, 4) for i in np.flatnonzero(tall)]
    return np.vstack(edges) if edges else NO_WALLS


# Where along a -> b (0 < t <= 1) the segment crosses walls, for each of several b's at once.
# b: (R, 2) array; returns an (R, N) array of t, inf where a wall is not crossed.
def _crossings(walls, ax, az, b):
    if len(walls) == 0:
        return np.full((len(b), 0), np.inf)
    rx, rz = (b[:, 0] - ax)[:, None], (b[:, 1] - az)[:, None]
    px, pz = walls[:, 0] - ax, walls[:, 1] - az
    sx, sz = walls[:, 2] - walls[:, 0], walls[:, 3] - walls[:, 1]
    denom = rx * sz - rz * sx
    safe = np.where(np.abs(denom) < 1e-12, 1.0, denom)
    t = (px * sz - pz * sx) / safe
    u = (px * rz - pz * rx) / safe
    hit = (np.abs(denom) >= 1e-12) & (t > 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)
    return np.where(hit, t, np.inf)


def segment_hits(walls, ax, az, bx, bz):
    t = _crossings(walls, ax, az, np.array([[bx, bz]], np.float64))[0]
    return t[np.isfinite(t)]


# 1.0 when a wall stands between listener and source, else 0.0.
def occlusion(walls, listener_xz, source_xz):
    (lx, lz), (sx, sz) = listener_xz, source_xz
    length = math.hypot(sx - lx, sz - lz)
    if length <= 2.0 * WALL_SKIN:
        return 0.0
    t = segment_hits(walls, lx, lz, sx, sz)
    skin = WALL_SKIN / length
    return 1.0 if np.any((t > skin) & (t < 1.0 - skin)) else 0.0


# The walls around the listener, re-measured every ACOUSTICS_UPDATE seconds or REMEASURE_MOVE metres:
# how enclosed the spot is (0 open .. 1 boxed in) and the echoes the nearest walls send back.
class Surroundings:

    def __init__(self, walls):
        self.walls = walls
        self.enclosure = 0.0
        # (delay s, gain, (dx, dz) towards the wall, distance m), nearest first.
        self.taps = []
        self._timer = 0.0
        self._at = None

    def update(self, dt, xz):
        self._timer -= dt
        moved = self._at is None or math.hypot(xz[0] - self._at[0], xz[1] - self._at[1]) > REMEASURE_MOVE
        if self._timer > 0.0 and not moved:
            return
        self._timer = config.ACOUSTICS_UPDATE
        self._at = (float(xz[0]), float(xz[1]))
        self.measure(*self._at)

    def measure(self, x, z):
        reach, count = config.ECHO_MAX_DISTANCE, max(1, int(config.ECHO_RAYS))
        angles = np.arange(count) * (2.0 * math.pi / count)
        directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        nearest = _crossings(self.walls, x, z, np.array([x, z]) + directions * reach).min(axis=1, initial=np.inf)
        hits = sorted((float(t) * reach, (float(d[0]), float(d[1])))
                      for t, d in zip(nearest, directions) if np.isfinite(t))
        self.enclosure = sum(1.0 - distance / reach for distance, _ in hits) / count
        taps = []
        for distance, direction in hits:
            delay = 2.0 * distance / config.SPEED_OF_SOUND
            if delay < config.ECHO_MIN_DELAY or any(abs(distance - tap[3]) < TAP_SEPARATION for tap in taps):
                continue
            gain = min(config.ECHO_GAIN, config.ECHO_GAIN * ECHO_REFERENCE / distance)
            taps.append((delay, gain, direction, distance))
            if len(taps) >= config.ECHO_MAX_TAPS:
                break
        self.taps = taps
