import numpy as np

import config
from scene.geometry2d import circle_hits_rings

FEET_CLEARANCE = 0.05


class CollisionWorld:

    MAX_STEP = 0.25

    def __init__(self, objects):
        mins, maxs, owners = [], [], []
        for obj in objects:
            if getattr(obj, "collidable", False):
                mins.append(np.asarray(obj.aabb_min, np.float32))
                maxs.append(np.asarray(obj.aabb_max, np.float32))
                owners.append(obj)
            boxes = getattr(obj, "collider_boxes", None)
            if boxes is not None and len(boxes):
                boxes = np.asarray(boxes, np.float32).reshape(-1, 6)
                mins.extend(boxes[:, :3])
                maxs.extend(boxes[:, 3:])
                owners.extend([None] * len(boxes))
        self.owners = owners
        self.dynamic_source = None
        self.collidable_objects = [owner for owner in owners if owner is not None]
        self.aabb_mins = np.array(mins, dtype=np.float32).reshape(-1, 3)
        self.aabb_maxs = np.array(maxs, dtype=np.float32).reshape(-1, 3)

    def _player_box(self, pos):
        r = config.PLAYER_RADIUS
        low = np.array([pos[0] - r, pos[1] - config.EYE_HEIGHT, pos[2] - r], dtype=np.float32)
        high = np.array([pos[0] + r, pos[1] + config.PLAYER_HEAD_GAP, pos[2] + r], dtype=np.float32)
        return low, high

    def collides(self, pos):
        if len(self.aabb_mins) == 0:
            return False
        player_low, player_high = self._player_box(pos)
        overlap = np.all((player_low < self.aabb_maxs) & (player_high > self.aabb_mins), axis=1)

        px, pz, r = float(pos[0]), float(pos[2]), config.PLAYER_RADIUS
        for i in np.flatnonzero(overlap):
            owner = self.owners[i]
            if owner is None:
                return True
            edges = getattr(owner, "footprint_edges", None)
            if edges is None or circle_hits_rings(px, pz, r, edges):
                return True
        return False

    # How far a small box of half-size radius can travel from start toward end before touching an obstacle.
    def clear_distance(self, start, end, radius=0.2, step=0.2):
        start = np.asarray(start, np.float32)
        span = np.asarray(end, np.float32) - start
        length = float(np.linalg.norm(span))
        if length < 1e-6 or len(self.aabb_mins) == 0:
            return length
        t = np.append(np.arange(step, length, step), length)
        points = start + span[None, :] * (t / length)[:, None]
        overlap = np.all((points[:, None, :] - radius < self.aabb_maxs[None])
                         & (points[:, None, :] + radius > self.aabb_mins[None]), axis=2)
        for k in np.flatnonzero(overlap.any(axis=1)):
            if self._point_blocked(points[k], radius, np.flatnonzero(overlap[k])):
                return float(t[k - 1]) if k else 0.0
        return length

    def _point_blocked(self, point, radius, candidates):
        for i in candidates:
            edges = getattr(self.owners[i], "footprint_edges", None)
            if edges is None or circle_hits_rings(float(point[0]), float(point[2]), radius, edges):
                return True
        return False

    def _hits_dynamic(self, pos, cur=None):
        source = self.dynamic_source
        if source is None:
            return False
        circles = source.circles()
        if len(circles) == 0:
            return False

        feet = pos[1] - config.EYE_HEIGHT
        if feet >= FEET_CLEARANCE + float(circles[:, 3].max()):
            return False
        dist = np.hypot(circles[:, 0] - pos[0], circles[:, 1] - pos[2])
        hit = (dist < circles[:, 2] + config.PLAYER_RADIUS) & (feet < circles[:, 3])
        if not hit.any():
            return False
        if cur is None:
            return True
        dist_before = np.hypot(circles[:, 0] - cur[0], circles[:, 1] - cur[2])
        return bool(np.any(hit & (dist <= dist_before + 1e-4)))

    def move(self, pos, delta):
        pos = np.asarray(pos, dtype=np.float32)
        delta = np.asarray(delta, dtype=np.float32)
        dist = float(np.linalg.norm(delta))
        if dist < 1e-9:
            return pos.copy()

        n_steps = max(1, int(np.ceil(dist / self.MAX_STEP)))
        step = delta / n_steps
        current = pos.copy()
        for _ in range(n_steps):
            for axis in (0, 2, 1):
                if step[axis] == 0.0:
                    continue
                trial = current.copy()
                trial[axis] += step[axis]
                if not self.collides(trial) and not self._hits_dynamic(trial, current):
                    current = trial
        return current
