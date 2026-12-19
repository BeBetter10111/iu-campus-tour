import numpy as np

import config
from scene.geometry2d import circle_hits_rings, circle_push, rect_edges, rings_to_edges

FEET_CLEARANCE = 0.05
# Longest move tested at once; shorter than the player's diameter, so nothing is skipped through.
SUBSTEP = 0.25
PUSH_ITERATIONS = 4
PUSH_EPSILON = 1e-3
# Footprint that has to touch a ledge to stand on it, so the player doesn't hover past its edge.
SUPPORT_RADIUS = 0.15
TOP_TOLERANCE = 1e-4


# Every collider is a vertical prism: a 2D outline (as edges) between two heights.
class CollisionWorld:

    def __init__(self, objects):
        mins, maxs, self.edges = [], [], []

        def add(low, high, edges):
            mins.append(np.asarray(low, np.float32))
            maxs.append(np.asarray(high, np.float32))
            self.edges.append(edges)

        self.collidable_objects = []
        for obj in objects:
            if getattr(obj, "collidable", False):
                low, high = np.asarray(obj.aabb_min, np.float32), np.asarray(obj.aabb_max, np.float32)
                edges = getattr(obj, "footprint_edges", None)
                add(low, high, rect_edges(low[0], low[2], high[0], high[2]) if edges is None else edges)
                self.collidable_objects.append(obj)
            boxes = getattr(obj, "collider_boxes", None)
            if boxes is not None and len(boxes):
                for x0, y0, z0, x1, y1, z1 in np.asarray(boxes, np.float32).reshape(-1, 6):
                    add((x0, y0, z0), (x1, y1, z1), rect_edges(x0, z0, x1, z1))
            for ring, y0, y1 in getattr(obj, "collider_shapes", None) or ():
                ring = np.asarray(ring, np.float32)
                (x0, z0), (x1, z1) = ring.min(axis=0), ring.max(axis=0)
                add((x0, y0, z0), (x1, y1, z1), rings_to_edges([ring]))

        self.dynamic_source = None
        self.aabb_mins = np.array(mins, dtype=np.float32).reshape(-1, 3)
        self.aabb_maxs = np.array(maxs, dtype=np.float32).reshape(-1, 3)

    # Colliders near the player's circle that stand in the way: below the head, above stepping height.
    def _blocking_candidates(self, pos, radius, step_height):
        if len(self.aabb_mins) == 0:
            return ()
        x, z = float(pos[0]), float(pos[2])
        feet = float(pos[1]) - config.EYE_HEIGHT
        head = float(pos[1]) + config.PLAYER_HEAD_GAP
        mins, maxs = self.aabb_mins, self.aabb_maxs
        near = ((mins[:, 0] < x + radius) & (maxs[:, 0] > x - radius)
                & (mins[:, 2] < z + radius) & (maxs[:, 2] > z - radius)
                & (mins[:, 1] < head) & (maxs[:, 1] > feet + step_height))
        return np.flatnonzero(near)

    def collides(self, pos, step_height=None):
        step_height = config.STEP_HEIGHT if step_height is None else step_height
        r = config.PLAYER_RADIUS
        px, pz = float(pos[0]), float(pos[2])
        return any(circle_hits_rings(px, pz, r, self.edges[i])
                   for i in self._blocking_candidates(pos, r, step_height))

    # True when a circle at (x, z) touches a collider reaching into the height band bottom..top.
    def circle_blocked(self, x, z, radius, bottom, top):
        if len(self.aabb_mins) == 0:
            return False
        mins, maxs = self.aabb_mins, self.aabb_maxs
        near = ((mins[:, 0] < x + radius) & (maxs[:, 0] > x - radius)
                & (mins[:, 2] < z + radius) & (maxs[:, 2] > z - radius)
                & (mins[:, 1] < top) & (maxs[:, 1] > bottom))
        return any(circle_hits_rings(float(x), float(z), radius, self.edges[i]) for i in np.flatnonzero(near))

    # Top of the highest ledge the player can stand on here: at most STEP_HEIGHT above the feet.
    def support_height(self, x, z, feet):
        if len(self.aabb_mins) == 0:
            return 0.0
        r = SUPPORT_RADIUS
        mins, maxs = self.aabb_mins, self.aabb_maxs
        tops = maxs[:, 1]
        near = ((mins[:, 0] < x + r) & (maxs[:, 0] > x - r) & (mins[:, 2] < z + r) & (maxs[:, 2] > z - r)
                & (tops > 0.0) & (tops <= feet + config.STEP_HEIGHT + TOP_TOLERANCE))
        for i in sorted(np.flatnonzero(near), key=lambda k: -tops[k]):
            if circle_hits_rings(float(x), float(z), r, self.edges[i]):
                return float(tops[i])
        return 0.0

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
            px, pz = float(points[k][0]), float(points[k][2])
            if any(circle_hits_rings(px, pz, radius, self.edges[i]) for i in np.flatnonzero(overlap[k])):
                return float(t[k - 1]) if k else 0.0
        return length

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

    # Pushes the player's circle out of whatever blocks it, deepest overlap first. Pushing out
    # along the wall normal keeps the motion along the wall, so the player slides at any angle.
    def _slide(self, trial):
        r = config.PLAYER_RADIUS
        for _ in range(PUSH_ITERATIONS):
            px, pz = float(trial[0]), float(trial[2])
            pushes = [circle_push(px, pz, r, self.edges[i])
                      for i in self._blocking_candidates(trial, r, config.STEP_HEIGHT)]
            pushes = [push for push in pushes if push is not None]
            if not pushes:
                return trial
            nx, nz, depth = max(pushes, key=lambda push: push[2])
            trial[0] += nx * (depth + PUSH_EPSILON)
            trial[2] += nz * (depth + PUSH_EPSILON)
        return None if self.collides(trial) else trial

    # The old axis-by-axis move, kept for corners the slide can't settle.
    def _axis_step(self, current, step):
        for axis in (0, 2, 1):
            if step[axis] == 0.0:
                continue
            trial = current.copy()
            trial[axis] += step[axis]
            if not self.collides(trial) and not self._hits_dynamic(trial, current):
                current = trial
        return current

    def move(self, pos, delta):
        pos = np.asarray(pos, dtype=np.float32)
        delta = np.asarray(delta, dtype=np.float32)
        dist = float(np.linalg.norm(delta))
        if dist < 1e-9:
            return pos.copy()

        n_steps = max(1, int(np.ceil(dist / SUBSTEP)))
        step = delta / n_steps
        current = pos.copy()
        for _ in range(n_steps):
            trial = self._slide(current + step)
            if trial is not None and not self._hits_dynamic(trial, current):
                current = trial
            else:
                current = self._axis_step(current, step)
        return current
