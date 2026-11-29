import math
from collections import defaultdict

import numpy as np

from graphics.mesh import _BOX_FACES
from scene.geometry2d import point_in_edges, dist_to_edges, circle_hits_rings
from scene.tour_route import build_graph

CAR_KINDS = {"service", "residential", "tertiary", "tertiary_link", "unclassified"}
PED_KINDS = {"footway", "path", "pedestrian", "cycleway", "track", "service"}
LANE_WIDTH = {"tertiary": 8.5, "tertiary_link": 5.5, "residential": 6.5, "unclassified": 5.5, "service": 5.5}

ROAD_WIDTH = {"tertiary": 8.5, "tertiary_link": 5.5, "residential": 6.5, "unclassified": 5.5, "service": 5.5,
              "track": 3.5, "cycleway": 3.0, "pedestrian": 4.5, "footway": 2.8, "path": 2.2}

# pedestrian hazard avoidance
PED_SEE_RANGE = 22.0              # m: how far a pedestrian notices a car
PED_FOV = math.radians(110.0)     # half-angle of the field of view (a car behind is not "seen")
PED_HEAR_RANGE = 6.0              # m: a car this close is noticed even outside the field of view
CAR_HALF_WIDTH = 0.9
CAR_CORRIDOR = CAR_HALF_WIDTH + 0.3 + 0.6   # lateral half-width of a car's path that a person must leave
ROADSIDE_MARGIN = 0.6             # m beyond the paved edge where a dodging person stands
DODGE_SPEED = 2.2                 # m/s sideways while stepping out of the way
TREE_CLEARANCE = {"tree": 1.2, "small": 1.0, "palm": 1.0, "shrub": 1.1}
WALL_CLEARANCE = 0.5

DEFAULTS = {"enabled": True, "cars":30, "pedestrians": 100, "parked_cars": 30,
            "car_speed": 6.0, "ped_speed": 1.3, "seed":2000}

# palette
PALETTE = [  # (r, g, b) 0-255, index = position
    (200, 40, 40), (40, 90, 190), (235, 235, 235), (30, 30, 35), (190, 190, 195), (230, 190, 40),
    (40, 140, 80), (150, 60, 160),                                    # 0-7  body colours
    (20, 20, 22), (150, 200, 230), (255, 240, 170), (210, 30, 30),    # 8 tyre 9 glass 10 lamp 11 tail
    (235, 190, 150), (120, 80, 55), (60, 60, 70), (50, 70, 120),      # 12 skin 13 hair 14 trousers 15 jeans
    (230, 230, 230), (210, 90, 70), (70, 130, 190), (240, 200, 70),   # 16-19 shirts
    (90, 160, 100), (180, 110, 190), (45, 45, 50), (110, 85, 60),     # 20-23
]
PALETTE_N = 8   # palette image is PALETTE_N x PALETTE_N cells
CELL = 4        # pixels per cell


def palette_image():
    img = np.zeros((PALETTE_N * CELL, PALETTE_N * CELL, 4), np.uint8)
    img[:] = (255, 0, 255, 255)
    for i, c in enumerate(PALETTE):
        r, q = divmod(i, PALETTE_N)
        img[r * CELL:(r + 1) * CELL, q * CELL:(q + 1) * CELL] = (*c, 255)
    return img


def _uv(i):
    r, q = divmod(i, PALETTE_N)
    return (q + 0.5) / PALETTE_N, (r + 0.5) / PALETTE_N


class Blockers(list):
    """Building footprints (edge arrays) + their bounding boxes, so point tests can skip
    far-away buildings cheaply. Behaves exactly like the plain list it wraps."""

    def __init__(self, edge_sets):
        super().__init__(edge_sets)
        self.boxes = [(e[:, [0, 2]].min(), e[:, [1, 3]].min(), e[:, [0, 2]].max(), e[:, [1, 3]].max())
                      if len(e) else (np.inf, np.inf, -np.inf, -np.inf) for e in self]


def _near(blockers, x, z, margin=0.0):
    """Edge sets of ``blockers`` whose bounding box (grown by ``margin``) contains (x, z)."""
    boxes = getattr(blockers, "boxes", None)
    if boxes is None:
        return blockers
    return [e for e, (x0, z0, x1, z1) in zip(blockers, boxes)
            if x0 - margin <= x <= x1 + margin and z0 - margin <= z <= z1 + margin]


# meshes
def _part(cx, cy, cz, sx, sy, sz, colour):
    """One axis-aligned box (centre + size) painted with a single palette colour."""
    size = np.array([sx, sy, sz], np.float32)
    u, v = _uv(colour)
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    verts, idx = [], []
    for fi, (n, t, b) in enumerate(_BOX_FACES):
        n, t, b = (np.array(a, np.float32) for a in (n, t, b))
        for st, sb in corners:
            p = 0.5 * size * (n + st * t + sb * b) + (cx, cy, cz)
            verts.append([*p, *n, u, v])
        k = fi * 4
        idx += [k, k + 1, k + 2, k, k + 2, k + 3]
    return np.array(verts, np.float32), np.array(idx, np.uint32)


def _merge(parts):
    verts, idx, off = [], [], 0
    for v, i in parts:
        verts.append(v)
        idx.append(i + off)
        off += len(v)
    return np.vstack(verts), np.concatenate(idx)


def car_arrays(body=0):
    """Car facing +X (length 4.2, width 1.8, height 1.45)."""
    parts = [_part(0, 0.60, 0, 4.2, 0.62, 1.8, body),
             _part(-0.25, 1.17, 0, 2.2, 0.52, 1.6, 9),
             _part(-0.25, 1.45, 0, 2.0, 0.06, 1.5, body)]
    for sx in (-1.3, 1.3):
        for sz in (-0.82, 0.82):
            parts.append(_part(sx, 0.32, sz, 0.66, 0.64, 0.24, 8))
    for sz in (-0.65, 0.65):
        parts.append(_part(2.1, 0.68, sz, 0.06, 0.16, 0.30, 10))
        parts.append(_part(-2.1, 0.68, sz, 0.06, 0.16, 0.30, 11))
    return _merge(parts)


def person_arrays(shirt=16, trousers=14, hair=13):
    """Pedestrian facing +X (height ~1.75)."""
    parts = [_part(0, 0.40, -0.10, 0.18, 0.80, 0.16, trousers), _part(0, 0.40, 0.10, 0.18, 0.80, 0.16, trousers),
             _part(0, 1.10, 0, 0.26, 0.64, 0.42, shirt),
             _part(0, 1.08, -0.28, 0.14, 0.58, 0.12, shirt), _part(0, 1.08, 0.28, 0.14, 0.58, 0.12, shirt),
             _part(0, 1.55, 0, 0.24, 0.24, 0.24, 12), _part(-0.02, 1.70, 0, 0.27, 0.10, 0.27, hair)]
    return _merge(parts)


# road graph
def _segment_clear(a, b, blockers, step=1.5):
    """True if no sample along a-b is inside (or touching) any blocker footprint."""
    n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1)
    for t in np.linspace(0.0, 1.0, n):
        x, z = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        for e in blockers:
            if point_in_edges(x, z, e):
                return False
    return True


def _inside(p, bounds):
    return bounds is None or (bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3])


def usable_graph(roads, kinds, blockers, bounds=None):
    """Road graph limited to ``kinds``; edges through buildings or outside ``bounds`` are removed."""
    adj = build_graph(roads, allowed=kinds)
    out = defaultdict(dict)
    for a, nb in adj.items():
        for b, w in nb.items():
            if a < b and _inside(a, bounds) and _inside(b, bounds) and _segment_clear(a, b, blockers):
                out[a][b] = w
                out[b][a] = w
    return out


# agents
class Agent:
    """Walks along graph edges on the right-hand lane. Pure data + update logic."""

    def __init__(self, kind, graph, rng, node, nxt, speed, lane, radius, length, top, colour_variant):
        self.kind, self.graph, self.rng = kind, graph, rng
        self.prev, self.node, self.nxt = node, node, nxt
        self.s = 0.0
        self.base_speed = speed * rng.uniform(0.85, 1.15)
        self.speed = 0.0
        self.lane, self.radius, self.length, self.top = lane, radius, length, top
        self.variant = colour_variant
        self.x = self.z = 0.0
        self.yaw = 0.0#
        self.phase = rng.uniform(0, 6.28)
        self.wait = 0.0
        self.ghost = 0.0
        self.widths = None            # {(a, b): paved width} of the graph edges (pedestrians)
        self.half_width = 1.4
        self.dodge = 0.0              # extra lateral offset (m, + = right) while avoiding a car
        self.dodge_target = 0.0
        self.alert = 0.0              # > 0 while a pedestrian is waiting at the roadside for a car
        self._replan = 0.0
        self.crossing = False         # a car is coming while this person crosses its road
        self._edge_len = 1.0
        self._set_edge(node, nxt)
        self.x, self.z = self._target()
        self.yaw = self._heading

    # geometry
    def _set_edge(self, a, b):
        self.node, self.nxt = a, b
        dx, dz = b[0] - a[0], b[1] - a[1]
        self._edge_len = max(math.hypot(dx, dz), 1e-6)
        self._dir = (dx / self._edge_len, dz / self._edge_len)
        self._heading = math.atan2(dz, dx)
        if self.widths is not None:
            self.half_width = 0.5 * self.widths.get((a, b), 2.8)

    def _target(self):
        dx, dz = self._dir
        rx, rz = -dz, dx          # right-hand side of travel (y up); positive lane = keep right
        off = self.lane + self.dodge
        px = self.node[0] + dx * self.s + rx * off
        pz = self.node[1] + dz * self.s + rz * off
        return px, pz

    def _lateral_point(self, off):
        """World point at lateral offset ``off`` (from the edge centre line) at the current ``s``."""
        dx, dz = self._dir
        return (self.node[0] + dx * self.s - dz * off, self.node[1] + dz * self.s + dx * off)

    def circles(self):
        """Collision circles (x, z, r): one for a person, two for a car."""
        if self.length <= 2 * self.radius + 0.1:
            return [(self.x, self.z, self.radius)]
        off = self.length / 2 - self.radius
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return [(self.x + c * off, self.z + s * off, self.radius),
                (self.x - c * off, self.z - s * off, self.radius)]

    def _choose_next(self):
        here, came = self.nxt, self.node
        options = [n for n in self.graph[here] if n != came]
        if not options:
            return came                      # dead end -> turn around
        hx, hz = self._dir
        w = []
        for n in options:
            d = math.hypot(n[0] - here[0], n[1] - here[1]) or 1.0
            w.append(math.exp(2.0 * ((n[0] - here[0]) * hx + (n[1] - here[1]) * hz) / d))
        w = np.array(w) / sum(w)
        return options[int(self.rng.choice(len(options), p=w))]

    # pedestrian: notice cars and step onto the roadside
    def _car_threats(self, cars):
        """(seen, near): ``seen`` = (distance, lateral) of visible cars whose path covers this person,
        ``near`` = lateral offsets (in this edge's frame) of every car close enough to matter."""
        dx, dz = self._dir
        rx, rz = -dz, dx
        bx, bz = self.node[0] + dx * self.s, self.node[1] + dz * self.s
        hx, hz = math.cos(self.yaw), math.sin(self.yaw)
        seen, near, crossing = [], [], False
        for c in cars:
            vx, vz = c.x - self.x, c.z - self.z
            d = math.hypot(vx, vz)
            if d > PED_SEE_RANGE:
                continue
            lat_here = (c.x - bx) * rx + (c.z - bz) * rz
            # only cars running along this way (roughly parallel) occupy a lateral band of it
            parallel = abs(math.cos(c.yaw) * dx + math.sin(c.yaw) * dz) > 0.5
            if parallel and d < 16.0:
                near.append(lat_here)
            cc, cs = math.cos(c.yaw), math.sin(c.yaw)
            fwd = -vx * cc - vz * cs                  # this person in the car's frame
            lat = vx * cs - vz * cc
            if not -c.length / 2 < fwd < 25.0:
                continue                              # car already past / too far down the road
            on_this_road = parallel and abs(lat_here) < self.half_width + 0.5
            if not on_this_road and abs(lat) >= CAR_CORRIDOR:
                continue                              # the car will not pass here
            visible = d < PED_HEAR_RANGE or (d > 1e-6 and (vx * hx + vz * hz) / d >= math.cos(PED_FOV))
            if not visible:
                continue
            if on_this_road:
                seen.append((d, lat_here))
            else:
                crossing = True                       # crossing the car's road: finish crossing quickly
        self.crossing = crossing
        return seen, near

    def _spot_clear(self, x, z, blockers, trees):
        if trees is not None and len(trees):
            if np.any((trees[:, 0] - x) ** 2 + (trees[:, 1] - z) ** 2 < trees[:, 2] ** 2):
                return False
        return not any(circle_hits_rings(x, z, WALL_CLEARANCE, e) for e in _near(blockers, x, z, WALL_CLEARANCE))

    def _path_clear(self, p_from, p_to, blockers, trees):
        """Sideways step from offset ``p_from`` to ``p_to`` touches no tree and no building."""
        n = max(2, int(abs(p_to - p_from) / 0.3) + 1)
        for t in np.linspace(0.0, 1.0, n)[1:]:
            x, z = self._lateral_point(p_from + (p_to - p_from) * t)
            if not self._spot_clear(x, z, blockers, trees):
                return False
        return True

    def _plan_dodge(self, seen, near, blockers, trees):
        """Pick a roadside offset: move away from the car, never across a car's path,
        never into a car corridor, never toward a tree/building. None = stay put."""
        p = self.lane + self.dodge
        edge = self.half_width + ROADSIDE_MARGIN
        primary = min(seen)[1]
        if abs(p - primary) < 0.05:                   # dead centre: prefer the side already chosen / right
            first = 1 if self.dodge_target >= 0 else -1
        else:
            first = 1 if p > primary else -1
        lanes = list(near) + [c for _, c in seen]
        for side in (first, -first):
            off = side * edge
            while side * off > 0:
                in_lane = any(abs(off - c) < CAR_CORRIDOR for c in lanes)
                crosses = any(min(p, off) < c < max(p, off) and abs(c - p) > 0.05 for c in lanes)
                if crosses:
                    break                             # this side means walking in front of a car
                if not in_lane and self._path_clear(p, off, blockers, trees):
                    return off
                off -= side * 0.4                     # a little closer to the road, still outside its lanes
        return None

    def _avoid_cars(self, dt, cars, blockers, trees):
        seen, near = self._car_threats(cars)
        if seen:
            self.alert = 1.0                          # keep waiting ~1 s after the car has gone
            self._replan -= dt
            if self._replan <= 0.0:
                self._replan = 0.3
                off = self._plan_dodge(seen, near, blockers, trees)
                # no safe roadside spot -> stand still where we are (the car stops for us)
                self.dodge_target = (off - self.lane) if off is not None else self.dodge
        else:
            self.alert = max(0.0, self.alert - dt)
            self._replan = 0.0
            if self.alert <= 0.0 and self.dodge != 0.0:
                p, back = self.lane + self.dodge, self.lane
                # step back onto the path only when no car is around that lane and the way is clear
                if not any(abs(back - c) < CAR_CORRIDOR or min(p, back) < c < max(p, back) for c in near) \
                        and self._path_clear(p, back, blockers, trees):
                    self.dodge_target = 0.0
                else:
                    self.dodge_target = self.dodge
        step = DODGE_SPEED * dt
        diff = self.dodge_target - self.dodge
        self.dodge += max(-step, min(step, diff))

    def update(self, dt, others, player, blockers, trees=None, cars=None):
        """Advance one step. ``others`` = list of Agents, ``player`` = (x, z) or None,
        ``trees`` = array (n, 3) x, z, keep-out radius; ``cars`` = moving car agents."""
        if self.kind == "ped":
            if cars is None:
                cars = [o for o in others if o.kind == "car"]
            self._avoid_cars(dt, cars, blockers, trees)
            if self.alert > 0.0 or self.dodge != 0.0:
                # waiting at the roadside: do not walk on (the path ahead may hold trees)
                self.speed = 0.0
                self.wait = 0.0
                self._settle(dt)
                return
        blocked = self._blocked(others, player)
        if self.kind == "ped" and self.crossing:
            blocked = False                           # never freeze in the middle of a carriageway
        if blocked and self.ghost <= 0.0:
            self.wait += dt
            if self.wait > 5.0:                  # deadlock breaker: ignore others for a moment
                self.ghost, self.wait = 3.0, 0.0
        else:
            self.wait = 0.0
        self.ghost = max(0.0, self.ghost - dt)
        want = 0.0 if (blocked and self.ghost <= 0.0) else self.base_speed
        if self.kind == "ped" and self.crossing and want > 0.0:
            want = self.base_speed * 1.8              # hurry across, never step sideways along the lane
        self.speed += (want - self.speed) * min(1.0, (6.0 if want == 0.0 else 2.5) * dt)
        self.s += self.speed * dt
        while self.s >= self._edge_len:
            self.s -= self._edge_len
            a, b = self.nxt, self._choose_next()
            self._set_edge(a, b)
        tx, tz = self._target()
        if any(point_in_edges(tx, tz, e) for e in _near(blockers, tx, tz)):    # never step into a building
            a, b = self.nxt, self.node
            self.s = max(0.0, self._edge_len - self.s)
            self._set_edge(a, b)
            tx, tz = self._target()
        self._settle(dt, tx, tz)

    def _settle(self, dt, tx=None, tz=None):
        if tx is None:
            tx, tz = self._target()
        k = min(1.0, 8.0 * dt)
        self.x += (tx - self.x) * k
        self.z += (tz - self.z) * k
        d = (self._heading - self.yaw + math.pi) % (2 * math.pi) - math.pi
        self.yaw += d * min(1.0, 6.0 * dt)
        self.phase += self.speed * dt * (4.5 if self.kind == "ped" else 0.0)

    def _blocked(self, others, player):
        gap = 5.0 + self.speed * 0.8 if self.kind == "car" else 1.8
        half_w = 1.25 if self.kind == "car" else 0.55
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        pts = [(player[0], player[1], 0.35)] if player is not None else []
        # cheap distance pre-check: a circle can only block if it lies inside the look-ahead box,
        # i.e. within hypot(gap + r + length/2, half_w + r) <= gap + length/2 + half_w + 2r of this
        # agent; other agents farther than that are skipped (same result, far fewer circles)
        x, z, base = self.x, self.z, gap + self.length / 2 + half_w
        for o in others:
            if o is self:
                continue
            reach = base + o.radius + (o.length / 2 if o.length > o.radius else o.radius)
            dx, dz = o.x - x, o.z - z
            if dx > reach or -dx > reach or dz > reach or -dz > reach:
                continue
            pts.extend(o.circles())
        for (px, pz, r) in pts:
            dx, dz = px - self.x, pz - self.z
            fwd, lat = dx * c + dz * s, -dx * s + dz * c
            if 0.0 < fwd < gap + r + self.length / 2 and abs(lat) < half_w + r:
                return True
        return False

    def pose(self):
        """(x, y, z, yaw_degrees, roll_degrees) for rendering."""
        if self.kind == "ped":
            return (self.x, abs(math.sin(self.phase)) * 0.05, self.z, -math.degrees(self.yaw),
                    math.sin(self.phase) * 4.0)
        return self.x, 0.04, self.z, -math.degrees(self.yaw), 0.0


class TrafficSystem:
    def __init__(self, agents, blockers, trees=None):
        self.agents = agents
        self.blockers = blockers if isinstance(blockers, Blockers) else Blockers(blockers)
        self.trees = np.asarray(trees if trees is not None else [], np.float32).reshape(-1, 3)
        self.cars = [a for a in agents if a.kind == "car"]

    def update(self, dt, player_xz=None):
        dt = min(dt, 0.1)
        for a in self.agents:
            a.update(dt, self.agents, player_xz, self.blockers, self.trees, self.cars)

    def circles(self):
        """Array (n, 4): x, z, radius, top_height for every collision circle."""
        rows = [(x, z, r, a.top) for a in self.agents for (x, z, r) in a.circles()]
        return np.array(rows, np.float32).reshape(-1, 4)


def _spawn(kind, graph, n, rng, min_gap, avoid, speed, lane_fn, radius, length, top, variants, spawn_clear=10.0):
    edges = [(a, b) for a, nb in graph.items() for b in nb if a < b and graph[a][b] >= 8.0]
    agents, tries = [], 0
    while len(agents) < n and edges and tries < n * 40:
        tries += 1
        a, b = edges[int(rng.integers(len(edges)))]
        if rng.random() < 0.5:
            a, b = b, a
        ag = Agent(kind, graph, rng, a, b, speed, lane_fn(a, b), radius, length, top, int(rng.integers(variants)))
        ag.s = rng.uniform(1.0, ag._edge_len - 1.0)
        ag.x, ag.z = ag._target()
        ag.yaw = ag._heading
        if any(math.hypot(ag.x - ax, ag.z - az) < spawn_clear for ax, az in avoid):
            continue
        if any(math.hypot(ag.x - o.x, ag.z - o.z) < min_gap for o in agents):
            continue
        agents.append(ag)
    return agents


def tree_keepouts(plants):
    """(x, z, kind, ...) plant tuples -> array (n, 3): x, z, radius a pedestrian must stay outside."""
    rows = [(p[0], p[1], TREE_CLEARANCE.get(p[2] if len(p) > 2 else "tree", 1.2)) for p in (plants or [])]
    return np.array(rows, np.float32).reshape(-1, 3)


def edge_widths(roads, kinds, widths=None):
    """{(a, b): paved width} for every graph edge of the given road kinds."""
    w_of = {**ROAD_WIDTH, **{k: float(v) for k, v in (widths or {}).items()}}
    out = {}
    for r in roads:
        k = r.get("kind")
        if k not in kinds:
            continue
        for p, q in zip(r["points"], r["points"][1:]):
            k1, k2 = (round(p[0], 2), round(p[1], 2)), (round(q[0], 2), round(q[1], 2))
            out[(k1, k2)] = out[(k2, k1)] = max(out.get((k1, k2), 0.0), w_of.get(k, 2.8))
    return out


def build_traffic(roads, blockers, cfg=None, avoid=(), seed=2024, bounds=None, trees=None, road_widths=None):
    """Create the car and pedestrian agents (no GL needed).
    ``trees`` = (x, z, keep-out radius) rows; ``road_widths`` = per-kind width overrides."""
    cfg = {**DEFAULTS, **(cfg or {})}
    rng = np.random.default_rng(cfg.get("seed", seed))
    car_graph = usable_graph(roads, CAR_KINDS, blockers, bounds)
    kind_of = {}
    for r in roads:
        if r.get("kind") in CAR_KINDS:
            for p, q in zip(r["points"], r["points"][1:]):
                k1, k2 = (round(p[0], 2), round(p[1], 2)), (round(q[0], 2), round(q[1], 2))
                kind_of[(k1, k2)] = kind_of[(k2, k1)] = r["kind"]

    def car_lane(a, b):
        return min(1.6, LANE_WIDTH.get(kind_of.get((a, b), "service"), 5.5) * 0.25)

    ped_graph = usable_graph(roads, PED_KINDS, blockers, bounds)
    cars = _spawn("car", car_graph, int(cfg["cars"]), rng, 14.0, avoid, cfg["car_speed"], car_lane,
                  1.0, 4.2, 1.5, 8)
    peds = _spawn("ped", ped_graph, int(cfg["pedestrians"]), rng, 2.5, avoid, cfg["ped_speed"],
                  lambda a, b: 0.5, 0.3, 0.0, 1.8, 6)
    widths = edge_widths(roads, PED_KINDS, road_widths)
    for p in peds:
        p.widths = widths
        p.half_width = 0.5 * widths.get((p.node, p.nxt), 2.8)
    return TrafficSystem(cars + peds, blockers, trees)


# parked cars
def roof_columns(polygon, spacing):
    """Column centres of a roofed car park (same layout rule as the roof builder)."""
    poly = np.asarray(polygon, float)
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    nx = max(2, int(np.ceil((hi[0] - lo[0] - 1.6) / spacing)) + 1)
    nz = max(2, int(np.ceil((hi[1] - lo[1] - 1.6) / spacing)) + 1)
    return [(cx, cz) for cx in np.linspace(lo[0] + 0.8, hi[0] - 0.8, nx)
            for cz in np.linspace(lo[1] + 0.8, hi[1] - 0.8, nz)]


def parked_car_spots(polygon, gates, rng, limit, columns=()):
    """Grid of parking spots inside a polygon, away from the border, gates and roof columns."""
    from scene.geometry2d import rings_to_edges
    poly = np.asarray(polygon, float)
    edges = rings_to_edges([poly])
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    gate_pts = [np.array(g["at"], float) for g in (gates or [])]
    spots = []
    for x in np.arange(lo[0] + 3.0, hi[0] - 2.0, 3.2):
        for z in np.arange(lo[1] + 4.0, hi[1] - 3.0, 6.5):
            if not point_in_edges(x, z, edges) or dist_to_edges(x, z, edges) < 3.2:
                continue
            if any(np.hypot(x - g[0], z - g[1]) < 6.0 for g in gate_pts):
                continue
            if any(abs(cx - x) < 1.5 and abs(cz - z) < 2.8 for cx, cz in columns):
                continue
            if rng.random() < 0.35:
                continue
            spots.append((float(x), float(z)))
    rng.shuffle(spots)
    return spots[:limit]


# scene hookup (needs GL)
def populate_traffic(scene, data, landscape, obstacle_edges, spawn_xz=None):
    """Add parked cars + moving cars/pedestrians to ``scene``. Never raises into the caller."""
    from graphics.mesh import Mesh
    from graphics.texture import Texture
    from scene.scene import SceneObject, DynamicObject

    cfg = {**DEFAULTS, **(landscape.get("traffic") or {})}
    if not cfg["enabled"]:
        return None
    palette = Texture(palette_image())
    rng = np.random.default_rng(cfg["seed"])
    mesh_cache = {}

    def car_mesh(i):
        if ("c", i) not in mesh_cache:
            mesh_cache[("c", i)] = Mesh(*car_arrays(i))
        return mesh_cache[("c", i)]

    def ped_mesh(i):
        if ("p", i) not in mesh_cache:
            shirts = (16, 17, 18, 19, 20, 21)
            trousers = (14, 15, 22, 23, 14, 15)
            mesh_cache[("p", i)] = Mesh(*person_arrays(shirts[i % 6], trousers[(i * 5 + 1) % 6], 13 if i % 2 else 22))
        return mesh_cache[("p", i)]

    # parked cars: ordinary static, collidable objects inside the user-defined parking lots
    n_parked = 0
    budget = int(cfg["parked_cars"])
    for p in landscape.get("parking", []):
        if budget <= 0:
            continue
        cols = roof_columns(p["polygon"], float(p["roof"].get("column_spacing", 8.0))) if p.get("roof") else ()
        for (x, z) in parked_car_spots(p["polygon"], p.get("gates"), rng, budget, cols):
            o = SceneObject(car_mesh(int(rng.integers(8))), palette, position=(x, 0.04, z), rotation_y=90.0)
            o.cast_shadow, o.collidable, o.specular, o.shininess = True, True, 0.35, 48.0
            scene.add(o)
            n_parked += 1
            budget -= 1

    pts = np.array([q for b in data["buildings"] for q in b["outer"]], float)
    margin = float(cfg.get("area_margin", 120.0))
    bounds = (pts[:, 0].min() - margin, pts[:, 1].min() - margin, pts[:, 0].max() + margin, pts[:, 1].max() + margin) \
        if len(pts) else None
    traffic = build_traffic(data.get("roads", []), obstacle_edges, cfg,
                            avoid=[spawn_xz] if spawn_xz else (), seed=cfg["seed"], bounds=bounds,
                            trees=tree_keepouts(getattr(scene, "plants", None)),
                            road_widths=landscape.get("road_widths"))
    for a in traffic.agents:
        mesh = car_mesh(a.variant) if a.kind == "car" else ped_mesh(a.variant)
        a.obj = DynamicObject(mesh, palette, specular=0.3 if a.kind == "car" else 0.05)
        a.obj.set_pose(*a.pose())
        scene.add_dynamic(a.obj)
    scene.traffic = traffic
    n_c = sum(a.kind == "car" for a in traffic.agents)
    print(f"[Traffic] {n_c} cars, {len(traffic.agents) - n_c} pedestrians, {n_parked} parked cars")
    return traffic
