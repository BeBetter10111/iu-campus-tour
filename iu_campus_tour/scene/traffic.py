import heapq
import math
from collections import defaultdict, deque

import numpy as np

from graphics.mesh import _BOX_FACES
from graphics.roads import merge_meshes
from scene.geometry2d import point_in_edges, dist_to_edges, circle_hits_rings, rings_to_edges
from scene.road_cleanup import find_crossings
from scene.tour_route import _key, build_graph, shortest_path
from scene.traffic_signals import (COMMIT_DIST, SIGNAL_BRAKE, SIGNAL_LOOKAHEAD, SIGNAL_MAX, STOP_BACK,
                                   place_signals)

CAR_KINDS = {"service", "residential", "tertiary", "tertiary_link", "unclassified"}
PED_KINDS = {"footway", "path", "pedestrian", "cycleway", "track", "service"}
# A car keeps this far (metres) right of the centre line, a quarter of the road's width at most.
LANE_MAX = 1.6
# Narrowest lane (metres right of centre) a car squeezes to beside a building; above the 0.8 m
# that _keeps_lane needs, so oncoming cars still pass.
LANE_MIN = 0.85
LANE_SQUEEZE_STEP = 0.05
# Sideways speed (m/s) when the lane changes: onto a road of another width, or to overtake.
LANE_SHIFT_RATE = 1.2

ROAD_WIDTH = {"tertiary": 8.5, "tertiary_link": 5.5, "residential": 6.5, "unclassified": 5.5, "service": 5.5,
              "track": 3.5, "cycleway": 3.0, "pedestrian": 4.5, "footway": 2.8, "path": 2.2}
DEFAULT_PATH_WIDTH = 2.8

PED_SEE_RANGE = 22.0
PED_FOV = math.radians(110.0)
PED_HEAR_RANGE = 6.0
CAR_HALF_WIDTH = 0.9
CAR_CORRIDOR = CAR_HALF_WIDTH + 0.3 + 0.6
ROADSIDE_MARGIN = 0.6
DODGE_SPEED = 3.0
DODGE_SEARCH_STEP = 0.4
DODGE_REPLAN_SECONDS = 0.3
TREE_CLEARANCE = 1.2
WALL_CLEARANCE = 0.5

BLOCKED_GIVE_UP = 5.0
GHOST_SECONDS = 3.0
# Closer than this (metres) to the player, a stuck agent turns around instead of ghosting through.
GHOST_MIN_PLAYER_DIST = 30.0
# Seconds an agent waits behind the player, or a car they left, before turning around.
PLAYER_GIVE_UP = 8.0

# Overtaking: after OVERTAKE_WAIT seconds behind a car going under half its speed (or a stopped car
# the player left), a car passes on the left if the oncoming lane is clear for OVERTAKE_CLEAR metres
# and no junction or light is within OVERTAKE_NO_JUNCTION. It creeps at OVERTAKE_CRAWL while pulling
# out, and goes back once the passed car is OVERTAKE_RETURN_GAP metres behind its tail.
OVERTAKE_WAIT = 2.0
OVERTAKE_CLEAR = 40.0
OVERTAKE_ABORT = 20.0
OVERTAKE_NO_JUNCTION = 25.0
OVERTAKE_ABORT_JUNCTION = 15.0
OVERTAKE_CRAWL = 2.0
OVERTAKE_RETURN_GAP = 6.0
# How far ahead (metres) the pull-out lane must be free of buildings.
OVERTAKE_SIDE_CHECK = 20.0
# Player circles at least this big are a car, which may be overtaken; a person on foot is not.
CAR_CIRCLE_MIN = 0.8

# Junctions without lights: the bigger road goes first, equal roads yield to the right, and a car
# waiting longer than JUNCTION_MAX_WAIT seconds goes before everyone else.
ROAD_RANK = {"tertiary": 3, "tertiary_link": 3, "residential": 2, "unclassified": 1, "service": 1}
JUNCTION_APPROACH = 25.0
JUNCTION_BOX = 7.0
JUNCTION_YIELD_RANGE = 20.0
JUNCTION_MAX_WAIT = 8.0
# Same as JUNCTION_APPROACH, so the route _yield_pass planned ahead already covers it.
CROSSWALK_LOOKAHEAD = JUNCTION_APPROACH
# Map junctions closer than this (metres) work as one: a car crossing either holds both.
JUNCTION_CLUSTER = 10.0
# A leg counts as "on the right" when its direction and the car's right vector agree this much.
RIGHT_SIDE_DOT = 0.3
# Emergency braking (m/s²): a car that can still stop this hard gives way.
JUNCTION_HARD_BRAKE = 2 * SIGNAL_BRAKE
# Turns (radians) closer than this count as equal at a light.
SIGNAL_TURN_MARGIN = 0.35
# A car this close to the junction node (m) is in its way.
JUNCTION_ENTRY = 3.0
# A junction is only entered with this much room (m) past it beyond the car's length, free of cars
# slower than EXIT_SLOW (m/s).
EXIT_ROOM = 2.0
EXIT_SLOW = 1.5
# Slower than this (m/s) short of the junction, a car hands its pass back.
GRANT_KEEP_SPEED = 0.2
# Consecutive edges this far apart (cosine) make a U-turn.
U_TURN_DOT = -0.8
PED_CROSSING_SPEEDUP = 1.8
# Crosswalks (metres): cars stop CROSSWALK_STOP_GAP short of the stripes while someone is on them or
# about to step on; a walker is about to step on within KERB_REACH of the kerb, heading for the road.
# A car edge passing within CROSSWALK_EDGE_SNAP of a crosswalk's centre point runs over it.
CROSSWALK_STOP_GAP = 1.0
KERB_REACH = 3.0
# A waiting walker aims to stop this far (metres) short of the kerb, to leave room to slow down.
KERB_STOP_GAP = 0.3
CROSSWALK_EDGE_SNAP = 0.5
# Walkers going round to a set-back crosswalk keep this far (metres) outside the kerb.
KERB_PATH_OUT = 0.5
EXIT_SPEEDUP = 2.0

# Agents plan routes to random destinations at least this far (metres) from where they plan.
ROUTE_MIN_DIST = {"car": 80.0, "ped": 40.0}
DESTINATION_TRIES = 8

# Morning: agents hidden overnight come back one per ARRIVAL_INTERVAL seconds at a gate at least
# ARRIVAL_MIN_PLAYER_DIST from the player, with nobody within ARRIVAL_GAP of it.
ARRIVAL_INTERVAL = 0.6
ARRIVAL_MIN_PLAYER_DIST = 40.0
ARRIVAL_GAP = {"car": 14.0, "ped": 2.5}
# If the player is near every gate, an arrival starts up to this far (road metres) back along the outside road.
ARRIVAL_LEAD_IN_MAX = 150.0
ARRIVAL_SEED = 31
# Map edge: a dead end whose road ran on past the traffic bounds, or that stops within MAP_EDGE_SLACK
# metres of them, is where agents leave the map; one left out of a piece of road network smaller than
# MAP_EDGE_MIN_NODES nodes is not used.
MAP_EDGE_SLACK = 25.0
MAP_EDGE_MIN_NODES = 10
# Share of new trips that head for a map edge, to leave there.
EDGE_TRIP_CHANCE = 0.25
# An agent that left the map stays out at least EDGE_REENTER_DELAY seconds; one comes back in at an
# edge at most every EDGE_ARRIVAL_INTERVAL seconds.
EDGE_REENTER_DELAY = 4.0
EDGE_ARRIVAL_INTERVAL = 1.5
# A player on foot, as traffic sees them.
PLAYER_CIRCLE_RADIUS = 0.35

# The simulation advances in fixed steps of SIM_STEP seconds, whatever the frame rate; drawing blends
# the last two steps. A frame longer than MAX_STEPS_PER_FRAME steps (under ~6 fps) drops the excess.
SIM_STEP = 1 / 30
MAX_STEPS_PER_FRAME = 5

DEFAULTS = {"enabled": True, "cars": 30, "pedestrians": 100, "parked_cars": 60,
            "car_speed": 6.0, "ped_speed": 1.3, "seed": 2000,
            "signals": True, "signals_max": SIGNAL_MAX}

PALETTE = [
    (200, 40, 40), (40, 90, 190), (235, 235, 235), (30, 30, 35), (190, 190, 195), (230, 190, 40),
    (40, 140, 80), (150, 60, 160),
    (20, 20, 22), (150, 200, 230), (255, 240, 170), (210, 30, 30),
    (235, 190, 150), (120, 80, 55), (60, 60, 70), (50, 70, 120),
    (230, 230, 230), (210, 90, 70), (70, 130, 190), (240, 200, 70),
    (90, 160, 100), (180, 110, 190), (45, 45, 50), (110, 85, 60),
    (255, 45, 35), (255, 200, 30), (60, 255, 110), (40, 40, 42), (28, 30, 32),
]
PALETTE_N = 8
CELL = 4

# Blockers index their boxes on a grid of this cell size (metres) for _near lookups.
BLOCKER_GRID_CELL = 16.0
# Widest _near margin the grid answers; wider ones scan every box.
BLOCKER_GRID_MARGIN = 1.0
# Cell sizes (metres) of the per-step agent grids: all agents for _blocked, cars for _car_threats.
AGENT_GRID_CELL = 8.0
CAR_GRID_CELL = 24.0
# Added to grid query radii so rounding never drops an agent the exact test would keep.
GRID_SLACK = 0.01

COLOR_TYRE = 8
COLOR_GLASS = 9
SIGNAL_LIT_COLORS = {"red": 24, "yellow": 25, "green": 26}
COLOR_SIGNAL_OFF = 27
COLOR_SIGNAL_HOUSING = 28


def palette_image():
    img = np.zeros((PALETTE_N * CELL, PALETTE_N * CELL, 4), np.uint8)
    img[:] = (255, 0, 255, 255)
    for i, color in enumerate(PALETTE):
        row, col = divmod(i, PALETTE_N)
        img[row * CELL:(row + 1) * CELL, col * CELL:(col + 1) * CELL] = (*color, 255)
    return img


def _uv(i):
    row, col = divmod(i, PALETTE_N)
    return (col + 0.5) / PALETTE_N, (row + 0.5) / PALETTE_N


class Blockers(list):

    def __init__(self, edge_sets):
        super().__init__(edge_sets)
        self.boxes = [
            (e[:, [0, 2]].min(), e[:, [1, 3]].min(), e[:, [0, 2]].max(), e[:, [1, 3]].max())
            if len(e) else (np.inf, np.inf, -np.inf, -np.inf)
            for e in self
        ]
        # Grid cell -> indices of the boxes (grown by BLOCKER_GRID_MARGIN) that overlap it, in order.
        self._cells = defaultdict(list)
        for i, (x0, z0, x1, z1) in enumerate(self.boxes):
            if not np.isfinite(x0):
                continue
            for cx in range(_grid_cell(x0 - BLOCKER_GRID_MARGIN), _grid_cell(x1 + BLOCKER_GRID_MARGIN) + 1):
                for cz in range(_grid_cell(z0 - BLOCKER_GRID_MARGIN), _grid_cell(z1 + BLOCKER_GRID_MARGIN) + 1):
                    self._cells[(cx, cz)].append(i)

    def near(self, x, z, margin=0.0):
        if margin <= BLOCKER_GRID_MARGIN:
            candidates = self._cells.get((_grid_cell(x), _grid_cell(z)), ())
        else:
            candidates = range(len(self))
        boxes = self.boxes
        out = []
        for i in candidates:
            x0, z0, x1, z1 = boxes[i]
            if x0 - margin <= x <= x1 + margin and z0 - margin <= z <= z1 + margin:
                out.append(self[i])
        return out


def _grid_cell(v):
    return math.floor(v / BLOCKER_GRID_CELL)


def _near(blockers, x, z, margin=0.0):
    near = getattr(blockers, "near", None)
    return blockers if near is None else near(x, z, margin)


def _hits(blockers, x, z):
    return any(point_in_edges(x, z, edges) for edges in _near(blockers, x, z))


# The line off metres right of a -> b runs clear of every blocker.
def _lane_clear(a, b, off, blockers, step=0.5):
    dx, dz = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dz) or 1.0
    rx, rz = -dz / length * off, dx / length * off
    n = max(2, int(length / step) + 1)
    return not any(_hits(blockers, a[0] + dx * t + rx, a[1] + dz * t + rz) for t in np.linspace(0.0, 1.0, n))


# Agent indices bucketed by grid cell; query returns a sorted superset of those within a square.
class AgentGrid:

    def __init__(self, cell_size):
        self.cell_size = cell_size
        self.cells = defaultdict(list)
        self.cell_of = {}

    def _cell(self, x, z):
        return math.floor(x / self.cell_size), math.floor(z / self.cell_size)

    def place(self, i, x, z):
        cell = self._cell(x, z)
        old = self.cell_of.get(i)
        if old == cell:
            return
        if old is not None:
            self.cells[old].remove(i)
        self.cells[cell].append(i)
        self.cell_of[i] = cell

    # Indices whose position may lie within radius of (x, z) on both axes.
    def query(self, x, z, radius):
        radius += GRID_SLACK
        size, floor = self.cell_size, math.floor
        x0, x1 = floor((x - radius) / size), floor((x + radius) / size)
        z0, z1 = floor((z - radius) / size), floor((z + radius) / size)
        cells, found = self.cells, []
        for cx in range(x0, x1 + 1):
            for cz in range(z0, z1 + 1):
                bucket = cells.get((cx, cz))
                if bucket:
                    found += bucket
        found.sort()
        return found


# The agents of one TrafficSystem step, gridded so _blocked and _car_threats only look at nearby
# ones. cars lines up with car_grid's indices. Call moved(i) after self[i] changes x/z.
class Crowd(list):

    def __init__(self, agents):
        super().__init__(agents)
        # Widest radius + circle extent of any agent: the most a neighbour adds to _blocked's reach.
        self.max_reach = max((a.radius + (a.length / 2 if a.length > a.radius else a.radius) for a in self),
                             default=0.0)
        self.grid = AgentGrid(AGENT_GRID_CELL)
        self.car_grid = AgentGrid(CAR_GRID_CELL)
        self.cars = []
        self._car_slot = {}
        for i, agent in enumerate(self):
            if agent.kind == "car":
                self._car_slot[i] = len(self.cars)
                self.cars.append(agent)
            self.moved(i)

    def moved(self, i):
        agent = self[i]
        self.grid.place(i, agent.x, agent.z)
        slot = self._car_slot.get(i)
        if slot is not None:
            self.car_grid.place(slot, agent.x, agent.z)


# (distance along the polyline to the point nearest (x, z), distance from it).
def _along_path(points, x, z):
    best, best_along, run = math.inf, 0.0, 0.0
    for (ax, az), (bx, bz) in zip(points, points[1:]):
        vx, vz = bx - ax, bz - az
        seg2 = vx * vx + vz * vz
        t = 0.0 if seg2 < 1e-12 else max(0.0, min(1.0, ((x - ax) * vx + (z - az) * vz) / seg2))
        cx, cz = ax + vx * t, az + vz * t
        d = math.hypot(x - cx, z - cz)
        seg = math.sqrt(seg2)
        if d < best:
            best, best_along = d, run + t * seg
        run += seg
    return best_along, best


def _part(cx, cy, cz, sx, sy, sz, colour):
    size = np.array([sx, sy, sz], np.float32)
    u, v = _uv(colour)
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    vertices, indices = [], []
    for face_index, face in enumerate(_BOX_FACES):
        normal, tangent, bitangent = (np.array(axis, np.float32) for axis in face)
        for sign_t, sign_b in corners:
            p = 0.5 * size * (normal + sign_t * tangent + sign_b * bitangent) + (cx, cy, cz)
            vertices.append([*p, *normal, u, v])
        base = face_index * 4
        indices += [base, base + 1, base + 2, base, base + 2, base + 3]
    return np.array(vertices, np.float32), np.array(indices, np.uint32)


def car_arrays(body=0):
    parts = [_part(0, 0.60, 0, 4.2, 0.62, 1.8, body),
             _part(-0.25, 1.17, 0, 2.2, 0.52, 1.6, COLOR_GLASS),
             _part(-0.25, 1.45, 0, 2.0, 0.06, 1.5, body)]
    for x in (-1.3, 1.3):
        for z in (-0.82, 0.82):
            parts.append(_part(x, 0.32, z, 0.66, 0.64, 0.24, COLOR_TYRE))
    return merge_meshes(parts)


def _segment_clear(a, b, blockers, step=1.5):
    n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1)
    for t in np.linspace(0.0, 1.0, n):
        x, z = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        for edges in blockers:
            if point_in_edges(x, z, edges):
                return False
    return True


def _inside(p, bounds):
    return bounds is None or (bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3])


def usable_graph(roads, kinds, blockers, bounds=None):
    adj = build_graph(roads, allowed=kinds)
    out = defaultdict(dict)
    for a, neighbours in adj.items():
        for b, length in neighbours.items():
            if a < b and _inside(a, bounds) and _inside(b, bounds) and _segment_clear(a, b, blockers):
                out[a][b] = length
                out[b][a] = length
    return out


# Dead ends of graph (from usable_graph with these bounds) where the road runs off the map.
def map_edge_nodes(roads, kinds, graph, bounds):
    if bounds is None:
        return frozenset()
    full = build_graph(roads, allowed=kinds)
    comp_of, members = graph_components(graph)
    x0, z0, x1, z1 = bounds
    edge = set()
    for node, neighbours in graph.items():
        if len(neighbours) != 1 or len(members[comp_of[node]]) < MAP_EDGE_MIN_NODES:
            continue
        cut = any(not _inside(n, bounds) for n in full.get(node, {}))
        near = min(node[0] - x0, node[1] - z0, x1 - node[0], z1 - node[1]) < MAP_EDGE_SLACK
        if cut or near:
            edge.add(node)
    return frozenset(edge)


# (node -> component id, component id -> its nodes) for the connected parts of a graph.
def graph_components(graph):
    comp_of, members = {}, []
    for start in graph:
        if start in comp_of:
            continue
        cid, stack, nodes = len(members), [start], []
        comp_of[start] = cid
        while stack:
            node = stack.pop()
            nodes.append(node)
            for n in graph[node]:
                if n not in comp_of:
                    comp_of[n] = cid
                    stack.append(n)
        members.append(nodes)
    return comp_of, members


class Agent:

    def __init__(self, kind, graph, rng, node, nxt, speed, lane, radius, length, top, colour_variant):
        self.kind, self.graph, self.rng = kind, graph, rng
        self.prev, self.node, self.nxt = node, node, nxt
        self.s = 0.0
        self.base_speed = speed * rng.uniform(0.85, 1.15)
        self.speed = 0.0
        self.lane, self.radius, self.length, self.top = lane, radius, length, top
        self.variant = colour_variant
        self.phase = rng.uniform(0, 6.28)
        self.wait = 0.0
        self.ghost = 0.0
        self.widths = None
        self.half_width = 1.4
        self.dodge = 0.0
        self.dodge_target = 0.0
        self.alert = 0.0
        self._replan = 0.0
        self.crossing = False
        self.hidden = False
        self.gate_turns = 0
        self.exit_dist = None
        # Dead ends where this agent can leave the map, and whether it has just reached one.
        self.edge_nodes = frozenset()
        self.at_map_edge = False
        # Nodes still to visit after nxt, ending at destination.
        self.route = deque()
        self.destination = None
        self.components = None
        self.at_light = False
        # While set, (graph, components) that route planning keeps to, e.g. off campus at night.
        self.region = None
        # (a, b) -> lane offset on that edge; None keeps the spawn lane (pedestrians).
        self.lane_for = None
        self.lane_target = lane
        # The agent being passed, "player" for a car the player drives or left, or None.
        self.overtaking = None
        self.slow_behind = 0.0
        # What _blocked last found ahead ("player", "other" or None) and the agent it was, if any.
        self.blocked_by = None
        self._blocker = None
        self._blocker_forward = math.inf
        # Set by TrafficSystem each step: distance to a junction's stop line to give way at, or None.
        self.yield_limit = None
        # Junctions this car has been let through, and when it first came up to each.
        self.granted = set()
        self.held = set()
        self.ahead_legs = {}
        self.arrived = {}
        # The node this agent came from into node.
        self.came_from = node
        self._edge_len = 1.0
        self._set_edge(node, nxt)
        self.x, self.z = self._target()
        self.yaw = self._heading
        self.snap()

    # Pose at the start of the coming step, for interpolate.
    def keep_previous(self):
        self.px, self.pz, self.pyaw, self.pphase = self.x, self.z, self.yaw, self.phase

    # After a jump: draw it where it is now, without blending from the old spot.
    def snap(self):
        self.keep_previous()
        self.rx, self.rz, self.ryaw, self.rphase = self.x, self.z, self.yaw, self.phase

    # Drawn pose: alpha of the way from the previous step's pose to the current one.
    def interpolate(self, alpha):
        self.rx = self.px + (self.x - self.px) * alpha
        self.rz = self.pz + (self.z - self.pz) * alpha
        yaw_diff = (self.yaw - self.pyaw + math.pi) % (2 * math.pi) - math.pi
        self.ryaw = self.pyaw + yaw_diff * alpha
        self.rphase = self.pphase + (self.phase - self.pphase) * alpha

    def _set_edge(self, a, b):
        if a != self.node:
            self.came_from = self.node
        self.node, self.nxt = a, b
        dx, dz = b[0] - a[0], b[1] - a[1]
        self._edge_len = max(math.hypot(dx, dz), 1e-6)
        self._dir = (dx / self._edge_len, dz / self._edge_len)
        self._heading = math.atan2(dz, dx)
        if self.widths is not None:
            self.half_width = 0.5 * self.widths.get((a, b), DEFAULT_PATH_WIDTH)
        if self.lane_for is not None:
            self.lane_target = (-1.0 if self.overtaking is not None else 1.0) * self.lane_for(a, b)

    def _lateral_point(self, off):
        dx, dz = self._dir
        return (self.node[0] + dx * self.s - dz * off, self.node[1] + dz * self.s + dx * off)

    def _target(self):
        return self._lateral_point(self.lane + self.dodge)

    def circles(self):
        if self.length <= 2 * self.radius + 0.1:
            return [(self.x, self.z, self.radius)]
        off = self.length / 2 - self.radius
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return [(self.x + c * off, self.z + s * off, self.radius),
                (self.x - c * off, self.z - s * off, self.radius)]

    def _choose_next(self):
        here, came_from = self.nxt, self.node
        if self.exit_dist is not None:
            way_out = self._exit_step(here)
            if way_out is not None:
                return way_out
        if not self.route:
            self._pick_destination()
        if self.route:
            step = self.route.popleft()
            if step in self.graph[here]:
                return step
            self.route.clear()
        return self._wander(here, came_from)

    def _wander(self, here, came_from):
        options = [n for n in self.graph[here] if n != came_from]
        if self.region is not None:
            options = [n for n in options if n in self.region[0]]
        if not options:
            return came_from
        hx, hz = self._dir
        weights = []
        for n in options:
            dist = math.hypot(n[0] - here[0], n[1] - here[1]) or 1.0
            straightness = ((n[0] - here[0]) * hx + (n[1] - here[1]) * hz) / dist
            weights.append(math.exp(2.0 * straightness))
        weights = np.array(weights) / sum(weights)
        return options[int(self.rng.choice(len(options), p=weights))]

    def _planning(self):
        if self.region is not None:
            return self.region
        if self.components is None:
            self.components = graph_components(self.graph)
        return self.graph, self.components

    def _pick_destination(self):
        found = self._destination_path(self.nxt, self.node)
        if found is not None:
            self.destination, self.route = found[0], deque(found[1][1:])

    # Plans on from the end of the route while less than length of it is left, so what lies just past
    # its end (a junction, a turn) is known before the car gets there.
    def _extend_route(self, length):
        if self.exit_dist is not None:
            return
        if not self.route:
            self._pick_destination()
            return
        if self._known_ahead(length) >= length:
            return
        here = self.route[-1]
        came_from = self.route[-2] if len(self.route) > 1 else self.nxt
        found = self._destination_path(here, came_from)
        if found is not None:
            self.destination = found[0]
            self.route.extend(found[1][1:])

    # (destination, path from here to it) for a new trip that does not start back towards came_from, or None.
    def _destination_path(self, here, came_from):
        graph, (comp_of, members) = self._planning()
        cid = comp_of.get(here)
        if cid is None or len(members[cid]) < 2:
            return None
        nodes = members[cid]
        if self.region is None and self.edge_nodes and self.rng.random() < EDGE_TRIP_CHANCE:
            edges = [n for n in self.edge_nodes if comp_of.get(n) == cid and n != here]
            if edges:
                nodes = edges
        can_go_on = any(n != came_from for n in graph[here])
        min_dist = ROUTE_MIN_DIST.get(self.kind, 40.0)
        fallback = None
        for _ in range(DESTINATION_TRIES):
            dest = nodes[int(self.rng.integers(len(nodes)))]
            if dest == here:
                continue
            if math.hypot(dest[0] - here[0], dest[1] - here[1]) < min_dist:
                fallback = fallback or dest
                continue
            path = shortest_path(graph, here, dest)
            # A route that starts back down the road just driven is a U-turn; avoid it unless at a dead end.
            if can_go_on and len(path) > 1 and path[1] == came_from:
                fallback = fallback or dest
                continue
            return dest, path
        if fallback is not None:
            return fallback, shortest_path(graph, here, fallback)
        return None

    # Route from nxt to dest along the shortest path; it starts after nxt is reached.
    def plan_route(self, dest):
        self.destination = dest
        self.route = deque(shortest_path(self._planning()[0], self.nxt, dest)[1:])

    # (node before it, node, road distance to it) for nxt and the planned nodes after it, while the
    # distance stays within lookahead.
    def _upcoming(self, lookahead):
        dist = self._edge_len - self.s
        prev, node = self.node, self.nxt
        upcoming = iter(self.route) if self.exit_dist is None else iter(())
        while True:
            yield prev, node, dist
            step = next(upcoming, None)
            if step is None or dist > lookahead:
                return
            dist += math.hypot(step[0] - node[0], step[1] - node[1])
            prev, node = node, step

    # Road distance to the last node of the planned route that _upcoming reaches.
    def _known_ahead(self, lookahead):
        last = 0.0
        for _prev, _node, dist in self._upcoming(lookahead):
            last = dist
        return last

    def _signal_ahead(self, signals):
        for prev, node, dist in self._upcoming(SIGNAL_LOOKAHEAD):
            signal = signals.get(node)
            if signal is not None:
                return signal, prev, dist
        return None

    # Road distance to the next junction (3+ roads meet) or light along the route, or inf.
    def _junction_ahead(self, lookahead, signals=None):
        for _prev, node, dist in self._upcoming(lookahead):
            if dist > lookahead:
                break
            if len(self.graph.get(node, ())) >= 3 or (signals and node in signals):
                return dist
        return math.inf

    # Distance the car may still cover before a light that tells it to stop, or None.
    def _light_limit(self, signals):
        found = self._signal_ahead(signals) if signals else None
        if found is None:
            return None
        signal, leg, dist = found
        state = signal.state(leg)
        to_line = dist - STOP_BACK
        if to_line < 0.0 or state == "green" or (state == "yellow" and to_line <= COMMIT_DIST):
            return None
        return to_line

    def _exit_step(self, here):
        if self.exit_dist.get(here) == 0.0:
            hx, hz = self._dir
            outside = [n for n in self.graph[here] if self.exit_dist.get(n) == 0.0 and n != self.node]
            if not outside:
                return None
            return max(outside, key=lambda n: ((n[0] - here[0]) * hx + (n[1] - here[1]) * hz)
                       / (math.hypot(n[0] - here[0], n[1] - here[1]) or 1.0))
        best, best_dist = None, math.inf
        for n, length in self.graph[here].items():
            dist = length + self.exit_dist.get(n, math.inf)
            if dist < best_dist:
                best, best_dist = n, dist
        return best

    def head_for_exit(self, exit_dist):
        self.exit_dist = exit_dist
        self.route.clear()
        ahead = (self._edge_len - self.s) + exit_dist.get(self.nxt, math.inf)
        behind = self.s + exit_dist.get(self.node, math.inf)
        if behind < ahead:
            self.turn_around()

    def turn_around(self):
        self.overtaking = None
        self.route.clear()
        a, b = self.nxt, self.node
        self.s = max(0.0, self._edge_len - self.s)
        self._set_edge(a, b)

    def _car_threats(self, cars, crowd=None):
        if crowd is not None:
            cars = [cars[k] for k in crowd.car_grid.query(self.x, self.z, PED_SEE_RANGE)]
        dx, dz = self._dir
        rx, rz = -dz, dx
        bx, bz = self.node[0] + dx * self.s, self.node[1] + dz * self.s
        hx, hz = math.cos(self.yaw), math.sin(self.yaw)
        seen, near, crossing = [], [], False
        for car in cars:
            vx, vz = car.x - self.x, car.z - self.z
            dist = math.hypot(vx, vz)
            if dist > PED_SEE_RANGE:
                continue
            lat_here = (car.x - bx) * rx + (car.z - bz) * rz
            parallel = abs(math.cos(car.yaw) * dx + math.sin(car.yaw) * dz) > 0.5
            if parallel and dist < 16.0:
                near.append(lat_here)

            cc, cs = math.cos(car.yaw), math.sin(car.yaw)
            ahead_of_car = -vx * cc - vz * cs
            beside_car = vx * cs - vz * cc
            if not -car.length / 2 < ahead_of_car < 25.0:
                continue
            on_this_road = parallel and abs(lat_here) < self.half_width + 0.5
            if not on_this_road and abs(beside_car) >= CAR_CORRIDOR:
                continue

            in_view = dist > 1e-6 and (vx * hx + vz * hz) / dist >= math.cos(PED_FOV)
            visible = dist < PED_HEAR_RANGE or in_view
            if not visible:
                continue
            if on_this_road:
                seen.append((dist, lat_here))
            else:
                crossing = True
        self.crossing = crossing
        return seen, near

    def _spot_clear(self, x, z, blockers, trees):
        if trees is not None and len(trees):
            if np.any((trees[:, 0] - x) ** 2 + (trees[:, 1] - z) ** 2 < trees[:, 2] ** 2):
                return False
        nearby = _near(blockers, x, z, WALL_CLEARANCE)
        return not any(circle_hits_rings(x, z, WALL_CLEARANCE, edges) for edges in nearby)

    def _path_clear(self, p_from, p_to, blockers, trees):
        n = max(2, int(abs(p_to - p_from) / 0.3) + 1)
        for t in np.linspace(0.0, 1.0, n)[1:]:
            x, z = self._lateral_point(p_from + (p_to - p_from) * t)
            if not self._spot_clear(x, z, blockers, trees):
                return False
        return True

    def _plan_dodge(self, seen, near, blockers, trees):
        p = self.lane + self.dodge
        edge = self.half_width + ROADSIDE_MARGIN
        nearest_car_lat = min(seen)[1]
        if abs(p - nearest_car_lat) < 0.05:
            first = 1 if self.dodge_target >= 0 else -1
        else:
            first = 1 if p > nearest_car_lat else -1
        car_lanes = list(near) + [lat for _, lat in seen]
        for side in (first, -first):
            off = side * edge
            while side * off > 0:
                in_lane = any(abs(off - c) < CAR_CORRIDOR for c in car_lanes)
                crosses_car = any(min(p, off) < c < max(p, off) and abs(c - p) > 0.05 for c in car_lanes)
                if crosses_car:
                    break
                if not in_lane and self._path_clear(p, off, blockers, trees):
                    return off
                off -= side * DODGE_SEARCH_STEP
        return None

    def _avoid_cars(self, dt, cars, blockers, trees, crowd=None):
        seen, near = self._car_threats(cars, crowd)
        if seen:
            self.alert = 1.0
            self._replan -= dt
            if self._replan <= 0.0:
                self._replan = DODGE_REPLAN_SECONDS
                off = self._plan_dodge(seen, near, blockers, trees)
                self.dodge_target = (off - self.lane) if off is not None else self.dodge
        else:
            self.alert = max(0.0, self.alert - dt)
            self._replan = 0.0
            if self.alert <= 0.0 and self.dodge != 0.0:
                p, back = self.lane + self.dodge, self.lane
                lane_busy = any(abs(back - c) < CAR_CORRIDOR or min(p, back) < c < max(p, back) for c in near)
                if not lane_busy and self._path_clear(p, back, blockers, trees):
                    self.dodge_target = 0.0
                else:
                    self.dodge_target = self.dodge
        step = DODGE_SPEED * dt
        diff = self.dodge_target - self.dodge
        self.dodge += max(-step, min(step, diff))

    # player: (x, z, r) circles the player takes up (a person, or the car they drive);
    # player_xz: where the player is, to keep ghosting out of their sight.
    def update(self, dt, others, player, blockers, trees=None, cars=None, signals=None, player_xz=None):
        if self.kind == "ped":
            if cars is None:
                cars = [o for o in others if o.kind == "car"]
            # A Crowd's own car list lines up with its car grid, so _car_threats can use it.
            crowd = others if getattr(others, "cars", None) is cars else None
            self._avoid_cars(dt, cars, blockers, trees, crowd)
            if self.alert > 0.0:
                self.speed = 0.0
                self.wait = 0.0
                self._settle(dt)
                return

        if self.kind == "car" and cars is None:
            cars = [o for o in others if o.kind == "car"]
        blocked = self._blocked(others, player)
        if self.kind == "ped" and self.crossing:
            blocked = None
        self.blocked_by = blocked
        limit = self._light_limit(signals) if self.kind == "car" else None
        if self.yield_limit is not None:
            limit = self.yield_limit if limit is None else min(limit, self.yield_limit)
        # Queued behind a light is not stuck, so it never counts towards going ghost.
        self.at_light = limit is not None
        near_player = player_xz is None or \
            math.hypot(self.x - player_xz[0], self.z - player_xz[1]) < GHOST_MIN_PLAYER_DIST
        if near_player:
            self.ghost = 0.0
        if blocked == "player":
            # Nobody passes through the player; after a long wait, go another way.
            if not self.at_light:
                self.wait += dt
            if self.wait > PLAYER_GIVE_UP:
                self._try_u_turn(others, player)
        elif blocked == "other" and self.ghost <= 0.0:
            if not self.at_light:
                self.wait += dt
            if self.wait > BLOCKED_GIVE_UP:
                if near_player:
                    self._try_u_turn(others, player)
                else:
                    self.ghost, self.wait = GHOST_SECONDS, 0.0
        else:
            self.wait = 0.0
        if 0.0 < self.ghost <= dt and blocked == "other" and self._blocker_forward < self.length:
            # Still inside the one it went through: stay a ghost until clear of it, or both stay stuck.
            self.ghost += dt
        self.ghost = max(0.0, self.ghost - dt)

        stopped = blocked == "player" or (blocked == "other" and self.ghost <= 0.0)
        if self.kind == "car":
            self._overtake_step(dt, blocked, cars, player, blockers, signals)
            if stopped and self.overtaking is not None and self._blocker_is_overtaken() \
                    and self._blocker_forward > self.length + 1.0:
                # Pulling out from behind the car being passed: creep on while moving over.
                stopped = False
        want = 0.0 if stopped else self.base_speed
        if self.overtaking is not None and stopped is False and blocked is not None:
            want = min(want, OVERTAKE_CRAWL)
        if self.kind == "ped" and self.crossing and want > 0.0:
            want = self.base_speed * PED_CROSSING_SPEEDUP
        if self.exit_dist is not None and want > 0.0:
            want *= EXIT_SPEEDUP
        if limit is not None:
            want = min(want, math.sqrt(2.0 * SIGNAL_BRAKE * limit))
        response = 6.0 if want == 0.0 else 2.5
        self.speed += (want - self.speed) * min(1.0, response * dt)
        advance = self.speed * dt
        if limit is not None and advance > limit:
            advance = limit
            self.speed = advance / dt if dt > 0.0 else 0.0
        self.s += advance
        if self.lane != self.lane_target:
            step = LANE_SHIFT_RATE * dt * min(1.0, max(0.3, self.speed / 3.0))
            self.lane += max(-step, min(step, self.lane_target - self.lane))

        while self.s >= self._edge_len:
            if self.nxt in self.edge_nodes and len(self.graph[self.nxt]) == 1:
                # Road runs off the map here: the traffic system takes it out, or turns it round.
                self.s = self._edge_len
                self.at_map_edge = True
                break
            self.s -= self._edge_len
            a, b = self.nxt, self._choose_next()
            self._set_edge(a, b)

        if self._lane_hits(blockers):
            # Step back from the dodge, then squeeze the lane, never past LANE_MIN onto the centre line;
            # reverse only if even that is blocked.
            self.dodge = self.dodge_target = 0.0
            if self._lane_hits(blockers):
                lane, sign = self.lane, (1.0 if self.lane >= 0.0 else -1.0)
                off = abs(lane) - LANE_SQUEEZE_STEP
                while off >= LANE_MIN - 1e-9:
                    self.lane = sign * off
                    if not self._lane_hits(blockers):
                        break
                    off -= LANE_SQUEEZE_STEP
                else:
                    self.lane = lane
                    self.turn_around()
        self._settle(dt, *self._target())

    # The lane point here, or for a car the one at its nose, is inside a blocker.
    def _lane_hits(self, blockers):
        tx, tz = self._target()
        if _hits(blockers, tx, tz):
            return True
        if self.kind != "car":
            return False
        ahead = min(self.s + self.length / 2 + 1.0, self._edge_len)
        (dx, dz), off = self._dir, self.lane + self.dodge
        return _hits(blockers, self.node[0] + dx * ahead - dz * off, self.node[1] + dz * ahead + dx * off)

    def _settle(self, dt, tx=None, tz=None):
        if tx is None:
            tx, tz = self._target()
        k = min(1.0, 8.0 * dt)
        self.x += (tx - self.x) * k
        self.z += (tz - self.z) * k
        yaw_diff = (self._heading - self.yaw + math.pi) % (2 * math.pi) - math.pi
        self.yaw += yaw_diff * min(1.0, 6.0 * dt)
        self.phase += self.speed * dt * (4.5 if self.kind == "ped" else 0.0)

    # (forward, lateral) of a point from this agent, along its heading; lateral > 0 is to its right.
    def _local(self, x, z):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dz = x - self.x, z - self.z
        return dx * c + dz * s, -dx * s + dz * c

    # A car in the right-hand half of its road, not passing.
    def _keeps_lane(self):
        return self.kind == "car" and self.overtaking is None and self.lane > 0.8

    def _road_lane(self):
        return self.lane_for(self.node, self.nxt) if self.lane_for is not None else abs(self.lane)

    # The slow car (or "player" car) in front worth passing, or None.
    def _slow_ahead(self, blocked):
        blocker = self._blocker
        if blocked == "other" and isinstance(blocker, Agent) and blocker.kind == "car" and not blocker.hidden:
            if blocker.speed < 0.5 * self.base_speed and not blocker.at_light and blocker.blocked_by is None:
                return blocker
        if blocked == "player" and isinstance(blocker, tuple) and blocker[1] >= CAR_CIRCLE_MIN:
            return "player"
        return None

    def _blocker_is_overtaken(self):
        if self.overtaking == "player":
            return isinstance(self._blocker, tuple)
        return self._blocker is not None and self._blocker is self.overtaking

    # No other car in the left half of the road within distance ahead.
    def _oncoming_clear(self, cars, distance):
        road_lane = self._road_lane()
        for other in cars:
            if other is self or other.hidden or other is self.overtaking:
                continue
            forward, lateral = self._local(other.x, other.z)
            from_centre = lateral + self.lane
            if 0.0 < forward < distance and -(road_lane + 2.0) < from_centre < 0.5:
                return False
        return True

    # No other car beside or just ahead in this car's own (right) lane.
    def _own_lane_clear(self, cars):
        road_lane = self._road_lane()
        for other in cars:
            if other is self or other.hidden:
                continue
            forward, lateral = self._local(other.x, other.z)
            if abs(lateral + self.lane - road_lane) < 1.8 and -(self.length + 2.0) < forward < self.length + 8.0:
                return False
        return True

    # The pull-out lane ahead runs clear of buildings.
    def _side_clear(self, blockers):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        shift = -self._road_lane() - self.lane
        bx, bz = self.x - s * shift, self.z + c * shift
        for d in np.arange(0.0, OVERTAKE_SIDE_CHECK + 0.1, 4.0):
            if _hits(blockers, bx + c * d, bz + s * d):
                return False
        return True

    # How far ahead (+) or behind (-) the car being passed is, or None once it is gone.
    def _overtaken_forward(self, player):
        if self.overtaking == "player":
            near = [self._local(px, pz) for px, pz, r in (player or ()) if r >= CAR_CIRCLE_MIN]
            near = [forward for forward, lateral in near if abs(lateral) < 6.0 and abs(forward) < 30.0]
            return max(near) if near else None
        target = self.overtaking
        return None if target.hidden else self._local(target.x, target.z)[0]

    def _end_overtake(self):
        self.overtaking = None
        self.slow_behind = 0.0
        self.lane_target = self._road_lane()

    def _overtake_step(self, dt, blocked, cars, player, blockers, signals):
        if self.overtaking is None:
            target = self._slow_ahead(blocked)
            if target is None:
                self.slow_behind = 0.0
                return
            self.slow_behind += dt
            if self.slow_behind < OVERTAKE_WAIT or self.at_light or self.exit_dist is not None \
                    or self.lane_for is None:
                return
            if self._junction_ahead(OVERTAKE_NO_JUNCTION, signals) < OVERTAKE_NO_JUNCTION \
                    or self._known_ahead(OVERTAKE_NO_JUNCTION) < OVERTAKE_NO_JUNCTION:
                return
            if not self._oncoming_clear(cars, OVERTAKE_CLEAR) or not self._side_clear(blockers):
                return
            self.overtaking = target
            self.slow_behind = self.wait = 0.0
            self.lane_target = -self._road_lane()
            return
        forward = self._overtaken_forward(player)
        if forward is None:
            self._end_overtake()
            return
        passed = forward < -(self.length + OVERTAKE_RETURN_GAP)
        if passed:
            if self._own_lane_clear(cars):
                self._end_overtake()
        elif not self._oncoming_clear(cars, OVERTAKE_ABORT) or \
                self._junction_ahead(OVERTAKE_ABORT_JUNCTION, signals) < OVERTAKE_ABORT_JUNCTION:
            self._end_overtake()

    # Turns back if the way behind is clear; either way the wait starts over.
    def _try_u_turn(self, others, player):
        if self._blocked(others, player, self.yaw + math.pi) is None:
            self.turn_around()
        self.wait = 0.0

    # What stands just ahead along heading (default the current yaw): "player", "other" or None.
    def _blocked(self, others, player, heading=None):
        gap = 5.0 + self.speed * 0.8 if self.kind == "car" else 1.8
        half_w = 1.25 if self.kind == "car" else 0.55
        # Along the road, not the body: mid-turn the body still points across the other lane.
        yaw = (self._heading if self.kind == "car" else self.yaw) if heading is None else heading
        c, s = math.cos(yaw), math.sin(yaw)
        record = heading is None
        if record:
            self._blocker, self._blocker_forward = None, math.inf
        for (px, pz, r) in (player or ()):
            dx, dz = px - self.x, pz - self.z
            forward, lateral = dx * c + dz * s, -dx * s + dz * c
            if 0.0 < forward < gap + r + self.length / 2 and abs(lateral) < half_w + r:
                if record:
                    self._blocker = ("player", r)
                    self._blocker_forward = forward
                return "player"
        circles = []
        x, z, base = self.x, self.z, gap + self.length / 2 + half_w
        if isinstance(others, Crowd):
            others = [others[i] for i in others.grid.query(x, z, base + others.max_reach)]
        # Not when about to turn back across into their lane.
        keeps_lane = self._keeps_lane() and not (self.kind == "car" and self._turns_back(gap + self.length))
        for other in others:
            if other is self:
                continue
            # Oncoming cars that keep to their own lane pass by, even where the road bends.
            if keeps_lane and other.kind == "car" and other._keeps_lane() \
                    and math.cos(other._heading - self._heading) < -0.5:
                continue
            other_extent = other.length / 2 if other.length > other.radius else other.radius
            reach = base + other.radius + other_extent
            dx, dz = other.x - x, other.z - z
            if dx > reach or -dx > reach or dz > reach or -dz > reach:
                continue
            circles.extend((circle, other) for circle in other.circles())
        path = self._path_ahead(gap + self.length / 2 + 1.5) if self.kind == "car" and record else None
        for (px, pz, r), other in circles:
            if path is not None:
                forward, lateral = _along_path(path, px, pz)
            else:
                dx, dz = px - self.x, pz - self.z
                forward, lateral = dx * c + dz * s, -dx * s + dz * c
            if 0.0 < forward < gap + r + self.length / 2 and abs(lateral) < half_w + r:
                if record:
                    self._blocker, self._blocker_forward = other, forward
                return "other"
        return None

    # Its route turns back on itself within length.
    def _turns_back(self, length):
        prev_dir = self._dir
        for prev, node, dist in self._upcoming(length):
            if prev == self.node:
                continue
            dx, dz = node[0] - prev[0], node[1] - prev[1]
            edge = math.hypot(dx, dz) or 1.0
            ux, uz = dx / edge, dz / edge
            if ux * prev_dir[0] + uz * prev_dir[1] < U_TURN_DOT:
                return True
            prev_dir = (ux, uz)
            if dist - edge > length:
                break
        return False

    # Polyline along the lane this car will drive, from where it is, at least length long:
    # round bends and through junction clusters, where a straight look-ahead misses what is in the way.
    def _path_ahead(self, length):
        # Know where it goes next, so the look-ahead follows the turn it takes there.
        self._extend_route(length)
        off = self.lane + self.dodge
        legs = []
        for prev, node, dist in self._upcoming(length):
            dx, dz = node[0] - prev[0], node[1] - prev[1]
            edge = math.hypot(dx, dz) or 1.0
            legs.append((node, -dz / edge, dx / edge))
            if dist >= length:
                break
        points = [(self.x, self.z)]
        for i, (node, nx, nz) in enumerate(legs):
            if i + 1 < len(legs):
                # Corner: halfway between the two lanes' offsets, so a sharp turn does not overshoot it.
                nx, nz = 0.5 * (nx + legs[i + 1][1]), 0.5 * (nz + legs[i + 1][2])
            points.append((node[0] + nx * off, node[1] + nz * off))
        covered = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
        if covered < length:
            ux, uz = legs[-1][2], -legs[-1][1]
            (bx, bz), rest = points[-1], length - covered
            points.append((bx + ux * rest, bz + uz * rest))
        return points

    def pose(self):
        if self.kind == "ped":
            return (self.rx, abs(math.sin(self.rphase)) * 0.05, self.rz, -math.degrees(self.ryaw),
                    math.sin(self.rphase) * 4.0)
        return self.rx, 0.04, self.rz, -math.degrees(self.ryaw), 0.0


def exit_distances(graph, campus_edges):
    dist = {node: 0.0 for node in graph if not point_in_edges(node[0], node[1], campus_edges)}
    queue = [(0.0, node) for node in dist]
    heapq.heapify(queue)
    while queue:
        d, node = heapq.heappop(queue)
        if d > dist[node]:
            continue
        for n, length in graph[node].items():
            nd = d + length
            if nd < dist.get(n, math.inf):
                dist[n] = nd
                heapq.heappush(queue, (nd, n))
    return dist


class TrafficSystem:
    def __init__(self, agents, blockers, trees=None, campus_edges=None, signals=()):
        self.agents = agents
        self.signals = list(signals)
        self.signal_at = {signal.node: signal for signal in self.signals}
        self.blockers = blockers if isinstance(blockers, Blockers) else Blockers(blockers)
        self.trees = np.asarray(trees if trees is not None else [], np.float32).reshape(-1, 3)
        self.cars = [a for a in agents if a.kind == "car"]
        self.campus_edges = campus_edges
        # Crosswalk records from find_crossings, and (a, b) car edge -> [(crosswalk, distance along it)].
        self.crosswalks = []
        self.crosswalks_on = {}
        self.closed = False
        self.closing = False
        self._closed_blockers = None
        self._exit_cache = {}
        self._outside_cache = {}
        # Agents hidden overnight, waiting to come back in through a gate.
        self.arrivals = deque()
        self._arrival_wait = 0.0
        # (agent, edge node it left by, time it left) for agents that drove off the map edge.
        self.edge_queue = deque()
        self._edge_wait = 0.0
        self.rng = np.random.default_rng(ARRIVAL_SEED)
        # Game time not yet simulated, under one SIM_STEP; alpha is that as a fraction of a step.
        self._acc = 0.0
        self.alpha = 1.0
        self.steps = 0
        self.time = 0.0
        self.kind_of = {}
        # node -> {leg node: road rank} for junctions without lights; built on the first step.
        self._junctions = None
        # node -> other junction nodes within JUNCTION_CLUSTER of it.
        self._nearby = {}

    def _has_campus(self):
        return self.campus_edges is not None and len(self.campus_edges) > 0

    def _inside(self, agent):
        return point_in_edges(agent.x, agent.z, self.campus_edges)

    def _exit_distances(self, graph):
        key = id(graph)
        if key not in self._exit_cache:
            self._exit_cache[key] = exit_distances(graph, self.campus_edges)
        return self._exit_cache[key]

    # (off-campus subgraph, its components, [(gate node, campus node it leads to)], off-campus node set).
    def _outside(self, graph):
        key = id(graph)
        if key not in self._outside_cache:
            outside = {n for n, d in self._exit_distances(graph).items() if d == 0.0}
            # Roads with both ends off campus can still clip a corner of it; night routes skip those too.
            sub = {n: {m: length for m, length in graph[n].items()
                       if m in outside and _segment_clear(n, m, [self.campus_edges])} for n in outside}
            gates = [(n, m) for n in outside for m in graph[n] if m not in outside]
            self._outside_cache[key] = (sub, graph_components(sub), gates, outside)
        return self._outside_cache[key]

    # Off campus while it is closed: plan only off-campus routes and turn back from a gate road.
    def _keep_outside(self, agent):
        sub, components, _gates, outside = self._outside(agent.graph)
        agent.region = (sub, components)
        if any(n not in outside for n in agent.route):
            agent.route.clear()
        if agent.nxt not in outside and agent.node in outside:
            agent.turn_around()

    def set_open(self, is_open, closing=False):
        has_campus = self._has_campus()
        closed = has_campus and not is_open
        closing = has_campus and is_open and closing
        if closing != self.closing:
            self.closing = closing
            for agent in self.agents:
                if closing and self._inside(agent):
                    agent.head_for_exit(self._exit_distances(agent.graph))
                    continue
                agent.exit_dist = None
                if closing:
                    self._keep_outside(agent)
                else:
                    agent.region = None
        if closed != self.closed:
            self.closed = closed
            self.arrivals.clear()
            off_map = {id(entry[0]) for entry in self.edge_queue}
            for agent in self.agents:
                if id(agent) in off_map:
                    continue
                agent.exit_dist = None
                if closed:
                    agent.hidden = agent.hidden or self._inside(agent) or agent.gate_turns >= 2
                    if not agent.hidden:
                        self._keep_outside(agent)
                    continue
                agent.region = None
                agent.gate_turns = 0
                if agent.hidden:
                    self.arrivals.append(agent)
            if self.arrivals:
                order = self.rng.permutation(len(self.arrivals))
                self.arrivals = deque(self.arrivals[i] for i in order)
                self._arrival_wait = 0.0

    @staticmethod
    def _player_dist(point, player_xz):
        if player_xz is None:
            return math.inf
        return math.hypot(point[0] - player_xz[0], point[1] - player_xz[1])

    def _far_from_player(self, point, player_xz):
        return self._player_dist(point, player_xz) >= ARRIVAL_MIN_PLAYER_DIST

    def _clear_of_others(self, agent, point):
        gap = ARRIVAL_GAP.get(agent.kind, 2.5)
        return not any(math.hypot(o.x - point[0], o.z - point[1]) < gap for o in self.agents if not o.hidden)

    # First off-campus node back along the road from the gate that is far from the player and clear,
    # with the nodes from it to the gate. None if there is none within ARRIVAL_LEAD_IN_MAX;
    # [] if there are far nodes but others are in the way of all of them.
    def _lead_in(self, agent, gate, sub, player_xz):
        dist, parent = {gate: 0.0}, {}
        queue = [(0.0, gate)]
        busy = False
        while queue:
            d, node = heapq.heappop(queue)
            if d > dist[node]:
                continue
            if node != gate and self._far_from_player(node, player_xz):
                if self._clear_of_others(agent, node):
                    chain = [node]
                    while chain[-1] != gate:
                        chain.append(parent[chain[-1]])
                    return chain
                busy = True
            for n, length in sub.get(node, {}).items():
                nd = d + length
                if nd <= ARRIVAL_LEAD_IN_MAX and nd < dist.get(n, math.inf):
                    dist[n], parent[n] = nd, node
                    heapq.heappush(queue, (nd, n))
        return [] if busy else None

    # Puts the agent at the start of chain (ending at gate), routed in through gate to somewhere on campus.
    def _place_arrival(self, agent, chain, inner, outside):
        steps = chain + [inner]
        self._place_on(agent, steps[0], steps[1])
        comp_of, members = agent._planning()[1]
        campus = [n for n in members[comp_of[inner]] if n not in outside and n != inner]
        if campus:
            dest = campus[int(self.rng.integers(len(campus)))]
            agent.destination = dest
            agent.route = deque(steps[2:] + shortest_path(agent.graph, inner, dest)[1:])
        else:
            agent.route = deque(steps[2:])
        agent.hidden = False
        agent.snap()

    # Puts the agent, still, at the start of the road from a to b, with no route.
    @staticmethod
    def _place_on(agent, a, b):
        agent.route.clear()
        agent.exit_dist, agent.region, agent.destination = None, None, None
        agent.overtaking = None
        agent.at_map_edge = False
        agent._set_edge(a, b)
        agent.s = 0.0
        agent.dodge = agent.dodge_target = 0.0
        agent.speed = agent.wait = agent.ghost = agent.alert = 0.0
        agent.gate_turns = 0
        agent.x, agent.z = agent._target()
        agent.yaw = agent._heading

    # An agent at a map-edge dead end drives off the map, or turns round if the player would see it go.
    def _reach_map_edge(self, agent, player_xz):
        agent.at_map_edge = False
        if not self._far_from_player((agent.x, agent.z), player_xz):
            agent.turn_around()
            return
        agent.hidden = True
        agent.route.clear()
        agent.exit_dist, agent.region, agent.destination = None, None, None
        self.edge_queue.append((agent, agent.nxt, self.time))

    # Brings the first agent that has been off the map long enough back in at another map edge.
    def _update_edge_queue(self, dt, player_xz):
        if not self.edge_queue:
            return
        self._edge_wait -= dt
        if self._edge_wait > 0.0:
            return
        for _ in range(len(self.edge_queue)):
            agent, left_by, left_at = self.edge_queue[0]
            if self.time - left_at < EDGE_REENTER_DELAY:
                return
            entry = self._edge_entry(agent, left_by, player_xz)
            if entry is None:
                self.edge_queue.rotate(-1)
                continue
            self.edge_queue.popleft()
            self._place_on(agent, entry, next(iter(agent.graph[entry])))
            if self.closed or self.closing:
                self._keep_outside(agent)
            agent._pick_destination()
            agent.hidden = False
            agent.snap()
            self._edge_wait = EDGE_ARRIVAL_INTERVAL
            return

    # A free map-edge node for agent to come in at, away from the one it left by if it can; None if none is.
    def _edge_entry(self, agent, left_by, player_xz):
        nodes = sorted(agent.edge_nodes)
        others = [n for n in nodes if n != left_by]
        if others:
            nodes = others
        for i in self.rng.permutation(len(nodes)):
            node = nodes[i]
            if self._far_from_player(node, player_xz) and self._clear_of_others(agent, node):
                return node
        return None

    # Brings the next overnight agent back through a gate, heading to somewhere on campus; False if none is free.
    def _release_arrival(self, player_xz):
        agent = self.arrivals[0]
        sub, _components, gates, outside = self._outside(agent.graph)
        if not gates:
            self.arrivals.popleft()
            agent.hidden = False
            agent.snap()
            return True
        free = [gates[i] for i in self.rng.permutation(len(gates)) if self._clear_of_others(agent, gates[i][0])]
        chosen = None
        for gate, inner in free:
            if self._far_from_player(gate, player_xz):
                chosen = ([gate], inner)
                break
        else:
            # Player is near every free gate: start further back on the outside road and walk in.
            # Only with no such road at all, come in at the gate farthest from the player.
            wait = False
            for gate, inner in free:
                chain = self._lead_in(agent, gate, sub, player_xz)
                if chain:
                    chosen = (chain, inner)
                    break
                wait = wait or chain == []
            else:
                if free and not wait:
                    gate, inner = max(free, key=lambda g: self._player_dist(g[0], player_xz))
                    chosen = ([gate], inner)
        if chosen is None:
            self.arrivals.rotate(-1)
            return False
        self.arrivals.popleft()
        self._place_arrival(agent, chosen[0], chosen[1], outside)
        return True

    # The player took this car over: it leaves the road now and a car like it drives in later.
    def take(self, agent):
        agent.hidden = True
        agent.route.clear()
        agent.exit_dist, agent.region, agent.destination = None, None, None
        if not self.closed and agent not in self.arrivals:
            self.arrivals.append(agent)

    def _update_arrivals(self, dt, player_xz):
        if not self.arrivals or self.closed:
            return
        self._arrival_wait -= dt
        if self._arrival_wait <= 0.0 and self._release_arrival(player_xz):
            self._arrival_wait = ARRIVAL_INTERVAL

    # player_circles: (x, z, r) the player takes up; by default a person standing at player_xz.
    def update(self, dt, player_xz=None, player_circles=None):
        if player_circles is None and player_xz is not None:
            player_circles = [(player_xz[0], player_xz[1], PLAYER_CIRCLE_RADIUS)]
        self._acc = min(self._acc + max(dt, 0.0), SIM_STEP * MAX_STEPS_PER_FRAME)
        while self._acc >= SIM_STEP:
            for agent in self.agents:
                agent.keep_previous()
            self._step(SIM_STEP, player_xz, player_circles)
            self._acc -= SIM_STEP
            self.steps += 1
        self.alpha = self._acc / SIM_STEP
        for agent in self.agents:
            if not agent.hidden:
                agent.interpolate(self.alpha)

    def _junction_map(self):
        if self._junctions is None:
            graph = next((a.graph for a in self.cars), {})
            self._junctions = {
                node: {leg: ROAD_RANK.get(self.kind_of.get((node, leg)), 1) for leg in legs}
                for node, legs in graph.items() if len(legs) >= 3 or node in self.signal_at}
            nodes = list(self._junctions)
            self._nearby = {a: [b for b in nodes if b != a and math.hypot(a[0] - b[0], a[1] - b[1])
                                < JUNCTION_CLUSTER] for a in nodes}
        return self._junctions

    # Gives way at junctions: sets each car's yield_limit (stop-line distance) or None. At a light only
    # cars it lets through take part, as both legs of a phase have green at once.
    def _yield_pass(self):
        junctions = self._junction_map()
        cars = [a for a in self.cars if not a.hidden]
        for car in cars:
            car.yield_limit = None
        if not junctions:
            return
        approaching, occupants = defaultdict(list), defaultdict(list)
        for car in cars:
            car._extend_route(JUNCTION_APPROACH)
            ahead = {}
            for prev, node, dist in car._upcoming(JUNCTION_APPROACH):
                if dist > JUNCTION_APPROACH:
                    break
                if node in self.signal_at:
                    # Not past a light; nor at it while the light holds it.
                    if car._light_limit(self.signal_at) is None:
                        ahead.setdefault(node, (prev, dist))
                    break
                if node in junctions and node not in ahead:
                    ahead[node] = (prev, dist)
            # Through once it is past the box or has turned off before it.
            # A pass is given back by a car that stops behind the line, queued, so it asks again.
            car.granted = {node for node in car.granted
                           if (node in ahead and (car.speed > GRANT_KEEP_SPEED or ahead[node][1] < STOP_BACK))
                           or (car.node == node and car.s < JUNCTION_BOX)}
            car.arrived = {node: car.arrived.get(node, self.time) for node in ahead}
            car.held &= set(ahead)
            car.ahead_legs = {node: prev for node, (prev, _dist) in ahead.items()}
            for node in car.granted:
                occupants[node].append(car)
            for node, (prev, dist) in ahead.items():
                if node not in car.granted:
                    approaching[node].append((car, prev, dist))
        for node, entries in approaching.items():
            # Through a neighbouring junction only while actually in it, not queued with a pass for it.
            holding = occupants[node] + [car for near in self._nearby.get(node, ()) for car in occupants[near]
                                         if math.hypot(car.x - near[0], car.z - near[1]) < JUNCTION_ENTRY]
            self._give_way(node, junctions[node], entries, holding, node in self.signal_at)

    # (leg it comes in from, leg it leaves by or None) for a car crossing node.
    @staticmethod
    def _movement(car, node, came_in):
        if car.node == node:
            return car.came_from, car.nxt
        route = list(car.route)
        if car.nxt == node:
            return came_in, route[0] if route else None
        if node in route:
            i = route.index(node)
            return came_in, route[i + 1] if i + 1 < len(route) else None
        return came_in, None

    @staticmethod
    def _conflict(a, b):
        (a_in, a_out), (b_in, b_out) = a, b
        if a_in == b_in:
            return False
        # Straight through in opposite directions: they pass each other.
        return not (a_out is not None and b_out is not None and a_out == b_in and b_out == a_in)

    # How far a movement turns at node, in radians (0 straight on), or None if its way out is unknown.
    @staticmethod
    def _turn(node, move):
        came_in, way_out = move
        if came_in is None or way_out is None:
            return None
        a = math.atan2(node[1] - came_in[1], node[0] - came_in[0])
        b = math.atan2(way_out[1] - node[1], way_out[0] - node[0])
        return abs((b - a + math.pi) % (2 * math.pi) - math.pi)

    def _yields(self, node, legs, mine, theirs, waited_mine, waited_theirs, signalled=False):
        if waited_theirs > JUNCTION_MAX_WAIT >= waited_mine:
            return True
        if waited_mine > JUNCTION_MAX_WAIT:
            return False
        if signalled:
            # Both have green: turning across or into the other's way gives way to going on straighter.
            turn_mine, turn_theirs = self._turn(node, mine), self._turn(node, theirs)
            if turn_mine is not None and turn_theirs is not None and abs(turn_mine - turn_theirs) > SIGNAL_TURN_MARGIN:
                return turn_mine > turn_theirs
        else:
            rank_mine, rank_theirs = legs.get(mine[0], 1), legs.get(theirs[0], 1)
            if rank_theirs != rank_mine:
                return rank_theirs > rank_mine
        if mine[0] is None or theirs[0] is None:
            return False
        hx, hz = node[0] - mine[0][0], node[1] - mine[0][1]
        length = math.hypot(hx, hz) or 1.0
        right = (-hz / length, hx / length)
        ux, uz = theirs[0][0] - node[0], theirs[0][1] - node[1]
        ulength = math.hypot(ux, uz) or 1.0
        return (ux * right[0] + uz * right[1]) / ulength > RIGHT_SIDE_DOT

    # Room for the car past node on its way out: no slow car there in the same direction, so going in
    # would not leave it stuck across the junction.
    def _exit_clear(self, node, car, way_out):
        if way_out is None:
            return True
        dx, dz = way_out[0] - node[0], way_out[1] - node[1]
        edge = math.hypot(dx, dz) or 1.0
        ux, uz = dx / edge, dz / edge
        room = min(edge, car.length + EXIT_ROOM)
        for other in self.cars:
            if other is car or other.hidden or other.speed > EXIT_SLOW:
                continue
            ox, oz = other.x - node[0], other.z - node[1]
            along, side = ox * ux + oz * uz, -ox * uz + oz * ux
            if 0.0 < along < room + other.length / 2 and 0.0 < side < 2 * car.lane_for(node, way_out) + 0.5 \
                    and math.cos(other.yaw - math.atan2(uz, ux)) > 0.5:
                return False
        return True

    def _give_way(self, node, legs, entries, occupants, signalled=False):
        moves = {id(car): self._movement(car, node, car.came_from if car.node == node else prev)
                 for car, prev, _dist in entries}
        for car in occupants:
            moves[id(car)] = self._movement(car, node, car.came_from if car.node == node
                                            else car.ahead_legs.get(node))
        # Only the front car of each leg asks; the ones behind queue up behind it.
        front = {}
        for car, prev, dist in sorted(entries, key=lambda e: e[2]):
            front.setdefault(prev, (car, prev, dist))
        waiting = [entry for entry in entries if front.get(entry[1]) is not entry]
        contenders = list(front.values())
        granted = list(occupants)

        def waited(car):
            return self.time - car.arrived.get(node, self.time)

        def free(car):
            if not self._exit_clear(node, car, moves[id(car)][1]):
                return False
            came_in = moves[id(car)][0]
            # Through already and driving off down the road this one comes in on: the other lane.
            return not any(self._conflict(moves[id(car)], moves[id(o)]) for o in granted
                           if not (o.node == node and o.nxt == came_in))

        def blocked_by_priority(car):
            for other, _prev, other_dist in contenders:
                if other is car or other_dist > JUNCTION_YIELD_RANGE or other in granted:
                    continue
                if not self._conflict(moves[id(car)], moves[id(other)]):
                    continue
                if self._yields(node, legs, moves[id(car)], moves[id(other)], waited(car), waited(other), signalled):
                    return True
            return False

        def stop(car, dist):
            car.held.add(node)
            limit = max(0.0, dist - STOP_BACK)
            car.yield_limit = limit if car.yield_limit is None else min(car.yield_limit, limit)

        undecided = []
        for car, prev, dist in sorted(contenders, key=lambda e: e[2]):
            # Too fast to stop short of the junction: it goes, and the others wait for it. Rolling off a
            # stop line is not that. Once held it stays able to stop: the limit clamps its advance.
            room = dist - JUNCTION_ENTRY
            committed = node not in car.held and room < min(COMMIT_DIST, car.speed ** 2 / (2.0 * JUNCTION_HARD_BRAKE))
            if committed or (free(car) and not blocked_by_priority(car)):
                car.granted.add(node)
                granted.append(car)
            else:
                undecided.append((car, dist))
        ready = [e for e in undecided if self._exit_clear(node, e[0], moves[id(e[0])][1])]
        if ready and not granted:
            # Everyone gives way to someone: the one waiting longest goes.
            car, dist = max(ready, key=lambda e: waited(e[0]))
            car.granted.add(node)
            granted.append(car)
            undecided.remove((car, dist))
        for car, dist in undecided:
            stop(car, dist)
        for car, _prev, dist in waiting:
            if node not in car.granted and not free(car):
                stop(car, dist)

    # Cars ahead of each crosswalk: [(car, distance to its stop line, committed)]. Committed: on the
    # stripes already, or moving too fast to stop at the line.
    def _cars_at_crosswalks(self):
        ahead = defaultdict(list)
        for car in self.cars:
            if car.hidden:
                continue
            for prev, node, dist in car._upcoming(CROSSWALK_LOOKAHEAD):
                edge_len = math.hypot(node[0] - prev[0], node[1] - prev[1])
                for crossing, s in self.crosswalks_on.get((prev, node), ()):
                    d = dist - (edge_len - s)
                    reach = crossing["half_len"] + car.length / 2
                    if not -reach < d < CROSSWALK_LOOKAHEAD:
                        continue
                    to_line = d - reach - CROSSWALK_STOP_GAP
                    on_it = d < reach
                    committed = on_it or (car.speed > 0.5 and to_line < car.speed ** 2 / (2.0 * SIGNAL_BRAKE))
                    ahead[id(crossing)].append((car, to_line, committed))
                if dist > CROSSWALK_LOOKAHEAD:
                    break
        return ahead

    # Cars stop for walkers on or about to step onto a crosswalk; walkers wait at the kerb for a car
    # that cannot stop in time.
    def _crosswalk_pass(self):
        peds = [a for a in self.agents if a.kind == "ped" and not a.hidden]
        for ped in peds:
            ped.yield_limit = None
        if not self.crosswalks:
            return
        ahead = self._cars_at_crosswalks()
        at = np.array([c["at"] for c in self.crosswalks])
        along_dir = np.array([c["dir"] for c in self.crosswalks])
        half_width = np.array([c["half_width"] for c in self.crosswalks])[:, None]
        half_len = np.array([c["half_len"] for c in self.crosswalks])[:, None]
        walkers = np.array([(p.x, p.z, p._dir[0], p._dir[1]) for p in peds]).reshape(-1, 4)
        # Rows are crosswalks, columns walkers, in each crosswalk's frame: along the road and across it.
        dx, dz = walkers[None, :, 0] - at[:, 0:1], walkers[None, :, 1] - at[:, 1:2]
        ux, uz = along_dir[:, 0:1], along_dir[:, 1:2]
        along, across = dx * ux + dz * uz, dx * -uz + dz * ux
        heading_across = walkers[None, :, 2] * -uz + walkers[None, :, 3] * ux
        on_it = (np.abs(across) < half_width) & (np.abs(along) < half_len + 0.5)
        toward_road = -heading_across * np.where(across > 0.0, 1.0, -1.0) > 0.5
        at_kerb = ((np.abs(along) < half_len + 1.5) & (np.abs(across) >= half_width)
                   & (np.abs(across) < half_width + KERB_REACH) & toward_road)
        kerb = np.maximum(0.0, np.abs(across) - half_width - KERB_STOP_GAP)
        for k in np.nonzero((on_it | at_kerb).any(axis=1))[0]:
            cars = ahead.get(id(self.crosswalks[k]), ())
            if any(committed for _, _, committed in cars):
                for j in np.nonzero(at_kerb[k])[0]:
                    ped, limit = peds[j], float(kerb[k, j])
                    ped.yield_limit = limit if ped.yield_limit is None else min(ped.yield_limit, limit)
            for car, to_line, committed in cars:
                if not committed:
                    car.yield_limit = to_line if car.yield_limit is None else min(car.yield_limit, to_line)

    def _step(self, dt, player_xz, player_circles=None):
        self.time += dt
        self._yield_pass()
        self._crosswalk_pass()
        for signal in self.signals:
            signal.update(dt)
        self._update_arrivals(dt, player_xz)
        self._update_edge_queue(dt, player_xz)
        if not (self.closed or self.closing):
            crowd = Crowd([a for a in self.agents if not a.hidden])
            for i, agent in enumerate(crowd):
                agent.update(dt, crowd, player_circles, self.blockers, self.trees, crowd.cars, self.signal_at,
                             player_xz)
                if agent.at_map_edge:
                    self._reach_map_edge(agent, player_xz)
                crowd.moved(i)
            return
        if self._closed_blockers is None:
            self._closed_blockers = Blockers(list(self.blockers) + [self.campus_edges])
        crowd = Crowd([a for a in self.agents if not a.hidden])
        for i, agent in enumerate(crowd):
            if agent.exit_dist is not None:
                agent.update(dt, crowd, player_circles, self.blockers, self.trees, crowd.cars, self.signal_at,
                             player_xz)
                if agent.at_map_edge:
                    self._reach_map_edge(agent, player_xz)
                crowd.moved(i)
                if not self._inside(agent):
                    agent.exit_dist = None
                    self._keep_outside(agent)
                continue
            # On its way out, or on a road that clips a campus corner: let it go on rather than bounce off the line.
            sub, _components, _gates, outside = self._outside(agent.graph)
            clips = agent.nxt in outside and agent.nxt not in sub.get(agent.node, {})
            before = dict(agent.__dict__)
            agent.update(dt, crowd, player_circles, self.blockers if clips else self._closed_blockers, self.trees,
                         crowd.cars, self.signal_at, player_xz)
            # One already walking out may cut back over the line at a corner; only stop those heading in.
            if self._inside(agent) and agent.nxt not in outside:
                agent.__dict__.update(before)
                agent.turn_around()
                agent.gate_turns += 1
                agent.hidden = agent.gate_turns >= 2
            if agent.at_map_edge:
                self._reach_map_edge(agent, player_xz)
            crowd.moved(i)

    def circles(self):
        rows = [(x, z, r, agent.top) for agent in self.agents if not agent.hidden
                for (x, z, r) in agent.circles()]
        return np.array(rows, np.float32).reshape(-1, 4)


def _spawn(kind, graph, n, rng, min_gap, avoid, speed, lane_fn, radius, length, top, variants, spawn_clear=10.0):
    edges = [(a, b) for a, neighbours in graph.items() for b in neighbours if a < b and graph[a][b] >= 8.0]
    agents, tries = [], 0
    while len(agents) < n and edges and tries < n * 40:
        tries += 1
        a, b = edges[int(rng.integers(len(edges)))]
        if rng.random() < 0.5:
            a, b = b, a
        agent = Agent(kind, graph, rng, a, b, speed, lane_fn(a, b), radius, length, top, int(rng.integers(variants)))
        agent.s = rng.uniform(1.0, agent._edge_len - 1.0)
        agent.x, agent.z = agent._target()
        agent.yaw = agent._heading
        agent.snap()
        if any(math.hypot(agent.x - ax, agent.z - az) < spawn_clear for ax, az in avoid):
            continue
        if any(math.hypot(agent.x - other.x, agent.z - other.z) < min_gap for other in agents):
            continue
        agents.append(agent)
    components = graph_components(graph)
    for agent in agents:
        agent.components = components
    return agents


def tree_keepouts(plants):
    rows = [(p[0], p[1], TREE_CLEARANCE) for p in (plants or [])]
    return np.array(rows, np.float32).reshape(-1, 3)


def edge_widths(roads, kinds, widths=None):
    width_of = {**ROAD_WIDTH, **{k: float(v) for k, v in (widths or {}).items()}}
    out = {}
    for road in roads:
        kind = road.get("kind")
        if kind not in kinds:
            continue
        for p, q in zip(road["points"], road["points"][1:]):
            k1, k2 = _key(p), _key(q)
            out[(k1, k2)] = out[(k2, k1)] = max(out.get((k1, k2), 0.0), width_of.get(kind, DEFAULT_PATH_WIDTH))
    return out


# (a, b) car edge -> [(crosswalk, distance along a -> b to its centre)] for the edges it lies on.
def crosswalks_on_edges(crosswalks, graph):
    out = defaultdict(list)
    for crossing in crosswalks:
        px, pz = crossing["at"]
        for a, neighbours in graph.items():
            for b in neighbours:
                dx, dz = b[0] - a[0], b[1] - a[1]
                length = math.hypot(dx, dz)
                if length < 1e-9:
                    continue
                s = ((px - a[0]) * dx + (pz - a[1]) * dz) / length
                side = abs((px - a[0]) * dz - (pz - a[1]) * dx) / length
                if -1e-6 <= s <= length + 1e-6 and side < CROSSWALK_EDGE_SNAP:
                    out[(a, b)].append((crossing, s))
    return dict(out)


def _link(graph, a, b):
    if a != b:
        graph[a][b] = graph[b][a] = math.hypot(b[0] - a[0], b[1] - a[1])


# Walkers who crossed where a crosswalk used to be, in a junction, go round by where it is now:
# to the kerb, along it to the crosswalk, over, and back to their path.
def route_through_crosswalks(graph, crosswalks):
    for crossing in crosswalks:
        if "from" not in crossing:
            continue
        old = np.asarray(crossing["from"], float)
        ux, uz = crossing["dir"]
        normal = np.array([-uz, ux])
        out = crossing["half_width"] + KERB_PATH_OUT
        centre = np.asarray(crossing["at"], float)
        new_kerb = {side: _key(centre + normal * side * out) for side in (1, -1)}
        crossed = False
        for a in list(graph):
            for b in list(graph.get(a, {})):
                if not a < b:
                    continue
                pa, pb = np.asarray(a, float), np.asarray(b, float)
                side_a, side_b = float((pa - old) @ normal), float((pb - old) @ normal)
                if side_a * side_b > 0.0 or max(abs(side_a), abs(side_b)) < 1e-6:
                    continue
                hit = pa + (pb - pa) * (side_a / (side_a - side_b))
                if np.hypot(*(hit - old)) > 0.5:
                    continue
                del graph[a][b], graph[b][a]
                for end, side in ((a, side_a), (b, side_b)):
                    if abs(side) < 1e-6:
                        continue
                    # Where this edge reaches the kerb path, or its far end if that is nearer the road.
                    kerb = end if abs(side) <= out else \
                        _key(hit + (np.asarray(end, float) - hit) * (out / abs(side)))
                    _link(graph, kerb, end)
                    _link(graph, kerb, new_kerb[1 if side > 0.0 else -1])
                crossed = True
        if crossed:
            _link(graph, new_kerb[1], new_kerb[-1])
        old_key = _key(old)
        if old_key in graph and not graph[old_key]:
            del graph[old_key]
        elif crossed and old_key in graph:
            # Walkers along the street still reach the side paths, by way of the crosswalk.
            for kerb in new_kerb.values():
                _link(graph, old_key, kerb)
    return graph


def build_traffic(roads, blockers, cfg=None, avoid=(), seed=2024, bounds=None, trees=None, road_widths=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    rng = np.random.default_rng(cfg.get("seed", seed))
    car_graph = usable_graph(roads, CAR_KINDS, blockers, bounds)

    kind_of = {}
    for road in roads:
        if road.get("kind") in CAR_KINDS:
            for p, q in zip(road["points"], road["points"][1:]):
                k1, k2 = _key(p), _key(q)
                kind_of[(k1, k2)] = kind_of[(k2, k1)] = road["kind"]

    width_of = {**ROAD_WIDTH, **{k: float(v) for k, v in (road_widths or {}).items()}}

    lane_blockers = blockers if isinstance(blockers, Blockers) else Blockers(blockers)
    lanes = {}

    # Widest lane on a -> b, down to LANE_MIN, that clears every building alongside.
    def car_lane(a, b):
        if (a, b) not in lanes:
            lane = min(LANE_MAX, 0.25 * width_of.get(kind_of.get((a, b), "service"), ROAD_WIDTH["service"]))
            while lane > LANE_MIN and not _lane_clear(a, b, lane, lane_blockers):
                lane = max(LANE_MIN, lane - LANE_SQUEEZE_STEP)
            lanes[(a, b)] = lane
        return lanes[(a, b)]

    crosswalks = find_crossings(roads, width_of, CAR_KINDS, PED_KINDS)
    ped_graph = route_through_crosswalks(usable_graph(roads, PED_KINDS, blockers, bounds), crosswalks)
    cars = _spawn("car", car_graph, int(cfg["cars"]), rng, 14.0, avoid, cfg["car_speed"], car_lane,
                  1.0, 4.2, 1.5, 8)
    car_edges = map_edge_nodes(roads, CAR_KINDS, car_graph, bounds)
    for car in cars:
        car.lane_for = car_lane
        car.edge_nodes = car_edges
    peds = _spawn("ped", ped_graph, int(cfg["pedestrians"]), rng, 2.5, avoid, cfg["ped_speed"],
                  lambda a, b: 0.5, 0.3, 0.0, 1.8, 6)
    widths = edge_widths(roads, PED_KINDS, road_widths)
    ped_edges = map_edge_nodes(roads, PED_KINDS, ped_graph, bounds)
    for ped in peds:
        ped.edge_nodes = ped_edges
        ped.widths = widths
        ped.half_width = 0.5 * widths.get((ped.node, ped.nxt), DEFAULT_PATH_WIDTH)
    signals = place_signals(car_graph, kind_of, int(cfg["signals_max"]), rng) if cfg["signals"] else []
    system = TrafficSystem(cars + peds, blockers, trees, signals=signals)
    system.crosswalks = crosswalks
    system.crosswalks_on = crosswalks_on_edges(system.crosswalks, car_graph)
    system.kind_of = kind_of
    system._junctions = None
    return system


def roof_columns(polygon, spacing):
    poly = np.asarray(polygon, float)
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    nx = max(2, int(np.ceil((hi[0] - lo[0] - 1.6) / spacing)) + 1)
    nz = max(2, int(np.ceil((hi[1] - lo[1] - 1.6) / spacing)) + 1)
    return [(cx, cz) for cx in np.linspace(lo[0] + 0.8, hi[0] - 0.8, nx)
            for cz in np.linspace(lo[1] + 0.8, hi[1] - 0.8, nz)]


# Parking spot spacing (metres): side to side within a row, and centre to centre between rows.
# The row pitch leaves a ~6.3 m aisle between 4.2 m cars parked nose to nose, room to drive out.
PARKING_STALL_WIDTH = 3.2
PARKING_ROW_PITCH = 10.5
# No spot within this side-to-side distance of a roof column if the column is less than
# PARKING_COLUMN_CLEAR_Z ahead or behind: 2.1 m half car + 0.14 m column + ~4.2 m to pull out.
PARKING_COLUMN_CLEAR_X = 1.5
PARKING_COLUMN_CLEAR_Z = 6.5


# Open lots from the map data have no fences, so their spots keep clear of what runs past or through them.
PARKING_ROAD_CLEAR = 4.0
PARKING_TREE_CLEAR = 2.5


def _edges_near(blockers, lo, hi, margin):
    out = []
    for edges in blockers:
        if len(edges) == 0:
            continue
        xs, zs = edges[:, [0, 2]], edges[:, [1, 3]]
        if xs.max() >= lo[0] - margin and xs.min() <= hi[0] + margin and zs.max() >= lo[1] - margin \
                and zs.min() <= hi[1] + margin:
            out.append(edges)
    return out


# Spots in an open (map) lot: road_edges are (x0, z0, x1, z1) centre lines of every road and path,
# blockers building outlines as edge arrays, keepouts (x, z, r) trees.
def open_lot_spots(ring, rng, limit, road_edges=None, blockers=(), keepouts=None):
    from scene.parked_cars import car_circles
    ring = np.asarray(ring, float)
    lo, hi = ring.min(axis=0), ring.max(axis=0)
    near = _edges_near(blockers, lo, hi, 5.0)
    roads = road_edges if road_edges is not None and len(road_edges) else None
    trees = np.asarray(keepouts if keepouts is not None else [], float).reshape(-1, 3)
    spots = []
    for x, z in parked_car_spots(ring, None, rng, 10 ** 6):
        if roads is not None and dist_to_edges(x, z, roads) < PARKING_ROAD_CLEAR:
            continue
        if len(trees) and np.any(np.hypot(trees[:, 0] - x, trees[:, 1] - z) < trees[:, 2] + PARKING_TREE_CLEAR):
            continue
        if any(circle_hits_rings(cx, cz, r, edges) for cx, cz, r in car_circles(x, z, -math.pi / 2)
               for edges in near):
            continue
        spots.append((x, z))
        if len(spots) >= limit:
            break
    return spots


def parked_car_spots(polygon, gates, rng, limit, columns=()):
    poly = np.asarray(polygon, float)
    edges = rings_to_edges([poly])
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    gate_points = [np.array(g["at"], float) for g in (gates or [])]
    spots = []
    for x in np.arange(lo[0] + 3.0, hi[0] - 2.0, PARKING_STALL_WIDTH):
        for z in np.arange(lo[1] + 4.0, hi[1] - 3.0, PARKING_ROW_PITCH):
            if not point_in_edges(x, z, edges) or dist_to_edges(x, z, edges) < 3.2:
                continue
            if any(np.hypot(x - g[0], z - g[1]) < 6.0 for g in gate_points):
                continue
            if any(abs(cx - x) < PARKING_COLUMN_CLEAR_X and abs(cz - z) < PARKING_COLUMN_CLEAR_Z
                   for cx, cz in columns):
                continue
            if rng.random() < 0.35:
                continue
            spots.append((float(x), float(z)))
    rng.shuffle(spots)
    return spots[:limit]


def populate_traffic(scene, data, landscape, obstacle_edges, spawn_xz=None):
    from graphics.mesh import Mesh
    from graphics.texture import Texture
    from scene.scene import DynamicObject
    from scene.avatar import OUTFITS, palette_image as body_palette_image
    from scene.parked_cars import ParkedCars
    from scene.pedestrian_figure import PedestrianFigure
    from scene.traffic_entity import TrafficEntity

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

    def car_object(variant):
        return DynamicObject(car_mesh(variant), palette, specular=0.35, shininess=48.0)

    parked = scene.parked_cars = scene.add_entity(ParkedCars(car_object))
    budget = int(cfg["parked_cars"])
    for parking in landscape.get("parking", []):
        if budget <= 0:
            continue
        if parking.get("roof"):
            columns = roof_columns(parking["polygon"], float(parking["roof"].get("column_spacing", 8.0)))
        else:
            columns = ()
        for (x, z) in parked_car_spots(parking["polygon"], parking.get("gates"), rng, budget, columns):
            # Nose along -z, as the lots were laid out.
            parked.add(x, z, -math.pi / 2, int(rng.integers(8)))
            budget -= 1

    # Then the open lots from the map, skipping any already laid out above.
    trees = tree_keepouts(getattr(scene, "plants", None))
    road_edges = np.array([(*p, *q) for road in data.get("roads", [])
                           for p, q in zip(road["points"], road["points"][1:])], float).reshape(-1, 4)
    laid_out = [rings_to_edges([p["polygon"]]) for p in landscape.get("parking", [])]
    for lot in data.get("parking", []):
        if budget <= 0:
            break
        ring = np.asarray(lot["ring"], float)
        centre = ring.mean(axis=0)
        if any(point_in_edges(centre[0], centre[1], edges) for edges in laid_out):
            continue
        for (x, z) in open_lot_spots(ring, rng, budget, road_edges, obstacle_edges, trees):
            parked.add(x, z, -math.pi / 2, int(rng.integers(8)))
            budget -= 1

    pts = np.array([q for b in data["buildings"] for q in b["outer"]], float)
    margin = float(cfg.get("area_margin", 120.0))
    if len(pts):
        bounds = (pts[:, 0].min() - margin, pts[:, 1].min() - margin,
                  pts[:, 0].max() + margin, pts[:, 1].max() + margin)
    else:
        bounds = None
    traffic = build_traffic(data.get("roads", []), obstacle_edges, cfg,
                            avoid=[spawn_xz] if spawn_xz else (), seed=cfg["seed"], bounds=bounds,
                            trees=tree_keepouts(getattr(scene, "plants", None)),
                            road_widths=landscape.get("road_widths"))
    boundary = (landscape.get("campus_boundary") or {}).get("polygon")
    if boundary:
        traffic.campus_edges = rings_to_edges([boundary])
    body_palette, body_meshes = Texture(body_palette_image()), {}
    objects = []
    for agent in traffic.agents:
        if agent.kind == "car":
            objects.append(DynamicObject(car_mesh(agent.variant), palette, specular=0.3))
        else:
            # Outfit 0 is the player's; pedestrians wear the others.
            outfit = 1 + agent.variant % (len(OUTFITS) - 1)
            objects.append(PedestrianFigure(outfit, body_palette, body_meshes))
    scene.add_entity(TrafficEntity(traffic, objects))
    _add_signals(scene, traffic, obstacle_edges, landscape.get("road_widths"), palette)
    return traffic


def _add_signals(scene, traffic, obstacle_edges, road_widths, palette):
    from graphics.mesh import Mesh
    from graphics.texture import Texture
    from scene.scene import SceneObject, DynamicObject
    from scene.traffic_signals import POLE_COLOR, STATES, SignalEntity, head_arrays, pole_arrays, signal_poles

    widths = {**ROAD_WIDTH, **{k: float(v) for k, v in (road_widths or {}).items()}}
    poles = signal_poles(traffic.signals, traffic.kind_of, obstacle_edges, widths)
    if not poles:
        return
    parts, boxes = pole_arrays(poles)
    obj = SceneObject(Mesh(*merge_meshes(parts)), Texture.solid(POLE_COLOR), specular=0.35,
                      shininess=48.0, collidable=False)
    obj.collider_boxes = boxes
    scene.add(obj)
    meshes = {state: Mesh(*head_arrays(state)) for state in STATES}
    heads = [DynamicObject(meshes["red"], palette, specular=0.4, shininess=48.0) for _ in poles]
    scene.add_entity(SignalEntity(poles, meshes, heads))
