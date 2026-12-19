import math

import numpy as np

from graphics.fence import oriented_box
from scene.geometry2d import circle_hits_rings
from scene.scene import NO_CIRCLES

MAJOR_KINDS = frozenset({"tertiary", "tertiary_link", "residential", "unclassified"})
SIGNAL_MIN_MAJOR_LEGS = 3
SIGNAL_MERGE_DIST = 20.0
SIGNAL_MAX = 16

GREEN_SECONDS = 12.0
YELLOW_SECONDS = 3.0
ALL_RED_SECONDS = 2.0
PHASE_SECONDS = GREEN_SECONDS + YELLOW_SECONDS + ALL_RED_SECONDS
CYCLE_SECONDS = 2 * PHASE_SECONDS
# Legs whose bearings (folded mod pi) are this close to the first leg's share its phase.
SAME_AXIS_ANGLE = math.radians(45.0)

STOP_BACK = 6.0
COMMIT_DIST = 8.0
SIGNAL_LOOKAHEAD = 45.0
SIGNAL_BRAKE = 3.0

POLE_ROAD_GAP = 0.8
POLE_HEIGHT = 3.05
POLE_WIDTH = 0.14
POLE_WALL_CLEARANCE = 1.0
POLE_COLOR = (55, 58, 62)
DEFAULT_ROAD_WIDTH = 5.5

STATES = ("red", "yellow", "green")


class Signal:

    def __init__(self, node, legs, offset=0.0):
        self.node = node
        self.legs = list(legs)
        self.offset = offset
        self.t = 0.0
        self.phase_of = {}
        ref = None
        for leg in self.legs:
            bearing = math.atan2(leg[1] - node[1], leg[0] - node[0]) % math.pi
            if ref is None:
                ref = bearing
            diff = abs(bearing - ref)
            diff = min(diff, math.pi - diff)
            self.phase_of[leg] = 0 if diff < SAME_AXIS_ANGLE else 1

    def update(self, dt):
        self.t += dt

    def state(self, leg):
        t = (self.t + self.offset) % CYCLE_SECONDS
        active, into = divmod(t, PHASE_SECONDS)
        if self.phase_of.get(leg, 0) != int(active):
            return "red"
        if into < GREEN_SECONDS:
            return "green"
        if into < GREEN_SECONDS + YELLOW_SECONDS:
            return "yellow"
        return "red"


def place_signals(car_graph, kind_of, max_count=SIGNAL_MAX, rng=None):
    candidates = []
    for node, neighbours in car_graph.items():
        if len(neighbours) < 3:
            continue
        major = sum(kind_of.get((node, n)) in MAJOR_KINDS for n in neighbours)
        if major >= SIGNAL_MIN_MAJOR_LEGS:
            candidates.append((-len(neighbours), -major, node))
    candidates.sort()
    signals = []
    for _deg, _major, node in candidates:
        if len(signals) >= max_count:
            break
        if any(math.hypot(node[0] - s.node[0], node[1] - s.node[1]) < SIGNAL_MERGE_DIST for s in signals):
            continue
        offset = float(rng.uniform(0.0, CYCLE_SECONDS)) if rng is not None else 0.0
        signals.append(Signal(node, sorted(car_graph[node]), offset))
    return signals


# One pole per approach leg: (x, z, facing yaw, signal, leg), on the right of the lane, at the stop line.
def signal_poles(signals, kind_of, obstacle_edges, road_widths=None):
    widths = road_widths or {}
    poles = []
    for signal in signals:
        nx, nz = signal.node
        for leg in signal.legs:
            length = math.hypot(nx - leg[0], nz - leg[1])
            if length < 1e-6:
                continue
            dx, dz = (nx - leg[0]) / length, (nz - leg[1]) / length
            back = min(STOP_BACK, length)
            side = widths.get(kind_of.get((leg, signal.node)), DEFAULT_ROAD_WIDTH) / 2 + POLE_ROAD_GAP
            x, z = nx - dx * back - dz * side, nz - dz * back + dx * side
            if any(circle_hits_rings(x, z, POLE_WALL_CLEARANCE, e) for e in obstacle_edges):
                continue
            poles.append((x, z, math.atan2(-dz, -dx), signal, leg))
    return poles


def pole_arrays(poles):
    parts = [oriented_box(x, z, 0.0, POLE_HEIGHT, POLE_WIDTH, POLE_WIDTH, yaw) for x, z, yaw, _s, _l in poles]
    boxes = [[x - 0.15, 0.0, z - 0.15, x + 0.15, POLE_HEIGHT + 1.1, z + 0.15] for x, z, *_ in poles]
    return parts, np.array(boxes, np.float32).reshape(-1, 6)


# Head in its own frame, lamps on +x (towards approaching cars); lit is one of STATES.
def head_arrays(lit):
    from graphics.roads import merge_meshes
    from scene.traffic import COLOR_SIGNAL_HOUSING, COLOR_SIGNAL_OFF, SIGNAL_LIT_COLORS, _part
    parts = [_part(0.0, POLE_HEIGHT + 0.55, 0.0, 0.35, 1.1, 0.4, COLOR_SIGNAL_HOUSING)]
    for state, y in zip(STATES, (0.9, 0.55, 0.2)):
        colour = SIGNAL_LIT_COLORS[state] if state == lit else COLOR_SIGNAL_OFF
        parts.append(_part(0.19, POLE_HEIGHT + y, 0.0, 0.04, 0.26, 0.26, colour))
    return merge_meshes(parts)


# Signal heads as one scene Entity; the simulation advances the signals, this only shows their state.
class SignalEntity:

    culled = True
    moving = True

    def __init__(self, poles, meshes, objects):
        self.heads = [(signal, leg, obj) for (_x, _z, _yaw, signal, leg), obj in zip(poles, objects)]
        self.meshes = meshes
        for (x, z, yaw, _s, _l), obj in zip(poles, objects):
            obj.set_pose(x, 0.0, z, -math.degrees(yaw))
        self._sync()

    def _sync(self):
        for signal, leg, obj in self.heads:
            obj.mesh = self.meshes[signal.state(leg)]

    def update(self, dt, tick):
        self._sync()

    def drawables(self):
        return [obj for _s, _l, obj in self.heads]

    def map_marker(self):
        return None

    def circles(self):
        return NO_CIRCLES
