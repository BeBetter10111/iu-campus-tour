import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from scene.light import DirectionalLight, MIN_LIGHT_ELEVATION
from scene.road_cleanup import find_crossings
from scene.path import CatmullRomPath
from scene.tour import TourController
from scene import traffic as T


def _at(phase):
    light = DirectionalLight()
    light.phase = phase
    light.advance(0.0)
    return light


def test_light_never_comes_from_below_the_horizon():
    for phase in np.linspace(0.0, 1.0, 49):
        light = _at(phase)
        assert light.direction[1] >= np.sin(np.radians(MIN_LIGHT_ELEVATION)) - 1e-5


def test_night_is_dim_but_readable():
    noon, midnight = _at(0.5), _at(0.0)
    assert midnight.sun_direction[1] < 0 < noon.sun_direction[1]
    day = float(noon.color.sum() + noon.ambient.sum())
    night = float(midnight.color.sum() + midnight.ambient.sum())
    assert 0.25 * day < night < 0.6 * day
    assert midnight.ambient[2] > midnight.ambient[0]


def test_pause_freezes_clock():
    light = DirectionalLight()
    light.paused = True
    phase = light.phase
    light.advance(30.0)
    assert light.phase == phase


WIDTHS = {"tertiary": 8.0, "footway": 2.8}
STREET = {"kind": "tertiary", "points": [[-50, 0], [50, 0]]}


def test_crossing_where_footway_crosses_street():
    walk = {"kind": "footway", "points": [[0, -20], [0, 20]]}
    crossings = find_crossings([STREET, walk], WIDTHS, {"tertiary"}, {"footway"})
    assert len(crossings) == 1
    quad = crossings[0]["quad"]
    xs = [c[0] for c in quad]
    zs = [c[1] for c in quad]
    assert max(zs) - min(zs) < 8.0 and max(xs) - min(xs) == 3.0
    assert crossings[0]["at"] == (0.0, 0.0) and crossings[0]["half_width"] == 4.0


def test_no_crossing_for_footway_ending_at_street():
    walk = {"kind": "footway", "points": [[0, -20], [0, 0]]}
    assert find_crossings([STREET, walk], WIDTHS, {"tertiary"}, {"footway"}) == []


def test_crossing_where_two_footways_meet_at_a_street_node():
    south = {"kind": "footway", "points": [[10, -20], [10, 0]]}
    north = {"kind": "footway", "points": [[10, 0], [10, 20]]}
    street = {"kind": "tertiary", "points": [[-50, 0], [10, 0], [50, 0]]}
    crossings = find_crossings([street, south, north], WIDTHS, {"tertiary"}, {"footway"})
    assert [c["at"] for c in crossings] == [(10.0, 0.0)]


def test_no_crossing_where_walkers_on_a_service_road_meet_another():
    lane = {"kind": "service", "points": [[0, -20], [0, 20]]}
    other = {"kind": "service", "points": [[-20, 0], [20, 0]]}
    widths = {"service": 5.5}
    assert find_crossings([lane, other], widths, {"service"}, {"service", "footway"}) == []


def _tour(clear=None):
    path = CatmullRomPath([(0, 1.7, 0), (100, 1.7, 0), (200, 1.7, 0), (300, 1.7, 0)], closed=False)
    tour = TourController(path, clear_fn=clear)
    cam = SimpleNamespace(position=np.zeros(3, np.float32), front=np.array([1.0, 0, 0], np.float32))
    cam.set_front = lambda d: setattr(cam, "front", np.asarray(d, np.float32) / np.linalg.norm(d))
    tour.start(cam)
    return tour, cam


def test_tour_waits_when_it_cannot_step_aside():
    tour, cam = _tour(clear=lambda x, z: False)
    tour.s = 10.0
    here = tour.path.point_at_distance(tour.s)
    person = np.array([[here[0] + 1.5, here[2], 0.3, 1.8]], np.float32)
    for _ in range(30):
        tour.update(cam, 1 / 30, obstacles=person)
    assert tour.waiting and tour.velocity < 0.5


def test_tour_steps_around_instead_of_walking_through():
    tour, cam = _tour()
    tour.s = 10.0
    here = tour.path.point_at_distance(tour.s)
    car = np.array([[here[0] + 6.0, here[2], 1.0, 1.5]], np.float32)
    widest = 0.0
    for _ in range(120):
        tour.update(cam, 1 / 30, obstacles=car)
        gap = np.hypot(cam.position[0] - car[0, 0], cam.position[2] - car[0, 1]) - car[0, 2]
        assert gap > config.PLAYER_RADIUS
        widest = max(widest, abs(tour.offset))
    assert widest > 1.0
    assert cam.position[0] > car[0, 0]


def test_tour_returns_to_path_when_free():
    tour, cam = _tour()
    tour.offset = tour._offset_target = 1.5
    for _ in range(90):
        tour.update(cam, 1 / 30, obstacles=None)
    assert tour.offset == 0.0


def test_blocked_precheck_matches_full_check():
    rng = np.random.default_rng(1)
    graph = {(0.0, 0.0): {(50.0, 0.0): 50.0}, (50.0, 0.0): {(0.0, 0.0): 50.0}}
    agents = []
    for k in range(40):
        kind = "car" if k % 3 == 0 else "ped"
        a = T.Agent(kind, graph, rng, (0.0, 0.0), (50.0, 0.0), 5.0, 0.0,
                    1.0 if kind == "car" else 0.3, 4.2 if kind == "car" else 0.0, 1.5, 0)
        a.x, a.z, a.yaw = rng.uniform(0, 30), rng.uniform(-4, 4), rng.uniform(-np.pi, np.pi)
        a.speed = rng.uniform(0, 6)
        agents.append(a)

    def full(self):
        gap = 5.0 + self.speed * 0.8 if self.kind == "car" else 1.8
        half_w = 1.25 if self.kind == "car" else 0.55
        yaw = self._heading if self.kind == "car" else self.yaw
        c, s = np.cos(yaw), np.sin(yaw)
        for o in agents:
            if o is self:
                continue
            if self._keeps_lane() and o.kind == "car" and o._keeps_lane() \
                    and np.cos(o._heading - self._heading) < -0.5:
                continue
            for px, pz, r in o.circles():
                dx, dz = px - self.x, pz - self.z
                fwd, lat = dx * c + dz * s, -dx * s + dz * c
                if 0.0 < fwd < gap + r + self.length / 2 and abs(lat) < half_w + r:
                    return True
        return False

    for a in agents:
        assert (a._blocked(agents, None) == "other") == full(a)


def test_blockers_bbox_filter_keeps_point_tests_exact():
    sq = np.array([[0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0]], float)
    b = T.Blockers([sq])
    assert len(T._near(b, 5, 5)) == 1 and len(T._near(b, 30, 5)) == 0
    assert len(T._near(b, 10.4, 5, margin=0.5)) == 1


def test_crosswalk_at_a_four_way_junction_is_set_back_from_it():
    street = {"kind": "tertiary", "points": [[-50, 0], [0, 0], [50, 0]]}
    lane = {"kind": "service", "points": [[0, -50], [0, 0], [0, 50]]}
    widths = {"tertiary": 8.0, "service": 5.5}
    crossings = find_crossings([street, lane], widths, {"tertiary", "service"}, {"service"})
    assert len(crossings) == 1
    crossing = crossings[0]
    # Clear of the service road's edge by the setback, stripes and all.
    x, z = crossing["at"]
    assert abs(z) < 1e-6 and abs(abs(x) - (2.75 + 1.0 + 1.5)) < 1e-6
    assert crossing["from"] == (0.0, 0.0) and crossing["dir"] in ((1.0, 0.0), (-1.0, 0.0))
