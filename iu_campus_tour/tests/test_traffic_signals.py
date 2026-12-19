import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from scene import traffic as T
from scene import traffic_signals as S
from scene.geometry2d import rings_to_edges
from scene.tour_route import shortest_path

CROSS = [{"kind": "tertiary", "points": [[-100, 0], [0, 0], [100, 0]]},
         {"kind": "tertiary", "points": [[0, -100], [0, 0], [0, 100]]}]
CENTRE = (0.0, 0.0)


def _cross_with_one_car():
    ts = T.build_traffic(CROSS, [], {"cars": 1, "pedestrians": 0, "signals_max": 1}, seed=1)
    car = ts.agents[0]
    car._set_edge((-100.0, 0.0), CENTRE)
    car.s, car.speed = 50.0, car.base_speed
    car.x, car.z = car._target()
    car.yaw = car._heading
    car.route.clear()
    return ts, car


def _force(signal, leg, state):
    for step in range(int(S.CYCLE_SECONDS * 10)):
        signal.t = step * 0.1
        if signal.state(leg) == state:
            return
    raise AssertionError(state)


def test_opposite_legs_share_phase_and_crossing_legs_never_both_go():
    sig = S.Signal(CENTRE, [(-50.0, 0.0), (50.0, 0.0), (0.0, -50.0), (0.0, 50.0)])
    assert sig.phase_of[(-50.0, 0.0)] == sig.phase_of[(50.0, 0.0)]
    assert sig.phase_of[(0.0, -50.0)] == sig.phase_of[(0.0, 50.0)] != sig.phase_of[(50.0, 0.0)]
    seen = set()
    for step in range(int(S.CYCLE_SECONDS * 10)):
        sig.t = step * 0.1
        ew, ns = sig.state((50.0, 0.0)), sig.state((0.0, 50.0))
        assert sig.state((-50.0, 0.0)) == ew and sig.state((0.0, -50.0)) == ns
        assert ew == "red" or ns == "red"
        seen.update((ew, ns))
    assert seen == {"red", "yellow", "green"}


def test_real_campus_signal_placement():
    with open(config.ASSET_DIR / "data" / "campus_osm.json", encoding="utf-8") as f:
        d = json.load(f)
    blockers = [rings_to_edges([b["outer"]]) for b in d["buildings"]]
    ts = T.build_traffic(d["roads"], blockers, {"cars": 4, "pedestrians": 0}, seed=2024)
    assert 1 <= len(ts.signals) <= S.SIGNAL_MAX
    for i, a in enumerate(ts.signals):
        assert len(a.legs) >= 3
        for b in ts.signals[i + 1:]:
            assert math.hypot(a.node[0] - b.node[0], a.node[1] - b.node[1]) >= S.SIGNAL_MERGE_DIST
    assert _signal_poles_ok(ts, blockers)


def _signal_poles_ok(ts, blockers):
    poles = S.signal_poles(ts.signals, ts.kind_of, blockers, T.ROAD_WIDTH)
    return 0 < len(poles) <= sum(len(s.legs) for s in ts.signals)


def test_car_stops_at_red_without_going_ghost_then_goes_on_green():
    ts, car = _cross_with_one_car()
    sig = ts.signal_at[CENTRE]
    leg = (-100.0, 0.0)
    _force(sig, leg, "red")
    start_t = sig.t
    # Hold red: rewind the clock each frame so only the car moves.
    for _ in range(int((T.BLOCKED_GIVE_UP + 12.0) / 0.05)):
        sig.t = start_t
        ts.update(0.05)
        assert car.nxt == CENTRE and car.s <= car._edge_len - S.STOP_BACK + 0.1
    assert car.speed < 0.1 and car.ghost == 0.0 and car.at_light
    _force(sig, leg, "green")
    for _ in range(200):
        ts.update(0.05)
    assert car.node != (-100.0, 0.0)


def test_car_already_committed_on_yellow_goes_through():
    ts, car = _cross_with_one_car()
    sig = ts.signal_at[CENTRE]
    _force(sig, (-100.0, 0.0), "yellow")
    car.s = car._edge_len - S.STOP_BACK - S.COMMIT_DIST / 2
    assert car._light_limit(ts.signal_at) is None


def test_agent_follows_planned_shortest_path_then_picks_a_new_destination():
    roads = [{"kind": "service", "points": [[0, 0], [40, 0], [80, 0], [120, 0]]},
             {"kind": "service", "points": [[40, 0], [40, 60], [120, 60], [120, 0]]}]
    ts = T.build_traffic(roads, [], {"cars": 1, "pedestrians": 0, "signals": False}, seed=4)
    car = ts.agents[0]
    car._set_edge((0.0, 0.0), (40.0, 0.0))
    car.s = 0.0
    dest = (120.0, 60.0)
    car.plan_route(dest)
    expected = shortest_path(car.graph, (40.0, 0.0), dest)
    visited = [car.nxt]
    for _ in range(4000):
        ts.update(0.05)
        if car.nxt != visited[-1]:
            visited.append(car.nxt)
        if car.destination != dest:
            break
    assert visited[:len(expected)] == expected
    assert car.destination != dest


def test_head_meshes_are_valid():
    for state in S.STATES:
        v, i = S.head_arrays(state)
        assert v.shape[1] == 8 and v.dtype == np.float32 and i.max() < len(v) and len(i) % 3 == 0
        assert np.all((v[:, 6:] >= 0) & (v[:, 6:] <= 1))
    lit = {state: S.head_arrays(state)[0][:, 6:].tobytes() for state in S.STATES}
    assert len(set(lit.values())) == 3
