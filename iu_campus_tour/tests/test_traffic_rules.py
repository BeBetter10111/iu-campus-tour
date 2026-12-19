import math
import os
import sys
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene import traffic as T

FAR = (5000.0, 5000.0)
NO_SIGNALS = {"pedestrians": 0, "signals": False}


def _system(roads, cars, road_widths=None):
    return T.build_traffic(roads, [], {**NO_SIGNALS, "cars": cars}, seed=3, road_widths=road_widths)


def _place(car, a, b, s, route=(), speed=None):
    car._set_edge(a, b)
    car.s = s
    car.speed = car.base_speed if speed is None else speed
    car.lane = car.lane_target
    car.x, car.z = car._target()
    car.yaw = car._heading
    car.route = deque(route)
    car.snap()


def _park(car, a, b, s):
    _place(car, a, b, s, speed=0.0)
    car.base_speed = 0.0


def _run(ts, seconds, each=None):
    for _ in range(int(round(seconds / T.SIM_STEP))):
        ts.update(T.SIM_STEP, FAR)
        if each is not None:
            each()


def _overlap(a, b):
    return min(math.hypot(p[0] - q[0], p[1] - q[1]) - p[2] - q[2] for p in a.circles() for q in b.circles())


MIXED = [{"kind": "tertiary", "points": [[0, 0], [100, 0]]},
         {"kind": "service", "points": [[100, 0], [400, 0]]}]


def _lane_run(road_widths=None):
    ts = _system(MIXED, 1, road_widths)
    car = ts.agents[0]
    _place(car, (0.0, 0.0), (100.0, 0.0), 70.0, route=[(400.0, 0.0)])
    lanes = [car.lane]
    _run(ts, 12.0, lambda: lanes.append(car.lane))
    return car, lanes


def test_lane_follows_the_road_it_is_on():
    car, lanes = _lane_run()
    assert lanes[0] == T.LANE_MAX
    assert car.node == (100.0, 0.0)
    assert abs(car.lane - 0.25 * T.ROAD_WIDTH["service"]) < 1e-6
    assert max(abs(b - a) for a, b in zip(lanes, lanes[1:])) <= T.LANE_SHIFT_RATE * T.SIM_STEP + 1e-9


def test_lane_uses_road_width_overrides():
    car, _lanes = _lane_run({"service": 4.0})
    assert abs(car.lane - 1.0) < 1e-6


LONG = [{"kind": "residential", "points": [[0, 0], [300, 0]]}]


def _overtake_scene(roads=LONG, ahead_of_parked=None):
    ts = _system(roads, 3 if ahead_of_parked else 2)
    follower, parked = ts.agents[0], ts.agents[1]
    _place(follower, (0.0, 0.0), (300.0, 0.0), 40.0)
    _park(parked, (0.0, 0.0), (300.0, 0.0), 70.0)
    return ts, follower, parked


def test_car_passes_a_stopped_car_and_pulls_back_in():
    ts, follower, parked = _overtake_scene()
    started, closest = [], [math.inf]

    def watch():
        closest[0] = min(closest[0], _overlap(follower, parked))
        if follower.overtaking is not None and not started:
            started.append(follower.s)

    _run(ts, 25.0, watch)
    assert started
    assert closest[0] > 0.0
    assert follower.s > parked.s + 30.0 or follower.node != (0.0, 0.0)
    assert follower.overtaking is None and follower.lane > 0.0


def test_car_passes_a_car_the_player_left_on_the_road():
    ts = _system(LONG, 1)
    follower = ts.agents[0]
    _place(follower, (0.0, 0.0), (300.0, 0.0), 40.0)
    left_car = [(x, 1.6, 1.0) for x in (68.6, 70.0, 71.4)]
    closest, started = math.inf, []
    for _ in range(int(round(25.0 / T.SIM_STEP))):
        ts.update(T.SIM_STEP, FAR, left_car)
        closest = min(closest, min(math.hypot(p[0] - q[0], p[1] - q[1]) - p[2] - q[2]
                                   for p in follower.circles() for q in left_car))
        if follower.overtaking is not None and not started:
            started.append(ts.time)
    assert started and started[0] < T.PLAYER_GIVE_UP
    assert closest > 0.0 and follower.x > 100.0
    assert follower.overtaking is None and follower.lane > 0.0


def test_no_overtaking_into_oncoming_traffic():
    ts = _system(LONG, 3)
    follower, parked, oncoming = ts.agents
    _place(follower, (0.0, 0.0), (300.0, 0.0), 40.0)
    _park(parked, (0.0, 0.0), (300.0, 0.0), 70.0)
    _place(oncoming, (300.0, 0.0), (0.0, 0.0), 200.0, speed=0.0)
    oncoming.base_speed = 0.0
    ever = []
    _run(ts, 6.0, lambda: ever.append(follower.overtaking))
    assert all(o is None for o in ever)


def test_no_overtaking_just_before_a_junction():
    roads = LONG + [{"kind": "residential", "points": [[80, 0], [80, 60]]}]
    ts = _system(roads, 2)
    follower, parked = ts.agents
    _place(follower, (0.0, 0.0), (80.0, 0.0), 40.0, route=[(300.0, 0.0)])
    _park(parked, (0.0, 0.0), (80.0, 0.0), 65.0)
    ever = []
    _run(ts, 6.0, lambda: ever.append(follower.overtaking))
    assert all(o is None for o in ever)


CENTRE = (0.0, 0.0)


def _box_cars(ts, cars):
    return [c for c in cars if math.hypot(c.x, c.z) < 4.0]


def test_side_road_gives_way_to_the_main_road():
    roads = [{"kind": "tertiary", "points": [[-100, 0], [0, 0], [100, 0]]},
             {"kind": "service", "points": [[0, -100], [0, 0]]}]
    ts = _system(roads, 2)
    main, side = ts.agents
    _place(main, (-100.0, 0.0), CENTRE, 75.0, route=[(100.0, 0.0)])
    _place(side, (0.0, -100.0), CENTRE, 75.0, route=[(100.0, 0.0)])
    order = []

    def watch():
        for car in (main, side):
            if car.node == CENTRE and car not in order:
                order.append(car)
        assert len(_box_cars(ts, ts.agents)) < 2

    _run(ts, 15.0, watch)
    assert order == [main, side]


CROSS = [{"kind": "residential", "points": [[-100, 0], [0, 0], [100, 0]]},
         {"kind": "residential", "points": [[0, -100], [0, 0], [0, 100]]}]


def test_equal_roads_give_way_to_the_right():
    ts = _system(CROSS, 2)
    east, north = ts.agents
    # Heading +x its right is +z, so the car coming in from +z has priority.
    # Both within yield range, so neither has simply arrived first.
    _place(east, (-100.0, 0.0), CENTRE, 85.0, route=[(100.0, 0.0)])
    _place(north, (0.0, 100.0), CENTRE, 85.0, route=[(0.0, -100.0)])
    order = []

    def watch():
        for car in (east, north):
            if car.node == CENTRE and car not in order:
                order.append(car)

    _run(ts, 15.0, watch)
    assert order == [north, east]


def test_four_way_tie_clears_one_at_a_time():
    ts = _system(CROSS, 4)
    legs = [(-100.0, 0.0), (0.0, 100.0), (100.0, 0.0), (0.0, -100.0)]
    leg_of = {}
    for car, leg in zip(ts.agents, legs):
        _place(car, leg, CENTRE, 75.0, route=[(-leg[0], -leg[1])])
        leg_of[id(car)] = leg
    through = set()

    def watch():
        inside = _box_cars(ts, ts.agents)
        # Opposite legs going straight pass each other; crossing legs never share the box.
        for i, a in enumerate(inside):
            for b in inside[i + 1:]:
                (ax, az), (bx, bz) = leg_of[id(a)], leg_of[id(b)]
                assert abs(ax * bx + az * bz) > 1.0
        for c in ts.agents:
            if c.node == CENTRE and c.s > 10.0:
                through.add(id(c))

    _run(ts, 30.0, watch)
    assert len(through) == 4


LIT = [{"kind": "tertiary", "points": [[-100, 0], [0, 0], [100, 0]]},
       {"kind": "tertiary", "points": [[0, -100], [0, 0], [0, 100]]}]


def _lit_cross(cars):
    ts = T.build_traffic(LIT, [], {"pedestrians": 0, "cars": cars, "signals_max": 1}, seed=3)
    signal = ts.signals[0]
    # Start of the east-west green, with all of it still to come.
    step = 0
    while not (signal.state((-100.0, 0.0)) == "green" and signal.state((0.0, 100.0)) == "red"):
        step += 1
        signal.t = step * 0.1
    return ts


def test_turning_across_gives_way_to_oncoming_at_a_green():
    ts = _lit_cross(2)
    turner, oncoming = ts.agents
    # Heading +x the right is +z, so turning to -z crosses the oncoming lane.
    _place(turner, (-100.0, 0.0), CENTRE, 85.0, route=[(0.0, -100.0)])
    _place(oncoming, (100.0, 0.0), CENTRE, 85.0, route=[(-100.0, 0.0)])
    order = []

    def watch():
        for car in (turner, oncoming):
            if car.node == CENTRE and car not in order:
                order.append(car)

    _run(ts, 10.0, watch)
    assert order == [oncoming, turner]


def test_junction_is_not_entered_until_its_exit_is_clear():
    ts = _system(CROSS, 2)
    car, stuck = ts.agents
    # Far enough out that braking for it alone would leave the car standing in the junction.
    _park(stuck, CENTRE, (100.0, 0.0), 6.0)
    _place(car, (-100.0, 0.0), CENTRE, 80.0, route=[(100.0, 0.0)])
    _run(ts, 8.0)
    assert car.node == (-100.0, 0.0) and car.s < 100.0 - T.STOP_BACK + 0.5
    stuck.base_speed = 6.0
    _run(ts, 10.0)
    assert car.node == CENTRE or car.node == (100.0, 0.0)
