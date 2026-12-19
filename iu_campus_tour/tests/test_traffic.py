import json
import math
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from scene import traffic as T
from scene.road_cleanup import find_crossings
from scene.collision import CollisionWorld
from scene.geometry2d import rings_to_edges, point_in_edges
from scene.scene import Scene, WorldTick
from scene.traffic_entity import TrafficEntity

SQUARE = rings_to_edges([[(20, -5), (30, -5), (30, 5), (20, 5)]])
ROADS = [{"kind": "service", "points": [[0, 0], [40, 0], [80, 0]]},
         {"kind": "footway", "points": [[0, 3], [40, 3], [80, 3]]},
         {"kind": "service", "points": [[80, 0], [80, 60]]}]


def _data():
    with open(config.ASSET_DIR / "data" / "campus_osm.json", encoding="utf-8") as f:
        return json.load(f)


def test_meshes_are_valid():
    for v, i in (T.car_arrays(3),):
        assert v.shape[1] == 8 and v.dtype == np.float32 and i.max() < len(v) and len(i) % 3 == 0
        assert np.all((v[:, 6:] >= 0) & (v[:, 6:] <= 1))
        assert np.allclose(np.linalg.norm(v[:, 3:6], axis=1), 1.0)
    assert T.car_arrays()[0][:, 1].max() < 2.0


def test_edges_through_buildings_are_removed():
    g = T.usable_graph(ROADS, T.CAR_KINDS, [SQUARE])
    assert (0.0, 0.0) not in g and (40.0, 0.0) in g and (80.0, 0.0) in g
    assert not any(a[0] < 25 < b[0] or b[0] < 25 < a[0] for a, nb in g.items() for b in nb)


def test_agents_never_enter_buildings_and_keep_apart():
    roads = [{"kind": "service", "points": [[0, 0], [40, 0], [80, 0]]},
             {"kind": "service", "points": [[80, 0], [80, 60], [0, 60], [0, 0]]}]
    ts = T.build_traffic(roads, [SQUARE], {"cars": 4, "pedestrians": 0}, seed=1)
    assert ts.agents
    rng_min = 1e9
    for _ in range(3000):
        ts.update(0.05)
        for a in ts.agents:
            assert not point_in_edges(a.x, a.z, SQUARE)
        for i, a in enumerate(ts.agents):
            for b in ts.agents[i + 1:]:
                rng_min = min(rng_min, math.hypot(a.x - b.x, a.z - b.z))
    assert rng_min > 1.0
    assert all(a.s >= 0 for a in ts.agents)


def test_pedestrians_use_paths_and_move():
    ts = T.build_traffic(ROADS, [SQUARE], {"cars": 0, "pedestrians": 3}, seed=3)
    start = [(a.x, a.z) for a in ts.agents]
    for _ in range(200):
        ts.update(0.05)
    assert any(math.hypot(a.x - x, a.z - z) > 1.0 for a, (x, z) in zip(ts.agents, start))


def test_scene_updates_moving_agents():
    scene = Scene()
    ts = T.build_traffic(ROADS, [SQUARE], {"cars": 1, "pedestrians": 1}, seed=3)
    scene.add_entity(TrafficEntity(ts))
    start = [(a.x, a.z) for a in ts.agents]

    scene.update_dynamic(0.05, (0.0, 0.0))

    assert any(math.hypot(a.x - x, a.z - z) > 0.0 for a, (x, z) in zip(ts.agents, start))


def test_player_blocked_by_agent_and_can_walk_away():
    ts = T.build_traffic(ROADS, [SQUARE], {"cars": 0, "pedestrians": 1}, seed=5)
    a = ts.agents[0]
    a.speed = a.base_speed = 0.0
    w = CollisionWorld([])
    w.dynamic_source = ts
    px, pz = a.x - 1.5, a.z
    pos = np.array([px, config.EYE_HEIGHT, pz], np.float32)
    out = w.move(pos, np.array([1.3, 0, 0], np.float32))
    assert math.hypot(out[0] - a.x, out[2] - a.z) >= a.radius + config.PLAYER_RADIUS - 0.3
    assert out[0] < a.x
    pos2 = np.array([a.x - 0.4, config.EYE_HEIGHT, a.z], np.float32)
    assert w.move(pos2, np.array([-1.0, 0, 0], np.float32))[0] < pos2[0]
    fly = np.array([a.x - 0.2, config.EYE_HEIGHT + 5, a.z], np.float32)
    assert w.move(fly, np.array([0.4, 0, 0], np.float32))[0] > fly[0]


def test_agent_stops_for_player_in_front():
    ts = T.build_traffic(ROADS, [SQUARE], {"cars": 0, "pedestrians": 1}, seed=5)
    a = ts.agents[0]
    c, s = math.cos(a.yaw), math.sin(a.yaw)
    player = (a.x + c * 1.0, a.z + s * 1.0)
    for _ in range(40):
        a.update(0.05, ts.agents, [(*player, T.PLAYER_CIRCLE_RADIUS)], [SQUARE])
    assert a.speed < 0.15


def test_real_campus_graphs():
    d = _data()
    blockers = [rings_to_edges([b["outer"]]) for b in d["buildings"]]
    ts = T.build_traffic(d["roads"], blockers, {"cars": 14, "pedestrians": 36}, seed=2024)
    kinds = [a.kind for a in ts.agents]
    assert kinds.count("car") >= 5 and kinds.count("ped") >= 10
    for _ in range(600):
        ts.update(0.05, (0.0, 0.0))
        for a in ts.agents:
            assert not any(point_in_edges(a.x, a.z, e) for e in blockers)
    assert ts.circles().shape[1] == 4


def test_parked_spots_inside_polygon():
    poly = [(0, 0), (40, 0), (40, 30), (0, 30)]
    spots = T.parked_car_spots(poly, [{"at": (20, 0)}], np.random.default_rng(1), 10)
    e = rings_to_edges([poly])
    assert 0 < len(spots) <= 10 and all(point_in_edges(x, z, e) for x, z in spots)


def test_roofed_parking_avoids_columns_and_bounds():
    poly = [(0, 0), (40, 0), (40, 30), (0, 30)]
    cols = T.roof_columns(poly, 8.0)
    spots = T.parked_car_spots(poly, [], np.random.default_rng(2), 50, cols)
    assert spots and all(not (abs(cx - x) < T.PARKING_COLUMN_CLEAR_X and abs(cz - z) < T.PARKING_COLUMN_CLEAR_Z)
                         for x, z in spots for cx, cz in cols)
    g = T.usable_graph(ROADS, T.CAR_KINDS, [], bounds=(-5, -5, 50, 50))
    assert all(p[0] <= 50 for p in g)


def test_parking_rows_leave_room_to_drive_out():
    from scene.parked_cars import CAR_CIRCLE_OFFSET, CAR_CIRCLE_RADIUS
    poly = [(0, 0), (60, 0), (60, 60), (0, 60)]
    spots = T.parked_car_spots(poly, [], np.random.default_rng(3), 500)
    same_column = [(a, b) for a in spots for b in spots if a < b and abs(a[0] - b[0]) < 0.1]
    assert same_column
    for (_x, za), (_x2, zb) in same_column:
        assert abs(za - zb) >= T.PARKING_ROW_PITCH - 1e-6
        assert abs(za - zb) - 2 * (CAR_CIRCLE_OFFSET + CAR_CIRCLE_RADIUS) >= 6.0


def test_open_lot_spots_keep_clear_of_roads_buildings_and_trees():
    from scene.geometry2d import circle_hits_rings
    from scene.parked_cars import car_circles
    lot = [(0, 0), (80, 0), (80, 60), (0, 60)]
    road = np.array([[0.0, 30.0, 80.0, 30.0]])
    building = rings_to_edges([[(50, 5), (75, 5), (75, 25), (50, 25)]])
    trees = [(20.0, 45.0, 1.2)]
    spots = T.open_lot_spots(lot, np.random.default_rng(4), 500, road, [building], trees)
    assert len(spots) > 10
    for x, z in spots:
        assert abs(z - 30.0) >= T.PARKING_ROAD_CLEAR
        assert not any(circle_hits_rings(cx, cz, r, building) for cx, cz, r in car_circles(x, z, -math.pi / 2))
        assert math.hypot(x - 20.0, z - 45.0) >= 1.2 + T.PARKING_TREE_CLEAR
    assert len(T.open_lot_spots(lot, np.random.default_rng(4), 5, road, [building], trees)) == 5


STRAIGHT = [{"kind": "service", "points": [[0, 0], [100, 0], [200, 0]]}]


def _road_pair(ped_x, car_x, car_dir, trees=None, ped_dir=1):
    rng = np.random.default_rng(0)
    cg = T.usable_graph(STRAIGHT, T.CAR_KINDS, [])
    pg = T.usable_graph(STRAIGHT, T.PED_KINDS, [])
    a, b = ((0.0, 0.0), (100.0, 0.0)) if ped_dir > 0 else ((100.0, 0.0), (0.0, 0.0))
    ped = T.Agent("ped", pg, rng, a, b, 1.3, 0.5, 0.3, 0.0, 1.8, 0)
    ped.widths = T.edge_widths(STRAIGHT, T.PED_KINDS)
    ped._set_edge(a, b)
    ped.s = ped_x if ped_dir > 0 else 100.0 - ped_x
    ped.x, ped.z = ped._target()
    ped.yaw = ped._heading
    a, b = ((0.0, 0.0), (100.0, 0.0)) if car_dir > 0 else ((200.0, 0.0), (100.0, 0.0))
    car = T.Agent("car", cg, rng, a, b, 5.5, 1.375, 1.0, 4.2, 1.5, 0)
    car.s = car_x if car_dir > 0 else 200.0 - car_x
    car.x, car.z = car._target()
    car.yaw = car._heading
    return T.TrafficSystem([car, ped], [], trees), car, ped


def _road_lateral(a):
    return a.z


def test_pedestrian_dodges_oncoming_car_to_roadside():
    ts, car, ped = _road_pair(ped_x=40.0, car_x=130.0, car_dir=-1)
    worst = 0.0
    dodged = False
    for _ in range(600):
        ts.update(0.05)
        if math.hypot(car.x - ped.x, car.z - ped.z) < 4.0:
            assert abs(_road_lateral(ped) - _road_lateral(car)) >= T.CAR_CORRIDOR - 0.15
        if abs(_road_lateral(ped)) > 2.75:
            dodged = True
        worst = max(worst, abs(car.x - ped.x) < 2.5 and abs(car.z - ped.z) < 1.2)
    assert dodged and not worst
    assert car.x < 30.0


def test_pedestrian_moves_away_from_car_never_across_its_lane():
    ts, car, ped = _road_pair(ped_x=40.0, car_x=110.0, car_dir=-1)
    side_car = math.copysign(1, car.z)
    furthest = 0.0
    for _ in range(380):
        ts.update(0.05)
        assert math.copysign(1, ped.z) != side_car or abs(ped.z) < abs(car.z)
        furthest = max(furthest, -side_car * ped.z)
    assert furthest > 2.75
    assert ped.dodge == 0.0 and abs(ped.z - 0.5) < 0.05


def test_pedestrian_never_steps_toward_a_tree():
    ts, car, ped = _road_pair(ped_x=40.0, car_x=130.0, car_dir=-1)
    ped_side = -math.copysign(1, car.z)
    tree = np.array([[ped.x, ped_side * 3.6, 1.2]], np.float32)
    ts.trees = tree
    for _ in range(600):
        ts.update(0.05)
        assert math.hypot(ped.x - tree[0, 0], ped.z - tree[0, 1]) >= 1.2 - 0.05
        assert abs(ped.z - car.z) >= 0.9 or abs(ped.x - car.x) > 2.5
    assert abs(ped.z) <= abs(tree[0, 1])


def test_unseen_car_behind_is_not_dodged():
    ts, car, ped = _road_pair(ped_x=60.0, car_x=20.0, car_dir=1)
    for _ in range(10):
        ts.update(0.05)
    assert ped.dodge == 0.0 and ped.alert == 0.0


def _fake_obj():
    poses = []
    return types.SimpleNamespace(visible=True, poses=poses, set_pose=lambda *pose: poses.append(pose))


def test_traffic_entity_keeps_render_objects_in_step_with_agents():
    ts = T.build_traffic(ROADS, [SQUARE], {"cars": 1, "pedestrians": 1}, seed=3)
    objects = [_fake_obj() for _ in ts.agents]
    entity = TrafficEntity(ts, objects)
    assert entity.culled and entity.moving and entity.drawables() == objects
    assert all(obj.poses[-1] == agent.pose() for agent, obj in zip(ts.agents, objects))

    ts.agents[0].hidden = True
    entity.update(0.05, WorldTick(player_xz=(0.0, 0.0)))

    assert not objects[0].visible and objects[1].visible
    assert all(obj.poses[-1] == agent.pose() for agent, obj in zip(ts.agents, objects))


def test_scene_is_the_collision_source_for_traffic():
    ts = T.build_traffic(ROADS, [SQUARE], {"cars": 0, "pedestrians": 1}, seed=5)
    a = ts.agents[0]
    scene = Scene()
    scene.add_entity(TrafficEntity(ts))
    assert scene.circles().tolist() == ts.circles().tolist()

    w = CollisionWorld([])
    w.dynamic_source = scene
    assert w._hits_dynamic(np.array([a.x, config.EYE_HEIGHT, a.z], np.float32))


def _count_turns(monkeypatch):
    turns = []
    original = T.Agent.turn_around

    def counting(agent):
        turns.append(agent)
        original(agent)
    monkeypatch.setattr(T.Agent, "turn_around", counting)
    return turns


# The 1.6 m lane at z=+1.6 (right of +x travel) runs into this box; a 1.05 m lane clears it.
SQUEEZE_BOX = rings_to_edges([[(20, 1.1), (30, 1.1), (30, 5), (20, 5)]])
SQUEEZE_ROAD = [{"kind": "service", "points": [[0, 0], [60, 0]]}]


def test_lane_clipping_a_building_squeezes_but_stays_right_of_centre(monkeypatch):
    turns = _count_turns(monkeypatch)
    graph = {(0.0, 0.0): {(60.0, 0.0): 60.0}, (60.0, 0.0): {(0.0, 0.0): 60.0}}
    car = T.Agent("car", graph, np.random.default_rng(0), (0.0, 0.0), (60.0, 0.0), 6.0, 1.6, 1.0, 4.2, 1.5, 0)
    assert not hasattr(car, "lane_cut")
    furthest = 0.0
    for _ in range(200):
        car.update(0.05, [car], None, [SQUEEZE_BOX])
        furthest = max(furthest, car.x)
        assert not point_in_edges(car.x, car.z, SQUEEZE_BOX)
        assert car.lane >= T.LANE_MIN - 1e-9
    assert not turns and furthest > 35.0


def test_lane_beside_a_building_is_narrowed_ahead_of_time():
    ts = T.build_traffic(SQUEEZE_ROAD, [SQUEEZE_BOX], {"cars": 1, "pedestrians": 0}, seed=1)
    lane_for = ts.cars[0].lane_for
    squeezed, other_way = lane_for((0.0, 0.0), (60.0, 0.0)), lane_for((60.0, 0.0), (0.0, 0.0))
    assert T.LANE_MIN <= squeezed < 1.1 and other_way == 0.25 * T.ROAD_WIDTH["service"]


def test_oncoming_cars_pass_beside_a_building_without_stopping():
    ts = T.build_traffic(SQUEEZE_ROAD, [SQUEEZE_BOX], {"cars": 1, "pedestrians": 0}, seed=1)
    graph, lane_for = ts.cars[0].graph, ts.cars[0].lane_for
    a, b = (0.0, 0.0), (60.0, 0.0)
    east = T.Agent("car", graph, np.random.default_rng(0), a, b, 6.0, lane_for(a, b), 1.0, 4.2, 1.5, 0)
    west = T.Agent("car", graph, np.random.default_rng(1), b, a, 6.0, lane_for(b, a), 1.0, 4.2, 1.5, 0)
    east.s = west.s = 5.0
    for car in (east, west):
        car.lane_for = lane_for
        car.speed = 6.0
    slowest = math.inf
    for _ in range(120):
        for car in (east, west):
            car.update(0.05, [east, west], None, [SQUEEZE_BOX])
            assert car._keeps_lane()
        slowest = min(slowest, east.speed, west.speed)
    # They have passed each other, still moving.
    assert east.x > west.x and slowest > 2.0


# A 40 m campus square, an outside loop south of it, and one gate road running north into it.
CAMPUS = rings_to_edges([[(0, 0), (40, 0), (40, 40), (0, 40)]])
GATE = (20.0, -20.0)
CAMPUS_ROADS = [{"kind": "service", "points": [[-60, -60], [100, -60], [100, -20], [20, -20], [-60, -20], [-60, -60]]},
                {"kind": "service", "points": [[20, -20], [20, 10], [20, 30]]}]


def _campus_traffic():
    ts = T.build_traffic(CAMPUS_ROADS, [], {"cars": 2, "pedestrians": 4, "signals": False}, seed=4)
    ts.campus_edges = CAMPUS
    return ts


def test_traffic_outside_a_closed_campus_stays_out_and_visible(monkeypatch):
    turns = _count_turns(monkeypatch)
    ts = _campus_traffic()
    outside = [a for a in ts.agents if not point_in_edges(a.x, a.z, CAMPUS)]
    assert len(outside) >= 4
    for _ in range(1200):
        ts.set_open(False)
        ts.update(0.05, (500.0, 500.0))
        for a in outside:
            assert not a.hidden and not point_in_edges(a.x, a.z, CAMPUS)
    # Only those caught on the gate road at closing time turn back, once each.
    assert len(turns) <= len(outside)


def test_morning_arrivals_come_in_through_the_gate_away_from_the_player():
    ts = _campus_traffic()
    ts.set_open(False)
    for a in ts.agents:
        a.hidden = True
    ts.set_open(True)

    appeared = {}
    for step in range(1200):
        ts.update(0.05, (500.0, 500.0))
        for a in ts.agents:
            if not a.hidden and id(a) not in appeared:
                appeared[id(a)] = (step, a.x, a.z, a.destination)
    assert len(appeared) == len(ts.agents)
    steps = sorted(step for step, *_ in appeared.values())
    gaps = [b - a for a, b in zip(steps, steps[1:])]
    assert min(gaps) * 0.05 >= T.ARRIVAL_INTERVAL - 0.06
    for _step, x, z, dest in appeared.values():
        assert math.hypot(x - GATE[0], z - GATE[1]) < 2.0
        assert dest is not None and point_in_edges(dest[0], dest[1], CAMPUS)


def test_morning_arrivals_walk_in_when_the_player_blocks_the_gate():
    ts = _campus_traffic()
    ts.set_open(False)
    for a in ts.agents:
        a.hidden = True
    ts.set_open(True)
    player = (GATE[0], GATE[1] - 10.0)

    appeared = set()
    reached = set()
    for _ in range(4000):
        ts.update(0.05, player)
        for a in ts.agents:
            if a.hidden:
                continue
            if id(a) not in appeared:
                appeared.add(id(a))
                assert math.hypot(a.x - player[0], a.z - player[1]) >= T.ARRIVAL_MIN_PLAYER_DIST - 2.0
                assert not point_in_edges(a.x, a.z, CAMPUS)
                assert any(math.hypot(n[0] - GATE[0], n[1] - GATE[1]) < 1.0 for n in [a.nxt, *a.route])
            if point_in_edges(a.x, a.z, CAMPUS):
                reached.add(id(a))
    assert len(appeared) == len(ts.agents)
    assert len(reached) == len(ts.agents)


def _run_steps(ts, frame_dt, steps):
    while ts.steps < steps:
        left = (steps - ts.steps) * T.SIM_STEP - ts._acc
        ts.update(min(frame_dt, left + 1e-9))


def test_traffic_is_frame_rate_independent():
    fast, slow = _campus_traffic(), _campus_traffic()
    _run_steps(fast, 1 / 144, 600)
    _run_steps(slow, 0.15, 600)
    assert fast.steps == slow.steps == 600
    for a, b in zip(fast.agents, slow.agents):
        assert (a.node, a.nxt, a.hidden) == (b.node, b.nxt, b.hidden)
        assert abs(a.x - b.x) < 1e-6 and abs(a.z - b.z) < 1e-6


def test_render_pose_interpolates_between_steps():
    ts = _campus_traffic()
    _run_steps(ts, 0.05, 60)
    car = next(a for a in ts.agents if a.kind == "car" and a.speed > 0.5)
    ts.update(T.SIM_STEP / 2)
    assert 0.4 < ts.alpha < 0.6
    moved = math.hypot(car.x - car.px, car.z - car.pz)
    assert moved > 0.01
    assert math.hypot(car.rx - car.px, car.rz - car.pz) == pytest.approx(moved * ts.alpha)
    assert math.hypot(car.x - car.rx, car.z - car.rz) == pytest.approx(moved * (1 - ts.alpha))

    _sub, _components, gates, outside = ts._outside(car.graph)
    gate, inner = gates[0]
    ts._place_arrival(car, [gate], inner, outside)
    assert (car.rx, car.rz, car.ryaw) == (car.x, car.z, car.yaw)


def test_a_car_the_player_left_on_the_road_stops_traffic():
    ts = T.build_traffic(ROADS, [], {"cars": 1, "pedestrians": 0, "signals": False}, seed=5)
    car = ts.agents[0]
    _run_steps(ts, 0.05, 30)
    c, s = math.cos(car.yaw), math.sin(car.yaw)
    blocker = (car.x + c * 6.0, car.z + s * 6.0)
    circles = [(blocker[0] + c * 1.2, blocker[1] + s * 1.2, 0.9), (blocker[0] - c * 1.2, blocker[1] - s * 1.2, 0.9)]
    for _ in range(80):
        ts.update(0.05, None, circles)
    assert car.speed < 0.3
    assert math.hypot(car.x - blocker[0], car.z - blocker[1]) > 3.0


def test_a_taken_traffic_car_comes_back_through_a_gate():
    ts = _campus_traffic()
    car = next(a for a in ts.agents if a.kind == "car")
    ts.take(car)
    assert car.hidden and car in ts.arrivals
    for _ in range(400):
        ts.update(0.05, (500.0, 500.0))
        if not car.hidden:
            break
    assert not car.hidden
    assert math.hypot(car.x - GATE[0], car.z - GATE[1]) < 2.0


def test_agents_never_pass_through_the_player():
    ts = T.build_traffic(STRAIGHT, [], {"cars": 0, "pedestrians": 1, "signals": False}, seed=5)
    ped = ts.agents[0]
    c, s = math.cos(ped.yaw), math.sin(ped.yaw)
    player = (ped.x + c * 3.0, ped.z + s * 3.0)
    circles = [(*player, T.PLAYER_CIRCLE_RADIUS)]
    heading = ped.yaw
    for _ in range(int((T.PLAYER_GIVE_UP + 4.0) / 0.05)):
        ts.update(0.05, player, circles)
        assert math.hypot(ped.x - player[0], ped.z - player[1]) > ped.radius + T.PLAYER_CIRCLE_RADIUS
        assert ped.ghost == 0.0
    turned = math.cos(ped.yaw - heading) < -0.5
    away = (ped.x - player[0]) * c + (ped.z - player[1]) * s < -3.0
    assert turned and away


def _head_on_pair():
    graph = T.usable_graph(STRAIGHT, T.PED_KINDS, [])
    rng = np.random.default_rng(0)
    a = T.Agent("ped", graph, rng, (0.0, 0.0), (100.0, 0.0), 1.3, 0.0, 0.3, 0.0, 1.8, 0)
    b = T.Agent("ped", graph, rng, (100.0, 0.0), (0.0, 0.0), 1.3, 0.0, 0.3, 0.0, 1.8, 0)
    a.s, b.s = 49.0, 49.0
    for agent in (a, b):
        agent.x, agent.z = agent._target()
        agent.snap()
    return T.TrafficSystem([a, b], []), a, b


def test_stuck_agents_near_the_player_u_turn_instead_of_ghosting():
    ts, a, b = _head_on_pair()
    headings = (a.yaw, b.yaw)
    player = (50.0, 10.0)
    for _ in range(int(10.0 / 0.05)):
        ts.update(0.05, player)
        assert a.ghost == 0.0 and b.ghost == 0.0
        assert math.hypot(a.x - b.x, a.z - b.z) > a.radius + b.radius
    assert math.cos(a.yaw - headings[0]) < -0.5 or math.cos(b.yaw - headings[1]) < -0.5


def test_stuck_agents_far_from_the_player_still_ghost():
    ts, a, b = _head_on_pair()
    ghosted = False
    for _ in range(int((T.BLOCKED_GIVE_UP + 1.0) / 0.05)):
        ts.update(0.05, (500.0, 500.0))
        ghosted = ghosted or a.ghost > 0.0 or b.ghost > 0.0
    assert ghosted


# A long straight road the bounds cut at x = ±100, with a short cul-de-sac off its middle.
EDGE_BOUNDS = (-100.0, -100.0, 100.0, 100.0)
EDGE_ROADS = [{"kind": "service", "points": [[x, 0] for x in range(-200, 201, 20)]},
              {"kind": "service", "points": [[0, 0], [0, 40]]}]
FAR_PLAYER = (500.0, 500.0)


def _edge_traffic(roads=EDGE_ROADS, bounds=EDGE_BOUNDS):
    return T.build_traffic(roads, [], {"cars": 1, "pedestrians": 0, "signals": False}, seed=5, bounds=bounds)


def test_map_edge_nodes_are_the_ends_of_roads_cut_by_the_bounds():
    graph = T.usable_graph(EDGE_ROADS, T.CAR_KINDS, [], EDGE_BOUNDS)
    assert T.map_edge_nodes(EDGE_ROADS, T.CAR_KINDS, graph, EDGE_BOUNDS) == {(-100.0, 0.0), (100.0, 0.0)}
    assert T.map_edge_nodes(EDGE_ROADS, T.CAR_KINDS, graph, None) == frozenset()


def test_traffic_drives_off_the_map_edge_and_comes_back_at_another(monkeypatch):
    turns = _count_turns(monkeypatch)
    ts = _edge_traffic()
    car = ts.agents[0]
    edges = car.edge_nodes
    left, came_back = [], []
    was_hidden = False
    for _ in range(4000):
        ts.update(0.05, FAR_PLAYER)
        assert len(ts.agents) == 1
        if car.hidden and not was_hidden:
            left.append(ts.edge_queue[0][1])
        if was_hidden and not car.hidden:
            came_back.append(car.node)
            assert car.node in edges and car.node != left[-1]
        was_hidden = car.hidden
    assert len(left) >= 2 and came_back
    assert not turns


def test_traffic_turns_back_at_the_map_edge_while_the_player_watches(monkeypatch):
    turns = _count_turns(monkeypatch)
    # Both edges, 100 m off, count as in the player's sight.
    monkeypatch.setattr(T, "ARRIVAL_MIN_PLAYER_DIST", 150.0)
    ts = _edge_traffic()
    car = ts.agents[0]
    for _ in range(2000):
        ts.update(0.05, (0.0, 10.0))
        assert not car.hidden
    assert turns


def test_some_trips_head_for_the_map_edge(monkeypatch):
    def edge_share(chance):
        monkeypatch.setattr(T, "EDGE_TRIP_CHANCE", chance)
        car = _edge_traffic().agents[0]
        dests = [car._destination_path((0.0, 0.0), (-20.0, 0.0)) for _ in range(2000)]
        return sum(d[0] in car.edge_nodes for d in dests if d) / len(dests)
    assert edge_share(T.EDGE_TRIP_CHANCE) >= edge_share(0.0) + 0.5 * T.EDGE_TRIP_CHANCE


def test_agents_off_the_map_overnight_do_not_also_arrive_through_a_gate():
    ts = _edge_traffic()
    ts.campus_edges = rings_to_edges([[(-10, 10), (10, 10), (10, 50), (-10, 50)]])
    car = ts.agents[0]
    ts._reach_map_edge(car, FAR_PLAYER)
    ts.set_open(False)
    ts.set_open(True)
    assert car not in ts.arrivals and len(ts.edge_queue) == 1


# A tertiary road along x, crossed by a footway along z at x=0.
CROSSWALK_ROADS = [{"kind": "tertiary", "points": [[-100, 0], [100, 0]]},
                   {"kind": "footway", "points": [[0, -20], [0, 20]]}]


def _crosswalk_pair(ped_z, car_x, car_speed):
    rng = np.random.default_rng(0)
    cg = T.usable_graph(CROSSWALK_ROADS, T.CAR_KINDS, [])
    pg = T.usable_graph(CROSSWALK_ROADS, T.PED_KINDS, [])
    ped = T.Agent("ped", pg, rng, (0.0, -20.0), (0.0, 20.0), 1.3, 0.5, 0.3, 0.0, 1.8, 0)
    ped.widths = T.edge_widths(CROSSWALK_ROADS, T.PED_KINDS)
    ped._set_edge((0.0, -20.0), (0.0, 20.0))
    ped.s = ped_z + 20.0
    ped.x, ped.z = ped._target()
    ped.yaw = ped._heading
    car = T.Agent("car", cg, rng, (-100.0, 0.0), (100.0, 0.0), 5.5, 1.6, 1.0, 4.2, 1.5, 0)
    car.s = car_x + 100.0
    car.x, car.z = car._target()
    car.yaw, car.speed = car._heading, car_speed
    ts = T.TrafficSystem([car, ped], [])
    ts.crosswalks = find_crossings(CROSSWALK_ROADS, T.ROAD_WIDTH, T.CAR_KINDS, T.PED_KINDS)
    ts.crosswalks_on = T.crosswalks_on_edges(ts.crosswalks, cg)
    return ts, car, ped


def test_car_stops_before_a_crosswalk_while_someone_is_on_it():
    ts, car, ped = _crosswalk_pair(ped_z=-4.0, car_x=-25.0, car_speed=5.5)
    assert len(ts.crosswalks) == 1
    half_width, half_len = ts.crosswalks[0]["half_width"], ts.crosswalks[0]["half_len"]
    stopped = False
    # Until the walker is across (they turn back at the footway's far end later).
    for _ in range(600):
        if ped.z >= half_width:
            break
        ts.update(0.05)
        assert car.x + car.length / 2 < -half_len + 0.2
        stopped = stopped or car.speed < 0.2
    for _ in range(200):
        ts.update(0.05)
    assert stopped and ped.z >= half_width and car.x > 20.0


def test_walker_waits_at_the_kerb_for_a_car_too_close_to_stop():
    ts, car, ped = _crosswalk_pair(ped_z=-6.0, car_x=-6.0, car_speed=5.5)
    half_width, half_len = ts.crosswalks[0]["half_width"], ts.crosswalks[0]["half_len"]
    waited = False
    for _ in range(400):
        ts.update(0.05)
        if car.x - car.length / 2 < half_len:
            assert ped.z < -half_width + 0.1
            waited = waited or ped.speed < 0.1
    assert waited and ped.z > half_width


def test_walkers_go_round_by_a_set_back_crosswalk():
    roads = [{"kind": "tertiary", "points": [[-50, 0], [0, 0], [50, 0]]},
             {"kind": "service", "points": [[0, -50], [0, 0], [0, 50]]}]
    crossings = find_crossings(roads, T.ROAD_WIDTH, T.CAR_KINDS, T.PED_KINDS)
    graph = T.route_through_crosswalks(T.usable_graph(roads, T.PED_KINDS, []), crossings)
    path = T.shortest_path(graph, (0.0, -50.0), (0.0, 50.0))
    x = crossings[0]["at"][0]
    # Over the road only on the stripes, never through the middle of the junction.
    assert (0.0, 0.0) not in graph
    for (ax, az), (bx, bz) in zip(path, path[1:]):
        if az * bz < 0.0:
            assert abs(ax - x) < 1e-6 and abs(bx - x) < 1e-6
