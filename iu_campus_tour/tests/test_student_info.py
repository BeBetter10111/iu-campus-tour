import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.hud import wrap_lines
from scene.camera import FirstPersonCamera
from scene.path import CatmullRomPath
from scene.places import (find_place, load_places, nearby_places, place_detail_lines,
                          place_label_lines, place_title)
from scene.tour import TourController
from scene.tour_stops import load_tour_stops

DATA = config.DATA_DIR / "places.json"
SQUARE = [(0, 1.7, 0), (40, 1.7, 0), (40, 1.7, 40), (0, 1.7, 40)]


def make_tour(stops, dwell=3.0):
    tour = TourController(CatmullRomPath(SQUARE, closed=True), stops=stops, dwell_seconds=dwell)
    cam = FirstPersonCamera(position=(0, 1.7, 0))
    tour.start(cam)
    return tour, cam


def run(tour, cam, seconds, dt=0.05):
    for _ in range(int(round(seconds / dt))):
        tour.update(cam, dt)


def test_tour_halts_at_first_stop_then_moves_on():
    tour, cam = make_tour([0.0])
    assert tour.at_stop and tour.stop_index == 0
    run(tour, cam, 2.0)
    assert tour.at_stop and tour.s == 0.0
    run(tour, cam, 1.5)
    assert not tour.at_stop and tour.s > 0.0


def test_tour_halts_when_passing_a_stop_and_enter_skips_it():
    tour, cam = make_tour([20.0])
    assert not tour.at_stop
    for _ in range(400):
        tour.update(cam, 0.05)
        if tour.at_stop:
            break
    assert tour.stop_index == 0 and 19.0 < tour.s < 21.0
    s = tour.s
    run(tour, cam, 1.0)
    assert tour.s == s
    tour.skip_stop()
    run(tour, cam, 1.0)
    assert tour.s > s and not tour.at_stop


def test_pause_freezes_the_stop_countdown():
    tour, cam = make_tour([0.0], dwell=2.0)
    tour.paused = True
    run(tour, cam, 5.0)
    assert tour.at_stop and abs(tour.dwell_remaining - 2.0) < 1e-9


def test_zero_dwell_disables_stops():
    tour, cam = make_tour([0.0, 20.0], dwell=0.0)
    tour.speed = 3.0
    run(tour, cam, 15.0)
    assert not tour.at_stop and tour.s > 25.0


def test_stop_detected_across_the_loop_seam():
    tour, _ = make_tour([1.0])
    total = tour.path.total_length
    assert tour._crossed_stop(total - 0.5, total + 1.5) == 0
    assert tour._crossed_stop(2.0, 5.0) is None


def test_every_place_has_a_description():
    places = load_places(DATA)
    for p in places:
        assert place_title(p) and p.get("info"), p
        assert p.get("details"), f"{place_title(p)} has no details"
        lines = place_detail_lines(p)
        assert lines[:2] == place_label_lines(p)


def test_find_and_nearby_places():
    places = load_places(DATA)
    assert find_place(places, "a1")["short"] == "A1"
    assert find_place(places, "Administration Building") is not None
    assert find_place(places, "nope") is None and find_place(places, None) is None
    a1 = find_place(places, "A1")
    near = nearby_places(places, a1["at"][0], a1["at"][1], 0.0)
    assert near[0] is a1


def test_tour_file_stops_have_names_info_and_known_places():
    places = load_places(DATA)
    eye_height, stops = load_tour_stops(config.TOUR_FILE)
    assert eye_height > 0.0 and len(stops) >= 3
    for stop in stops:
        assert stop["name"] and stop["info"] and len(stop["at"]) == 2
        assert stop.get("look") is None or find_place(places, stop["look"]) is not None, stop["look"]


def test_places_have_unique_keys_and_the_fields_labels_need():
    places = load_places(DATA)
    for key in ("key", "short"):
        values = [place[key] for place in places]
        assert len(values) == len(set(values)), key
    for place in places:
        assert len(place["at"]) == 2 and place["radius"] > 0 and place["info"], place["short"]
    for i, a in enumerate(places):
        for b in places[i + 1:]:
            gap = np.hypot(a["at"][0] - b["at"][0], a["at"][1] - b["at"][1])
            assert gap > min(a["radius"], b["radius"]), (a["short"], b["short"])


def test_jump_to_stop_puts_the_camera_there_and_restarts_the_wait():
    path = CatmullRomPath(SQUARE, closed=True)
    tour = TourController(path, height_fn=lambda x, z: 2.0, stops=[10.0, 50.0, 90.0], dwell_seconds=3.0,
                          stop_looks=[None, (100.0, 0.0), None])
    cam = FirstPersonCamera(position=(0, 1.7, 0))
    tour.start(cam)
    tour.paused = True
    tour.jump_to_stop(1, cam)
    assert tour.at_stop and tour.stop_index == 1 and tour.paused
    assert tour.s == 50.0 and tour.dwell_remaining == 3.0
    expected = path.point_at_distance(50.0)
    assert np.allclose(cam.position, (expected[0], expected[1] + 2.0, expected[2]), atol=1e-5)
    to_look = np.array([100.0 - cam.position[0], 0.0, 0.0 - cam.position[2]])
    assert np.dot(cam.front, to_look / np.linalg.norm(to_look)) > 0.999


def test_the_session_refuses_a_stop_it_does_not_have():
    from core.tour_session import TourSession
    session = TourSession.__new__(TourSession)
    session.stops = [("a", 0.0), ("b", 0.5)]
    assert not session.jump_to_stop(2, None) and not session.jump_to_stop(-1, None)


def test_wrap_lines():
    assert wrap_lines(["a b c d", ""], 3) == ["a b", "c d", ""]
    assert all(len(line) <= 20 for line in wrap_lines(["word " * 30], 20))
