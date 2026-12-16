import config
from scene.path import CatmullRomPath
from scene.places import find_place, nearby_places, place_in_view
from scene.tour import TourController

TOUR_SPEED_MIN = 0.5
TOUR_SPEED_MAX = 12.0
STOP_SEARCH_RADIUS = 80.0


class TourSession:

    def __init__(self, scene, places, height_fn, clear_fn):
        tour_points = getattr(scene, "tour_waypoints", None) or config.TOUR_WAYPOINTS
        path = CatmullRomPath(tour_points, closed=True)
        tour_info = getattr(scene, "tour_info", None) or {}

        self.places = places
        self.stops = tour_info.get("stops") or []
        self.stop_details = [
            self._stop_detail(i, name, fraction * path.total_length, path)
            for i, (name, fraction) in enumerate(self.stops)
        ]
        self.controller = TourController(
            path,
            height_fn=height_fn,
            clear_fn=clear_fn,
            stops=[fraction * path.total_length for _, fraction in self.stops],
            stop_looks=[detail["look"] for detail in self.stop_details],
        )
        self.label_place = None

    def _stop_detail(self, index, name, s, path):
        names = list(getattr(config, "TOUR_STOP_NAMES", []) or [])
        infos = list(getattr(config, "TOUR_STOP_INFO", []) or [])
        name_matches = index < len(infos) and index < len(names) and names[index] == name
        spec = infos[index] if name_matches else {}

        place = find_place(self.places, spec.get("look"))
        if place is None:
            point = path.point_at_distance(s)
            near = nearby_places(self.places, float(point[0]), float(point[2]), STOP_SEARCH_RADIUS)
            place = near[0] if near else None

        look = None
        if place is not None:
            look = tuple(place.get("look_at", place["at"]))
        return {"info": spec.get("info", ""), "place": place, "look": look}

    def start(self, camera):
        self.controller.start(camera)

    def update(self, camera, dt, obstacles=None):
        self.controller.update(camera, dt, obstacles=obstacles)
        if self.controller.at_stop:
            self.label_place = None
        else:
            self.label_place = place_in_view(self.places, camera.position, camera.front)

    def toggle_pause(self):
        self.controller.paused = not self.controller.paused
        return self.controller.paused

    def change_speed(self, step):
        speed = self.controller.speed + step
        self.controller.speed = min(max(speed, TOUR_SPEED_MIN), TOUR_SPEED_MAX)
        return self.controller.speed

    # Returns False when not at a stop, so there is nothing to skip.
    def skip_stop(self):
        if not self.controller.at_stop:
            return False
        self.controller.skip_stop()
        return True
