import config
from scene.data import load_json


# (eye_height, stops) from the tour file; each stop is {"name", "at": [x, z], "info", "look"}.
def load_tour_stops(path=None):
    path = path or config.TOUR_FILE
    if not path.exists():
        return config.EYE_HEIGHT, []
    data = load_json(path)
    return float(data.get("eye_height", config.EYE_HEIGHT)), list(data.get("stops", []))


def stop_waypoints(eye_height, stops):
    return [(float(stop["at"][0]), eye_height, float(stop["at"][1])) for stop in stops]
