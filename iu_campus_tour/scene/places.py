import math

from scene.data import load_json

DEFAULT_PLACE_RADIUS = 10.0


def load_places(path):
    return load_json(path).get("places", []) if path.exists() else []


def _radius(place):
    return float(place.get("radius", DEFAULT_PLACE_RADIUS))


def place_in_view(places, pos, front, max_dist=120.0, slack_deg=5.0):
    fx, fz = float(front[0]), float(front[2])
    front_len = math.hypot(fx, fz)
    if front_len < 1e-6:
        return None
    fx, fz = fx / front_len, fz / front_len

    best, best_edge_dist = None, None
    for place in places:
        dx, dz = place["at"][0] - float(pos[0]), place["at"][1] - float(pos[2])
        dist = math.hypot(dx, dz)
        if dist > max_dist:
            continue
        radius = _radius(place)
        if dist <= radius:
            tolerance = 90.0
        else:
            tolerance = min(90.0, slack_deg + math.degrees(math.asin(radius / dist)))
        cos_angle = (dx * fx + dz * fz) / max(dist, 1e-6)
        angle = math.degrees(math.acos(max(-1.0, min(1.0, cos_angle))))
        if angle <= tolerance and (best_edge_dist is None or dist - radius < best_edge_dist):
            best, best_edge_dist = place, dist - radius
    return best


def place_title(place):
    return place.get("name_en") or place.get("short") or "?"


def find_place(places, name):
    if not name:
        return None
    wanted = str(name).strip().lower()
    for place in places:
        names = (str(place.get(key, "")).strip().lower() for key in ("short", "name_en", "name_vi"))
        if any(candidate == wanted for candidate in names):
            return place
    return None


def nearby_places(places, x, z, max_dist=60.0):
    found = []
    for place in places:
        edge_dist = math.hypot(place["at"][0] - x, place["at"][1] - z) - _radius(place)
        if edge_dist <= max_dist:
            found.append((max(edge_dist, 0.0), place))
    found.sort(key=lambda item: item[0])
    return [place for _, place in found]


def place_label_lines(place):
    lines = [place_title(place)]
    if place.get("info"):
        lines.append(place["info"])
    return lines


def place_detail_lines(place):
    lines = place_label_lines(place)
    if place.get("floors"):
        lines.append(f"Floors: {place['floors']}")
    lines += [str(detail) for detail in place.get("details", [])]
    return lines
