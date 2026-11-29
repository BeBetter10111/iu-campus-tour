import math

import numpy as np

from scene.data import load_json


def load_places(path):
    """List of places from places.json ([] if the file is missing)."""
    return load_json(path).get("places", []) if path.exists() else []


def place_in_view(places, pos, front, max_dist=120.0, slack_deg=5.0):
    """Return the nearest place the camera is looking at, or None.

    A place counts when its centre lies inside a horizontal cone around the view
    direction; the cone widens with the place radius and is a half-plane when the
    camera is already inside that radius.
    """
    fx, fz = float(front[0]), float(front[2])
    fl = math.hypot(fx, fz)
    if fl < 1e-6:
        return None
    fx, fz = fx / fl, fz / fl
    best, best_key = None, None
    for p in places:
        dx, dz = p["at"][0] - float(pos[0]), p["at"][1] - float(pos[2])
        dist = math.hypot(dx, dz)
        if dist > max_dist:
            continue
        r = float(p.get("radius", 10.0))
        tol = 90.0 if dist <= r else min(90.0, slack_deg + math.degrees(math.asin(r / dist)))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (dx * fx + dz * fz) / max(dist, 1e-6)))))
        if ang <= tol and (best_key is None or dist - r < best_key):
            best, best_key = p, dist - r
    return best


def place_for_key(places, key_name):
    return next((p for p in places if p.get("key") == key_name), None)


def teleport_pose(place, collides, eye_y):
    """Return (position, yaw_deg) for a place, nudging the stand point if it is blocked.

    collides(pos) -> bool; eye_y(x, z) -> camera height there. Returns None if nothing is free.
    """
    sx, sz = place.get("stand", place["at"])
    lx, lz = place.get("look_at", place["at"])
    spots = [(sx, sz)] + [(sx + r * math.cos(math.radians(a)), sz + r * math.sin(math.radians(a)))
                          for r in (1.5, 3.0, 4.5, 6.0, 9.0, 12.0) for a in range(0, 360, 30)]
    for x, z in spots:
        pos = np.array([x, eye_y(x, z), z], np.float32)
        if not collides(pos):
            return pos, math.degrees(math.atan2(lz - z, lx - x))
    return None


def place_title(place):
    """Display name of a place (English first, then Vietnamese, then the short code)."""
    return place.get("name_en") or place.get("name_vi") or place.get("short") or "?"


def find_place(places, name):
    """Find a place by its short code, English or Vietnamese name (case-insensitive)."""
    if not name:
        return None
    n = str(name).strip().lower()
    for p in places:
        if any(str(p.get(k, "")).strip().lower() == n for k in ("short", "name_en", "name_vi")):
            return p
    return None


def nearby_places(places, x, z, max_dist=60.0):
    """Places whose edge (centre distance minus radius) is within max_dist of (x, z), nearest first."""
    found = []
    for p in places:
        d = math.hypot(p["at"][0] - x, p["at"][1] - z) - float(p.get("radius", 10.0))
        if d <= max_dist:
            found.append((max(d, 0.0), p))
    found.sort(key=lambda item: item[0])
    return [p for _, p in found]


def place_label_lines(place):
    """Short two-line label shown under the crosshair: name, one-line description."""
    lines = [place_title(place)]
    if place.get("info"):
        lines.append(place["info"])
    return lines


def place_detail_lines(place):
    """Full description for the info panel (I key)."""
    lines = place_label_lines(place)
    if place.get("floors"):
        lines.append(f"Floors: {place['floors']}")
    lines += [str(d) for d in place.get("details", [])]
    return lines
