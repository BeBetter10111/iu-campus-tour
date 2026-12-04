import math

import numpy as np

from scene.data import load_json


def load_places(path):
    return load_json(path).get("places", []) if path.exists() else []


def place_in_view(places, pos, front, max_dist=120.0, slack_deg=5.0):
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



def place_title(place):
    return place.get("name_en") or place.get("name_vi") or place.get("short") or "?"


def find_place(places, name):
    if not name:
        return None
    n = str(name).strip().lower()
    for p in places:
        if any(str(p.get(k, "")).strip().lower() == n for k in ("short", "name_en", "name_vi")):
            return p
    return None


def nearby_places(places, x, z, max_dist=60.0):
    found = []
    for p in places:
        d = math.hypot(p["at"][0] - x, p["at"][1] - z) - float(p.get("radius", 10.0))
        if d <= max_dist:
            found.append((max(d, 0.0), p))
    found.sort(key=lambda item: item[0])
    return [p for _, p in found]


def place_label_lines(place):
    lines = [place_title(place)]
    if place.get("info"):
        lines.append(place["info"])
    return lines


def place_detail_lines(place):
    lines = place_label_lines(place)
    if place.get("floors"):
        lines.append(f"Floors: {place['floors']}")
    lines += [str(d) for d in place.get("details", [])]
    return lines
