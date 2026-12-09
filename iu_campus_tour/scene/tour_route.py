import heapq
import math
from collections import defaultdict

import numpy as np

from scene.geometry2d import nearest_on_edges, point_in_edges

ALLOWED_KINDS = {"service", "footway", "path", "pedestrian", "residential", "cycleway", "unclassified", "track"}
KEY_DIGITS = 2

ROUTE_SPACING = 1.0
PUSH_SMOOTH_WINDOW = 4.0
SNAP_WARN_DISTANCE = 15.0
CLEARANCE_TOLERANCE = 0.25


def _key(p):
    return (round(float(p[0]), KEY_DIGITS), round(float(p[1]), KEY_DIGITS))


def build_graph(roads, allowed=ALLOWED_KINDS):
    adj = defaultdict(dict)
    for road in roads:
        if road.get("kind") not in allowed:
            continue
        keys = [_key(p) for p in road["points"]]
        for a, b in zip(keys, keys[1:]):
            if a == b:
                continue
            length = math.hypot(a[0] - b[0], a[1] - b[1])
            adj[a][b] = length
            adj[b][a] = length
    return adj


def snap_to_graph(adj, xz):
    px, pz = float(xz[0]), float(xz[1])
    best = (np.inf, None, None, None)
    for a, neighbours in adj.items():
        for b in neighbours:
            if a < b:
                abx, abz = b[0] - a[0], b[1] - a[1]
                t = ((px - a[0]) * abx + (pz - a[1]) * abz) / max(abx * abx + abz * abz, 1e-12)
                t = min(1.0, max(0.0, t))
                cx, cz = a[0] + t * abx, a[1] + t * abz
                dist = math.hypot(px - cx, pz - cz)
                if dist < best[0]:
                    best = (dist, a, b, (cx, cz))

    dist, a, b, closest = best
    node = _key(closest)
    if node not in adj:
        del adj[a][b]
        del adj[b][a]
        for end in (a, b):
            length = math.hypot(end[0] - node[0], end[1] - node[1])
            adj[node][end] = length
            adj[end][node] = length
    return node, dist


def shortest_path(adj, src, dst):
    dist, prev = {src: 0.0}, {}
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if u == dst:
            break
        if d > dist.get(u, np.inf):
            continue
        for v, length in adj[u].items():
            new_dist = d + length
            if new_dist < dist.get(v, np.inf):
                dist[v], prev[v] = new_dist, u
                heapq.heappush(heap, (new_dist, v))
    if dst not in dist:
        raise ValueError(f"No road connects {src} to {dst}")

    path, u = [dst], dst
    while u != src:
        u = prev[u]
        path.append(u)
    return path[::-1]


def resample(points, spacing, closed=True):
    P = np.asarray(points, dtype=np.float64)
    if closed:
        P = np.vstack([P, P[:1]])
    seg_len = np.hypot(*(P[1:] - P[:-1]).T)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cum[-1]
    n = max(int(round(total / spacing)), 3)
    s = np.linspace(0, total, n, endpoint=not closed)
    return np.stack([np.interp(s, cum, P[:, 0]), np.interp(s, cum, P[:, 1])], axis=1)


def smooth(points, window, spacing, closed=True):
    half = max(int(round(window / spacing)) // 2, 1)
    P = np.asarray(points, dtype=np.float64)
    out = np.zeros_like(P)
    if closed:
        for shift in range(-half, half + 1):
            out += np.roll(P, shift, axis=0)
        return out / (2 * half + 1)
    padded = np.vstack([np.repeat(P[:1], half, 0), P, np.repeat(P[-1:], half, 0)])
    for shift in range(2 * half + 1):
        out += padded[shift:shift + len(P)]
    return out / (2 * half + 1)


def _push_once(P, obstacles, clearance):
    moved = False
    for i in range(len(P)):
        x, z = P[i]
        for edges in obstacles:
            dist, cx, cz = nearest_on_edges(x, z, edges)
            inside = point_in_edges(x, z, edges)
            if inside or dist < clearance:
                vx, vz = (cx - x, cz - z) if inside else (x - cx, z - cz)
                length = math.hypot(vx, vz)
                if length < 1e-9:
                    vx, vz, length = 1.0, 0.0, 1.0
                x, z = cx + vx / length * clearance, cz + vz / length * clearance
                moved = True
        P[i] = (x, z)
    return moved


def push_from_obstacles(points, obstacles, clearance, passes=4, spacing=1.0):
    P = np.array(points, dtype=np.float64)
    for _ in range(passes):
        if not _push_once(P, obstacles, clearance):
            return P
        P = smooth(P, PUSH_SMOOTH_WINDOW, spacing)
    _push_once(P, obstacles, clearance)
    return P


def min_clearance(points, obstacles):
    best = np.inf
    for x, z in points:
        for edges in obstacles:
            dist, _, _ = nearest_on_edges(x, z, edges)
            best = min(best, -dist if point_in_edges(x, z, edges) else dist)
    return best


def _route_through_stops(adj, stops, snaps):
    route, marks, prev_node = [], [], None
    for i, stop in enumerate(stops):
        if "snap" in stop:
            node = snaps[i]
            if prev_node is not None:
                route += [np.array(p) for p in shortest_path(adj, prev_node, node)[1:]]
            else:
                route.append(np.array(node))
            marks.append(len(route) - 1)
            prev_node = node
        else:
            marks.append(len(route))
            route += [np.array(p, dtype=np.float64) for p in stop["free"]]
            prev_node = None

    first, last = stops[0], stops[-1]
    last_index = len(stops) - 1
    if "snap" in first and "snap" in last and snaps[0] != snaps[last_index]:
        route += [np.array(p) for p in shortest_path(adj, snaps[last_index], snaps[0])[1:-1]]
    return route, marks


def build_tour(roads, spec, obstacles, eye_height=1.7, waypoint_spacing=7.0):
    warnings = []
    adj = build_graph(roads)
    stops = spec["stops"]

    snaps = {}
    for i, stop in enumerate(stops):
        if "snap" in stop:
            node, dist = snap_to_graph(adj, stop["snap"])
            snaps[i] = node
            if dist > SNAP_WARN_DISTANCE:
                warnings.append(f"Stop '{stop.get('name', i)}' is {dist:.0f} m from the nearest road (check coordinates)")

    route, marks = _route_through_stops(adj, stops, snaps)

    R = np.array(route, dtype=np.float64)
    keep = [0] + [i for i in range(1, len(R)) if np.hypot(*(R[i] - R[i - 1])) > 1e-6]
    R = R[keep]

    spacing = ROUTE_SPACING
    dense = resample(R, spacing, closed=True)
    dense = smooth(dense, spec.get("corner_smoothing", 10.0), spacing, closed=True)
    clearance = float(spec.get("clearance", 2.0))
    dense = push_from_obstacles(dense, obstacles, clearance, spacing=spacing)
    achieved_clearance = min_clearance(dense[::2], obstacles)

    points = resample(dense, waypoint_spacing, closed=True)
    y = float(spec.get("eye_height", eye_height))
    waypoints = [(float(x), y, float(z)) for x, z in points]
    total = float(np.sum(np.hypot(*(np.roll(dense, -1, 0) - dense).T)))

    route_arr = np.array(route, dtype=np.float64)
    cum_route = np.concatenate([[0.0], np.cumsum(np.hypot(*(route_arr[1:] - route_arr[:-1]).T))])
    closing_length = float(np.hypot(*(route_arr[0] - route_arr[-1])))
    total_route = max(cum_route[-1] + closing_length, 1e-9)
    stop_progress = [
        (stop.get("name", f"Stop {i + 1}"), float(cum_route[min(marks[i], len(route_arr) - 1)] / total_route))
        for i, stop in enumerate(stops)
    ]

    if achieved_clearance < clearance - CLEARANCE_TOLERANCE:
        warnings.append(f"Route is {achieved_clearance:.2f} m from a wall (< {clearance} m desired); check the stops")
    return {"waypoints": waypoints, "length": total, "clearance": achieved_clearance, "stops": stop_progress,
            "warnings": warnings, "dense": dense}
