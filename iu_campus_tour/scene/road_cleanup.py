import numpy as np

from scene.geometry2d import point_in_edges, rings_to_edges
from scene.tour_route import _key, build_graph


def apply_road_edits(roads, edits):
    if not edits:
        return list(roads), {"removed": 0, "replaced": 0, "added": 0}
    remove = set(edits.get("remove", []))
    replace = edits.get("replace", {})
    out, report = [], {"removed": 0, "replaced": 0, "added": 0}
    for road in roads:
        road_id = road.get("id")
        if road_id in remove:
            report["removed"] += 1
            continue
        if road_id in replace:
            road = {**road, **replace[road_id]}
            report["replaced"] += 1
        out.append(road)
    for road in edits.get("add", []):
        out.append({"name": "", **road})
        report["added"] += 1
    return out, report


def _polyline_len(P):
    P = np.asarray(P, float)
    return float(np.hypot(*(P[1:] - P[:-1]).T).sum()) if len(P) > 1 else 0.0


def _seg_params(a, b, edges):
    r = b - a
    x0, z0, x1, z1 = edges.T
    sx, sz = x1 - x0, z1 - z0
    denom = r[0] * sz - r[1] * sx
    ok = np.abs(denom) > 1e-12
    denom = np.where(ok, denom, 1.0)
    wx, wz = x0 - a[0], z0 - a[1]
    t = (wx * sz - wz * sx) / denom
    u = (wx * r[1] - wz * r[0]) / denom
    hit = ok & (t > 1e-9) & (t < 1 - 1e-9) & (u >= 0) & (u <= 1)
    return t[hit]


def _dist_to_polyline(p, P):
    a, b = P[:-1], P[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    closest = a + ab * t[:, None]
    return float(np.hypot(*(p - closest).T).min())


def clip_roads_to_buildings(roads, building_rings, min_len=3.0, connect_tol=1.5):
    edge_sets = [rings_to_edges([ring]) for ring in building_rings]
    edge_sets = [e for e in edge_sets if len(e)]
    if not edge_sets:
        return list(roads), {"cut": 0, "dropped": 0}

    def inside(p):
        return any(point_in_edges(float(p[0]), float(p[1]), e) for e in edge_sets)

    polylines = [np.asarray(road["points"], float) for road in roads]
    out, report = [], {"cut": 0, "dropped": 0}
    for idx, (road, P) in enumerate(zip(roads, polylines)):
        if len(P) < 2:
            out.append(road)
            continue
        crossings = [np.sort(np.concatenate([_seg_params(a, b, e) for e in edge_sets]))
                     for a, b in zip(P[:-1], P[1:])]
        if not any(len(c) for c in crossings) and not any(inside(p) for p in P):
            out.append(road)
            continue

        pieces, current, current_start_cut = [], [], False
        for (a, b), ts in zip(zip(P[:-1], P[1:]), crossings):
            cuts = [0.0] + list(ts) + [1.0]
            for t0, t1 in zip(cuts[:-1], cuts[1:]):
                if t1 - t0 < 1e-9:
                    continue
                p0, p1 = a + (b - a) * t0, a + (b - a) * t1
                if inside((p0 + p1) / 2):
                    if current:
                        pieces.append((current, current_start_cut, True))
                        current = []
                    continue
                if not current:
                    current, current_start_cut = [p0], t0 > 0.0 or (len(pieces) > 0 or inside(p0))
                current.append(p1)
        if current:
            pieces.append((current, current_start_cut, False))

        if len(pieces) == 1 and not pieces[0][1] and not pieces[0][2]:
            out.append(road)
            continue
        report["cut"] += 1
        others = [Q for j, Q in enumerate(polylines) if j != idx and len(Q) > 1]

        def joined(p):
            return any(_dist_to_polyline(p, Q) <= connect_tol for Q in others)

        for k, (points, start_cut, end_cut) in enumerate(pieces):
            points = np.asarray(points, float)
            free_ends = ([points[0]] if not start_cut else []) + ([points[-1]] if not end_cut else [])
            if _polyline_len(points) < min_len or not any(joined(p) for p in free_ends):
                report["dropped"] += 1
                continue
            out.append({**road, "id": f"{road.get('id', '?')}#{k}",
                        "points": [[float(x), float(z)] for x, z in points]})
    return out, report


def _resample(P, step):
    seg = P[1:] - P[:-1]
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    s = np.unique(np.concatenate([np.arange(0.0, cum[-1], step), cum]))
    i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    t = (s - cum[i]) / np.maximum(seg_len[i], 1e-12)
    return s, P[i] + seg[i] * t[:, None], cum


def _slice(P, cum, s0, s1):
    def at(s):
        i = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(P) - 2))
        t = (s - cum[i]) / max(cum[i + 1] - cum[i], 1e-12)
        return P[i] + (P[i + 1] - P[i]) * t
    inner = [P[i] for i in range(len(P)) if s0 < cum[i] < s1]
    return np.array([at(s0)] + inner + [at(s1)])


def _end_dir(P, at_start):
    d = (P[1] - P[0]) if at_start else (P[-2] - P[-1])
    return d / max(np.hypot(*d), 1e-12)


def split_at_junctions(roads, widths, marked_kinds, vehicle_kinds, step=0.5, pad=1.5, min_marked=6.0):
    vehicle_roads = [(i, np.asarray(r["points"], float), widths[r["kind"]] / 2)
                     for i, r in enumerate(roads) if r.get("kind") in vehicle_kinds and len(r["points"]) > 1]

    ends = {}
    for i, P, _ in vehicle_roads:
        for at_start in (True, False):
            key = tuple(np.round(P[0 if at_start else -1], 1))
            ends.setdefault(key, []).append((i, _end_dir(P, at_start)))

    def continuation(i, j):
        for meeting in ends.values():
            ids = [k for k, _ in meeting]
            if len(meeting) == 2 and set(ids) == {i, j}:
                (_, d1), (_, d2) = meeting
                if float(d1 @ d2) < -0.85:
                    return True
        return False

    result = {}
    for i, P, half_width in vehicle_roads:
        if roads[i]["kind"] not in marked_kinds:
            continue
        s, samples, cum = _resample(P, step)
        seg_index = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(P) - 2)
        tangents = P[seg_index + 1] - P[seg_index]
        tangents /= np.maximum(np.hypot(tangents[:, 0], tangents[:, 1]), 1e-12)[:, None]

        plain = np.zeros(len(samples), bool)
        for j, Q, other_half_width in vehicle_roads:
            if j == i or continuation(i, j):
                continue
            reach = half_width + other_half_width
            lo = Q.min(0) - half_width - other_half_width
            hi = Q.max(0) + half_width + other_half_width
            near = ((samples[:, 0] > lo[0]) & (samples[:, 0] < hi[0])
                    & (samples[:, 1] > lo[1]) & (samples[:, 1] < hi[1]))
            if not near.any():
                continue
            a, b = Q[:-1], Q[1:]
            ab = b - a
            for k in np.nonzero(near)[0]:
                t = np.clip(((samples[k] - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
                dist = np.hypot(*(samples[k] - (a + ab * t[:, None])).T)
                m = int(np.argmin(dist))
                if dist[m] >= reach:
                    continue
                other_dir = ab[m] / max(np.hypot(*ab[m]), 1e-12)
                cos = abs(float(other_dir @ tangents[k]))
                if cos > 0.94 and dist[m] > max(half_width, other_half_width):
                    continue
                if dist[m] < other_half_width + half_width * cos + 0.3:
                    plain[k] = True
        if not plain.any():
            continue

        grown = np.zeros_like(plain)
        for k in np.nonzero(plain)[0]:
            grown |= np.abs(s - s[k]) <= pad
        plain = grown

        runs, run_start = [], 0
        for k in range(1, len(s) + 1):
            if k == len(s) or plain[k] != plain[run_start]:
                runs.append([s[run_start], s[k - 1] if k == len(s) else s[k], bool(plain[run_start])])
                run_start = k
        for run in runs:
            if not run[2] and run[1] - run[0] < min_marked:
                run[2] = True
        merged = []
        for run in runs:
            if merged and merged[-1][2] == run[2]:
                merged[-1][1] = run[1]
            else:
                merged.append(list(run))
        result[i] = [(_slice(P, cum, a, b), is_plain) for a, b, is_plain in merged if b - a > 1e-6]
    return result


CROSSING_WIDTH = 3.0
CROSSING_INSET = 0.35
# A walk node this close (metres) to a road's centre line stands on it.
ON_LINE = 0.05
# A walk neighbour at least this far (metres) off the centre line is on one side of the road.
SIDE_MIN = 0.5
# Gap (metres) between a crosswalk's stripes and the edge of a road crossing its street at a junction.
JUNCTION_SETBACK = 1.0
# A junction this close (metres) to a street's centre line stands on that street.
JUNCTION_ON_LINE = 0.5


def _crossing(p, street_dir, half_width, kind):
    normal = np.array([-street_dir[1], street_dir[0]])
    half_u = max(half_width - CROSSING_INSET, 0.5)
    half_v = CROSSING_WIDTH / 2
    quad = []
    for cu, cv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        q = p + normal * (cu * half_u) + street_dir * (cv * half_v)
        # Texture u runs along the road, so the stripes repeat along it.
        quad.append((float(q[0]), float(q[1]), cv * half_v, cu * half_u))
    return {"at": (float(p[0]), float(p[1])), "dir": (float(street_dir[0]), float(street_dir[1])),
            "half_width": float(half_width), "half_len": half_v, "kind": kind, "quad": quad}


# Crosswalks wherever the walking network (walk_kinds) crosses a car road, through the middle of an
# edge or at a shared node with walkways on both sides; a walkway that only ends at a road is none.
def find_crossings(roads, widths, car_kinds, walk_kinds, merge_dist=4.0):
    walk = build_graph(roads, allowed=walk_kinds)
    kind_of = {}
    for road in roads:
        if road.get("kind") in walk_kinds:
            keys = [_key(p) for p in road["points"]]
            for a, b in zip(keys, keys[1:]):
                kind_of[(a, b)] = kind_of[(b, a)] = road["kind"]
    edges = [(a, b) for a in walk for b in walk[a] if a < b]
    if not edges:
        return []
    starts = np.array([a for a, _ in edges], float)
    ends = np.array([b for _, b in edges], float)
    nodes = list(walk)
    node_xy = np.array(nodes, float)
    found = []
    for road in roads:
        kind = road.get("kind")
        if kind not in car_kinds or len(road["points"]) < 2:
            continue
        half_width = widths[kind] / 2
        S = np.asarray(road["points"], float)
        for c, d in zip(S[:-1], S[1:]):
            seg_len = float(np.hypot(*(d - c)))
            if seg_len < 1e-9:
                continue
            u = (d - c) / seg_len
            n = np.array([-u[1], u[0]])
            points = []
            # Walk edges with their ends on opposite sides of the centre line.
            side_a, side_b = (starts - c) @ n, (ends - c) @ n
            for i in np.nonzero(side_a * side_b < 0.0)[0]:
                # Walkers on a road of this same kind meet it at a junction, not a crosswalk.
                if kind_of.get(edges[i]) == kind:
                    continue
                p = starts[i] + (ends[i] - starts[i]) * (side_a[i] / (side_a[i] - side_b[i]))
                if -1e-6 <= (p - c) @ u <= seg_len + 1e-6:
                    points.append(p)
            # Walk nodes on the centre line with walkways leaving to both sides.
            off, along = (node_xy - c) @ n, (node_xy - c) @ u
            for j in np.nonzero((np.abs(off) < ON_LINE) & (along >= -1e-6) & (along <= seg_len + 1e-6))[0]:
                node, sides = nodes[j], set()
                for other in walk[node]:
                    side = (np.asarray(other, float) - c) @ n
                    if kind_of.get((node, other)) != kind and abs(side) > SIDE_MIN:
                        sides.add(side > 0.0)
                if len(sides) == 2:
                    points.append(node_xy[j])
            for p in points:
                # One crosswalk per spot, even where a road is split into several ways there.
                if any(np.hypot(p[0] - f["at"][0], p[1] - f["at"][1]) < merge_dist
                       and abs(u @ np.asarray(f["dir"])) > 0.7 for f in found):
                    continue
                found.append(_crossing(p, u, half_width, kind))
    return _set_back_from_junctions(found, roads, widths, car_kinds)


# The point distance metres from start along the street through next, keeping as straight as the
# roads allow at each node, and the street's direction there.
def _along_street(graph, start, next_node, distance):
    a, b = np.asarray(start, float), np.asarray(next_node, float)
    prev, node = start, next_node
    while True:
        seg = b - a
        seg_len = float(np.hypot(*seg))
        direction = seg / max(seg_len, 1e-12)
        if distance <= seg_len:
            return a + direction * distance, direction
        onward = [m for m in graph[node] if m != prev]
        if not onward:
            return b, direction
        distance -= seg_len
        nxt = max(onward, key=lambda m: (np.asarray(m, float) - b) @ direction
                  / max(float(np.hypot(*(np.asarray(m, float) - b))), 1e-12))
        prev, node, a, b = node, nxt, b, np.asarray(nxt, float)


# A crosswalk whose stripes reach into a junction moves out along a street arm until they clear the
# roads crossing there; "from" keeps the spot walkers used to cross at.
def _set_back_from_junctions(crossings, roads, widths, car_kinds):
    car = build_graph(roads, allowed=car_kinds)
    kind_of = {}
    for road in roads:
        if road.get("kind") in car_kinds:
            keys = [_key(p) for p in road["points"]]
            for a, b in zip(keys, keys[1:]):
                kind_of[(a, b)] = kind_of[(b, a)] = road["kind"]
    junctions = [node for node in car if len(car[node]) >= 3]
    out = []
    for crossing in crossings:
        p, u = np.asarray(crossing["at"]), np.asarray(crossing["dir"])
        n = np.array([-u[1], u[0]])
        moved = None
        for j in junctions:
            jp = np.asarray(j, float)
            along = float((p - jp) @ u)
            if abs(float((p - jp) @ n)) > JUNCTION_ON_LINE or abs(along) > 20.0:
                continue
            arms, crossing_halves = [], []
            for m in car[j]:
                arm = np.asarray(m, float) - jp
                arm_len = float(np.hypot(*arm))
                if arm_len < 1e-9:
                    continue
                if abs(arm @ u) / arm_len >= 0.7:
                    arms.append((arm / arm_len, m))
                else:
                    crossing_halves.append(widths[kind_of[(j, m)]] / 2)
            if not crossing_halves or not arms:
                continue
            need = max(crossing_halves) + JUNCTION_SETBACK + crossing["half_len"]
            if abs(along) >= need:
                continue
            # Keep to the side it was on if that clears every other junction too, else go where it
            # is farthest from them.
            def clearance(arm):
                spot = _along_street(car, j, arm[1], need)[0]
                return min((float(np.hypot(*(spot - np.asarray(o, float)))) for o in junctions if o != j),
                           default=np.inf)
            same_side = [a for a in arms if abs(along) > 0.1 and (a[0] @ u) * along > 0.0]
            clear = [a for a in same_side if clearance(a) >= need]
            arm = clear[0] if clear else max(arms, key=clearance)
            moved, arm_dir = _along_street(car, j, arm[1], need)
            street_dir = arm_dir if arm_dir @ u > 0.0 else -arm_dir
            break
        if moved is None:
            out.append(crossing)
            continue
        # Two crosswalks from one junction can land on the same arm.
        if any(np.hypot(*(moved - np.asarray(o["at"]))) < 1.0 for o in out):
            continue
        record = _crossing(moved, street_dir, crossing["half_width"], crossing["kind"])
        # Still over the old spot: walkers cross on the stripes as they are.
        if np.hypot(*(moved - p)) > record["half_len"]:
            record["from"] = crossing["at"]
        out.append(record)
    return out
