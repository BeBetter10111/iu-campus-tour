import numpy as np

from graphics.extrude import signed_area
from scene.geometry2d import dist_points_edges, points_in_edges, rings_to_edges

TREE = "tree"
TREE_RADIUS = 2.0
TREE_CANOPY = 2.2
CHUNK = 400
ROAD_CHUNK = 300


DOOR_RADIUS = 3.2
DOOR_LANE_BACK = -0.5
DOOR_LANE_LENGTH = 9.0
DOOR_LANE_HALF_WIDTH = 2.0
SPAWN_CLEARANCE = 6.0


def _segments(edges_list):
    return np.vstack(edges_list) if edges_list else np.zeros((0, 4))


def _point_segment_dist(p, x0, z0, x1, z1):
    abx, abz = (x1 - x0)[None], (z1 - z0)[None]
    px, pz = p[:, :1], p[:, 1:]
    t = np.clip(((px - x0) * abx + (pz - z0) * abz) / np.maximum(abx ** 2 + abz ** 2, 1e-12), 0, 1)
    return np.sqrt((px - (x0 + t * abx)) ** 2 + (pz - (z0 + t * abz)) ** 2)


def dist_points_segments(P, segs):
    P = np.asarray(P, float).reshape(-1, 2)
    if len(segs) == 0:
        return np.full(len(P), np.inf)
    out = np.empty(len(P))
    for start in range(0, len(P), CHUNK):
        out[start:start + CHUNK] = dist_points_edges(P[start:start + CHUNK], segs)
    return out


class Constraints:

    def __init__(self, building_edges, road_segs, parking_edges, doors, tour_pts, spawn_xz=None, paved_edges=()):
        self.building_edges = building_edges
        self.all_walls = _segments(building_edges)
        self.road_segs = road_segs
        self.parking_edges = parking_edges
        self.doors = doors
        if tour_pts is not None and len(tour_pts):
            self.tour = np.asarray(tour_pts, float).reshape(-1, 2)
        else:
            self.tour = np.zeros((0, 2))
        self.spawn = spawn_xz
        self.paved_edges = list(paved_edges)

    def valid(self, P, wall=3.0, road=1.5, tour=3.0, parking=1.5, paved=0.4):
        P = np.asarray(P, float).reshape(-1, 2)
        ok = np.ones(len(P), bool)

        for edges in self.building_edges:
            ok &= ~points_in_edges(P, edges)
        ok &= dist_points_segments(P, self.all_walls) >= wall

        if len(self.road_segs):
            x0, z0, x1, z1, half_width = self.road_segs.T
            for start in range(0, len(P), ROAD_CHUNK):
                dist = _point_segment_dist(P[start:start + ROAD_CHUNK], x0, z0, x1, z1)
                ok[start:start + ROAD_CHUNK] &= (dist - half_width[None] >= road).all(axis=1)

        for edges in self.parking_edges:
            ok &= ~points_in_edges(P, edges)
            ok &= dist_points_segments(P, edges) >= parking
        for edges in self.paved_edges:
            ok &= ~points_in_edges(P, edges)
            ok &= dist_points_segments(P, edges) >= paved

        if len(self.tour):
            dist = np.sqrt(((P[:, None, :] - self.tour[None]) ** 2).sum(axis=2)).min(axis=1)
            ok &= dist >= tour

        for door_x, door_z, nx, nz in self.doors:
            rel = P - np.array([door_x, door_z])
            along = rel @ np.array([nx, nz])
            across = rel @ np.array([-nz, nx])
            near_door = np.hypot(rel[:, 0], rel[:, 1]) < DOOR_RADIUS
            in_lane = ((along >= DOOR_LANE_BACK) & (along <= DOOR_LANE_LENGTH)
                       & (np.abs(across) < DOOR_LANE_HALF_WIDTH))
            ok &= ~(near_door | in_lane)

        if self.spawn is not None:
            ok &= np.hypot(*(P - np.asarray(self.spawn)).T) >= SPAWN_CLEARANCE
        return ok


class Placer:

    def __init__(self, constraints, rng):
        self.c = constraints
        self.rng = rng
        self.pos = np.zeros((0, 2))
        self.rad = np.zeros(0)
        self.items = []

    def _free(self, p, r):
        if len(self.pos) == 0:
            return True
        return bool(np.all(np.hypot(*(self.pos - p).T) >= self.rad + r))

    def place(self, p, r, kind, source):
        self.pos = np.vstack([self.pos, p])
        self.rad = np.append(self.rad, r)
        self.items.append((float(p[0]), float(p[1]), kind, source))

    def add(self, cands, source, limit, **clear):
        cands = np.asarray(cands, float).reshape(-1, 2)
        if len(cands) == 0 or limit <= 0:
            return 0
        ok = self.c.valid(cands, **dict(clear, wall=max(clear.get("wall", 3.0), TREE_CANOPY)))
        placed = 0
        for p in cands[ok]:
            if self._free(p, TREE_RADIUS):
                self.place(p, TREE_RADIUS, TREE, source)
                placed += 1
                if placed >= limit:
                    break
        return placed


def _in_polygon_candidates(poly, n, rng):
    poly = np.asarray(poly, float)
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    P = rng.uniform(lo, hi, size=(n, 2))
    return P[points_in_edges(P, rings_to_edges([poly]))]


def road_side_points(roads, styles, spacing, bounds, hw_extra):
    x0, z0, x1, z1 = bounds
    out = []
    for road in roads:
        style = styles.get(road.get("kind"))
        if style is None or road["kind"] not in ("tertiary", "service", "residential", "unclassified"):
            continue
        pts = np.asarray(road["points"], float)
        inside = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > z0) & (pts[:, 1] < z1)
        if len(pts) < 2 or not inside.any():
            continue
        side_offset = style[1] / 2 + hw_extra
        seg = pts[1:] - pts[:-1]
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        total = seg_len.sum()
        if total < spacing:
            continue
        cum = np.concatenate([[0], np.cumsum(seg_len)])
        for s in np.arange(spacing / 2, total, spacing):
            i = min(int(np.searchsorted(cum, s) - 1), len(seg) - 1)
            t = (s - cum[i]) / max(seg_len[i], 1e-9)
            center = pts[i] + seg[i] * t
            normal = np.array([-seg[i][1], seg[i][0]]) / max(seg_len[i], 1e-9)
            for side in (1, -1):
                out.append(center + side * normal * side_offset)
    return np.array(out).reshape(-1, 2)


def generate_vegetation(spec, constraints, roads, road_styles, bounds, existing_trees=(), seed=None):
    seed = spec.get("seed", 42) if seed is None else seed
    rng = np.random.default_rng(seed)
    placer = Placer(constraints, rng)
    stats = {}

    osm = np.asarray(existing_trees, float).reshape(-1, 2)
    inside = np.zeros(len(osm), bool)
    for edges in constraints.building_edges:
        inside |= points_in_edges(osm, edges)
    wall_dist = dist_points_segments(osm, constraints.all_walls)
    for p, is_inside, dist in zip(osm, inside, wall_dist):
        if not is_inside and dist >= TREE_CANOPY:
            placer.place(p, TREE_RADIUS, TREE, "osm")
    stats["osm"] = len(placer.items)

    for zone in spec.get("tree_zones", []):
        poly = np.asarray(zone["polygon"], float)
        area = abs(signed_area(poly))
        target = int(round(float(zone.get("density", 3.0)) * area / 100.0))
        cands = _in_polygon_candidates(poly, max(target * 80, 400), rng)
        source = "zone:" + zone.get("name", "?")
        n = placer.add(cands, source, target,
                       wall=zone.get("wall_clearance", 0.8), road=zone.get("road_clearance", 1.0),
                       tour=zone.get("tour_clearance", 1.8))
        stats["zone:" + zone.get("name", "?")] = n

    street = spec.get("street_trees", {})
    if street.get("enabled", True):
        x0, z0, x1, z1 = bounds
        margin = float(street.get("margin", 40.0))
        cands = road_side_points(roads, road_styles, float(street.get("spacing", 14.0)),
                                 (x0 - margin, z0 - margin, x1 + margin, z1 + margin),
                                 float(street.get("offset", 2.4)))
        cands = cands[rng.permutation(len(cands))] if len(cands) else cands
        stats["street"] = placer.add(cands, "street", int(street.get("max", 120)),
                                     wall=4.0, road=1.2, tour=2.5)

    perimeter = spec.get("perimeter", {})
    if perimeter.get("enabled", True):
        x0, z0, x1, z1 = bounds
        margin = float(perimeter.get("margin", 90.0))
        count = int(perimeter.get("count", 220))
        cands = rng.uniform((x0 - margin, z0 - margin), (x1 + margin, z1 + margin), size=(count * 40, 2))
        wall_dist = dist_points_segments(cands, constraints.all_walls)
        falloff = float(perimeter.get("falloff", 60.0))
        keep = rng.random(len(cands)) < np.exp(-np.maximum(wall_dist - 6.0, 0.0) / falloff)
        stats["perimeter"] = placer.add(cands[keep], "perimeter", count,
                                        wall=float(perimeter.get("wall_clearance", 5.0)), road=1.8, tour=3.0)

    return [(x, z, kind) for x, z, kind, _ in placer.items], stats
