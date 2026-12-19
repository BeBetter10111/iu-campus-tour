import math

import numpy as np

import config
from graphics.extrude import extrude_arrays, signed_area
from graphics.facade_decor import facade_panel
from graphics.fence import fence_for_polygon, gates_from_roads, oriented_box, perimeter_fence, PERIMETER_HEIGHT
from graphics.furniture import place_benches, benches_mesh
from graphics.mesh import Mesh, create_box
from graphics.procedural_textures import (facade_texture, window_layout, ground_texture as make_ground_texture,
                                          vegetation_textures,
                                          FLOOR_H, TILE_W, GRASS_TILE, ASPHALT_TILE, PAVING_TILE,
                                          CONCRETE_TILE, MARKED_TILE, GRAVEL_TILE)
from graphics.roads import polyline_strip, polygon_flat, merge_meshes, quad_flat
from graphics.stairs import Stair, stairs_mesh
from graphics.vegetation import build_plants
from scene.data import load_json
from scene.airplane import Airplane
from scene.geometry2d import rings_to_edges, circle_hits_rings
from scene.landscape import Constraints, generate_vegetation
from scene.road_cleanup import apply_road_edits, clip_roads_to_buildings, find_crossings
from scene.scene import Scene, SceneObject
from scene.street_lamps import add_street_lamps, place_lamps
from scene.traffic import PED_KINDS, roof_columns

DATA_DIR = config.DATA_DIR
ROAD_Y = 0.030
ROAD_WIDTHS = {"tertiary": 8.5, "tertiary_link": 5.5, "residential": 6.5, "unclassified": 5.5, "service": 5.5,
               "track": 3.5, "cycleway": 3.0, "pedestrian": 4.5, "footway": 2.8, "path": 2.2,
               "platform": 3.0}
# Just under car roads (and their 0-0.002 jitter) so roads cover footways where they cross.
FOOT_Y = ROAD_Y - 0.003
_MARKED = ("asphalt_marked", MARKED_TILE, True, ROAD_Y)
_PLAIN = ("asphalt", ASPHALT_TILE, False, ROAD_Y)
_PAVED = ("paving", PAVING_TILE, False, FOOT_Y)
_GRAVEL = ("gravel", GRAVEL_TILE, False, FOOT_Y)
# kind -> (texture, tile, full_width, y)
ROAD_LOOKS = {"tertiary": _MARKED, "residential": _MARKED, "unclassified": _MARKED,
              "tertiary_link": _PLAIN, "service": _PLAIN,
              "footway": _PAVED, "pedestrian": _PAVED, "platform": _PAVED,
              "cycleway": ("cycleway", ASPHALT_TILE, False, FOOT_Y),
              "path": _GRAVEL, "track": _GRAVEL}
ROAD_STYLE = {kind: (ROAD_LOOKS[kind][0], width, ROAD_LOOKS[kind][3], ROAD_LOOKS[kind][1], ROAD_LOOKS[kind][2])
              for kind, width in ROAD_WIDTHS.items()}
VEHICLE_KINDS = {"tertiary", "tertiary_link", "residential", "unclassified", "service"}
# Every road or footpath crossing the boundary is a gate; bus platforms are not paths.
GATE_KINDS = set(ROAD_WIDTHS) - {"platform"}

# Above car roads and their 0-0.002 jitter.
CROSSWALK_Y = ROAD_Y + 0.004
PARKING_Y = 0.026
ASPHALT_AREA_Y = 0.028
PAVED_Y = 0.070

ROAD_MARGIN = 300.0
RAISED_MIN = 2.5
ROOF_ONLY_KINDS = {"roof", "carport", "canopy"}
SPAWN_CLEARANCE = 6.0
ROOF_ONLY_HEIGHT = 3.5
SMALL_BUILDING_AREA = 40.0
LAMP_AREA_MARGIN = 120.0
MINIMAP_MARGIN = 40.0
VEGETATION_MARGIN = 150.0
FENCE_LOOK = dict(cast_shadow=False, specular=0.2, shininess=24.0)
GROUND_LOOK = dict(specular=0.02, shininess=8.0)


def _norm(s):
    return " ".join(str(s).casefold().split())


def _empty_overrides():
    return {"by_name": {}, "by_id": {}, "extra_buildings": []}


def load_overrides(path):
    raw = load_json(path)
    return {"by_name": {_norm(k): v for k, v in raw.get("by_name", {}).items()},
            "by_id": raw.get("by_id", {}),
            "extra_buildings": raw.get("extra_buildings", [])}


def _polygon_area(ring):
    return abs(signed_area(ring))


def resolve_style(b, overrides):
    kind = (b.get("kind") or "yes").lower()
    name = b.get("name") or ""
    building_id = b.get("id", "")
    by_name = overrides["by_name"]
    by_id = overrides["by_id"].get(building_id, {})

    style = dict(by_name.get(_norm(b["name_en"]), {})) if b.get("name_en") else {}
    style.update(by_name.get(_norm(name), {}))
    doors = list(style.get("doors", [])) + list(by_id.get("doors", []))
    style.update(by_id)

    roof_only = style.get("roof_only", kind in ROOF_ONLY_KINDS)
    folded_name = name.casefold()
    under_construction = "xây dựng" in folded_name or "construction" in folded_name or kind == "construction"

    levels = style.get("levels") or b.get("levels")
    height = style.get("height") or b.get("height")
    if height is None:
        if roof_only:
            height = ROOF_ONLY_HEIGHT
        else:
            if levels is None:
                if under_construction:
                    levels = 3
                else:
                    levels = 1 if _polygon_area(b["outer"]) < SMALL_BUILDING_AREA else 2
            height = float(levels) * FLOOR_H
    if levels is None:
        levels = max(1, round(height / FLOOR_H))

    if style.get("min_height"):
        base = float(style["min_height"])
    else:
        base = float(style.get("min_levels") or 0) * FLOOR_H
    base = min(base, float(height) - 0.5) if base else 0.0

    return {
        "levels": levels, "height": float(height), "base": base,
        "facade": style.get("facade") or ("concrete" if under_construction else "plain"),
        "facade_by_side": style.get("facade_by_side"),
        "facade_zones": style.get("facade_zones") or [],
        "decor": style.get("decor") or [],
        "roof_only": bool(roof_only),
        "lift": float(style.get("lift", 0.0)),
        "plinth": style.get("plinth"),
        "ground_facade": style.get("ground_facade"),
        "doors": doors,
        "collidable": bool(style.get("collidable", not roof_only)),
        "skip": bool(style.get("skip", False)),
    }


def _has_plinth(st):
    if st["lift"] <= 0:
        return False
    if st["plinth"] is not None:
        return st["plinth"]
    return st["base"] == 0 and not st["roof_only"]


def _obj(geometry, texture, collidable=False, specular=0.10, **kw):
    mesh = geometry if isinstance(geometry, Mesh) else Mesh(*geometry)
    return SceneObject(mesh, texture, collidable=collidable, specular=specular, **kw)


def find_spawn(data, collider_edges):
    pts = np.array([p for b in data["buildings"] for p in b["outer"]], dtype=np.float64)
    if len(pts) == 0:
        return (0.0, 15.0), -90.0
    cx, cz = (pts.min(axis=0) + pts.max(axis=0)) / 2
    start = np.array([cx, pts[:, 1].max() + 10.0])
    candidates = [start] + [start + radius * np.array([math.cos(angle), math.sin(angle)])
                            for radius in np.arange(6.0, 400.0, 6.0)
                            for angle in np.radians(np.arange(0, 360, 20))]
    for candidate in candidates:
        if not any(circle_hits_rings(candidate[0], candidate[1], SPAWN_CLEARANCE, e) for e in collider_edges):
            yaw = math.degrees(math.atan2(cz - candidate[1], cx - candidate[0]))
            return (float(candidate[0]), float(candidate[1])), yaw
    return (float(start[0]), float(start[1])), -90.0


def effective_road_styles(landscape):
    styles = dict(ROAD_STYLE)
    for kind, width in (landscape or {}).get("road_widths", {}).items():
        if kind in styles:
            style = styles[kind]
            styles[kind] = (style[0], float(width), *style[2:])
    return styles


def _inside(pts, bounds):
    x0, z0, x1, z1 = bounds
    return any(x0 <= p[0] <= x1 and z0 <= p[1] <= z1 for p in pts)


def road_segments(roads, styles, bounds):
    rows = []
    for road in roads:
        style = styles.get(road.get("kind"))
        if style is not None and _inside(road["points"], bounds):
            pts = road["points"]
            rows += [[a[0], a[1], b[0], b[1], style[1] / 2] for a, b in zip(pts, pts[1:])]
    return np.array(rows, dtype=np.float64).reshape(-1, 5)


def add_ground_layers(scene, data, bounds, styles=None, extra_concrete=(), extra_paving=(), extra_asphalt=()):
    styles = styles or ROAD_STYLE
    groups, count = {}, 0

    def add(tex_kind, part, counted=True):
        nonlocal count
        if part is not None:
            groups.setdefault(tex_kind, []).append(part)
            count += counted

    roads = [r for r in data.get("roads", []) if r.get("kind") in styles and _inside(r["points"], bounds)]
    for k, road in enumerate(roads):
        tex_kind, width, y, tile, full_width = styles[road["kind"]]
        pts = road["points"]
        dy = 0.001 * (k % 3)
        closed = len(pts) > 3 and pts[0] == pts[-1]
        add(tex_kind, polyline_strip(pts, width, y + dy, tile, full_width=full_width, closed=closed))
    widths = {kind: style[1] for kind, style in styles.items()}
    for crossing in find_crossings(roads, widths, VEHICLE_KINDS, PED_KINDS):
        add("crossing", quad_flat(crossing["quad"], CROSSWALK_Y), counted=False)

    osm_parking = [pk["ring"] for pk in data.get("parking", []) if _inside(pk["ring"], bounds)]
    for ring in osm_parking + list(extra_concrete):
        add("concrete", polygon_flat(ring, PARKING_Y, CONCRETE_TILE))
    for ring in extra_paving:
        add("paving", polygon_flat(ring, PAVED_Y, PAVING_TILE))
    for ring in extra_asphalt:
        add("asphalt", polygon_flat(ring, ASPHALT_AREA_Y, ASPHALT_TILE))

    for tex_kind, parts in groups.items():
        scene.add(_obj(merge_meshes(parts), make_ground_texture(tex_kind), cast_shadow=False, **GROUND_LOOK))
    return count, len(groups)


def ray_road_hit(origin, n, segs, max_len):
    best = None
    for x0, z0, x1, z1, half_width in segs:
        e = np.array([x1 - x0, z1 - z0])
        seg_len = float(np.hypot(*e))
        denom = n[0] * e[1] - n[1] * e[0]
        if seg_len < 1e-6 or abs(denom) < 1e-9:
            continue
        w = np.array([x0 - origin[0], z0 - origin[1]])
        t = (w[0] * e[1] - w[1] * e[0]) / denom
        u = (w[0] * n[1] - w[1] * n[0]) / denom
        if t > 0 and 0.0 <= u <= 1.0 and t <= max_len:
            e_unit = e / seg_len
            cos_angle = abs(float(n @ np.array([-e_unit[1], e_unit[0]])))
            to_edge = t - half_width / max(cos_angle, 0.3)
            if best is None or to_edge < best:
                best = to_edge
    return best


def door_frame(door, door_h=2.7, jamb=0.12, depth=0.18, lift=0.0):
    cx, cz = door["at"]
    nx, nz = door["normal"]
    along_wall = np.array([nz, -nx])
    angle = float(np.arctan2(along_wall[1], along_wall[0]))
    width = door["width"]
    parts = []
    for side in (-1, 1):
        c = np.array([cx, cz]) + along_wall * side * (width / 2 + jamb / 2)
        parts.append(oriented_box(c[0], c[1], lift, lift + door_h, jamb, depth, angle))
    parts.append(oriented_box(cx, cz, lift + door_h, lift + door_h + 0.14, width + 2 * jamb, depth, angle))
    return parts


def _manual_building(i, b):
    return {"id": b.get("id", f"manual/{i}"), "name": b.get("name", ""), "name_en": "", "kind": b.get("kind", "yes"),
            "levels": None, "height": None, "holes": b.get("holes", []), "outer": b["outer"]}


def _clean_roads(data, active, overrides, landscape):
    roads, _ = apply_road_edits(data.get("roads", []), landscape.get("road_edits"))
    if landscape.get("clip_roads_to_buildings", True):
        rings = []
        for b in active:
            style = resolve_style(b, overrides)
            if not style["roof_only"] and style["base"] < RAISED_MIN:
                rings.append(b["outer"])
        roads, _ = clip_roads_to_buildings(roads, rings)
    return {**data, "roads": roads}


class _Acc:

    def __init__(self):
        self.report = []
        self.n_walls = 0
        self.collider_edges = []
        self.obstacle_edges = []
        self.footprints = []
        self.door_points = []
        self.frame_parts = []
        self.stairs = []
        self.door_stairs = []
        self.asphalt = []


def zone_kind_fn(zones):
    if not zones:
        return None

    def kind_of_edge(p0, p1, _n):
        mx, mz = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        for zone in zones:
            x0, z0, x1, z1 = zone["box"]
            if x0 <= mx <= x1 and z0 <= mz <= z1:
                return zone["kind"]
        return None

    return kind_of_edge


def _add_decor(scene, b, st, item, roof_tex):
    kind, lift = item.get("kind", "iu_tower"), st["lift"]
    if item.get("type") == "crown":
        crown_height = float(item.get("height", FLOOR_H))
        geo = extrude_arrays(item["outer"], None, st["height"] + crown_height, TILE_W, FLOOR_H, default_kind=kind,
                             base=st["height"], lift=lift, plinth=False)
        for wall_kind, mesh in geo["walls"].items():
            scene.add(_obj(mesh, facade_texture(wall_kind), specular=0.12))
        scene.add(_obj(geo["roof"], roof_tex, specular=0.05))
    else:
        y0, y1 = (float(y) for y in item["y"])
        uv_size = (float(item.get("uv_width", FLOOR_H)), FLOOR_H) if item.get("uv") == "world" else None
        mesh = facade_panel(b["outer"], item["at"], float(item["width"]), y0 + lift, y1 + lift,
                            depth=float(item.get("depth", 0.12)), uv_size=uv_size, v_base=lift)
        scene.add(_obj(mesh, facade_texture(kind), specular=float(item.get("specular", 0.12))))


def _add_building(scene, b, st, acc, roof_tex):
    try:
        geo = extrude_arrays(b["outer"], b.get("holes"), st["height"], TILE_W, FLOOR_H,
                             kind_of_side=st["facade_by_side"], kind_of_edge=zone_kind_fn(st["facade_zones"]),
                             default_kind=st["facade"],
                             roof_only=st["roof_only"], base=st["base"],
                             ground_kind=st["ground_facade"], doors=st["doors"],
                             lift=st["lift"], plinth=st["plinth"], recess=window_layout)
    except ValueError:
        return
    label = b.get("name") or b.get("id")
    edges = rings_to_edges([b["outer"]] + list(b.get("holes") or []))
    acc.footprints.append(edges)
    if st["base"] < RAISED_MIN and not st["roof_only"]:
        acc.obstacle_edges.append(edges)

    outer = np.array(b["outer"])
    xs, zs = outer[:, 0], outer[:, 1]
    for k, (kind, mesh) in enumerate(geo["walls"].items()):
        obj = _obj(mesh, facade_texture(kind), collidable=st["collidable"] and k == 0, specular=0.12)
        if obj.collidable:
            bottom = st["base"] + (st["lift"] if st["base"] else 0.0)
            obj.aabb_min = np.array([xs.min(), bottom, zs.min()], dtype=np.float32)
            obj.aabb_max = np.array([xs.max(), st["height"] + st["lift"], zs.max()], dtype=np.float32)
            obj.footprint_edges = edges
            acc.collider_edges.append(edges)
        scene.add(obj)
        acc.n_walls += 1

    scene.add(_obj(geo["roof"], roof_tex, specular=0.05))
    for item in st["decor"]:
        try:
            _add_decor(scene, b, st, item, roof_tex)
        except (ValueError, KeyError) as e:
            acc.report.append(f"  {label}: decor {item.get('type', 'panel')}/{item.get('kind')} skipped: {e}")
    if geo["bottom"] is not None:
        scene.add(_obj(geo["bottom"], roof_tex, specular=0.02))

    _add_doors(st, geo, acc)


def _add_doors(st, geo, acc):
    ok_doors = [d for d in geo["doors"] if d.get("ok")]
    for door in ok_doors:
        acc.door_points.append((door["at"][0], door["at"][1], door["normal"][0], door["normal"][1]))
        acc.frame_parts += door_frame(door, lift=st["lift"])
        spec = door.get("spec") or {}
        stair = None
        if _has_plinth(st):
            stair_spec = spec.get("stairs")
            if isinstance(stair_spec, dict) and "width" in stair_spec:
                wanted_width = float(stair_spec["width"])
            else:
                wanted_width = door["width"] + 2.0
            back, forward = door["run"]
            straight_len, center = door["edge_len"] + back + forward, door["s_center"] + back
            max_width = 2 * min(center, straight_len - center) - 0.3
            stair = Stair(door["at"], door["normal"], max(min(wanted_width, max_width), door["width"] + 0.4),
                          st["lift"])
            acc.stairs.append(stair)
        acc.door_stairs.append((door, stair))


def _add_parking(scene, p, report, roof_tex):
    if p.get("fence", True):
        fence, shapes, _ = fence_for_polygon(p["polygon"], p.get("gates"))
        obj = _obj(fence, facade_texture("fence"), **FENCE_LOOK)
        obj.collider_shapes = shapes
        scene.add(obj)
    if not p.get("roof"):
        return

    roof = p["roof"]
    height, thickness = float(roof.get("height", 3.2)), float(roof.get("thickness", 0.25))
    geo = extrude_arrays(p["polygon"], [], height + thickness, base=height, default_kind="roof")
    for kind, mesh in geo["walls"].items():
        scene.add(_obj(mesh, facade_texture(kind), specular=0.05))
    scene.add(_obj(geo["roof"], roof_tex, specular=0.05))
    scene.add(_obj(geo["bottom"], roof_tex, cast_shadow=False, specular=0.02))

    gates = [np.array(gate["at"], float) for gate in p.get("gates", [])]
    columns, boxes = [], []
    for cx, cz in roof_columns(p["polygon"], float(roof.get("column_spacing", 8.0))):
        if any(np.hypot(cx - gate[0], cz - gate[1]) < 3.5 for gate in gates):
            continue
        columns.append(oriented_box(cx, cz, 0.0, height, 0.28, 0.28, 0.0))
        boxes.append([cx - 0.14, 0.0, cz - 0.14, cx + 0.14, height, cz + 0.14])
    if columns:
        obj = _obj(merge_meshes(columns), facade_texture("stone"), specular=0.05)
        obj.collider_boxes = np.array(boxes, np.float32)
        scene.add(obj)


def _door_path(d, stair, segs, dp):
    normal = np.array(d["normal"], float)
    along = np.array([normal[1], -normal[0]])
    origin = np.array(d["at"], float) + normal * (stair.depth if stair is not None else 0.0)
    hit = ray_road_hit(origin, normal, segs, float(dp.get("max_length", 30.0)))
    length = hit + 0.3 if hit is not None else float(dp.get("default_length", 8.0))
    if length < 0.6:
        return None
    width = d["width"] + float(dp.get("extra_width", 2.5))
    return [tuple(origin - along * width / 2 - normal * 0.1), tuple(origin + along * width / 2 - normal * 0.1),
            tuple(origin + along * width / 2 + normal * length), tuple(origin - along * width / 2 + normal * length)]


def _add_paving(scene, data, landscape, styles, acc, all_pts, extra_concrete, extra_paving, paved_edges):
    lo, hi = all_pts.min(axis=0) - ROAD_MARGIN, all_pts.max(axis=0) + ROAD_MARGIN
    bounds = (lo[0], lo[1], hi[0], hi[1])

    paved_areas = landscape.get("paved_areas", [])
    asphalt = ([area["polygon"] for area in landscape.get("asphalt_areas", [])]
               + [area["polygon"] for area in paved_areas if area.get("surface") == "asphalt"])
    paved_edges += [rings_to_edges([ring]) for ring in asphalt]

    door_paths = landscape.get("door_paths", {})
    if door_paths.get("enabled", True):
        segs = road_segments(data.get("roads", []), styles, bounds)
        for door, stair in acc.door_stairs:
            ring = _door_path(door, stair, segs, door_paths)
            if ring is not None:
                asphalt.append(ring)
                paved_edges.append(rings_to_edges([ring]))

    benches = []
    for area in paved_areas:
        if area.get("surface") != "asphalt":
            extra_paving.append(area["polygon"])
            paved_edges.append(rings_to_edges([area["polygon"]]))
        bench_spec = area.get("benches")
        if bench_spec and bench_spec.get("count", 0) > 0:
            rng = np.random.default_rng(bench_spec.get("seed", 7))
            door_clearance = bench_spec.get("door_clearance", 4.0)
            avoid = ([(x, z, door_clearance) for x, z, _, _ in acc.door_points]
                     + [tuple(a) for a in bench_spec.get("avoid", [])])
            benches += place_benches(area["polygon"], int(bench_spec["count"]),
                                     float(bench_spec.get("min_spacing", 9.0)), avoid, rng)
    if benches:
        mesh, shapes = benches_mesh(benches)
        obj = _obj(mesh, facade_texture("stone"), specular=0.08, shininess=16.0)
        obj.collider_shapes = shapes
        scene.add(obj)
        scene.benches = benches
    acc.asphalt = asphalt
    add_ground_layers(scene, data, bounds, styles, extra_concrete, extra_paving, asphalt)


def _add_campus_fence(scene, data, landscape, styles, report):
    boundary = landscape.get("campus_boundary", {})
    if not (boundary.get("fence", False) and boundary.get("polygon")):
        return
    ring = [tuple(p) for p in boundary["polygon"]]
    gates = [dict(g) for g in boundary.get("gates", [])]
    if boundary.get("auto_gates", True):
        gates += gates_from_roads(ring, data.get("roads", []), styles, kinds=GATE_KINDS)
    (solid_mesh, bar_mesh), shapes, _ = perimeter_fence(
        ring, gates, height=float(boundary.get("height", PERIMETER_HEIGHT)))
    for mesh, tex, look in ((solid_mesh, "stone", dict(specular=0.10, shininess=24.0)),
                            (bar_mesh, "fence", dict(specular=0.22, shininess=32.0))):
        obj = _obj(mesh, facade_texture(tex), **look)
        scene.add(obj)
    # One set of colliders for the whole fence, not one per mesh.
    obj.collider_shapes = shapes


def _config_tour_specs():
    cfg_points = getattr(config, "TOUR_WAYPOINTS", None)
    if not (cfg_points and len(cfg_points) >= 3):
        return None, None
    stop_names = list(getattr(config, "TOUR_STOP_NAMES", []) or [])
    names = [stop_names[i] if i < len(stop_names) else f"Waypoint {i + 1}" for i in range(len(cfg_points))]
    base = {
        "eye_height": float(cfg_points[0][1]),
        "clearance": float(getattr(config, "TOUR_CLEARANCE", 2.5)),
        "corner_smoothing": float(getattr(config, "TOUR_CORNER_RADIUS", 12.0)),
    }
    along_roads = {**base, "stops": [{"name": n, "snap": [float(p[0]), float(p[2])]}
                                     for n, p in zip(names, cfg_points)]}
    straight = {**base, "stops": [{"name": n, "free": [[float(p[0]), float(p[2])]]}
                                  for n, p in zip(names, cfg_points)]}
    return along_roads, straight


def _add_tour(scene, data, tour_spec, obstacle_edges):
    scene.tour_waypoints, scene.tour_info = None, None
    fallback_spec = None
    from_config, straight = _config_tour_specs()
    if from_config is not None:
        tour_spec, fallback_spec = from_config, straight
    if not tour_spec:
        return
    from scene.tour_route import build_tour
    for spec in (tour_spec, fallback_spec):
        if spec is None:
            continue
        try:
            tour = build_tour(data.get("roads", []), spec, obstacle_edges, eye_height=config.EYE_HEIGHT)
        except Exception:
            continue
        scene.tour_waypoints, scene.tour_info = tour["waypoints"], tour
        return


def _add_vegetation(scene, data, landscape, styles, acc, all_pts, parking_edges, paved_edges, spawn_xz):
    bounds = (all_pts[:, 0].min(), all_pts[:, 1].min(), all_pts[:, 0].max(), all_pts[:, 1].max())
    wide = (bounds[0] - VEGETATION_MARGIN, bounds[1] - VEGETATION_MARGIN,
            bounds[2] + VEGETATION_MARGIN, bounds[3] + VEGETATION_MARGIN)
    tour_points = scene.tour_info["dense"] if scene.tour_info else None
    constraints = Constraints(acc.footprints, road_segments(data.get("roads", []), styles, wide),
                              parking_edges, acc.door_points, tour_points, spawn_xz, paved_edges)
    plants, _ = generate_vegetation(landscape, constraints, data.get("roads", []), styles, bounds,
                                    existing_trees=[tuple(p) for p in data.get("trees", [])])
    if plants:
        trunk, canopy, boxes = build_plants(plants)
        foliage_tex, trunk_tex = vegetation_textures()
        if canopy is not None:
            scene.add(_obj(canopy, foliage_tex, **GROUND_LOOK))
        if trunk is not None:
            obj = _obj(trunk, trunk_tex, **GROUND_LOOK)
            obj.collider_boxes = boxes
            scene.add(obj)
    scene.plants = plants


def build_campus_from_osm(data, overrides=None, ground_texture=None, tour_spec=None, landscape=None):
    overrides = overrides or _empty_overrides()
    landscape = landscape or {}
    styles = effective_road_styles(landscape)
    scene = Scene()

    extra_buildings = [_manual_building(i, b) for i, b in enumerate(overrides.get("extra_buildings", []))]
    all_buildings = list(data["buildings"]) + extra_buildings
    active = [b for b in all_buildings if not resolve_style(b, overrides)["skip"]]
    data = _clean_roads(data, active, overrides, landscape)

    extent = max([abs(c) for b in active for p in b["outer"] for c in p] + [100.0])
    ground_size = 2.0 * (extent + 250.0)
    ground_mesh = create_box((ground_size, 0.2, ground_size), tex_size=GRASS_TILE)
    grass = ground_texture if ground_texture is not None else make_ground_texture("grass")
    scene.add(_obj(ground_mesh, grass, position=(0, -0.1, 0), cast_shadow=False, **GROUND_LOOK))

    roof_tex = facade_texture("roof")
    acc = _Acc()
    for b in sorted(active, key=lambda b: -_polygon_area(b["outer"])):
        _add_building(scene, b, resolve_style(b, overrides), acc, roof_tex)
    if acc.frame_parts:
        scene.add(_obj(merge_meshes(acc.frame_parts), facade_texture("fence"), **FENCE_LOOK))

    user_parking = landscape.get("parking", [])
    extra_concrete = [p["polygon"] for p in user_parking]
    parking_edges = ([rings_to_edges([pk["ring"]]) for pk in data.get("parking", [])]
                     + [rings_to_edges([p["polygon"]]) for p in user_parking])
    for parking in user_parking:
        _add_parking(scene, parking, acc.report, roof_tex)

    all_pts = np.array([p for b in active for p in b["outer"]], dtype=np.float64)
    extra_paving, paved_edges = [], [rings_to_edges([s.footprint()]) for s in acc.stairs]
    if len(all_pts):
        _add_paving(scene, data, landscape, styles, acc, all_pts, extra_concrete, extra_paving, paved_edges)
    if acc.stairs:
        scene.add(_obj(stairs_mesh(acc.stairs), facade_texture("stair"), specular=0.05))
    _add_campus_fence(scene, data, landscape, styles, acc.report)
    if len(all_pts):
        widths = {kind: style[1] for kind, style in styles.items()}
        lo, hi = all_pts.min(axis=0), all_pts.max(axis=0)
        roads = data.get("roads", [])
        lamp_bounds = (lo[0] - LAMP_AREA_MARGIN, lo[1] - LAMP_AREA_MARGIN,
                       hi[0] + LAMP_AREA_MARGIN, hi[1] + LAMP_AREA_MARGIN)
        add_street_lamps(scene, place_lamps(roads, widths, acc.obstacle_edges, lamp_bounds))
        scene.minimap_info = ([b["outer"] for b in active], roads, widths,
                              (lo[0] - MINIMAP_MARGIN, lo[1] - MINIMAP_MARGIN,
                               hi[0] + MINIMAP_MARGIN, hi[1] + MINIMAP_MARGIN),
                              acc.asphalt)
        scene.add_entity(Airplane(center=(lo + hi) / 2, start_phase=config.DAY_NIGHT_START_PHASE))

    _add_tour(scene, data, tour_spec, acc.obstacle_edges)

    (spawn_x, spawn_z), yaw = find_spawn({"buildings": active}, acc.collider_edges)
    scene.spawn_pos = (spawn_x, config.EYE_HEIGHT, spawn_z)
    scene.spawn_yaw = yaw

    stairs = acc.stairs

    def height_at(x, z):
        height = 0.0
        for stair in stairs:
            height = max(height, stair.height_at(x, z))
        return height

    scene.height_at = height_at
    scene.stairs = stairs

    if len(all_pts) and landscape.get("vegetation", True):
        _add_vegetation(scene, data, landscape, styles, acc, all_pts, parking_edges, paved_edges,
                        (spawn_x, spawn_z))


    if len(all_pts):
        lo, hi = all_pts.min(axis=0) - ROAD_MARGIN, all_pts.max(axis=0) + ROAD_MARGIN
        # Used to choose footstep sounds: on roads and paving, or on grass.
        scene.walk_areas = (road_segments(data.get("roads", []), styles, (lo[0], lo[1], hi[0], hi[1])),
                            parking_edges + paved_edges)

    from scene.traffic import populate_traffic
    scene.traffic = populate_traffic(scene, data, landscape, acc.obstacle_edges, spawn_xz=(spawn_x, spawn_z))
    return scene
