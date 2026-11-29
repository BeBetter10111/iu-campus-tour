"""Build the campus scene from OpenStreetMap data plus hand-made overrides."""

import math
import traceback

import numpy as np

import config
from graphics.extrude import extrude_arrays, signed_area
from graphics.fence import fence_for_polygon, gates_from_roads, oriented_box, perimeter_fence, PERIMETER_HEIGHT
from graphics.furniture import place_benches, benches_mesh
from graphics.mesh import Mesh, create_box
from graphics.procedural_textures import (facade_texture, ground_texture as make_ground_texture, vegetation_textures,
                                          FLOOR_H, TILE_W, GRASS_TILE, ASPHALT_TILE, MARKED_TILE, PAVING_TILE,
                                          CONCRETE_TILE)
from graphics.roads import polyline_strip, polygon_flat, merge_meshes, quad_flat
from graphics.stairs import Stair, stairs_mesh
from graphics.vegetation import build_plants
from scene.data import load_json  # noqa: F401  (re-exported: scene.campus imports it from here)
from scene.geometry2d import rings_to_edges, circle_hits_rings, point_in_edges
from scene.landscape import Constraints, generate_vegetation
from scene.road_cleanup import apply_road_edits, clip_roads_to_buildings, split_at_junctions, find_crossings
from scene.scene import Scene, SceneObject
from scene.traffic import roof_columns

DATA_DIR = config.DATA_DIR
# Ground layers, bottom -> top (y in metres). Layers are a few mm apart so they never z-fight:
#   walkways (under roads, so a footway crossing a street is covered by the asphalt + a zebra crossing)
#   < parking < marked streets < junction patches (plain asphalt) < plain service roads
#   < zebra crossings < paved plazas / door paths.
# kind: (texture, width m, y, texture tile m, texture spans full width)
ROAD_STYLE = {
    "tertiary":      ("asphalt_marked", 8.5, 0.034, MARKED_TILE, True),
    "tertiary_link": ("asphalt_marked", 5.5, 0.036, MARKED_TILE, True),
    "residential":   ("asphalt",        6.5, 0.050, ASPHALT_TILE, False),
    "unclassified":  ("asphalt",        5.5, 0.052, ASPHALT_TILE, False),
    "service":       ("asphalt",        5.5, 0.054, ASPHALT_TILE, False),
    "track":         ("concrete",       3.5, 0.016, CONCRETE_TILE, False),
    "cycleway":      ("asphalt",        3.0, 0.014, ASPHALT_TILE, False),
    "pedestrian":    ("paving",         4.5, 0.012, PAVING_TILE, False),
    "footway":       ("paving",         2.8, 0.010, PAVING_TILE, False),
    "path":          ("paving",         2.2, 0.008, PAVING_TILE, False),
}
VEHICLE_KINDS = {"tertiary", "tertiary_link", "residential", "unclassified", "service"}
WALK_KINDS = {"footway", "path", "pedestrian"}
GATE_KINDS = VEHICLE_KINDS          # roads that get an automatic gate in the campus fence
JUNCTION_Y = 0.044
CROSSING_Y = 0.060
PARKING_Y = 0.026
PAVED_Y = 0.070
ROAD_MARGIN = 300.0          # roads are drawn this far beyond the buildings
RAISED_MIN = 2.5             # blocks starting higher than this do not block the tour
ROOF_ONLY_KINDS = {"roof", "carport", "canopy"}
SPAWN_CLEARANCE = 6.0
FENCE_LOOK = dict(cast_shadow=False, specular=0.2, shininess=24.0)
GROUND_LOOK = dict(specular=0.02, shininess=8.0)


def _norm(s):
    return " ".join(str(s).casefold().split())


def _empty_overrides():
    return {"by_name": {}, "by_id": {}, "connect_doors": {}, "extra_buildings": []}


def load_overrides(path):
    """Load and normalize building overrides."""
    if not path.exists():
        return _empty_overrides()
    raw = load_json(path)
    connect_doors = {}
    for c in raw.get("connect", []):  # a shared doorway between two touching buildings
        door = {"at": c["at"], "width": c.get("width", 4.0), "inner": True}
        for bid in c["between"]:
            connect_doors.setdefault(bid, []).append(door)
    return {"by_name": {_norm(k): v for k, v in raw.get("by_name", {}).items()},
            "by_id": raw.get("by_id", {}),
            "connect_doors": connect_doors,
            "extra_buildings": raw.get("extra_buildings", [])}


def _polygon_area(ring):
    return abs(signed_area(ring))


def resolve_style(b, overrides):
    """Resolve a building style from overrides (name < id) and OSM tags."""
    kind = (b.get("kind") or "yes").lower()
    name = b.get("name") or ""
    bid = b.get("id", "")
    by_name = overrides["by_name"]
    by_id = overrides["by_id"].get(bid, {})

    ov = dict(by_name.get(_norm(b["name_en"]), {})) if b.get("name_en") else {}
    ov.update(by_name.get(_norm(name), {}))
    # Doors from every source are combined rather than overridden.
    doors = list(ov.get("doors", [])) + list(by_id.get("doors", [])) \
        + list(overrides.get("connect_doors", {}).get(bid, []))
    ov.update(by_id)

    roof_only = ov.get("roof_only", kind in ROOF_ONLY_KINDS)
    under_construction = "xây dựng" in name.casefold() or "construction" in name.casefold() or kind == "construction"
    levels = ov.get("levels") or b.get("levels")
    height = ov.get("height") or b.get("height")
    if height is None:
        if roof_only:
            height = 3.5
        else:
            if levels is None:
                levels = 3 if under_construction else (1 if _polygon_area(b["outer"]) < 40 else 2)
            height = float(levels) * FLOOR_H
    if levels is None:
        levels = max(1, round(height / FLOOR_H))
    base = float(ov["min_height"]) if ov.get("min_height") else float(ov.get("min_levels") or 0) * FLOOR_H
    base = min(base, float(height) - 0.5) if base else 0.0
    return {
        "levels": levels, "height": float(height), "base": base,
        "facade": ov.get("facade") or ("concrete" if under_construction else "plain"),
        "facade_by_side": ov.get("facade_by_side"),
        "roof_only": bool(roof_only),
        "lift": float(ov.get("lift", 0.0)),
        "plinth": ov.get("plinth"),
        "ground_facade": ov.get("ground_facade"),
        "enterable": bool(ov.get("enterable", False)),
        "doors": doors,
        "collidable": bool(ov.get("collidable", not roof_only)),
        "skip": bool(ov.get("skip", False)),
    }


def _has_plinth(st):
    """Same default as extrude_arrays: lifted ground-level buildings get a plinth."""
    if st["lift"] <= 0:
        return False
    return st["plinth"] if st["plinth"] is not None else (st["base"] == 0 and not st["roof_only"])


def _obj(geometry, texture, collidable=False, specular=0.10, **kw):
    """SceneObject from a Mesh or a (verts, idx) pair; not collidable unless asked."""
    mesh = geometry if isinstance(geometry, Mesh) else Mesh(*geometry)
    return SceneObject(mesh, texture, collidable=collidable, specular=specular, **kw)


def find_spawn(data, collider_edges):
    """Find a safe spawn point south of the building group, facing its centre."""
    pts = np.array([p for b in data["buildings"] for p in b["outer"]], dtype=np.float64)
    if len(pts) == 0:
        return (0.0, 15.0), -90.0
    cx, cz = (pts.min(axis=0) + pts.max(axis=0)) / 2
    start = np.array([cx, pts[:, 1].max() + 10.0])
    candidates = [start] + [start + r * np.array([math.cos(a), math.sin(a)])
                            for r in np.arange(6.0, 400.0, 6.0) for a in np.radians(np.arange(0, 360, 20))]
    for c in candidates:
        if not any(circle_hits_rings(c[0], c[1], SPAWN_CLEARANCE, e) for e in collider_edges):
            yaw = math.degrees(math.atan2(cz - c[1], cx - c[0]))
            return (float(c[0]), float(c[1])), yaw
    return (float(start[0]), float(start[1])), -90.0


def effective_road_styles(landscape):
    """Apply road-width overrides to the default road styles."""
    styles = dict(ROAD_STYLE)
    for kind, w in (landscape or {}).get("road_widths", {}).items():
        if kind in styles:
            st = styles[kind]
            styles[kind] = (st[0], float(w), *st[2:])
    return styles


def _inside(pts, bounds):
    x0, z0, x1, z1 = bounds
    return any(x0 <= p[0] <= x1 and z0 <= p[1] <= z1 for p in pts)


def road_segments(roads, styles, bounds):
    """Return road segments [x0, z0, x1, z1, half_width] within the bounds."""
    rows = []
    for r in roads:
        st = styles.get(r.get("kind"))
        if st is not None and _inside(r["points"], bounds):
            pts = r["points"]
            rows += [[a[0], a[1], b[0], b[1], st[1] / 2] for a, b in zip(pts, pts[1:])]
    return np.array(rows, dtype=np.float64).reshape(-1, 5)


def add_ground_layers(scene, data, bounds, styles=None, extra_concrete=(), extra_paving=()):
    """Add roads, zebra crossings, parking and paved areas, one merged mesh per texture."""
    styles = styles or ROAD_STYLE
    groups, count = {}, 0

    def add(tex_kind, part, counted=True):
        nonlocal count
        if part is not None:
            groups.setdefault(tex_kind, []).append(part)
            count += counted

    roads = [r for r in data.get("roads", []) if r.get("kind") in styles and _inside(r["points"], bounds)]
    widths = {k: st[1] for k, st in styles.items()}
    marked = {k for k, st in styles.items() if st[4]}
    pieces = split_at_junctions(roads, widths, marked, VEHICLE_KINDS)
    for k, r in enumerate(roads):
        tex_kind, width, y, tile, full = styles[r["kind"]]
        pts = r["points"]
        dy = 0.001 * (k % 3)        # tiny per-road offset avoids z-fighting where roads overlap
        if k in pieces:
            # Marked street: markings stop before junctions, the junction itself is plain asphalt.
            for sub, plain in pieces[k]:
                if plain:
                    add("asphalt", polyline_strip(sub, width, JUNCTION_Y + dy, ASPHALT_TILE), counted=False)
                else:
                    add(tex_kind, polyline_strip(sub, width, y + dy, tile, full_width=full), counted=False)
            count += 1
        else:
            closed = len(pts) > 3 and pts[0] == pts[-1]
            add(tex_kind, polyline_strip(pts, width, y + dy, tile, full_width=full, closed=closed))
    # Zebra crossings where a walkway crosses a street (the walkway itself runs under the asphalt).
    for corners in find_crossings(roads, widths, VEHICLE_KINDS, WALK_KINDS):
        add("crossing", quad_flat(corners, CROSSING_Y), counted=False)
    for ring in [pk["ring"] for pk in data.get("parking", []) if _inside(pk["ring"], bounds)] + list(extra_concrete):
        add("concrete", polygon_flat(ring, PARKING_Y, CONCRETE_TILE))
    for ring in extra_paving:
        add("paving", polygon_flat(ring, PAVED_Y, PAVING_TILE))
    for tex_kind, parts in groups.items():
        scene.add(_obj(merge_meshes(parts), make_ground_texture(tex_kind), cast_shadow=False, **GROUND_LOOK))
    return count, len(groups)


def ray_road_hit(origin, n, segs, max_len):
    """Distance from `origin` along direction `n` to the nearest road edge, or None."""
    best = None
    for x0, z0, x1, z1, hw in segs:
        e = np.array([x1 - x0, z1 - z0])
        L = float(np.hypot(*e))
        den = n[0] * e[1] - n[1] * e[0]
        if L < 1e-6 or abs(den) < 1e-9:
            continue
        w = np.array([x0 - origin[0], z0 - origin[1]])
        t = (w[0] * e[1] - w[1] * e[0]) / den      # along the ray
        u = (w[0] * n[1] - w[1] * n[0]) / den      # along the segment
        if t > 0 and 0.0 <= u <= 1.0 and t <= max_len:
            en = e / L
            cosang = abs(float(n @ np.array([-en[1], en[0]])))
            te = t - hw / max(cosang, 0.3)          # stop at the road edge, not its centre
            if best is None or te < best:
                best = te
    return best


def door_frame(door, door_h=2.7, jamb=0.12, depth=0.18, lift=0.0):
    """Build a doorway frame (two jambs and a lintel) as mesh parts."""
    cx, cz = door["at"]
    nx, nz = door["normal"]
    d = np.array([nz, -nx])                          # along the wall
    ang = float(np.arctan2(d[1], d[0]))
    w = door["width"]
    parts = []
    for s in (-1, 1):
        c = np.array([cx, cz]) + d * s * (w / 2 + jamb / 2)
        parts.append(oriented_box(c[0], c[1], lift, lift + door_h, jamb, depth, ang))
    parts.append(oriented_box(cx, cz, lift + door_h, lift + door_h + 0.14, w + 2 * jamb, depth, ang))
    return parts


def _manual_building(i, b):
    """Convert manually defined buildings to the OSM building format."""
    return {"id": b.get("id", f"manual/{i}"), "name": b.get("name", ""), "name_en": "", "kind": b.get("kind", "yes"),
            "levels": None, "height": None, "holes": b.get("holes", []), "outer": b["outer"]}


def _clean_roads(data, active, overrides, landscape):
    """Apply manual road edits, then cut roads under ground-level buildings and drop dead-end stubs."""
    roads, rep = apply_road_edits(data.get("roads", []), landscape.get("road_edits"))
    if any(rep.values()):
        print(f"[OSM] road edits from landscape.json: removed {rep['removed']}, replaced {rep['replaced']}, added {rep['added']}")
    if landscape.get("clip_roads_to_buildings", True):
        rings = []
        for b in active:
            st = resolve_style(b, overrides)
            if not st["roof_only"] and st["base"] < RAISED_MIN:
                rings.append(b["outer"])
        roads, crep = clip_roads_to_buildings(roads, rings)
        if crep["cut"]:
            print(f"[OSM] roads under buildings: clipped {crep['cut']}, dropped {crep['dropped']} short stubs")
    return {**data, "roads": roads}


# --------------------------------------------------------------------------- build steps

class _Acc:
    """Things gathered while adding buildings, needed by later steps."""

    def __init__(self):
        self.report = []           # warnings printed at the end
        self.n_walls = 0
        self.collider_edges = []   # footprints of collidable buildings (spawn search)
        self.obstacle_edges = []   # footprints the tour must avoid
        self.footprints = []       # all footprints (vegetation)
        self.door_points = []      # (x, z, nx, nz) per door
        self.frame_parts = []
        self.stairs = []
        self.door_stairs = []      # (door, stair or None) for outside doors
        self.interiors = []        # (footprint, floor height) of enterable lifted buildings


def _add_building(scene, b, st, acc, roof_tex):
    try:
        geo = extrude_arrays(b["outer"], b.get("holes"), st["height"], TILE_W, FLOOR_H,
                             kind_of_side=st["facade_by_side"], default_kind=st["facade"],
                             roof_only=st["roof_only"], base=st["base"],
                             ground_kind=st["ground_facade"], doors=st["doors"], enterable=st["enterable"],
                             lift=st["lift"], plinth=st["plinth"])
    except ValueError as e:
        acc.report.append(f"  bỏ qua {b.get('id')}: {e}")
        return
    label = b.get("name") or b.get("id")
    edges = rings_to_edges([b["outer"]] + list(b.get("holes") or []))
    acc.footprints.append(edges)
    if st["base"] < RAISED_MIN and not st["roof_only"]:
        acc.obstacle_edges.append(edges)

    # Walls: only the first group carries the building's collider.
    outer = np.array(b["outer"])
    xs, zs = outer[:, 0], outer[:, 1]
    for k, (kind, mesh) in enumerate(geo["walls"].items()):
        obj = _obj(mesh, facade_texture(kind), collidable=st["collidable"] and k == 0, specular=0.12)
        if obj.collidable:
            obj.aabb_min = np.array([xs.min(), st["base"] + (st["lift"] if st["base"] else 0.0), zs.min()], dtype=np.float32)
            obj.aabb_max = np.array([xs.max(), st["height"] + st["lift"], zs.max()], dtype=np.float32)
            if st["enterable"] and geo["wall_edges"] is not None:
                obj.wall_edges = geo["wall_edges"]       # walls only, so the inside is walkable
            else:
                obj.footprint_edges = edges
            acc.collider_edges.append(edges)
        scene.add(obj)
        acc.n_walls += 1

    scene.add(_obj(geo["roof"], roof_tex, specular=0.05))
    if geo["bottom"] is not None:
        scene.add(_obj(geo["bottom"], roof_tex, specular=0.02))
    if st["enterable"] and st["lift"] > 0:
        acc.interiors.append((edges, st["lift"]))
    if geo["interior"] is not None:
        for part, tex_kind in (("walls", "interior_wall"), ("floor", "interior_floor"), ("ceiling", "interior_ceiling")):
            mesh = geo["interior"][part]
            if len(mesh[1]):
                scene.add(_obj(mesh, facade_texture(tex_kind), cast_shadow=False, specular=0.04))

    ok_doors = [d for d in geo["doors"] if d.get("ok")]
    for d in ok_doors:
        acc.door_points.append((d["at"][0], d["at"][1], d["normal"][0], d["normal"][1]))
        acc.frame_parts += door_frame(d, lift=st["lift"])
        spec = d.get("spec") or {}
        if spec.get("inner"):            # connecting doors between buildings: no stairs or paths
            continue
        stair = None
        if _has_plinth(st):
            sw = spec.get("stairs")
            w_req = float(sw["width"]) if isinstance(sw, dict) and "width" in sw else d["width"] + 2.0
            # Never wider than the straight wall the door sits on.
            back, fwd = d["run"]
            s_tot, s_c = d["edge_len"] + back + fwd, d["s_center"] + back
            w_max = 2 * min(s_c, s_tot - s_c) - 0.3
            stair = Stair(d["at"], d["normal"], max(min(w_req, w_max), d["width"] + 0.4), st["lift"])
            acc.stairs.append(stair)
        acc.door_stairs.append((d, stair))

    for d in geo["doors"]:
        if not d.get("ok"):
            acc.report.append(f"  {label}: cửa tại {tuple(round(c, 1) for c in d['at'])} bị bỏ ({d.get('why')})")
    if st["doors"]:
        print(f"[OSM] {label}: {len(ok_doors)}/{len(st['doors'])} cửa" + (", vào được bên trong" if st["enterable"] else ""))
    if geo["forced"] or geo["holes_ignored"]:
        acc.report.append(f"  {label}: " + ("có lỗ/sân trong (mái phủ kín lỗ) " if geo["holes_ignored"] else "")
                          + (f"{geo['forced']} lần cắt tai ép (đường viền suy biến)" if geo["forced"] else ""))


def _add_parking(scene, p, report, roof_tex):
    """Fence (with gates) and optional roof on columns for a user-defined parking lot."""
    if p.get("fence", True):
        fence, boxes, rep = fence_for_polygon(p["polygon"], p.get("gates"))
        obj = _obj(fence, facade_texture("fence"), **FENCE_LOOK)
        obj.collider_boxes = boxes
        scene.add(obj)
        for r in rep:
            if not r["ok"]:
                report.append(f"  bãi xe {p.get('name', '?')}: cổng tại {r['at']} cách rào quá xa, bỏ qua")
    if not p.get("roof"):
        return
    rf = p["roof"]
    h, th = float(rf.get("height", 3.2)), float(rf.get("thickness", 0.25))
    g = extrude_arrays(p["polygon"], [], h + th, base=h, default_kind="roof")
    for kind, mesh in g["walls"].items():
        scene.add(_obj(mesh, facade_texture(kind), specular=0.05))
    scene.add(_obj(g["roof"], roof_tex, specular=0.05))
    scene.add(_obj(g["bottom"], roof_tex, cast_shadow=False, specular=0.02))

    # Grid of columns 0.8 m inside the outline, leaving gates free.
    gates = [np.array(gt["at"], float) for gt in p.get("gates", [])]
    cols, boxes = [], []
    for cx, cz in roof_columns(p["polygon"], float(rf.get("column_spacing", 8.0))):
        if any(np.hypot(cx - g_[0], cz - g_[1]) < 3.5 for g_ in gates):
            continue
        cols.append(oriented_box(cx, cz, 0.0, h, 0.28, 0.28, 0.0))
        boxes.append([cx - 0.14, 0.0, cz - 0.14, cx + 0.14, h, cz + 0.14])
    if cols:
        obj = _obj(merge_meshes(cols), facade_texture("stone"), specular=0.05)
        obj.collider_boxes = np.array(boxes, np.float32)
        scene.add(obj)


def _door_path(d, stair, segs, dp):
    """Paved strip from a door (or the foot of its stairs) to the nearest road, or None."""
    n = np.array(d["normal"], float)
    along = np.array([n[1], -n[0]])
    o = np.array(d["at"], float) + n * (stair.depth if stair is not None else 0.0)
    hit = ray_road_hit(o, n, segs, float(dp.get("max_length", 30.0)))
    length = hit + 0.3 if hit is not None else float(dp.get("default_length", 8.0))
    if length < 0.6:
        return None
    w = d["width"] + float(dp.get("extra_width", 2.5))
    return [tuple(o - along * w / 2 - n * 0.1), tuple(o + along * w / 2 - n * 0.1),
            tuple(o + along * w / 2 + n * length), tuple(o - along * w / 2 + n * length)]


def _add_paving(scene, data, landscape, styles, acc, all_pts, extra_concrete, extra_paving, paved_edges):
    """Door paths, paved areas with benches, then all roads/parking/paving meshes."""
    lo, hi = all_pts.min(axis=0) - ROAD_MARGIN, all_pts.max(axis=0) + ROAD_MARGIN
    bounds = (lo[0], lo[1], hi[0], hi[1])
    dp = landscape.get("door_paths", {})
    if dp.get("enabled", True):
        segs = road_segments(data.get("roads", []), styles, bounds)
        for d, stair in acc.door_stairs:
            ring = _door_path(d, stair, segs, dp)
            if ring is not None:
                extra_paving.append(ring)
                paved_edges.append(rings_to_edges([ring]))

    benches = []
    for area in landscape.get("paved_areas", []):
        extra_paving.append(area["polygon"])
        paved_edges.append(rings_to_edges([area["polygon"]]))
        bn = area.get("benches")
        if bn and bn.get("count", 0) > 0:
            rng = np.random.default_rng(bn.get("seed", 7))
            avoid = [(x, z, bn.get("door_clearance", 4.0)) for x, z, _, _ in acc.door_points] \
                + [tuple(a) for a in bn.get("avoid", [])]
            benches += place_benches(area["polygon"], int(bn["count"]), float(bn.get("min_spacing", 9.0)), avoid, rng)
    if benches:
        mesh, boxes = benches_mesh(benches)
        obj = _obj(mesh, facade_texture("stone"), specular=0.08, shininess=16.0)
        obj.collider_boxes = boxes
        scene.add(obj)
        scene.benches = benches
        print(f"[OSM] {len(benches)} ghế đá (mỗi ghế 3 chỗ ngồi)")

    n_roads, n_groups = add_ground_layers(scene, data, bounds, styles, extra_concrete, extra_paving)
    print(f"[OSM] đã trải {n_roads} đường/lối đi/bãi xe ({n_groups} nhóm texture); {len(acc.stairs)} cầu thang")


def _add_campus_fence(scene, data, landscape, styles, report):
    """Perimeter fence along landscape.json "campus_boundary", with gates where roads cross it."""
    boundary = landscape.get("campus_boundary", {})
    if not (boundary.get("fence", False) and boundary.get("polygon")):
        return
    ring = [tuple(p) for p in boundary["polygon"]]
    gates = [dict(g) for g in boundary.get("gates", [])]
    if boundary.get("auto_gates", True):
        gates += gates_from_roads(ring, data.get("roads", []), styles, kinds=GATE_KINDS)
    (solid_mesh, bar_mesh), boxes, fence_report = perimeter_fence(
        ring, gates, height=float(boundary.get("height", PERIMETER_HEIGHT)))
    for mesh, tex, look in ((solid_mesh, "stone", dict(specular=0.10, shininess=24.0)),     # plinth + pillars
                            (bar_mesh, "fence", dict(specular=0.22, shininess=32.0))):      # rails + pickets
        obj = _obj(mesh, facade_texture(tex), **look)
        obj.collider_boxes = boxes
        scene.add(obj)
    for r in fence_report:
        if not r["ok"]:
            report.append(f"  rào campus: cổng tại {r['at']} nằm ngoài ranh giới")
    print(f"[OSM] rào campus {len(ring)} cạnh, {len(gates)} cổng")


def _config_tour_specs():
    """Tour specs from config.TOUR_WAYPOINTS (>= 3 corners), or (None, None).

    The first snaps each corner onto the road network and joins consecutive corners by the
    shortest road route, so the camera walks along real streets instead of across lawns.
    The second (straight lines between the corners) is used only if road routing fails."""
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
    roads = {**base, "stops": [{"name": n, "snap": [float(p[0]), float(p[2])]} for n, p in zip(names, cfg_points)]}
    straight = {**base, "stops": [{"name": n, "free": [[float(p[0]), float(p[2])]]} for n, p in zip(names, cfg_points)]}
    return roads, straight


def _add_tour(scene, data, tour_spec, obstacle_edges):
    """Automatic tour route; if every attempt fails the app falls back to config.TOUR_WAYPOINTS."""
    scene.tour_waypoints, scene.tour_info = None, None
    fallback_spec = None
    from_config, straight = _config_tour_specs()
    if from_config is not None:           # config.py waypoints take priority over tour.json
        tour_spec, fallback_spec = from_config, straight
    if not tour_spec:
        return
    from scene.tour_route import build_tour
    for spec in (tour_spec, fallback_spec):
        if spec is None:
            continue
        try:
            tour = build_tour(data.get("roads", []), spec, obstacle_edges, eye_height=config.EYE_HEIGHT)
        except Exception as e:
            print(f"[Tour] Không dựng được tuyến tự động ({e}):")
            traceback.print_exc()
            continue
        scene.tour_waypoints, scene.tour_info = tour["waypoints"], tour
        speed = config.TOUR_SPEED
        print(f"[Tour] {len(tour['waypoints'])} waypoint, dài {tour['length']:.0f} m "
              f"(~{tour['length'] / speed / 60:.1f} phút ở {speed} m/s), cách tường tối thiểu {tour['clearance']:.1f} m")
        for w in tour["warnings"]:
            print("[Tour] cảnh báo:", w)
        return
    print("[Tour] -> dùng config.TOUR_WAYPOINTS")


def _add_vegetation(scene, data, landscape, styles, acc, all_pts, parking_edges, paved_edges, spawn_xz):
    bounds = (all_pts[:, 0].min(), all_pts[:, 1].min(), all_pts[:, 0].max(), all_pts[:, 1].max())
    wide = (bounds[0] - 150, bounds[1] - 150, bounds[2] + 150, bounds[3] + 150)
    cons = Constraints(acc.footprints, road_segments(data.get("roads", []), styles, wide),
                       parking_edges, acc.door_points,
                       scene.tour_info["dense"] if scene.tour_info else None, spawn_xz, paved_edges)
    plants, stats = generate_vegetation(landscape, cons, data.get("roads", []), styles, bounds,
                                        existing_trees=[tuple(p) for p in data.get("trees", [])])
    if plants:
        trunk, canopy, boxes = build_plants(plants, seed=landscape.get("seed", 42))
        foliage_tex, trunk_tex = vegetation_textures()
        if canopy is not None:
            scene.add(_obj(canopy, foliage_tex, **GROUND_LOOK))
        if trunk is not None:
            obj = _obj(trunk, trunk_tex, **GROUND_LOOK)
            obj.collider_boxes = boxes
            scene.add(obj)
        detail = ", ".join(f"{k.replace('zone:', '')}={v}" for k, v in stats.items() if v)
        print(f"[Cây] {len(plants)} cây/bụi ({detail}); {len(boxes)} thân cây có va chạm")
    scene.plants = plants


def build_campus_from_osm(data, overrides=None, ground_texture=None, tour_spec=None, landscape=None):
    overrides = overrides or _empty_overrides()
    landscape = landscape or {}
    styles = effective_road_styles(landscape)
    scene = Scene()

    all_buildings = list(data["buildings"]) + [_manual_building(i, b)
                                               for i, b in enumerate(overrides.get("extra_buildings", []))]
    active = [b for b in all_buildings if not resolve_style(b, overrides)["skip"]]
    data = _clean_roads(data, active, overrides, landscape)

    # Grass ground plane large enough to cover everything.
    extent = max([abs(c) for b in active for p in b["outer"] for c in p] + [100.0])
    G = 2.0 * (extent + 250.0)
    scene.add(_obj(create_box((G, 0.2, G), tex_size=GRASS_TILE),
                   ground_texture if ground_texture is not None else make_ground_texture("grass"),
                   position=(0, -0.1, 0), cast_shadow=False, **GROUND_LOOK))

    # Buildings, largest first.
    roof_tex = facade_texture("roof")
    acc = _Acc()
    for b in sorted(active, key=lambda b: -_polygon_area(b["outer"])):
        _add_building(scene, b, resolve_style(b, overrides), acc, roof_tex)
    if acc.frame_parts:
        scene.add(_obj(merge_meshes(acc.frame_parts), facade_texture("fence"), **FENCE_LOOK))
    if acc.stairs:
        scene.add(_obj(stairs_mesh(acc.stairs), facade_texture("stair"), specular=0.05))

    # Parking lots defined in landscape.json.
    user_parking = landscape.get("parking", [])
    extra_concrete = [p["polygon"] for p in user_parking]
    parking_edges = [rings_to_edges([pk["ring"]]) for pk in data.get("parking", [])] \
        + [rings_to_edges([p["polygon"]]) for p in user_parking]
    for p in user_parking:
        _add_parking(scene, p, acc.report, roof_tex)

    all_pts = np.array([p for b in active for p in b["outer"]], dtype=np.float64)
    extra_paving, paved_edges = [], [rings_to_edges([s.footprint()]) for s in acc.stairs]
    if len(all_pts):
        _add_paving(scene, data, landscape, styles, acc, all_pts, extra_concrete, extra_paving, paved_edges)
    _add_campus_fence(scene, data, landscape, styles, acc.report)

    _add_tour(scene, data, tour_spec, acc.obstacle_edges)

    (sx, sz), yaw = find_spawn({"buildings": active}, acc.collider_edges)
    scene.spawn_pos = (sx, config.EYE_HEIGHT, sz)
    scene.spawn_yaw = yaw

    interiors, stairs = acc.interiors, acc.stairs

    def height_at(x, z):
        """Return walking height at a point, including stairs and lifted floors."""
        h = 0.0
        for edges, lift in interiors:
            if lift > h and point_in_edges(x, z, edges):
                h = lift
        for s in stairs:
            h = max(h, s.height_at(x, z))
        return h

    scene.height_at = height_at
    scene.stairs = stairs

    if len(all_pts) and landscape.get("vegetation", True):
        _add_vegetation(scene, data, landscape, styles, acc, all_pts, parking_edges, paved_edges, (sx, sz))

    # Moving cars / pedestrians and parked cars; a failure here never breaks the campus.
    try:
        from scene.traffic import populate_traffic
        populate_traffic(scene, data, landscape, acc.obstacle_edges, spawn_xz=(sx, sz))
    except Exception as e:
        print(f"[Traffic] Không khởi tạo được phương tiện/người đi bộ: {e}")
        traceback.print_exc()

    print(f"[OSM] {len(active)}/{len(all_buildings)} tòa nhà (đã bỏ {len(all_buildings) - len(active)} tòa skip) -> "
          f"{len(scene.objects)} vật thể ({acc.n_walls} nhóm tường); điểm xuất phát ({sx:.1f}, {sz:.1f})")
    for line in acc.report:
        print("[OSM] cảnh báo:" + line)
    return scene
