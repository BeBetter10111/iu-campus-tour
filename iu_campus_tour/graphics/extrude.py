import numpy as np

EPS = 1e-9
DOOR_SNAP_MAX = 8.0
DOOR_MIN_PIECE = 0.15
DOOR_MIN_WIDTH = 0.8
DEFAULT_DOOR_WIDTH = 2.6
WINDOW_EDGE_MARGIN = 0.05


def signed_area(poly):
    p = np.asarray(poly, dtype=np.float64)
    q = np.roll(p, -1, axis=0)
    return 0.5 * float(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))


def dedupe(points, tol):
    pts = []
    for p in np.asarray(points, dtype=np.float64):
        if not pts or np.hypot(*(p - pts[-1])) >= tol:
            pts.append(p)
    return np.array(pts)


def clean_ring(poly, tol=0.02):
    pts = dedupe(poly, tol)
    if len(pts) > 1 and np.hypot(*(pts[0] - pts[-1])) < tol:
        pts = pts[:-1]
    return pts


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _in_triangle(p, a, b, c, eps=1e-9):
    return _cross(a, b, p) >= -eps and _cross(b, c, p) >= -eps and _cross(c, a, p) >= -eps


def triangulate(poly):
    p = np.asarray(poly, dtype=np.float64)
    if len(p) < 3:
        return [], 0
    idx = list(range(len(p)))
    if signed_area(p) < 0:
        idx.reverse()

    def corner(k):
        return idx[k - 1], idx[k], idx[(k + 1) % len(idx)]

    def is_ear(k):
        i0, i1, i2 = corner(k)
        a, b, c = p[i0], p[i1], p[i2]
        if _cross(a, b, c) <= EPS:
            return False
        return not any(_in_triangle(p[j], a, b, c) for j in idx if j not in (i0, i1, i2))

    tris, forced = [], 0
    while len(idx) > 3:
        ear = next((k for k in range(len(idx)) if is_ear(k)), None)
        if ear is None:
            forced += 1
            ear = max(range(len(idx)), key=lambda k: _cross(*(p[i] for i in corner(k))))
        tris.append(corner(ear))
        del idx[ear]
    tris.append(tuple(idx))
    return tris, forced


def side_of_normal(nx, nz):
    if abs(nx) >= abs(nz):
        return "E" if nx > 0 else "W"
    return "S" if nz > 0 else "N"


def ring_edges(ring, keep_short=False):
    ring = np.asarray(ring, dtype=np.float64)
    edges = []
    for i in range(len(ring)):
        p0, p1 = ring[i], ring[(i + 1) % len(ring)]
        length = float(np.hypot(*(p1 - p0)))
        if length < 1e-3:
            if keep_short:
                edges.append(None)
            continue
        d = (p1 - p0) / length
        edges.append((p0, p1, length, d, (-d[1], d[0])))
    return edges


def nearest_edge(at, edges):
    best = None
    for i, edge in enumerate(edges):
        if edge is None:
            continue
        p0, _, length, d = edge[:4]
        t = float(np.clip((at - p0) @ d, 0.0, length))
        dist = float(np.hypot(*(at - (p0 + d * t))))
        if best is None or dist < best[0]:
            best = (dist, i, t)
    return best


def solid_pieces(gaps, length, tol):
    pieces, cur = [], 0.0
    for a, b in sorted(gaps):
        if a > cur + tol:
            pieces.append((cur, a))
        cur = max(cur, b)
    if cur < length - tol:
        pieces.append((cur, length))
    return pieces


def _merge_gaps(gaps):
    out = []
    for a, b in sorted(gaps):
        if out and a <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _clockwise(ring, strict=True):
    ring = np.asarray(ring, dtype=np.float64)
    area = signed_area(ring)
    is_ccw = area > 0 if strict else area >= 0
    return ring[::-1] if is_ccw else ring


def _quad(v, idx, p0, p1, y0, y1, n, u0, u1, v0, v1):
    start = len(v)
    nx, nz = n
    v += [[p0[0], y0, p0[1], nx, 0, nz, u0, v0], [p1[0], y0, p1[1], nx, 0, nz, u1, v0],
          [p1[0], y1, p1[1], nx, 0, nz, u1, v1], [p0[0], y1, p0[1], nx, 0, nz, u0, v1]]
    idx += [start, start + 1, start + 2, start, start + 2, start + 3]


def _flat(ring, tris, y, tile, up=True):
    ny = 1 if up else -1
    verts = np.array([[x, y, z, 0, ny, 0, x / tile, z / tile] for x, z in ring], np.float32)
    idx = [k for i0, i1, i2 in tris for k in ((i0, i2, i1) if up else (i0, i1, i2))]
    return verts, np.array(idx, np.uint32)


def flat_polygon(ring, y, tile, up=True):
    ring = np.asarray(ring, dtype=np.float64)
    tris, _ = triangulate(ring)
    return _flat(ring, tris, y, tile, up)


def _face(v, idx, corners, n, uvs):
    c = np.asarray(corners, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    if float(np.cross(c[1] - c[0], c[2] - c[0]) @ n) < 0:
        c, uvs = c[[0, 3, 2, 1]], [uvs[0], uvs[3], uvs[2], uvs[1]]
    start = len(v)
    for p, (u, t) in zip(c, uvs):
        v.append([p[0], p[1], p[2], n[0], n[1], n[2], u, t])
    idx += [start, start + 1, start + 2, start, start + 2, start + 3]


def _window_rows(a, b, y0, y1, s_off, tile_w, floor_h, layout):
    w, h, margin = layout["w"], layout["h"], WINDOW_EDGE_MARGIN
    rows = []
    for floor in range(int(np.floor(y0 / floor_h)) - 1, int(np.ceil(y1 / floor_h)) + 1):
        bottom = floor * floor_h + layout["cy"] - h / 2
        if bottom < y0 + margin or bottom + h > y1 - margin:
            continue
        cols = []
        first_tile = int(np.floor((s_off + a) / tile_w)) - 1
        last_tile = int(np.ceil((s_off + b) / tile_w)) + 1
        for tile in range(first_tile, last_tile):
            for center in layout["centers"]:
                start = tile * tile_w + center - s_off - w / 2
                if start >= a + margin and start + w <= b - margin:
                    cols.append((start, start + w))
        if cols:
            rows.append((bottom, bottom + h, sorted(cols)))
    return rows


def _wall_piece(groups, kind, p0, d, nrm, a, b, y0, y1, s_off, tile_w, floor_h, layout):
    p0, d = np.asarray(p0, np.float64), np.asarray(d, np.float64)
    n = np.array([nrm[0], 0.0, nrm[1]])
    along, up = np.array([d[0], 0.0, d[1]]), np.array([0.0, 1.0, 0.0])

    def P(s, y):
        q = p0 + d * s
        return np.array([q[0], y, q[1]])

    #UV
    def uv(s, y):
        return ((s_off + s) / tile_w, y / floor_h)

    v, idx = groups.setdefault(kind, ([], []))

    def rect(s0, s1, ya, yb, inset=0.0):
        if s1 - s0 > 1e-6 and yb - ya > 1e-6:
            off = -n * inset
            _face(v, idx, [P(s0, ya) + off, P(s1, ya) + off, P(s1, yb) + off, P(s0, yb) + off], n,
                  [uv(s0, ya), uv(s1, ya), uv(s1, yb), uv(s0, yb)])

    rows = _window_rows(a, b, y0, y1, s_off, tile_w, floor_h, layout) if layout else []
    if not rows:
        rect(a, b, y0, y1)
        return

    # Add the window reveals
    reveal_v, reveal_idx = groups.setdefault(layout["reveal_kind"], ([], []))
    depth = float(layout["depth"])
    inner = -n * depth
    cur_y = y0
    for ya, yb, cols in rows:
        rect(a, b, cur_y, ya)
        cur_s = a
        for sa, sb in cols:
            rect(cur_s, sa, ya, yb)
            cur_s = sb
            rect(sa, sb, ya, yb, inset=depth)
            bl, br, tr, tl = P(sa, ya), P(sb, ya), P(sb, yb), P(sa, yb)
            hh, ww = yb - ya, sb - sa
            _face(reveal_v, reveal_idx, [bl, bl + inner, tl + inner, tl], along,
                  [(0, 0), (depth, 0), (depth, hh), (0, hh)])
            _face(reveal_v, reveal_idx, [br, br + inner, tr + inner, tr], -along,
                  [(0, 0), (depth, 0), (depth, hh), (0, hh)])
            _face(reveal_v, reveal_idx, [tl, tr, tr + inner, tl + inner], -up,
                  [(0, 0), (ww, 0), (ww, depth), (0, depth)])
            _face(reveal_v, reveal_idx, [bl, br, br + inner, bl + inner], up,
                  [(0, 0), (ww, 0), (ww, depth), (0, depth)])
        rect(cur_s, b, ya, yb)
        cur_y = yb
    rect(a, b, cur_y, y1)


def _arrays(groups):
    return {k: (np.array(v, np.float32), np.array(i, np.uint32)) for k, (v, i) in groups.items()}


def _edge_kind(kind_of_edge, kind_of_side, default_kind, p0, p1, n):
    kind = kind_of_edge(p0, p1, n) if kind_of_edge else None
    return kind or (kind_of_side or {}).get(side_of_normal(*n), default_kind)


def build_walls(outer, holes, height, tile_w, floor_h, kind_of_side=None, default_kind="main", base=0.0,
                recess=None, kind_of_edge=None):
    groups = {}

    def add_ring(ring, is_outer):
        ring = np.asarray(ring, dtype=np.float64)
        if (signed_area(ring) < 0) != is_outer:
            ring = ring[::-1]
        s = 0.0
        for p0, p1, length, _, n in ring_edges(ring):
            kind = _edge_kind(kind_of_edge, kind_of_side, default_kind, p0, p1, n)
            layout = recess(kind) if recess else None
            if layout:
                _wall_piece(groups, kind, p0, (p1 - p0) / length, n, 0.0, length, base, height, s,
                            tile_w, floor_h, layout)
            else:
                v, idx = groups.setdefault(kind, ([], []))
                _quad(v, idx, p0, p1, base, height, n, s / tile_w, (s + length) / tile_w,
                      base / floor_h, height / floor_h)
            s += length

    add_ring(outer, True)
    for hole in holes or []:
        add_ring(hole, False)
    return _arrays(groups)


def build_roof(outer, height, tile=6.0, both_faces=False):
    outer = np.asarray(outer, dtype=np.float64)
    tris, forced = triangulate(outer)
    v, i = _flat(outer, tris, height, tile, up=True)
    if both_faces:
        bv, bi = _flat(outer, tris, height, tile, up=False)
        v, i = np.vstack([v, bv]), np.concatenate([i, bi + len(v)]).astype(np.uint32)
    return v, i, forced


def build_underside(outer, base, tile=6.0):
    return flat_polygon(outer, base, tile, up=False)


def _run_extent(edges, i, cos_tol=0.9986):
    n = len(edges)

    def walk(step):
        total, j = 0.0, i
        for _ in range(n):
            k = (j + step) % n
            if k == i or edges[k] is None or float(edges[k][3] @ edges[i][3]) < cos_tol:
                break
            total += edges[k][2]
            j = k
        return total

    return walk(-1), walk(1)


def _snap_doors(edges, doors):
    gaps = {i: [] for i in range(len(edges))}
    report = []
    for door in doors or []:
        at = np.asarray(door["at"], dtype=np.float64)
        best = nearest_edge(at, edges)
        if best is None or best[0] > DOOR_SNAP_MAX:
            why = f"{best[0]:.1f} m from wall" if best else "no wall"
            report.append({"at": tuple(at), "ok": False, "why": why})
            continue
        dist, i, t = best
        p0, _, length, d, nrm = edges[i]
        width = min(float(door.get("width", DEFAULT_DOOR_WIDTH)), length - 2 * DOOR_MIN_PIECE)
        if width < DOOR_MIN_WIDTH:
            report.append({"at": tuple(at), "ok": False, "why": "wall edge is too short"})
            continue
        start = min(max(DOOR_MIN_PIECE, t - width / 2), length - DOOR_MIN_PIECE - width)
        gaps[i].append((start, start + width))
        center = p0 + d * (start + width / 2)
        report.append({"at": (float(center[0]), float(center[1])), "normal": (float(nrm[0]), float(nrm[1])),
                       "width": width, "snap_dist": dist, "ok": True, "spec": door,
                       "edge_len": length, "s_center": start + width / 2, "run": _run_extent(edges, i)})
    return gaps, report


def build_walls_ground(outer, height, tile_w, floor_h, default_kind, ground_kind, kind_of_side=None,
                       doors=None, recess=None, kind_of_edge=None):
    ring = _clockwise(outer)
    edges = ring_edges(ring, keep_short=True)
    gaps, report = _snap_doors(edges, doors)

    band_top = min(floor_h, height)
    has_upper = height > band_top + 0.05
    walls = {}

    def ground_quad(pa, pb, ua, ub, n):
        gv, gi = walls.setdefault(ground_kind, ([], []))
        _quad(gv, gi, pa, pb, 0.0, band_top, n, ua, ub, 0.0, band_top / floor_h)

    ground_layout = recess(ground_kind) if recess else None
    s_cum = 0.0
    for i, edge in enumerate(edges):
        if edge is None:
            continue
        p0, p1, length, d, nrm = edge
        openings = _merge_gaps(gaps[i])
        walls.setdefault(ground_kind, ([], []))

        for a, b in solid_pieces(openings, length, 1e-6):
            pa, pb = p0 + d * a, p0 + d * b
            if ground_layout:
                _wall_piece(walls, ground_kind, p0, d, nrm, a, b, 0.0, band_top, s_cum, tile_w, floor_h,
                            ground_layout)
            else:
                ground_quad(pa, pb, (s_cum + a) / tile_w, (s_cum + b) / tile_w, nrm)

        for a, b in openings:
            ground_quad(p0 + d * a, p0 + d * b, (s_cum + a) / tile_w, (s_cum + b) / tile_w, nrm)

        if has_upper:
            kind_up = _edge_kind(kind_of_edge, kind_of_side, default_kind, p0, p1, nrm)
            up_layout = recess(kind_up) if recess else None
            if up_layout:
                _wall_piece(walls, kind_up, p0, d, nrm, 0.0, length, band_top, height, s_cum, tile_w, floor_h,
                            up_layout)
            else:
                uv, ui = walls.setdefault(kind_up, ([], []))
                _quad(uv, ui, p0, p1, band_top, height, nrm, s_cum / tile_w, (s_cum + length) / tile_w,
                      band_top / floor_h, height / floor_h)
        s_cum += length

    return {"walls": _arrays(walls), "doors": report}


def _plinth_walls(outer, lift, tile_w, floor_h):
    v, idx, s = [], [], 0.0
    for p0, p1, length, _, n in ring_edges(_clockwise(outer)):
        _quad(v, idx, p0, p1, 0.0, lift, n, s / tile_w, (s + length) / tile_w, 0.0, lift / floor_h)
        s += length
    return np.array(v, np.float32), np.array(idx, np.uint32)


def _raised(mesh, dy):
    v = mesh[0].copy()
    v[:, 1] += dy
    return v, mesh[1]


def extrude_arrays(outer, holes, height, tile_w=10.8, floor_h=3.6, roof_tile=6.0,
                   kind_of_side=None, default_kind="main", roof_only=False, base=0.0,
                   ground_kind=None, doors=None, lift=0.0, plinth=None, recess=None,
                   kind_of_edge=None):
    outer = clean_ring(outer)
    holes = [clean_ring(h) for h in (holes or []) if len(h) >= 3]
    if len(outer) < 3:
        raise ValueError("Outer ring must contain at least three vertices")

    door_report = []
    if roof_only:
        walls = {}
    elif (ground_kind or doors) and base == 0:
        ground = build_walls_ground(outer, height, tile_w, floor_h, default_kind, ground_kind or default_kind,
                                    kind_of_side, doors, recess=recess, kind_of_edge=kind_of_edge)
        walls, door_report = ground["walls"], ground["doors"]
    else:
        walls = build_walls(outer, holes, height, tile_w, floor_h, kind_of_side, default_kind, base=base,
                            recess=recess, kind_of_edge=kind_of_edge)

    roof_v, roof_i, forced = build_roof(outer, height, roof_tile, both_faces=roof_only)
    bottom = build_underside(outer, base, roof_tile) if (base > 0 and not roof_only) else None
    res = {"walls": walls, "roof": (roof_v, roof_i), "bottom": bottom, "forced": forced,
           "holes_ignored": bool(holes), "lift": float(lift), "doors": door_report}

    if lift:
        res["walls"] = {k: _raised(m, lift) for k, m in res["walls"].items()}
        res["roof"] = _raised(res["roof"], lift)
        if res["bottom"] is not None:
            res["bottom"] = _raised(res["bottom"], lift)
        if plinth is None:
            plinth = base == 0 and not roof_only
        if plinth:
            plinth_kind = ground_kind or default_kind
            plinth_v, plinth_i = _plinth_walls(outer, lift, tile_w, floor_h)
            if plinth_kind in res["walls"]:
                v0, i0 = res["walls"][plinth_kind]
                res["walls"][plinth_kind] = (np.vstack([v0, plinth_v]), np.concatenate([i0, plinth_i + len(v0)]))
            else:
                res["walls"][plinth_kind] = (plinth_v, plinth_i)
    return res
