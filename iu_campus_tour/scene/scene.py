import math
from typing import NamedTuple, Protocol

import numpy as np

import config
from graphics import math3d as m3d
from scene.static_chunks import build_chunks


class WorldTick(NamedTuple):
    player_xz: tuple = None
    day_phase: float = 0.0
    campus_open: bool = True
    campus_closing: bool = False
    day_seconds: float = config.DAY_NIGHT_DURATION
    # (x, z, r) of what the player occupies, for traffic to stop at; None means a person at player_xz.
    player_circles: list = None


class MapMarker(NamedTuple):
    x: float
    z: float
    radius: float
    color: tuple


NO_CIRCLES = np.zeros((0, 4), np.float32)
NORMAL_MAP_UNIT = 3
_flat_normal = None


# Textures without a normal map get this 1x1 "straight up" one, so the shader needs no branch.
def flat_normal_map():
    global _flat_normal
    if _flat_normal is None:
        from graphics.texture import Texture
        _flat_normal = Texture(np.array([[[128, 128, 255, 255]]], np.uint8))
    return _flat_normal


# Anything that moves on its own. Register with Scene.add_entity; drawing, shadows,
# the minimap, player collision and the tour then pick it up without being edited.
class Entity(Protocol):
    moving: bool
    # True: drawn only near the camera (config.DYNAMIC_DRAW_DISTANCE / DYNAMIC_SHADOW_DISTANCE).
    culled: bool

    def update(self, dt: float, tick: WorldTick) -> None: ...

    def drawables(self) -> list: ...

    def map_marker(self) -> "MapMarker | None": ...

    # Rows of (x, z, radius, top) the player and the tour must not walk into.
    def circles(self) -> np.ndarray: ...


class SceneObject:

    def __init__(self, mesh, texture, position=(0, 0, 0), rotation_y=0.0, scale=(1, 1, 1),
                 specular=0.1, shininess=32.0, cast_shadow=True, collidable=True):
        self.mesh, self.texture = mesh, texture
        self.specular, self.shininess = specular, shininess
        self.cast_shadow, self.collidable = cast_shadow, collidable

        self.model = (m3d.translate(*position)
                      @ m3d.rotate_y(np.radians(rotation_y))
                      @ m3d.scale(*scale))
        self.normal_matrix = np.linalg.inv(self.model[:3, :3]).T.astype(np.float32)
        self._compute_world_aabb()

    def _compute_world_aabb(self):
        lo, hi = self.mesh.bounds_min, self.mesh.bounds_max
        corners = np.array([[x, y, z, 1.0]
                            for x in (lo[0], hi[0])
                            for y in (lo[1], hi[1])
                            for z in (lo[2], hi[2])], dtype=np.float32)
        world = (self.model @ corners.T).T[:, :3]
        self.aabb_min = world.min(axis=0)
        self.aabb_max = world.max(axis=0)
        # Visual bounds for frustum culling; aabb_* may later be replaced by a collision box.
        self.cull_min, self.cull_max = self.aabb_min.copy(), self.aabb_max.copy()


class DynamicObject:

    def __init__(self, mesh, texture, specular=0.1, shininess=32.0, cast_shadow=True):
        self.mesh, self.texture = mesh, texture
        self.specular, self.shininess, self.cast_shadow = specular, shininess, cast_shadow
        self.model = np.identity(4, dtype=np.float32)
        self.normal_matrix = np.identity(3, dtype=np.float32)
        self.visible = True

    # Same result as translate @ rotate_y(yaw) @ rotate_z(pitch) @ rotate_x(roll), written out to skip
    # small numpy products.
    def set_pose(self, x, y, z, yaw_deg, roll_deg=0.0, pitch_deg=0.0):
        yaw = math.radians(yaw_deg)
        c, s = math.cos(yaw), math.sin(yaw)
        if roll_deg or pitch_deg:
            roll, pitch = math.radians(roll_deg), math.radians(pitch_deg)
            cr, sr = math.cos(roll), math.sin(roll)
            cp, sp = math.cos(pitch), math.sin(pitch)
            rows = ((c * cp, s * sr - c * sp * cr, c * sp * sr + s * cr),
                    (sp, cp * cr, -cp * sr),
                    (-s * cp, s * sp * cr + c * sr, c * cr - s * sp * sr))
        else:
            rows = ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
        (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = rows
        self.model = np.array(((r00, r01, r02, x), (r10, r11, r12, y), (r20, r21, r22, z),
                               (0.0, 0.0, 0.0, 1.0)), np.float32)
        self.normal_matrix = np.array(rows, np.float32)


# World-space bounding boxes of meshes under their model matrices: (centers, half extents).
def world_bounds(models, meshes):
    lo = np.array([mesh.bounds_min for mesh in meshes], np.float32)
    hi = np.array([mesh.bounds_max for mesh in meshes], np.float32)
    rotation = models[:, :3, :3]
    centers = np.einsum("nij,nj->ni", rotation, (lo + hi) * 0.5) + models[:, :3, 3]
    extents = np.einsum("nij,nj->ni", np.abs(rotation), (hi - lo) * 0.5)
    return centers, extents


# Objects that share mesh, texture and material draw as one instanced call: [(example, indices)].
def group_by_look(objects):
    groups = {}
    for i, obj in enumerate(objects):
        key = (id(obj.mesh), id(obj.texture), obj.specular, obj.shininess)
        groups.setdefault(key, (obj, []))[1].append(i)
    return [(obj, np.array(indices, np.intp)) for obj, indices in groups.values()]


# Every visible entity drawable with its pose stacked, taken once per frame and shared by all passes.
class DynamicSnapshot:

    def __init__(self, objects, culled):
        self.objects = objects
        self.culled = np.array(culled, bool)
        self.casts = np.array([obj.cast_shadow for obj in objects], bool)
        self.models = np.array([obj.model for obj in objects], np.float32).reshape(-1, 4, 4)
        self.normals = np.array([obj.normal_matrix for obj in objects], np.float32).reshape(-1, 3, 3)
        if objects:
            self.centers, self.extents = world_bounds(self.models, [obj.mesh for obj in objects])
        self.groups = group_by_look(objects)

    # max_dist applies only to drawables of culled entities.
    def mask(self, depth, frustum=None, eye=None, max_dist=None):
        mask = self.casts.copy() if depth else np.ones(len(self.objects), bool)
        if frustum is not None and len(self.objects):
            mask &= m3d.boxes_in_frustum(frustum, self.centers, self.extents)
        if eye is not None and max_dist:
            dist_sq = (self.models[:, 0, 3] - float(eye[0])) ** 2 + (self.models[:, 2, 3] - float(eye[2])) ** 2
            mask &= ~self.culled | (dist_sq <= float(max_dist) ** 2)
        return mask


class Scene:
    def __init__(self):
        self.objects = []
        self.entities = []
        self.lamps = np.zeros((0, 3), np.float32)
        self._static_chunks = None
        self._static_boxes = None
        self._snapshot = None
        self._batches = {}
        self._last_texture = None
        # Draw calls since the last begin_frame.
        self.draw_calls = 0

    def add(self, obj):
        self.objects.append(obj)
        self.objects.sort(key=lambda o: id(o.texture))
        self._static_chunks = self._static_boxes = None
        return obj

    # Call once per frame after update_dynamic, before any draw.
    def begin_frame(self):
        self.draw_calls = 0
        self._snapshot = None

    def static_chunks(self):
        if self._static_chunks is None:
            self._static_chunks = build_chunks(self.objects)
        return self._static_chunks

    def _static_centers_extents(self):
        if self._static_boxes is None:
            chunks = self.static_chunks()
            lo = np.array([chunk.cull_min for chunk in chunks], np.float32).reshape(-1, 3)
            hi = np.array([chunk.cull_max for chunk in chunks], np.float32).reshape(-1, 3)
            self._static_boxes = ((lo + hi) * 0.5, (hi - lo) * 0.5)
        return self._static_boxes

    def _visible_static(self, frustum):
        chunks = self.static_chunks()
        if frustum is None or not chunks:
            return chunks
        mask = m3d.boxes_in_frustum(frustum, *self._static_centers_extents())
        return [chunk for chunk, inside in zip(chunks, mask) if inside]

    @staticmethod
    def _visible_dynamic(objects, frustum):
        if frustum is None or not objects:
            return objects
        models = np.array([obj.model for obj in objects], np.float32)
        mask = m3d.boxes_in_frustum(frustum, *world_bounds(models, [obj.mesh for obj in objects]))
        return [obj for obj, inside in zip(objects, mask) if inside]

    def dynamic_snapshot(self):
        if self._snapshot is None:
            objects, culled = [], []
            for entity in self.entities:
                for obj in entity.drawables():
                    if getattr(obj, "visible", True):
                        objects.append(obj)
                        culled.append(entity.culled)
            self._snapshot = DynamicSnapshot(objects, culled)
        return self._snapshot

    def add_entity(self, entity):
        self.entities.append(entity)
        return entity

    def has_motion(self):
        return any(entity.moving for entity in self.entities)

    def map_markers(self):
        markers = (entity.map_marker() for entity in self.entities)
        return [marker for marker in markers if marker is not None]

    def circles(self, exclude=None):
        parts = [entity.circles() for entity in self.entities if entity is not exclude]
        parts = [part for part in parts if len(part)]
        return np.concatenate(parts) if parts else NO_CIRCLES

    def update_dynamic(self, dt, player_xz=None, campus_open=True, campus_closing=False, day_phase=0.0,
                       day_seconds=config.DAY_NIGHT_DURATION, player_circles=None):
        tick = WorldTick(player_xz, day_phase, campus_open, campus_closing, day_seconds, player_circles)
        for entity in self.entities:
            entity.update(dt, tick)

    # frustum: planes from m3d.frustum_planes; None draws everything.
    def draw(self, shader, eye=None, frustum=None):
        shader.set_int("uTexture", 0)
        self._last_texture = None
        self._draw_static(shader, frustum, depth=False)
        self._draw_dynamic(shader, False, eye, getattr(config, "DYNAMIC_DRAW_DISTANCE", None), frustum)

    # frustum here is a shadow cascade's box (graphics.cascades.caster_planes), open toward the sun,
    # so casters outside the camera view still throw shadows into it.
    def draw_depth(self, shader, eye=None, frustum=None):
        self._draw_static(shader, frustum, depth=True)
        self._draw_dynamic(shader, True, eye, getattr(config, "DYNAMIC_SHADOW_DISTANCE", None), frustum)

    def _draw_static(self, shader, frustum, depth):
        for chunk in self._visible_static(frustum):
            if depth and not chunk.cast_shadow:
                continue
            self._draw_batch(shader, chunk.batch(), chunk, depth)

    def _draw_dynamic(self, shader, depth, eye, max_dist, frustum=None):
        snapshot = self.dynamic_snapshot()
        if not snapshot.objects:
            return
        mask = snapshot.mask(depth, frustum, eye, max_dist)
        for look, indices in snapshot.groups:
            chosen = indices[mask[indices]]
            if not len(chosen):
                continue
            batch = self._batch_for(look.mesh)
            batch.upload(snapshot.models[chosen], snapshot.normals[chosen])
            self._draw_batch(shader, batch, look, depth)

    # One reusable batch per dynamic mesh; each group uploads and draws before the next reuses it.
    def _batch_for(self, mesh):
        batch = self._batches.get(id(mesh))
        if batch is None or batch.mesh is not mesh:
            from graphics.mesh import InstanceBatch
            batch = self._batches[id(mesh)] = InstanceBatch(mesh)
        return batch

    # look: anything with texture, specular and shininess (a chunk or an example object).
    def _draw_batch(self, shader, batch, look, depth):
        if not depth:
            if look.texture is not self._last_texture:
                # Look up (and maybe create) the normal map first: creating a texture binds it to the active unit.
                normal_map = getattr(look.texture, "normal_map", None) or flat_normal_map()
                look.texture.bind(0)
                normal_map.bind(NORMAL_MAP_UNIT)
                self._last_texture = look.texture
            shader.set_float("uSpecular", look.specular)
            shader.set_float("uShininess", look.shininess)
        batch.draw()
        self.draw_calls += 1
