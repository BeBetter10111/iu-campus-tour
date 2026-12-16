from typing import NamedTuple, Protocol

import numpy as np

import config
from graphics import math3d as m3d


class WorldTick(NamedTuple):
    player_xz: tuple = None
    day_phase: float = 0.0
    campus_open: bool = True
    campus_closing: bool = False
    day_seconds: float = config.DAY_NIGHT_DURATION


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

    def set_pose(self, x, y, z, yaw_deg, roll_deg=0.0):
        rotation = m3d.rotate_y(np.radians(yaw_deg))
        if roll_deg:
            rotation = rotation @ m3d.rotate_x(np.radians(roll_deg))
        self.model = (m3d.translate(x, y, z) @ rotation).astype(np.float32)
        self.normal_matrix = np.ascontiguousarray(rotation[:3, :3], dtype=np.float32)


class Scene:
    def __init__(self):
        self.objects = []
        self.entities = []
        self.lamps = np.zeros((0, 3), np.float32)
        self._static_boxes = None

    def add(self, obj):
        self.objects.append(obj)
        self.objects.sort(key=lambda o: id(o.texture))
        self._static_boxes = None
        return obj

    def _static_centers_extents(self):
        if self._static_boxes is None:
            lo = np.array([obj.cull_min for obj in self.objects], np.float32).reshape(-1, 3)
            hi = np.array([obj.cull_max for obj in self.objects], np.float32).reshape(-1, 3)
            self._static_boxes = ((lo + hi) * 0.5, (hi - lo) * 0.5)
        return self._static_boxes

    def _visible_static(self, frustum):
        if frustum is None or not self.objects:
            return self.objects
        mask = m3d.boxes_in_frustum(frustum, *self._static_centers_extents())
        return [obj for obj, inside in zip(self.objects, mask) if inside]

    @staticmethod
    def _visible_dynamic(objects, frustum):
        if frustum is None or not objects:
            return objects
        models = np.array([obj.model for obj in objects], np.float32)
        lo = np.array([obj.mesh.bounds_min for obj in objects], np.float32)
        hi = np.array([obj.mesh.bounds_max for obj in objects], np.float32)
        rotation = models[:, :3, :3]
        centers = np.einsum("nij,nj->ni", rotation, (lo + hi) * 0.5) + models[:, :3, 3]
        extents = np.einsum("nij,nj->ni", np.abs(rotation), (hi - lo) * 0.5)
        mask = m3d.boxes_in_frustum(frustum, centers, extents)
        return [obj for obj, inside in zip(objects, mask) if inside]

    def add_entity(self, entity):
        self.entities.append(entity)
        return entity

    def has_motion(self):
        return any(entity.moving for entity in self.entities)

    def map_markers(self):
        markers = (entity.map_marker() for entity in self.entities)
        return [marker for marker in markers if marker is not None]

    def circles(self):
        parts = [entity.circles() for entity in self.entities]
        parts = [part for part in parts if len(part)]
        return np.concatenate(parts) if parts else NO_CIRCLES

    def _entity_drawables(self, culled):
        return [obj for entity in self.entities if entity.culled == culled for obj in entity.drawables()]

    def update_dynamic(self, dt, player_xz=None, campus_open=True, campus_closing=False, day_phase=0.0,
                       day_seconds=config.DAY_NIGHT_DURATION):
        tick = WorldTick(player_xz, day_phase, campus_open, campus_closing, day_seconds)
        for entity in self.entities:
            entity.update(dt, tick)

    # frustum: planes from m3d.frustum_planes; None draws everything.
    def draw(self, shader, eye=None, frustum=None):
        shader.set_int("uTexture", 0)
        self._draw(shader, self._visible_static(frustum), depth=False)
        self._draw_entities(shader, False, eye, getattr(config, "DYNAMIC_DRAW_DISTANCE", None), frustum)

    # frustum here is a shadow cascade's box (graphics.cascades.caster_planes), open toward the sun,
    # so casters outside the camera view still throw shadows into it.
    def draw_depth(self, shader, eye=None, frustum=None):
        self._draw(shader, self._visible_static(frustum), depth=True)
        self._draw_entities(shader, True, eye, getattr(config, "DYNAMIC_SHADOW_DISTANCE", None), frustum)

    def _draw_entities(self, shader, depth, eye, max_dist, frustum=None):
        near = self._visible_dynamic(self._entity_drawables(culled=False), frustum)
        far = self._visible_dynamic(self._entity_drawables(culled=True), frustum)
        self._draw(shader, near, depth)
        self._draw(shader, far, depth, eye=eye, max_dist=max_dist)

    @staticmethod
    def _draw(shader, objects, depth, eye=None, max_dist=None):
        last_texture = None
        cull = eye is not None and max_dist
        if cull:
            eye_x, eye_z, max_dist_sq = float(eye[0]), float(eye[2]), float(max_dist) ** 2
        for obj in objects:
            if depth and not obj.cast_shadow:
                continue
            if not getattr(obj, "visible", True):
                continue
            if cull:
                dist_sq = (obj.model[0, 3] - eye_x) ** 2 + (obj.model[2, 3] - eye_z) ** 2
                if dist_sq > max_dist_sq:
                    continue
            if not depth and obj.texture is not last_texture:
                # Look up (and maybe create) the normal map first: creating a texture binds it to the active unit.
                normal_map = getattr(obj.texture, "normal_map", None) or flat_normal_map()
                obj.texture.bind(0)
                normal_map.bind(NORMAL_MAP_UNIT)
                last_texture = obj.texture
            shader.set_mat4("uModel", obj.model)
            if not depth:
                shader.set_mat3("uNormalMatrix", obj.normal_matrix)
                shader.set_float("uSpecular", obj.specular)
                shader.set_float("uShininess", obj.shininess)
            obj.mesh.draw()
