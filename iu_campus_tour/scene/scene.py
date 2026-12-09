import numpy as np

import config
from graphics import math3d as m3d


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
        self.dynamic = []
        self.traffic = None
        self.airplane = None
        self.lamps = np.zeros((0, 3), np.float32)

    def add(self, obj):
        self.objects.append(obj)
        self.objects.sort(key=lambda o: id(o.texture))
        return obj

    def add_dynamic(self, obj):
        self.dynamic.append(obj)
        return obj

    def update_dynamic(self, dt, player_xz=None, campus_open=True, campus_closing=False, day_phase=0.0):
        if self.airplane is not None:
            self.airplane.update(dt, day_phase)
        if self.traffic is None:
            return
        if hasattr(self.traffic, "set_open"):
            self.traffic.set_open(campus_open, closing=campus_closing)
        self.traffic.update(dt, player_xz)
        for agent in self.traffic.agents:
            if hasattr(agent, "obj"):
                agent.obj.visible = not getattr(agent, "hidden", False)
                agent.obj.set_pose(*agent.pose())

    def draw(self, shader, eye=None):
        shader.set_int("uTexture", 0)
        self._draw(shader, self.objects, depth=False)
        self._draw(shader, self.dynamic, depth=False, eye=eye,
                   max_dist=getattr(config, "DYNAMIC_DRAW_DISTANCE", None))
        if self.airplane is not None:
            self._draw(shader, [self.airplane.obj], depth=False)

    def draw_depth(self, shader, eye=None):
        self._draw(shader, self.objects, depth=True)
        self._draw(shader, self.dynamic, depth=True, eye=eye,
                   max_dist=getattr(config, "DYNAMIC_SHADOW_DISTANCE", None))
        if self.airplane is not None:
            self._draw(shader, [self.airplane.obj], depth=True)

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
                obj.texture.bind(0)
                last_texture = obj.texture
            shader.set_mat4("uModel", obj.model)
            if not depth:
                shader.set_mat3("uNormalMatrix", obj.normal_matrix)
                shader.set_float("uSpecular", obj.specular)
                shader.set_float("uShininess", obj.shininess)
            obj.mesh.draw()
