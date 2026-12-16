import numpy as np
from OpenGL.GL import (
    glClearColor, glClear, glEnable, glDisable,
    GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST, GL_CULL_FACE, GL_DEPTH_CLAMP,
)

import config
from graphics import math3d as m3d
from graphics.shader import Shader
from graphics.shadow_map import ShadowMap

LAMP_DAYLIGHT_ON = 0.55
LAMP_FADE_RANGE = 0.35
MAX_LAMPS = 24
SHADOW_FADE_START = 1.0
SHADOW_FADE_END = 0.5

DEBUG_NAMES = ("normal", "shadow factor", "normals")


class Renderer:

    def __init__(self, window):
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glClearColor(*config.CLEAR_COLOR)

        self.window = window
        self.shader = Shader.from_files("phong.vert", "phong.frag")
        self.depth_shader = Shader.from_files("shadow.vert", "shadow.frag")
        self.shadow_map = ShadowMap(config.SHADOW_MAP_SIZE)

        self.use_blinn = False
        self.shadows_on = True
        self.debug_mode = 0
        self._shadow_dirty = True

    @property
    def debug_name(self):
        return DEBUG_NAMES[self.debug_mode]

    def toggle_blinn(self):
        self.use_blinn = not self.use_blinn
        return self.use_blinn

    def toggle_shadows(self):
        self.shadows_on = not self.shadows_on
        self._shadow_dirty = True
        return self.shadows_on

    def cycle_debug(self):
        self.debug_mode = (self.debug_mode + 1) % len(DEBUG_NAMES)
        return self.debug_name

    def invalidate_shadows(self, changed=True):
        self._shadow_dirty = self._shadow_dirty or bool(changed)

    def shadow_strength(self, light):
        if not self.shadows_on:
            return 0.0
        fade = (light.daylight - SHADOW_FADE_END) / (SHADOW_FADE_START - SHADOW_FADE_END)
        return float(np.clip(fade, 0.0, 1.0))

    def render_world(self, scene, skybox, camera, light):
        if self.shadow_strength(light) > 0.0 and self._shadow_dirty:
            self._render_shadow_pass(scene, camera, light)
            self._shadow_dirty = False

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        view = camera.get_view_matrix()
        projection = camera.get_projection_matrix(self.window.aspect)

        self._set_scene_uniforms(scene, camera, light, view, projection)
        self.shadow_map.bind(1)

        frustum = m3d.frustum_planes(projection @ view) if config.FRUSTUM_CULLING else None
        scene.draw(self.shader, eye=camera.position, frustum=frustum)
        skybox.draw(view, projection, light.sun_direction, light.color)

    def _render_shadow_pass(self, scene, camera, light):
        self.shadow_map.begin()
        glEnable(GL_DEPTH_CLAMP)
        self.depth_shader.use()
        self.depth_shader.set_mat4("uLightSpace", light.light_space)
        scene.draw_depth(self.depth_shader, eye=camera.position)
        glDisable(GL_DEPTH_CLAMP)
        self.shadow_map.end(self.window.width, self.window.height)

    def _set_scene_uniforms(self, scene, camera, light, view, projection):
        shader = self.shader
        strength = self.shadow_strength(light)
        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_mat4("uLightSpace", light.light_space)
        shader.set_vec3("uLightDir", *light.direction)
        shader.set_vec3("uLightColor", *light.color)
        shader.set_vec3("uAmbient", *light.ambient)
        shader.set_vec3("uViewPos", *camera.position)
        shader.set_int("uBlinn", int(self.use_blinn))
        shader.set_int("uShadowsOn", int(strength > 0.0))
        shader.set_float("uShadowStrength", strength)
        shader.set_int("uDebug", self.debug_mode)
        shader.set_float("uShadowTexel", 1.0 / config.SHADOW_MAP_SIZE)
        shader.set_float("uNormalOffset", light.normal_offset)
        shader.set_float("uBias", config.SHADOW_BIAS)
        shader.set_int("uShadowMap", 1)
        self._set_lamp_uniforms(scene.lamps, camera, light)

    def _set_lamp_uniforms(self, lamps, camera, light):
        shader = self.shader
        if len(lamps):
            strength = float(np.clip((LAMP_DAYLIGHT_ON - light.daylight) / LAMP_FADE_RANGE, 0.0, 1.0))
        else:
            strength = 0.0
        shader.set_float("uLampStrength", strength)
        if strength <= 0.0:
            shader.set_int("uLampCount", 0)
            return
        dist_sq = ((lamps[:, 0] - camera.position[0]) ** 2
                   + (lamps[:, 2] - camera.position[2]) ** 2)
        nearest = lamps[np.argsort(dist_sq)[:MAX_LAMPS]]
        shader.set_vec3_array("uLampPos", nearest)
        shader.set_int("uLampCount", len(nearest))
