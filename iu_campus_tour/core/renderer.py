import numpy as np
from OpenGL.GL import (
    glClearColor, glClear, glEnable, glDisable,
    GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST, GL_CULL_FACE, GL_DEPTH_CLAMP,
)

import config
from graphics import math3d as m3d
from graphics.cascades import ShadowCascades, caster_planes
from graphics.precipitation import Precipitation
from graphics.shader import Shader
from graphics.shadow_map import ShadowMapArray
from scene.scene import NORMAL_MAP_UNIT
from scene.skybox import sky_tint
from scene.weather import apply_to_light, fog_color, fog_density, ground_params, sky_params

LAMP_DAYLIGHT_ON = 0.55
LAMP_FADE_RANGE = 0.35
MAX_LAMPS = 24
SHADOW_UNIT = 1
ENV_UNIT = 2
SHADOW_FADE_START = 1.0
SHADOW_FADE_END = 0.5

DEBUG_NAMES = ("normal", "shadow factor", "normals", "cascades")


class Renderer:

    def __init__(self, window):
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glClearColor(*config.CLEAR_COLOR)

        self.window = window
        self.shader = Shader.from_files("phong.vert", "phong.frag")
        self.depth_shader = Shader.from_files("shadow.vert", "shadow.frag")
        self.cascades = ShadowCascades()
        count = self.cascades.count
        self.shadow_map = ShadowMapArray(config.SHADOW_MAP_SIZE, count)
        self.precipitation = Precipitation()
        # Per cascade: the Cascade its layer was last drawn with (the shader samples with that one),
        # frames since that draw, and whether scene motion made it stale.
        self._drawn = [None] * count
        self._age = [0] * count
        self._dirty = [True] * count

        self.use_blinn = False
        self.shadows_on = True
        self.normal_maps_on = True
        self.reflections_on = True
        self.debug_mode = 0

    @property
    def debug_name(self):
        return DEBUG_NAMES[self.debug_mode]

    def toggle_blinn(self):
        self.use_blinn = not self.use_blinn
        return self.use_blinn

    def toggle_normal_maps(self):
        self.normal_maps_on = not self.normal_maps_on
        return self.normal_maps_on

    def toggle_reflections(self):
        self.reflections_on = not self.reflections_on
        return self.reflections_on

    def toggle_shadows(self):
        self.shadows_on = not self.shadows_on
        self.invalidate_shadows()
        return self.shadows_on

    def cycle_debug(self):
        self.debug_mode = (self.debug_mode + 1) % len(DEBUG_NAMES)
        return self.debug_name

    def invalidate_shadows(self, changed=True):
        if changed:
            self._dirty = [True] * len(self._dirty)

    def shadow_strength(self, light, weather=None):
        if not self.shadows_on:
            return 0.0
        fade = (light.daylight - SHADOW_FADE_END) / (SHADOW_FADE_START - SHADOW_FADE_END)
        _color, _ambient, cloud_scale = apply_to_light(light, weather)
        return float(np.clip(fade, 0.0, 1.0)) * cloud_scale

    def render_world(self, scene, skybox, camera, light, weather=None):
        view = camera.get_view_matrix()
        projection = camera.get_projection_matrix(self.window.aspect)
        scene.begin_frame()
        if self.shadow_strength(light, weather) > 0.0:
            self._update_shadow_maps(scene, camera, light, view)

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        light_color, ambient, _shadow_scale = apply_to_light(light, weather)
        self._set_scene_uniforms(scene, camera, light, view, projection, weather)
        self.shadow_map.bind(SHADOW_UNIT)
        skybox.cubemap.bind(ENV_UNIT)

        frustum = m3d.frustum_planes(projection @ view) if config.FRUSTUM_CULLING else None
        scene.draw(self.shader, eye=camera.position, frustum=frustum)
        skybox.draw(view, projection, light.sun_direction, light.color, **sky_params(light, weather))
        self.precipitation.draw(view, projection, camera.position, weather, light_color, ambient)

    def _layers_to_draw(self, cascades):
        layers = []
        for i, cascade in enumerate(cascades):
            self._age[i] += 1
            drawn = self._drawn[i]
            if drawn is not None and not self._dirty[i] and drawn.key == cascade.key:
                continue
            far = i >= config.SHADOW_FAR_CASCADE_START
            if far and drawn is not None and self._age[i] < config.SHADOW_FAR_CASCADE_INTERVAL:
                continue
            layers.append(i)
        return layers

    def _update_shadow_maps(self, scene, camera, light, view):
        cascades = self.cascades.compute(view, self.window.aspect, light.direction)
        layers = self._layers_to_draw(cascades)
        if not layers:
            return
        glEnable(GL_DEPTH_CLAMP)
        self.depth_shader.use()
        for i in layers:
            cascade = cascades[i]
            self.shadow_map.begin(i)
            self.depth_shader.set_mat4("uLightSpace", cascade.light_space)
            scene.draw_depth(self.depth_shader, eye=camera.position, frustum=caster_planes(cascade.light_space))
            self._drawn[i], self._age[i], self._dirty[i] = cascade, 0, False
        glDisable(GL_DEPTH_CLAMP)
        self.shadow_map.end(self.window.width, self.window.height)

    def _set_cascade_uniforms(self, shader):
        drawn = self._drawn
        if any(c is None for c in drawn):
            return
        texels = np.array([c.texel for c in drawn], np.float32)
        ranges = np.array([c.depth_range for c in drawn], np.float32)
        shader.set_mat4_array("uLightSpace", [c.light_space for c in drawn])
        shader.set_float_array("uCascadeFar", [c.far for c in drawn])
        shader.set_float_array("uCascadeOffset", texels * config.SHADOW_NORMAL_OFFSET)
        shader.set_float_array("uCascadeBias", texels * config.SHADOW_BIAS_TEXELS / ranges)
        shader.set_int("uCascadeCount", len(drawn))
        shader.set_float("uCascadeBlend", config.SHADOW_CASCADE_BLEND)
        shader.set_float("uShadowFar", self.cascades.max_distance)

    def _set_scene_uniforms(self, scene, camera, light, view, projection, weather=None):
        shader = self.shader
        strength = self.shadow_strength(light, weather)
        light_color, ambient, _shadow_scale = apply_to_light(light, weather)
        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_vec3("uLightDir", *light.direction)
        shader.set_vec3("uLightColor", *light_color)
        shader.set_vec3("uAmbient", *ambient)
        shader.set_vec3("uViewPos", *camera.position)
        shader.set_int("uBlinn", int(self.use_blinn))
        shader.set_int("uShadowsOn", int(strength > 0.0))
        shader.set_float("uShadowStrength", strength)
        shader.set_int("uDebug", self.debug_mode)
        shader.set_float("uShadowTexel", 1.0 / config.SHADOW_MAP_SIZE)
        shader.set_int("uShadowMap", SHADOW_UNIT)
        self._set_cascade_uniforms(shader)
        self._set_surface_uniforms(shader, light)
        shader.set_vec3("uFogColor", *fog_color(light, weather))
        shader.set_float("uFogDensity", fog_density(weather))
        ground = ground_params(weather)
        shader.set_float("uWetness", ground["wetness"])
        shader.set_float("uSnowCover", ground["snow_cover"])
        self._set_lamp_uniforms(scene.lamps, camera, light)

    def _set_surface_uniforms(self, shader, light):
        shader.set_int("uNormalMap", NORMAL_MAP_UNIT)
        shader.set_int("uNormalMapping", int(self.normal_maps_on))
        shader.set_float("uNormalStrength", config.NORMAL_MAP_STRENGTH)
        tint, dusk = sky_tint(light.sun_direction)
        shader.set_int("uEnvMap", ENV_UNIT)
        shader.set_int("uReflections", int(self.reflections_on))
        shader.set_vec3("uSkyTint", *tint)
        shader.set_vec3("uSkyDusk", *dusk)
        shader.set_float("uGlassReflect", config.GLASS_REFLECT)
        shader.set_float("uGlassF0", config.GLASS_F0)
        shader.set_float("uGlassShininess", config.GLASS_SHININESS)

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
