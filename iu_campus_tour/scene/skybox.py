import numpy as np
from OpenGL.GL import (glDepthFunc, glDisable, glEnable,
                       GL_LEQUAL, GL_LESS, GL_CULL_FACE)

import config
from graphics.shader import Shader
from graphics.mesh import create_sphere
from graphics.texture import Cubemap

NIGHT_SKY = np.array((0.07, 0.09, 0.18), np.float32)
DUSK_SKY = np.array((0.60, 0.30, 0.35), np.float32) * 0.7


def _smoothstep(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


# CPU copy of skybox.frag's time-of-day colouring, for surfaces that reflect the sky:
# (multiplier for the cubemap colour, dusk glow added near the horizon).
def sky_tint(sun_dir):
    h = float(np.asarray(sun_dir, np.float32)[1] / max(np.linalg.norm(sun_dir), 1e-6))
    day = _smoothstep(-0.25, 0.2, h)
    dusk = 1.0 - _smoothstep(0.0, 0.35, abs(h))
    return NIGHT_SKY + (1.0 - NIGHT_SKY) * day, DUSK_SKY * dusk


class Skybox:
    def __init__(self):
        self.shader = Shader.from_files("skybox.vert", "skybox.frag")
        self.dome = create_sphere()
        self.cubemap = Cubemap.load_or_procedural(config.SKYBOX_DIR)

    def draw(self, view, projection, sun_dir, sun_color, cloud=0.0, fog_color=(0.0, 0.0, 0.0),
             fog_amount=0.0, flash=0.0):
        view_rotation = view.copy()
        view_rotation[:3, 3] = 0.0

        glDepthFunc(GL_LEQUAL)
        glDisable(GL_CULL_FACE)     
        self.shader.use()
        self.shader.set_mat4("uView", view_rotation)
        self.shader.set_mat4("uProjection", projection)
        self.shader.set_int("uSkybox", 0)
        self.shader.set_vec3("uSunDir", *sun_dir)
        self.shader.set_vec3("uSunColor", *sun_color)
        self.shader.set_float("uCloud", float(cloud))
        self.shader.set_vec3("uFogColor", *(float(c) for c in fog_color))
        self.shader.set_float("uFogAmount", float(fog_amount))
        self.shader.set_float("uFlash", float(flash))
        self.cubemap.bind(0)
        self.dome.draw()
        glEnable(GL_CULL_FACE)
        glDepthFunc(GL_LESS)
