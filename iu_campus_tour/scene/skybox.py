"""Skybox that surrounds and follows the camera."""

from OpenGL.GL import (glDepthFunc, glDisable, glEnable,
                       GL_LEQUAL, GL_LESS, GL_CULL_FACE)

import config
from graphics.shader import Shader
from graphics.mesh import create_box
from graphics.texture import Cubemap


class Skybox:
    def __init__(self):
        self.shader = Shader.from_files("skybox.vert", "skybox.frag")
        self.cube = create_box()
        self.cubemap = Cubemap.load_or_procedural(config.SKYBOX_DIR)

    def draw(self, view, projection, sun_dir, sun_color):
        view_rot = view.copy()
        view_rot[:3, 3] = 0.0       # rotation only: the sky stays centred on the camera

        glDepthFunc(GL_LEQUAL)      # the sky is drawn at the far plane, behind everything
        glDisable(GL_CULL_FACE)     # the cube is seen from inside
        self.shader.use()
        self.shader.set_mat4("uView", view_rot)
        self.shader.set_mat4("uProjection", projection)
        self.shader.set_int("uSkybox", 0)
        self.shader.set_vec3("uSunDir", *sun_dir)
        self.shader.set_vec3("uSunColor", *sun_color)
        self.cubemap.bind(0)
        self.cube.draw()
        glEnable(GL_CULL_FACE)
        glDepthFunc(GL_LESS)
