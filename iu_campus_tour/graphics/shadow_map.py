import numpy as np
from OpenGL.GL import (
    glGenTextures, glBindTexture, glTexImage3D, glTexParameteri, glTexParameterfv,
    glGenFramebuffers, glBindFramebuffer, glFramebufferTextureLayer,
    glDrawBuffer, glReadBuffer, glViewport, glClear, glCullFace, glActiveTexture,
    GL_TEXTURE_2D_ARRAY, GL_TEXTURE0, GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
    GL_DEPTH_COMPONENT, GL_DEPTH_COMPONENT24, GL_FLOAT, GL_NONE,
    GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T,
    GL_TEXTURE_BORDER_COLOR, GL_LINEAR, GL_CLAMP_TO_BORDER,
    GL_TEXTURE_COMPARE_MODE, GL_TEXTURE_COMPARE_FUNC, GL_COMPARE_REF_TO_TEXTURE, GL_LEQUAL,
    GL_DEPTH_BUFFER_BIT, GL_FRONT, GL_BACK,
)


# One depth layer per shadow cascade. Compare mode + linear filtering makes every lookup a
# hardware 2x2 percentage-closer filter (sampler2DArrayShadow in the shader).
class ShadowMapArray:

    def __init__(self, size, layers):
        self.size, self.layers = size, layers

        self.texture = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D_ARRAY, self.texture)
        glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_DEPTH_COMPONENT24, size, size, layers, 0,
                     GL_DEPTH_COMPONENT, GL_FLOAT, None)
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER)
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER)
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE)
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL)
        glTexParameterfv(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_BORDER_COLOR,
                         np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32))

        self.fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, self.texture, 0, 0)
        glDrawBuffer(GL_NONE)
        glReadBuffer(GL_NONE)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def begin(self, layer):
        glViewport(0, 0, self.size, self.size)
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, self.texture, 0, layer)
        glClear(GL_DEPTH_BUFFER_BIT)
        glCullFace(GL_FRONT)

    def end(self, width, height):
        glCullFace(GL_BACK)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glViewport(0, 0, width, height)

    def bind(self, unit=1):
        glActiveTexture(GL_TEXTURE0 + unit)
        glBindTexture(GL_TEXTURE_2D_ARRAY, self.texture)
