import pygame
from OpenGL.GL import glViewport

import config

DEPTH_BUFFER_BITS = 24


class Window:

    def __init__(self, width=config.WINDOW_WIDTH, height=config.WINDOW_HEIGHT):
        pygame.init()

        set_attr = pygame.display.gl_set_attribute
        set_attr(pygame.GL_CONTEXT_MAJOR_VERSION, config.GL_MAJOR)
        set_attr(pygame.GL_CONTEXT_MINOR_VERSION, config.GL_MINOR)
        set_attr(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        set_attr(pygame.GL_DEPTH_SIZE, DEPTH_BUFFER_BITS)
        if config.MSAA_SAMPLES > 0:
            set_attr(pygame.GL_MULTISAMPLEBUFFERS, 1)
            set_attr(pygame.GL_MULTISAMPLESAMPLES, config.MSAA_SAMPLES)
        self._open((width, height))
        pygame.display.set_caption(config.WINDOW_TITLE)

        self.width, self.height = width, height
        self.minimized = False
        glViewport(0, 0, width, height)

    @staticmethod
    def _open(size):
        flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
        vsync = 1 if config.VSYNC else 0
        attempts = [(vsync, True), (vsync, False), (0, False)]
        for use_vsync, use_msaa in attempts:
            if not use_msaa:
                pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 0)
                pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 0)
            try:
                pygame.display.set_mode(size, flags, vsync=use_vsync)
                return
            except pygame.error:
                continue

    @property
    def aspect(self):
        return self.width / max(self.height, 1)

    def resize(self, width, height):
        if width <= 0 or height <= 0:
            self.minimized = True
            return
        self.minimized = False
        self.width, self.height = width, height
        glViewport(0, 0, width, height)

    def swap(self):
        pygame.display.flip()

    def set_title(self, title):
        pygame.display.set_caption(title)

    def close(self):
        pygame.quit()
