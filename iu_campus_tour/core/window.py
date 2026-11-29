import pygame
from OpenGL.GL import (
    glGetString, glViewport,
    GL_VERSION, GL_RENDERER, GL_SHADING_LANGUAGE_VERSION,
)

import config


class Window:
    def __init__(self, width=config.WINDOW_WIDTH, height=config.WINDOW_HEIGHT):
        pygame.init()
        self._open((width, height))
        pygame.display.set_caption(config.WINDOW_TITLE)
        self.width, self.height = width, height
        glViewport(0, 0, width, height)
        self._print_gl_info()

    @staticmethod
    def _open(size):
        """Create the OpenGL window, dropping vsync and then MSAA if the driver lacks them."""
        attempts = [(config.VSYNC, config.MSAA_SAMPLES), (False, config.MSAA_SAMPLES), (False, 0)]
        for i, (vsync, msaa) in enumerate(attempts):
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, config.GL_MAJOR)
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, config.GL_MINOR)
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
            pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1 if msaa > 0 else 0)
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, msaa if msaa > 0 else 0)
            try:
                pygame.display.set_mode(size, pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE,
                                        vsync=1 if vsync else 0)
                return
            except pygame.error as e:
                if i == len(attempts) - 1:
                    raise
                print(f"[Window] {e} -> thử lại không có vsync/MSAA")

    @property
    def aspect(self):
        return self.width / max(self.height, 1)

    def resize(self, width, height):
        self.width, self.height = width, height
        glViewport(0, 0, width, height)

    def swap(self):
        pygame.display.flip()

    def set_title(self, title):
        pygame.display.set_caption(title)

    def close(self):
        pygame.quit()

    @staticmethod
    def _print_gl_info():
        print("OpenGL  :", glGetString(GL_VERSION).decode())
        print("GLSL    :", glGetString(GL_SHADING_LANGUAGE_VERSION).decode())
        print("Renderer:", glGetString(GL_RENDERER).decode())
