import pygame
from OpenGL.GL import (
    glGetString, glViewport,
    GL_VERSION, GL_RENDERER, GL_SHADING_LANGUAGE_VERSION,
)

import config


class Window:
    def __init__(self, width=config.WINDOW_WIDTH, height=config.WINDOW_HEIGHT):
        pygame.init()

        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, config.GL_MAJOR)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, config.GL_MINOR)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        if config.MSAA_SAMPLES > 0:
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, config.MSAA_SAMPLES)
        self._open((width, height))
        pygame.display.set_caption(config.WINDOW_TITLE)

        self.width, self.height = width, height
        self.minimized = False
        glViewport(0, 0, width, height)
        self._print_gl_info()

    @staticmethod
    def _open(size):
        """Create the window. Weaker GPUs / remote desktops may lack MSAA or vsync:
        retry without MSAA, then without MSAA + vsync."""
        flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
        vsync = 1 if config.VSYNC else 0
        attempts = [(vsync, True, "MSAA"), (vsync, False, "MSAA + vsync"), (0, False, None)]
        for vs, msaa, next_drop in attempts:
            if not msaa:
                pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 0)
                pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 0)
            try:
                pygame.display.set_mode(size, flags, vsync=vs)
                return
            except pygame.error as exc:
                if next_drop is None:
                    raise
                print(f"[Window] Could not create window ({exc}) -> retrying without {next_drop}")

    @property
    def aspect(self):
        return self.width / max(self.height, 1)

    def resize(self, width, height):
        # A minimised window reports 0x0: keep the last valid size and skip rendering.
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

    @staticmethod
    def _print_gl_info():
        print("OpenGL  :", glGetString(GL_VERSION).decode())
        print("GLSL    :", glGetString(GL_SHADING_LANGUAGE_VERSION).decode())
        print("Renderer:", glGetString(GL_RENDERER).decode())
