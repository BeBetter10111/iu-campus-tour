import sys

import config

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

import OpenGL
OpenGL.ERROR_CHECKING = config.GL_ERROR_CHECKING   

from core.app import App


def main():
    App().run()


if __name__ == "__main__":
    main()
