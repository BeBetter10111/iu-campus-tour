from pathlib import Path
import re

import numpy as np
from OpenGL.GL import (
    glCreateShader, glShaderSource, glCompileShader, glGetShaderiv, glGetShaderInfoLog,
    glCreateProgram, glAttachShader, glLinkProgram,
    glDeleteShader, glUniformMatrix3fv, glUseProgram, glGetUniformLocation,
    glUniformMatrix4fv, glUniform3f, glUniform3fv, glUniform4f, glUniform1f, glUniform1fv, glUniform1i,
    GL_VERTEX_SHADER, GL_FRAGMENT_SHADER, GL_COMPILE_STATUS, GL_TRUE,
)

SHADER_DIR = Path(__file__).resolve().parent.parent / "assets" / "shaders"


class Shader:

    def __init__(self, vert_src, frag_src):
        vertex = self._compile(GL_VERTEX_SHADER, vert_src)
        fragment = self._compile(GL_FRAGMENT_SHADER, frag_src)
        self.program = glCreateProgram()
        glAttachShader(self.program, vertex)
        glAttachShader(self.program, fragment)
        glLinkProgram(self.program)
        glDeleteShader(vertex)
        glDeleteShader(fragment)
        self._uniforms = {}

    @classmethod
    def from_files(cls, vert_name, frag_name):
        return cls((SHADER_DIR / vert_name).read_text(encoding="utf-8"),
                   (SHADER_DIR / frag_name).read_text(encoding="utf-8"))

    @staticmethod
    def _compile(kind, source):
        source = source.encode("ascii", "ignore").decode("ascii")

        shader = glCreateShader(kind)
        glShaderSource(shader, source)
        glCompileShader(shader)
        if not glGetShaderiv(shader, GL_COMPILE_STATUS):
            log = glGetShaderInfoLog(shader).decode(errors="ignore")
            lines = source.splitlines()
            context = ""
            for line_number in re.findall(r"\d+:(\d+)", log):
                n = int(line_number)
                if 1 <= n <= len(lines):
                    context += f"\n  line {n}: {lines[n - 1].strip()}"
            kind_name = "VERTEX" if kind == GL_VERTEX_SHADER else "FRAGMENT"
            raise RuntimeError(f"{kind_name} shader compile error:\n{log}{context}")
        return shader

    def use(self):
        glUseProgram(self.program)

    def _loc(self, name):
        if name not in self._uniforms:
            self._uniforms[name] = glGetUniformLocation(self.program, name)
        return self._uniforms[name]

    def set_mat4(self, name, m):
        glUniformMatrix4fv(self._loc(name), 1, GL_TRUE, np.ascontiguousarray(m, dtype=np.float32))

    def set_mat3(self, name, m):
        glUniformMatrix3fv(self._loc(name), 1, GL_TRUE, np.ascontiguousarray(m, dtype=np.float32))

    def set_vec3(self, name, x, y, z):
        glUniform3f(self._loc(name), x, y, z)

    def set_vec4(self, name, x, y, z, w):
        glUniform4f(self._loc(name), x, y, z, w)

    def set_float(self, name, v):
        glUniform1f(self._loc(name), v)

    def set_int(self, name, v):
        glUniform1i(self._loc(name), v)

    def set_vec3_array(self, name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 3)
        if len(arr):
            glUniform3fv(self._loc(name), len(arr), arr)

    def set_mat4_array(self, name, mats):
        mats = np.ascontiguousarray(mats, dtype=np.float32).reshape(-1, 4, 4)
        if len(mats):
            glUniformMatrix4fv(self._loc(name), len(mats), GL_TRUE, mats)

    def set_float_array(self, name, values):
        values = np.ascontiguousarray(values, dtype=np.float32).ravel()
        if len(values):
            glUniform1fv(self._loc(name), len(values), values)
