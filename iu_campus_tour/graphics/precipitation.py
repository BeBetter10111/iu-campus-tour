import ctypes

import numpy as np
from OpenGL.GL import (
    glBindBuffer, glBindVertexArray, glBlendFunc, glBufferData, glDepthMask, glDisable, glDrawArrays,
    glEnable, glEnableVertexAttribArray, glGenBuffers, glGenVertexArrays, glVertexAttribPointer,
    GL_ARRAY_BUFFER, GL_BLEND, GL_FALSE, GL_FLOAT, GL_LINES, GL_ONE_MINUS_SRC_ALPHA, GL_POINTS,
    GL_PROGRAM_POINT_SIZE, GL_SRC_ALPHA, GL_STATIC_DRAW, GL_TRUE,
)

from graphics.shader import Shader

MAX_RAIN = 12000
MAX_SNOW = 6000
# Drops live in this box (metres) centred on the camera and wrap around it, all in the vertex shader.
BOX = (50.0, 30.0, 50.0)
RAIN_VELOCITY = (1.2, -9.0, 0.6)
SNOW_VELOCITY = (0.3, -1.0, 0.2)
# A rain streak spans this many seconds of the drop's fall (~0.5 m).
RAIN_STREAK = 0.055
RAIN_ALPHA = 0.35
SNOW_ALPHA = 0.9
SNOW_POINT_SIZE = 60.0
FLOATS_PER_DROP_VERTEX = 5


# Per vertex: seed position in [0, 1)^3, a per-drop random in [0, 1), and a tail flag.
# With streaks, each drop is a head vertex (flag 0) followed by its tail (flag 1).
def drop_seeds(count, rng, streaks):
    seeds = rng.random((count, 4), dtype=np.float32)
    if not streaks:
        return np.c_[seeds, np.zeros(count, np.float32)].astype(np.float32)
    doubled = np.repeat(seeds, 2, axis=0)
    flags = np.tile(np.array([0.0, 1.0], np.float32), count)
    return np.c_[doubled, flags].astype(np.float32)


class _DropBuffer:

    def __init__(self, vertices):
        self.vertex_count = len(vertices)
        self.vao = glGenVertexArrays(1)
        glBindVertexArray(self.vao)
        vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        data = np.ascontiguousarray(vertices, np.float32)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
        stride = FLOATS_PER_DROP_VERTEX * 4
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(12))
        glBindVertexArray(0)

    def draw(self, mode, share, per_drop):
        drops = int(self.vertex_count // per_drop * min(max(share, 0.0), 1.0))
        if drops:
            glBindVertexArray(self.vao)
            glDrawArrays(mode, 0, drops * per_drop)


class Precipitation:

    def __init__(self, seed=11):
        rng = np.random.default_rng(seed)
        self.shader = Shader.from_files("precip.vert", "precip.frag")
        self.rain = _DropBuffer(drop_seeds(MAX_RAIN, rng, streaks=True))
        self.snow = _DropBuffer(drop_seeds(MAX_SNOW, rng, streaks=False))

    # light_color / ambient: the weather-adjusted values the scene was lit with.
    def draw(self, view, projection, camera_pos, weather, light_color, ambient):
        if weather is None:
            return
        rain, snow = weather.current.rain, weather.current.snow
        if rain <= 0.01 and snow <= 0.01:
            return
        shader = self.shader
        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_vec3("uCamera", *(float(v) for v in camera_pos))
        shader.set_vec3("uBox", *BOX)
        shader.set_float("uTime", float(weather.t))
        light = np.minimum(np.asarray(ambient, np.float32) + 0.3 * np.asarray(light_color, np.float32), 1.0)

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        if rain > 0.01:
            shader.set_int("uSnow", 0)
            shader.set_vec3("uVelocity", *RAIN_VELOCITY)
            shader.set_float("uStreak", RAIN_STREAK)
            shader.set_vec3("uColor", *(light * np.array((0.85, 0.9, 1.0), np.float32) * 1.3))
            shader.set_float("uAlpha", RAIN_ALPHA)
            self.rain.draw(GL_LINES, rain, 2)
        if snow > 0.01:
            glEnable(GL_PROGRAM_POINT_SIZE)
            shader.set_int("uSnow", 1)
            shader.set_vec3("uVelocity", *SNOW_VELOCITY)
            shader.set_float("uStreak", 0.0)
            shader.set_float("uPointSize", SNOW_POINT_SIZE)
            shader.set_vec3("uColor", *np.minimum(light * 1.6, 1.0))
            shader.set_float("uAlpha", SNOW_ALPHA)
            self.snow.draw(GL_POINTS, snow, 1)
            glDisable(GL_PROGRAM_POINT_SIZE)
        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)
        glBindVertexArray(0)
