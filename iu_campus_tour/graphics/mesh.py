import ctypes

import numpy as np
from OpenGL.GL import (
    glGenVertexArrays, glBindVertexArray, glGenBuffers, glBindBuffer, glBufferData,
    glVertexAttribPointer, glEnableVertexAttribArray, glDrawElements,
    GL_ARRAY_BUFFER, GL_ELEMENT_ARRAY_BUFFER, GL_STATIC_DRAW, GL_FLOAT, GL_FALSE,
    GL_TRIANGLES, GL_UNSIGNED_INT,
)

FLOATS_PER_VERTEX = 8
FLOAT_SIZE = 4

_VERTEX_ATTRIBUTES = (
    (0, 3, 0),
    (1, 3, 12),
    (2, 2, 24),
)


class Mesh:

    def __init__(self, vertices, indices):
        vertices = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1, FLOATS_PER_VERTEX)
        indices = np.ascontiguousarray(indices, dtype=np.uint32)
        self.index_count = len(indices)

        self.bounds_min = vertices[:, :3].min(axis=0)
        self.bounds_max = vertices[:, :3].max(axis=0)

        self.vao = glGenVertexArrays(1)
        glBindVertexArray(self.vao)

        vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)

        ebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)

        stride = FLOATS_PER_VERTEX * FLOAT_SIZE
        for location, size, offset in _VERTEX_ATTRIBUTES:
            glEnableVertexAttribArray(location)
            glVertexAttribPointer(location, size, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(offset))

        glBindVertexArray(0)

    def draw(self):
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)


_BOX_FACES = [
    ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
]


def create_box(size=(1.0, 1.0, 1.0), tex_size=1.0):
    return Mesh(*box_arrays(size, tex_size=tex_size))


def box_arrays(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), tex_size=1.0):
    size = np.asarray(size, dtype=np.float32)
    center = np.asarray(center, dtype=np.float32)
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    uvs = ((0, 0), (1, 0), (1, 1), (0, 1))

    vertices, indices = [], []
    for face_index, face in enumerate(_BOX_FACES):
        normal, tangent, bitangent = (np.array(axis, dtype=np.float32) for axis in face)
        extent_u, extent_v = abs(size @ tangent), abs(size @ bitangent)
        for (sign_u, sign_v), (u, v) in zip(corners, uvs):
            position = center + 0.5 * size * (normal + sign_u * tangent + sign_v * bitangent)
            vertices.append([*position, *normal, u * extent_u / tex_size, v * extent_v / tex_size])
        base = face_index * 4
        indices += [base, base + 1, base + 2, base, base + 2, base + 3]
    return np.array(vertices, dtype=np.float32), np.array(indices, dtype=np.uint32)


def create_sphere(radius=1.0, rings=32, segments=64):
    polar = np.linspace(0.0, np.pi, rings + 1, dtype=np.float32)
    azimuth = np.linspace(0.0, 2.0 * np.pi, segments + 1, dtype=np.float32)
    theta, phi = np.meshgrid(polar, azimuth, indexing="ij")

    normals = np.stack([np.sin(theta) * np.cos(phi), np.cos(theta), np.sin(theta) * np.sin(phi)], axis=-1)
    uvs = np.stack([phi / (2.0 * np.pi), 1.0 - theta / np.pi], axis=-1)
    vertices = np.concatenate([normals * radius, normals, uvs], axis=-1).reshape(-1, FLOATS_PER_VERTEX)

    columns = segments + 1
    row, col = np.meshgrid(np.arange(rings), np.arange(segments), indexing="ij")
    top_left = (row * columns + col).ravel()
    top_right, bottom_left = top_left + 1, top_left + columns
    bottom_right = bottom_left + 1
    indices = np.stack([top_left, bottom_left, top_right, top_right, bottom_left, bottom_right], axis=-1)
    return Mesh(vertices, indices.ravel())
