import math

import numpy as np

import config

IDENTITY_MODEL = np.identity(4, dtype=np.float32)
IDENTITY_NORMAL = np.identity(3, dtype=np.float32)


# Static objects with one look, merged into a single world-space mesh drawn with one call.
# The source objects stay in Scene.objects for collision; only drawing uses chunks.
class StaticChunk:

    def __init__(self, members):
        first = members[0]
        self.members = members
        self.texture, self.specular, self.shininess = first.texture, first.specular, first.shininess
        self.cast_shadow = first.cast_shadow
        self.cull_min = np.min([obj.cull_min for obj in members], axis=0).astype(np.float32)
        self.cull_max = np.max([obj.cull_max for obj in members], axis=0).astype(np.float32)
        self._batch = None

    # GL objects are made on first draw, so chunks can be built and tested without a context.
    def batch(self):
        if self._batch is None:
            from graphics.mesh import InstanceBatch, Mesh
            if len(self.members) == 1:
                obj = self.members[0]
                mesh, model, normal = obj.mesh, obj.model, obj.normal_matrix
            else:
                mesh, model, normal = Mesh(*bake(self.members)), IDENTITY_MODEL, IDENTITY_NORMAL
            self._batch = InstanceBatch(mesh)
            self._batch.upload(model[None], normal[None])
        return self._batch


def bake(objects):
    from graphics.roads import merge_meshes
    parts = []
    for obj in objects:
        vertices, indices = obj.mesh.arrays
        model = np.asarray(obj.model, np.float32)
        moved = vertices.copy()
        moved[:, :3] = vertices[:, :3] @ model[:3, :3].T + model[:3, 3]
        normals = vertices[:, 3:6] @ np.asarray(obj.normal_matrix, np.float32).T
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        moved[:, 3:6] = normals / np.maximum(lengths, 1e-8)
        parts.append((moved, indices))
    return merge_meshes(parts)


def chunk_key(obj, cell):
    look = (id(obj.texture), obj.specular, obj.shininess, obj.cast_shadow)
    size = obj.cull_max - obj.cull_min
    if max(size[0], size[2]) > cell:
        return ("alone", id(obj))
    center = (obj.cull_min + obj.cull_max) * 0.5
    return look + (math.floor(center[0] / cell), math.floor(center[2] / cell))


# Groups by look and by grid cell, so frustum culling still drops far-away parts of the campus.
def build_chunks(objects, cell=None):
    cell = cell or config.STATIC_CHUNK_SIZE
    groups = {}
    for obj in objects:
        groups.setdefault(chunk_key(obj, cell), []).append(obj)
    chunks = [StaticChunk(members) for members in groups.values()]
    chunks.sort(key=lambda chunk: id(chunk.texture))
    return chunks
