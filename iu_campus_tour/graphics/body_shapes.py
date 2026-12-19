import numpy as np

from graphics.roads import merge_meshes

F32 = np.float32
DEFAULT_SEGMENTS = 14
CAP_RINGS = 5


# Surface of revolution around +Y. profile rows are (y, radius, normal_y, normal_r), top to bottom;
# radius 0 at both ends closes the shape. Triangles wind counter-clockwise seen from outside.
def _lathe(profile, segments, uv, scale=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0)):
    profile = np.asarray(profile, F32)
    phi = np.linspace(0.0, 2.0 * np.pi, segments + 1, dtype=F32)
    cos_p, sin_p = np.cos(phi)[None, :], np.sin(phi)[None, :]
    y, r, ny, nr = (profile[:, i:i + 1] for i in range(4))

    sx, sy, sz = scale
    pos = np.stack([r * cos_p * sx, np.broadcast_to(y, (len(profile), segments + 1)) * sy, r * sin_p * sz], -1)
    pos += np.asarray(center, F32)
    # Normals of a scaled surface scale by the inverse factors.
    nrm = np.stack([nr * cos_p / sx, np.broadcast_to(ny, (len(profile), segments + 1)) / sy, nr * sin_p / sz], -1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-8)

    uvs = np.broadcast_to(np.asarray(uv, F32), pos.shape[:2] + (2,))
    vertices = np.concatenate([pos, nrm, uvs], -1).reshape(-1, 8)

    cols = segments + 1
    row, col = np.meshgrid(np.arange(len(profile) - 1), np.arange(segments), indexing="ij")
    a = (row * cols + col).ravel()
    b, c = a + cols, a + 1
    d = b + 1
    indices = np.stack([a, c, b, c, d, b], -1).ravel()
    return vertices.astype(F32), indices.astype(np.uint32)


def _cap(cy, radius, top):
    theta = np.linspace(0.0, np.pi / 2, CAP_RINGS + 1)
    if not top:
        theta = theta + np.pi / 2
    return [(cy + radius * np.cos(t), radius * np.sin(t), np.cos(t), np.sin(t)) for t in theta]


# Tapered capsule from y=top down to y=top-length; joints sit at the cap centres.
def limb_arrays(length, r_top, r_bottom, uv, segments=DEFAULT_SEGMENTS, top=0.0):
    profile = _cap(top, r_top, True) + _cap(top - length, r_bottom, False)
    return _lathe(profile, segments, uv)


def ellipsoid_arrays(radii, center, uv, segments=DEFAULT_SEGMENTS):
    theta = np.linspace(0.0, np.pi, 2 * CAP_RINGS + 1)
    profile = [(np.cos(t), np.sin(t), np.cos(t), np.sin(t)) for t in theta]
    return _lathe(profile, segments, uv, scale=radii, center=center)


def merge(parts):
    return merge_meshes(list(parts))
