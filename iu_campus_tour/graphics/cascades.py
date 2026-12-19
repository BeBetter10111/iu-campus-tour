import math
from typing import NamedTuple

import numpy as np

import config
from graphics import math3d as m3d

WORLD_UP = np.array([0.0, 1.0, 0.0], np.float32)
LIGHT_NEAR = 0.1
NEAR_PLANE_ROW = 4


class Cascade(NamedTuple):
    light_space: np.ndarray
    far: float
    texel: float
    depth_range: float
    key: tuple


# Practical split scheme: a blend of logarithmic (even texel density) and uniform splits.
def split_distances(near, far, count, blend):
    i = np.arange(1, count + 1) / count
    log = near * (far / near) ** i
    uniform = near + (far - near) * i
    return blend * log + (1.0 - blend) * uniform


# Smallest sphere around the view-frustum slice between depths d0 and d1, as (view-space depth, radius).
# It depends only on the lens, never on where the camera looks, so turning doesn't rescale the shadow map.
def slice_sphere(fov_deg, aspect, d0, d1):
    k2 = math.tan(math.radians(fov_deg) / 2.0) ** 2 * (1.0 + aspect * aspect)
    z = min(max((d1 * d1 - d0 * d0) * (1.0 + k2) / (2.0 * (d1 - d0)), d0), d1)
    radius = math.sqrt(max((d1 - z) ** 2 + k2 * d1 * d1, (z - d0) ** 2 + k2 * d0 * d0))
    return z, radius


def light_basis(light_dir):
    forward = -np.asarray(light_dir, np.float32)
    right = m3d.normalize(np.cross(forward, WORLD_UP))
    return right, np.cross(right, forward)


def fit_cascade(center, radius, light_dir, size, caster_margin, far):
    light_dir = m3d.normalize(light_dir)
    right, up = light_basis(light_dir)
    texel = 2.0 * radius / size
    # Snap the centre to whole texels across the light so moving the camera doesn't make edges crawl.
    along_r, along_u = float(center @ right), float(center @ up)
    snap_r, snap_u = math.floor(along_r / texel), math.floor(along_u / texel)
    center = center + right * (snap_r * texel - along_r) + up * (snap_u * texel - along_u)

    depth_range = 2.0 * radius + caster_margin
    eye = center + light_dir * (radius + caster_margin)
    projection = m3d.orthographic(-radius, radius, -radius, radius, LIGHT_NEAR, depth_range)
    light_space = (projection @ m3d.look_at(eye, center, WORLD_UP)).astype(np.float32)
    key = (snap_r, snap_u, tuple(np.round(light_dir, 6)))
    return Cascade(light_space, float(far), texel, depth_range - LIGHT_NEAR, key)


# Planes for picking shadow casters: the cascade's box without its near (sun-side) plane,
# so tall things between the sun and the box still cast into it (depth clamp flattens them).
def caster_planes(light_space):
    return np.delete(m3d.frustum_planes(light_space), NEAR_PLANE_ROW, axis=0)


class ShadowCascades:

    def __init__(self, count=None, size=None, max_distance=None):
        self.count = count or config.SHADOW_CASCADES
        self.size = size or config.SHADOW_MAP_SIZE
        self.max_distance = max_distance or config.SHADOW_MAX_DISTANCE
        self.splits = split_distances(config.NEAR_PLANE, self.max_distance, self.count, config.SHADOW_SPLIT_BLEND)
        self._spheres = {}

    # Keyed by FOV too, since the Settings screen can change it while running.
    def _spheres_for(self, aspect):
        key = (config.FOV, aspect)
        if key not in self._spheres:
            starts = [config.NEAR_PLANE, *self.splits[:-1]]
            self._spheres[key] = [slice_sphere(config.FOV, aspect, d0, d1) for d0, d1 in zip(starts, self.splits)]
        return self._spheres[key]

    def compute(self, view, aspect, light_dir):
        camera_to_world = np.linalg.inv(view)
        cascades = []
        for (depth, radius), far in zip(self._spheres_for(aspect), self.splits):
            center = (camera_to_world @ np.array([0.0, 0.0, -depth, 1.0], np.float32))[:3]
            cascades.append(fit_cascade(center, radius, light_dir, self.size, config.SHADOW_CASTER_MARGIN, far))
        return cascades
