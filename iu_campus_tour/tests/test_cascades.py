import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from graphics import math3d as m3d
from graphics.cascades import ShadowCascades, caster_planes, split_distances

ASPECT = 16 / 9
SUN = m3d.normalize((0.4, 0.6, 0.3))


def _view(eye=(0.0, 1.7, 0.0), yaw=-90.0, pitch=0.0):
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    front = np.array([np.cos(yaw) * np.cos(pitch), np.sin(pitch), np.sin(yaw) * np.cos(pitch)], np.float32)
    eye = np.asarray(eye, np.float32)
    return m3d.look_at(eye, eye + front, (0, 1, 0))


def _slice_corners(view, d0, d1):
    tan = np.tan(np.radians(config.FOV) / 2)
    pts = [(sx * d * tan * ASPECT, sy * d * tan, -d, 1.0) for d in (d0, d1) for sx in (-1, 1) for sy in (-1, 1)]
    return (np.linalg.inv(view) @ np.array(pts, np.float32).T).T


def test_splits_grow_and_end_at_the_shadow_distance():
    splits = split_distances(config.NEAR_PLANE, 250.0, 4, 0.75)
    assert np.all(np.diff(splits) > 0) and splits[0] > config.NEAR_PLANE
    assert np.allclose(splits, [16.2, 35.0, 73.4, 250.0], atol=0.2)


def test_every_slice_lies_inside_its_cascade_for_any_view():
    cascades = ShadowCascades(4, 2048, 250.0)
    starts = [config.NEAR_PLANE, *cascades.splits[:-1]]
    for yaw, pitch in ((-90, 0), (0, -30), (135, 20), (60, -80)):
        view = _view((12.0, 5.0, -40.0), yaw, pitch)
        for cascade, d0, d1 in zip(cascades.compute(view, ASPECT, SUN), starts, cascades.splits):
            clip = (cascade.light_space @ _slice_corners(view, d0, d1).T).T
            ndc = clip[:, :3] / clip[:, 3:]
            assert np.all(np.abs(ndc) <= 1.0 + 1e-4)


def test_turning_the_camera_keeps_texel_sizes():
    cascades = ShadowCascades(4, 2048, 250.0)
    a = cascades.compute(_view(yaw=-90), ASPECT, SUN)
    b = cascades.compute(_view(yaw=37, pitch=-25), ASPECT, SUN)
    assert [c.texel for c in a] == [c.texel for c in b]
    assert a[0].texel < 0.02 and a[-1].texel < 0.3


def test_sub_texel_moves_keep_the_map_still():
    cascades = ShadowCascades(4, 2048, 250.0)
    base = cascades.compute(_view(), ASPECT, SUN)
    nudged = cascades.compute(_view((0.0, 1.7, 0.0005)), ASPECT, SUN)
    moved = cascades.compute(_view((0.0, 1.7, 3.0)), ASPECT, SUN)
    assert base[-1].key == nudged[-1].key
    assert np.allclose(base[-1].light_space, nudged[-1].light_space)
    assert all(b.key != m.key for b, m in zip(base, moved))


def test_casters_toward_the_sun_are_kept_and_ones_behind_are_culled():
    cascade = ShadowCascades(4, 2048, 250.0).compute(_view(), ASPECT, SUN)[0]
    planes = caster_planes(cascade.light_space)
    center = _slice_corners(_view(), config.NEAR_PLANE, cascade.far)[:, :3].mean(axis=0)
    half = np.array([[1.0, 1.0, 1.0]], np.float32)
    toward_sun = center + SUN * 400.0
    away = center - SUN * 400.0
    assert m3d.boxes_in_frustum(planes, toward_sun[None], half)[0]
    assert not m3d.boxes_in_frustum(planes, away[None], half)[0]


def test_changing_fov_recomputes_the_slice_spheres(monkeypatch):
    cascades = ShadowCascades.__new__(ShadowCascades)
    cascades.splits = split_distances(config.NEAR_PLANE, 250.0, 4, 0.75)
    cascades._spheres = {}
    monkeypatch.setattr(config, "FOV", 60.0)
    narrow = cascades._spheres_for(ASPECT)
    monkeypatch.setattr(config, "FOV", 90.0)
    wide = cascades._spheres_for(ASPECT)
    assert wide[-1][1] > narrow[-1][1]
