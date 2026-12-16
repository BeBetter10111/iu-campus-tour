import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graphics.procedural_textures import (FRAME, GLASS, WINDOW_LAYOUTS, _GROUND, _make, _rect_px, facade_maps,
                                          height_to_normal, with_glass_alpha)
from scene.skybox import NIGHT_SKY, sky_tint


def _decode(rgba):
    return rgba[..., :3].astype(np.float64) / 255.0 * 2.0 - 1.0


def test_flat_height_gives_straight_up_normals():
    rgba = height_to_normal(np.zeros((8, 8)))
    assert np.all(rgba[..., :3] == (128, 128, 255)) and np.all(rgba[..., 3] == 255)


def test_slopes_tilt_normals_away_from_the_rise():
    ramp = np.tile(np.arange(16.0), (16, 1))
    n_u = _decode(height_to_normal(ramp, 1.0))[4:12, 4:12]
    n_v = _decode(height_to_normal(ramp.T, 1.0))[4:12, 4:12]
    assert np.all(n_u[..., 0] < -0.5) and np.allclose(n_u[..., 1], 0.0, atol=0.01)
    assert np.all(n_v[..., 1] < -0.5) and np.allclose(n_v[..., 0], 0.0, atol=0.01)


def test_normals_are_unit_length():
    rng = np.random.default_rng(0)
    n = _decode(height_to_normal(rng.normal(size=(32, 32)) * 3.0, 2.0))
    assert np.allclose(np.linalg.norm(n, axis=-1), 1.0, atol=0.02)


def _window_center_px(kind):
    layout = WINDOW_LAYOUTS[kind]
    x0, y0, x1, y1 = _rect_px(6.0, layout["cy"], layout["w"], layout["h"])
    return (y0 + y1) // 2 + 4, (x0 + x1) // 2 + 4


def test_maroon_windows_are_recessed_glass_inside_raised_frames():
    img = _make("maroon")
    rgb = np.asarray(img)
    height, glass = facade_maps("maroon", img)
    row, col = _window_center_px("maroon")
    assert tuple(rgb[row, col]) == GLASS and glass[row, col] == 1.0
    assert glass[2, 2] == 0.0
    frame = np.all(rgb == FRAME, axis=-1)
    assert frame.any() and not glass[frame].any()
    assert height[frame].min() > height[glass == 1.0].max()


def test_glass_mask_goes_into_alpha():
    img = _make("maroon")
    _height, glass = facade_maps("maroon", img)
    rgba = with_glass_alpha(np.asarray(img.convert("RGBA")), glass)
    assert np.all(rgba[glass == 1.0, 3] == 0) and np.all(rgba[glass == 0.0, 3] == 255)


def test_walls_and_ground_have_no_glass():
    for kind in ("concrete", "white_plain", "roof", "reveal_maroon", "iu_sign"):
        assert not facade_maps(kind, _make(kind))[1].any()
    for make in _GROUND.values():
        assert np.all(make()[..., 3] == 255)


def test_iu_glass_strip_is_mostly_glass_but_mullions_are_not():
    _height, glass = facade_maps("iu_glass", _make("iu_glass"))
    assert 0.7 < (glass > 0).mean() < 0.95
    # Tinted glass reflects less, so its orange still shows.
    assert 0.0 < glass.max() < 1.0


def test_sky_tint_follows_the_sun():
    noon, noon_dusk = sky_tint((0.0, 1.0, 0.0))
    night, _ = sky_tint((0.0, -1.0, 0.0))
    assert np.allclose(noon, 1.0) and np.allclose(noon_dusk, 0.0)
    assert np.allclose(night, NIGHT_SKY)
    assert sky_tint((1.0, 0.0, 0.0))[1].max() > 0.3
