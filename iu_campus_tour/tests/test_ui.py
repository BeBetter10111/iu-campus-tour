import os
import sys
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core.ui as ui


class StubTexture:
    def __init__(self, data):
        self.height, self.width = data.shape[:2]
        self.data = data


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.overlay = ui.Overlay.__new__(ui.Overlay)

    def test_text_texture_supports_overlay_options(self):
        with patch.object(ui, "Texture", StubTexture):
            texture = self.overlay.make_text_texture(
                ["IU CAMPUS VIRTUAL TOUR", "[1] Explore"],
                font_size=20,
                min_size=(560, 300),
            )

        self.assertEqual((texture.width, texture.height), (560, 300))
        self.assertEqual(texture.data[:, :, :3].max(), 255)

    def test_draw_at_positions_supported_anchors(self):
        texture = StubTexture(np.zeros((100, 200, 4), dtype=np.uint8))
        draw = Mock()
        self.overlay.draw = draw

        for anchor in ("center", "bottomleft", "topleft"):
            self.overlay.draw_at(texture, 1000, 500, anchor=anchor)

        tint = (1.0, 1.0, 1.0, 1.0)
        draw.assert_has_calls([
            call(texture, (-0.2, -0.2, 0.4, 0.4), tint),
            call(texture, (-0.96, -0.92, 0.4, 0.4), tint),
            call(texture, (-0.96, 0.52, 0.4, 0.4), tint),
        ])

    def test_draw_at_returns_pixel_rect_and_new_anchors(self):
        texture = StubTexture(np.zeros((100, 200, 4), dtype=np.uint8))
        self.overlay.draw = Mock()

        x, y, w, h = self.overlay.draw_at(texture, 1000, 500, anchor="topleft")
        self.assertTrue(np.allclose((x, y, w, h), (20, 20, 200, 100)))
        x, y, w, h = self.overlay.draw_at(texture, 1000, 500, anchor="topright")
        self.assertTrue(np.allclose((x, y), (780, 20)))
        x, y, w, h = self.overlay.draw_at(texture, 1000, 500, anchor="bottomcenter", offset=(10, -5))
        self.assertTrue(np.allclose((x, y), (410, 375)))
        with self.assertRaises(ValueError):
            self.overlay.draw_at(texture, 1000, 500, anchor="nowhere")

    def test_draw_at_rejects_zero_sized_window(self):
        texture = StubTexture(np.zeros((10, 10, 4), dtype=np.uint8))
        with self.assertRaises(ValueError):
            self.overlay.draw_at(texture, 0, 0)

    def test_vietnamese_text_renders_with_alignment_and_colors(self):
        with patch.object(ui, "Texture", StubTexture):
            tex = self.overlay.make_text_texture(
                ["Free exploration"], title=False, align="center", min_size=(400, 100),
                colors=((255, 0, 0),))
        self.assertEqual((tex.width, tex.height), (400, 100))
        rgb = tex.data[:, :, :3].reshape(-1, 3)
        self.assertTrue(((rgb[:, 0] == 255) & (rgb[:, 1] == 0)).any())


if __name__ == "__main__":
    unittest.main()
