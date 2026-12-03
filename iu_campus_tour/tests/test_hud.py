import os
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.hud import CachedText, MenuUI, Toast, compass_text, stop_status


class CompassTests(unittest.TestCase):
    def test_cardinal_and_diagonal_directions(self):
        self.assertEqual(compass_text((0, 0, -1))[0], "N")
        self.assertEqual(compass_text((1, 0, 0))[0], "E")
        self.assertEqual(compass_text((0, 0, 1))[0], "S")
        self.assertEqual(compass_text((-1, 0, 0))[0], "W")
        self.assertEqual(compass_text((1, 0, -1))[0], "NE")
        self.assertAlmostEqual(compass_text((1, 0, 0))[1], 90.0)


class StopStatusTests(unittest.TestCase):
    STOPS = [("A", 0.0), ("B", 0.3), ("C", 0.6)]

    def test_current_and_next(self):
        self.assertEqual(stop_status(self.STOPS, 0.0), ("A", "B"))
        self.assertEqual(stop_status(self.STOPS, 0.45), ("B", "C"))

    def test_wraps_after_last_stop(self):
        self.assertEqual(stop_status(self.STOPS, 0.9), ("C", "A"))

    def test_progress_rounded_just_below_a_stop(self):
        self.assertEqual(stop_status(self.STOPS, 0.3 - 1e-12), ("B", "C"))

    def test_halted_stop_index_wins(self):
        self.assertEqual(stop_status(self.STOPS, 0.1, current=2), ("C", "A"))
        self.assertEqual(stop_status(self.STOPS, 0.45, current=None), ("B", "C"))

    def test_no_stops(self):
        self.assertIsNone(stop_status([], 0.5))
        self.assertIsNone(stop_status(None, 0.5))


class ToastTests(unittest.TestCase):
    def test_lifetime_and_fade(self):
        toast = Toast(Mock(), duration=1.0)
        self.assertEqual(toast.alpha(), 0.0)
        toast.show("hi")
        self.assertEqual(toast.alpha(), 1.0)
        toast.update(0.8)
        self.assertAlmostEqual(toast.alpha(), 0.5)
        toast.update(1.0)
        self.assertEqual(toast.alpha(), 0.0)


class CachedTextTests(unittest.TestCase):
    def test_rebuilds_only_when_content_changes(self):
        overlay = Mock()
        overlay.make_text_texture.side_effect = lambda *a, **k: Mock()
        cache = CachedText(overlay)
        first = cache.get(["a"], font_size=20)
        self.assertIs(cache.get(["a"], font_size=20), first)
        self.assertEqual(overlay.make_text_texture.call_count, 1)
        second = cache.get(["b"], font_size=20)
        self.assertIsNot(second, first)
        first.delete.assert_called_once()


class MenuNavigationTests(unittest.TestCase):
    def setUp(self):
        self.menu = MenuUI(Mock())
        self.menu.set_items([("free", "1"), ("tour", "2"), ("quit", "3")])

    def test_keyboard_wraps(self):
        self.menu.move(-1)
        self.assertEqual(self.menu.selected_id(), "quit")
        self.menu.move(1)
        self.assertEqual(self.menu.selected_id(), "free")

    def test_mouse_hit_and_hover(self):
        self.menu.rects = [(100, 100, 200, 50), (100, 160, 200, 50), (100, 220, 200, 50)]
        self.assertEqual(self.menu.hit(150, 180), 1)
        self.assertIsNone(self.menu.hit(10, 10))
        self.menu.hover(150, 240)
        self.assertEqual(self.menu.selected_id(), "quit")
        self.menu.hover(10, 10)
        self.assertEqual(self.menu.selected_id(), "quit")


if __name__ == "__main__":
    unittest.main()
