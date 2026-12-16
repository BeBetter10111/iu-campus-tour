import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graphics import math3d as m3d
from scene.scene import Scene

UNIT = np.array([[0.5, 0.5, 0.5]], np.float32)


# Camera at the origin looking down -Z, like the default first-person view.
def _planes(near=0.1, far=100.0):
    view = m3d.look_at((0, 0, 0), (0, 0, -1), (0, 1, 0))
    return m3d.frustum_planes(m3d.perspective(60.0, 16 / 9, near, far) @ view)


def _inside(center, extents=UNIT):
    return bool(m3d.boxes_in_frustum(_planes(), np.array([center], np.float32), extents)[0])


def test_box_in_front_is_visible():
    assert _inside((0, 0, -10))


def test_boxes_behind_beside_and_past_far_plane_are_culled():
    assert not _inside((0, 0, 10))
    assert not _inside((50, 0, -10))
    assert not _inside((0, 50, -10))
    assert not _inside((0, 0, -200))


def test_box_straddling_an_edge_is_kept():
    assert _inside((0, 0, -10), extents=np.array([[0.5, 0.5, 15.0]], np.float32))
    assert _inside((8, 0, -10), extents=np.array([[3.0, 0.5, 0.5]], np.float32))


def _static(center):
    lo = np.array(center, np.float32) - 0.5
    return SimpleNamespace(texture=None, cull_min=lo, cull_max=lo + 1.0)


def test_scene_filters_static_objects_and_rebuilds_after_add():
    scene = Scene()
    front = scene.add(_static((0, 0, -10)))
    scene.add(_static((0, 0, 10)))
    assert scene._visible_static(_planes()) == [front]
    side = scene.add(_static((2, 0, -10)))
    assert sorted(map(id, scene._visible_static(_planes()))) == sorted(map(id, [front, side]))
    assert len(scene._visible_static(None)) == 3


def test_dynamic_objects_use_their_current_pose():
    mesh = SimpleNamespace(bounds_min=np.array([-1, 0, -1], np.float32),
                           bounds_max=np.array([1, 2, 1], np.float32))
    car = SimpleNamespace(mesh=mesh, model=m3d.translate(0, 0, -20))
    assert Scene._visible_dynamic([car], _planes()) == [car]
    car.model = m3d.translate(0, 0, 20)
    assert Scene._visible_dynamic([car], _planes()) == []
