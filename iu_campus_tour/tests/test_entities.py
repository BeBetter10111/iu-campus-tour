import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene.airplane import Airplane
from scene.scene import MapMarker, Scene, WorldTick


class Balloon:

    culled = False

    def __init__(self):
        self.moving = False
        self.ticks = []
        mesh = SimpleNamespace(bounds_min=np.zeros(3, np.float32), bounds_max=np.ones(3, np.float32))
        self.obj = SimpleNamespace(name="balloon", mesh=mesh, texture=None, specular=0.1, shininess=32.0,
                                   cast_shadow=True, model=np.identity(4), normal_matrix=np.identity(3))

    def update(self, dt, tick):
        self.ticks.append((dt, tick))
        self.moving = True

    def drawables(self):
        return [self.obj]

    def map_marker(self):
        return MapMarker(1.0, 2.0, 3, (1, 0, 0, 1)) if self.moving else None

    def circles(self):
        return np.array([[1.0, 2.0, 0.5, 3.0]], np.float32)


def test_scene_drives_any_registered_entity_without_special_cases():
    scene = Scene()
    balloon = scene.add_entity(Balloon())
    assert not scene.has_motion()
    assert scene.map_markers() == []

    scene.update_dynamic(0.5, (4.0, 5.0), day_phase=0.25)

    dt, tick = balloon.ticks[0]
    assert dt == 0.5 and tick == WorldTick((4.0, 5.0), 0.25, True, False)
    assert scene.has_motion()
    assert scene.map_markers() == [MapMarker(1.0, 2.0, 3, (1, 0, 0, 1))]
    snapshot = scene.dynamic_snapshot()
    assert snapshot.objects == [balloon.obj]
    assert snapshot.culled.tolist() == [False]
    assert scene.circles().tolist() == [[1.0, 2.0, 0.5, 3.0]]


def _fake_plane_obj():
    poses = []
    return SimpleNamespace(visible=True, poses=poses, set_pose=lambda *pose: poses.append(pose))


def test_airplane_is_an_entity_that_flies_and_reports_a_map_marker():
    obj = _fake_plane_obj()
    plane = Airplane(center=(0.0, 0.0), start_phase=0.0, obj=obj, rng=np.random.default_rng(1))
    assert not plane.moving and plane.map_marker() is None and not obj.visible

    plane.update(0.1, WorldTick(day_phase=plane.schedule[0]))

    assert plane.moving and obj.visible and obj.poses
    marker = plane.map_marker()
    x, z = plane.xz
    assert (marker.x, marker.z) == (float(x), float(z))
    assert plane.drawables() == [obj]


def test_airplane_replans_when_the_day_length_changes():
    plane = Airplane(center=(0.0, 0.0), start_phase=0.2, obj=_fake_plane_obj(), rng=np.random.default_rng(2))
    plane.update(0.1, WorldTick(day_phase=0.6, day_seconds=86400.0))
    assert plane.day_seconds == 86400.0
    assert not plane.moving
    assert all(0.6 <= phase < 1.0 for phase in plane.schedule)
