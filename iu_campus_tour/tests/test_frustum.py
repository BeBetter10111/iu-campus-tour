import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graphics import math3d as m3d
from scene.scene import DynamicSnapshot, Scene, group_by_look
from scene.static_chunks import bake, build_chunks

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


def _static(center, size=1.0, texture=None, cast_shadow=True):
    lo = np.array(center, np.float32) - size / 2
    return SimpleNamespace(texture=texture, specular=0.1, shininess=32.0, cast_shadow=cast_shadow,
                           cull_min=lo, cull_max=lo + size)


def _member_ids(chunks):
    return sorted(id(obj) for chunk in chunks for obj in chunk.members)


def test_scene_filters_static_chunks_and_rebuilds_after_add():
    scene = Scene()
    front = scene.add(_static((0, 0, -10)))
    back = scene.add(_static((0, 0, 10)))
    assert _member_ids(scene._visible_static(_planes())) == [id(front)]
    side = scene.add(_static((2, 0, -10)))
    visible = scene._visible_static(_planes())
    assert len(visible) == 1 and _member_ids(visible) == sorted(map(id, [front, side]))
    assert _member_ids(scene._visible_static(None)) == sorted(map(id, [front, back, side]))


def test_chunks_split_by_look_and_cell_and_keep_large_objects_alone():
    stone, glass = object(), object()
    near_a, near_b = _static((1, 0, 1), texture=stone), _static((5, 0, 3), texture=stone)
    other_look = _static((2, 0, 2), texture=glass)
    no_shadow = _static((3, 0, 3), texture=stone, cast_shadow=False)
    other_cell = _static((100, 0, 1), texture=stone)
    ground = _static((0, 0, 0), size=500.0, texture=stone)
    chunks = build_chunks([near_a, near_b, other_look, no_shadow, other_cell, ground], cell=64.0)
    members = sorted(sorted(map(id, chunk.members)) for chunk in chunks)
    expected = [sorted(map(id, [near_a, near_b])), [id(other_look)], [id(no_shadow)], [id(other_cell)], [id(ground)]]
    assert members == sorted(expected)
    joined = next(chunk for chunk in chunks if len(chunk.members) == 2)
    assert np.allclose(joined.cull_min, [0.5, -0.5, 0.5]) and np.allclose(joined.cull_max, [5.5, 0.5, 3.5])


def test_bake_moves_vertices_and_normals_into_world_space():
    vertices = np.array([[1, 0, 0, 1, 0, 0, 0.25, 0.5], [0, 0, 1, 0, 0, 1, 1, 1]], np.float32)
    indices = np.array([0, 1, 0], np.uint32)
    turned = m3d.translate(10, 2, 0) @ m3d.rotate_y(np.radians(90.0))
    objects = [SimpleNamespace(mesh=SimpleNamespace(arrays=(vertices, indices)), model=model,
                               normal_matrix=np.linalg.inv(model[:3, :3]).T)
               for model in (np.identity(4, dtype=np.float32), turned)]
    baked, baked_indices = bake(objects)
    assert np.allclose(baked[:2], vertices)
    assert np.allclose(baked[2:, :3], (turned @ np.c_[vertices[:, :3], np.ones(2)].T).T[:, :3], atol=1e-5)
    assert np.allclose(baked[2:, 3:6], vertices[:, :3] @ turned[:3, :3].T, atol=1e-5)
    assert np.allclose(baked[2:, 6:], vertices[:, 6:])
    assert baked_indices.tolist() == [0, 1, 0, 2, 3, 2]


def _drawable(mesh, x, z, texture=None, cast_shadow=True):
    return SimpleNamespace(mesh=mesh, texture=texture, specular=0.1, shininess=32.0, cast_shadow=cast_shadow,
                           model=m3d.translate(x, 0, z), normal_matrix=np.identity(3))


def test_drawables_sharing_mesh_and_texture_form_one_group():
    car, person = _unit_mesh(), _unit_mesh()
    objects = [_drawable(car, 0, 0), _drawable(person, 1, 0), _drawable(car, 2, 0), _drawable(car, 3, 0, texture=1)]
    groups = group_by_look(objects)
    assert [indices.tolist() for _look, indices in groups] == [[0, 2], [1], [3]]


def test_snapshot_mask_culls_by_frustum_shadow_and_distance_of_culled_entities_only():
    mesh = _unit_mesh()
    objects = [_drawable(mesh, 0, -10), _drawable(mesh, 0, 10), _drawable(mesh, 0, -60),
               _drawable(mesh, 0, -60), _drawable(mesh, 0, -5, cast_shadow=False)]
    snapshot = DynamicSnapshot(objects, culled=[True, True, True, False, False])
    assert snapshot.mask(False, _planes()).tolist() == [True, False, True, True, True]
    eye = (0.0, 0.0, 0.0)
    assert snapshot.mask(True, _planes(), eye, 30.0).tolist() == [True, False, False, True, False]


def _unit_mesh():
    return SimpleNamespace(bounds_min=np.array([-1, 0, -1], np.float32), bounds_max=np.array([1, 2, 1], np.float32))


def test_dynamic_objects_use_their_current_pose():
    mesh = SimpleNamespace(bounds_min=np.array([-1, 0, -1], np.float32),
                           bounds_max=np.array([1, 2, 1], np.float32))
    car = SimpleNamespace(mesh=mesh, model=m3d.translate(0, 0, -20))
    assert Scene._visible_dynamic([car], _planes()) == [car]
    car.model = m3d.translate(0, 0, 20)
    assert Scene._visible_dynamic([car], _planes()) == []
