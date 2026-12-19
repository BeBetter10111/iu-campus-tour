import math
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from graphics.body_shapes import ellipsoid_arrays, limb_arrays
from scene.avatar import (BONE, SKELETON, Avatar, Gait, body_arrays, locomotion_pose, pose_matrices,
                          turn_toward)


def _world_points(matrices):
    pts = []
    for model, (vertices, _indices) in zip(matrices, body_arrays()):
        local = np.c_[vertices[:, :3], np.ones(len(vertices))]
        pts.append((model @ local.T).T[:, :3])
    return np.vstack(pts)


def _standing(feet=(0.0, 0.0, 0.0)):
    return pose_matrices(feet, 0.0, locomotion_pose(0.0, 0.0, 0.0, 0.0), plant=True)


def test_shapes_face_outward_with_unit_normals():
    for vertices, indices in (limb_arrays(0.4, 0.08, 0.05, (0.5, 0.5)),
                              ellipsoid_arrays((0.1, 0.2, 0.05), (1, 2, 3), (0.5, 0.5))):
        assert indices.max() < len(vertices)
        assert np.allclose(np.linalg.norm(vertices[:, 3:6], axis=1), 1.0, atol=1e-5)
        tri = indices.reshape(-1, 3)
        p, n = vertices[:, :3], vertices[:, 3:6]
        face = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        real = np.linalg.norm(face, axis=1) > 1e-10
        outward = (face[real] * n[tri[real]].sum(axis=1)).sum(axis=1)
        assert np.all(outward > 0)


def test_standing_body_is_human_sized_with_feet_on_the_ground():
    pts = _world_points(_standing((5.0, 2.0, -3.0)))
    assert abs(pts[:, 1].min() - 2.0) < 0.02
    assert abs(pts[:, 1].max() - (2.0 + config.EYE_HEIGHT + 0.1)) < 0.05


def test_walking_legs_swing_opposite_and_knees_bend_forward_only():
    for phase in np.linspace(0.0, 2.0 * math.pi, 9):
        pose = locomotion_pose(phase, 1.0, 0.5, 0.0)
        left, right = pose[BONE["thigh_l"], 0], pose[BONE["thigh_r"], 0]
        assert left * right <= 1e-6
        assert pose[BONE["shin_l"], 0] <= 0.0 and pose[BONE["shin_r"], 0] <= 0.0


def test_walking_keeps_the_lowest_foot_planted():
    for phase in np.linspace(0.0, 2.0 * math.pi, 9):
        matrices = pose_matrices((0.0, 0.0, 0.0), 0.0, locomotion_pose(phase, 1.0, 0.5, 0.0), plant=True)
        assert abs(_world_points(matrices)[:, 1].min()) < 0.03


def test_standing_still_gives_the_idle_pose_and_keeps_heading():
    gait = Gait(heading=30.0)
    for _ in range(30):
        pose = gait.step(1 / 60, (0.0, 0.0), airborne=False, flying=False)
    assert gait.heading == 30.0
    assert np.allclose(pose, locomotion_pose(gait.phase, 0.0, 0.0, math.sin(2 * math.pi * gait.t / 4.0)))


def test_body_turns_toward_the_direction_of_travel():
    gait = Gait(heading=0.0)
    for _ in range(120):
        gait.step(1 / 60, (0.0, -5.0), airborne=False, flying=False)
    assert abs(gait.heading - 90.0) < 1e-3
    assert turn_toward(170.0, -170.0, 5.0) == 175.0


def _avatar():
    camera = SimpleNamespace(position=np.array([0.0, config.EYE_HEIGHT, 0.0], np.float32),
                             front=np.array([1.0, 0.0, 0.0], np.float32), fly_mode=False)
    player = SimpleNamespace(jump_velocity=0.0)
    parts = [SimpleNamespace(visible=True, model=None, normal_matrix=None) for _ in SKELETON]
    return Avatar(camera, player, parts=parts), camera


def test_avatar_never_blocks_the_player_and_toggles_all_parts():
    avatar, _camera = _avatar()
    assert len(avatar.circles()) == 0 and avatar.map_marker() is None
    assert not avatar.moving and not any(p.visible for p in avatar.parts)
    avatar.visible = True
    assert avatar.moving and all(p.visible for p in avatar.parts)


def test_avatar_follows_the_player_and_ignores_teleports():
    avatar, camera = _avatar()
    avatar.visible = True
    avatar.update(1 / 60, None)
    camera.position = camera.position + np.array([0.0, 0.0, 50.0], np.float32)
    avatar.update(1 / 60, None)
    pelvis = avatar.parts[BONE["pelvis"]].model
    assert abs(pelvis[2, 3] - 50.0) < 1e-3
    assert avatar.gait.speed == 0.0
