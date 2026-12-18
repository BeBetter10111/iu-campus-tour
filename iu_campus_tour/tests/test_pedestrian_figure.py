import math
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from scene.avatar import (BONE, OUTFITS, PALETTE_CELL, SKELETON, Gait, body_arrays, palette_image,
                          standing_arrays)
from scene.pedestrian_figure import PedestrianFigure
from scene.traffic_entity import TrafficEntity


def _fake_part():
    poses = []
    return SimpleNamespace(visible=True, model=None, normal_matrix=None, poses=poses,
                           set_pose=lambda *pose: poses.append(pose))


def _figure():
    return PedestrianFigure(parts=[_fake_part() for _ in SKELETON], far=_fake_part())


def _agent(x=0.0, z=0.0, yaw=0.0, speed=1.3, hidden=False):
    return SimpleNamespace(x=x, z=z, yaw=yaw, rx=x, rz=z, ryaw=yaw, speed=speed, hidden=hidden)


def _entity(agents):
    figures = [_figure() for _ in agents]
    return TrafficEntity(SimpleNamespace(agents=agents), figures), figures


def _jointed(figure):
    return all(p.visible for p in figure.parts) and not figure.far.visible


def _rigid(figure):
    return not any(p.visible for p in figure.parts) and figure.far.visible


def test_palette_has_one_row_per_outfit_and_outfits_only_change_colour():
    assert palette_image().shape[0] == PALETTE_CELL * len(OUTFITS)
    player, ped = body_arrays(0), body_arrays(3)
    for (a, _ia), (b, _ib) in zip(player, ped):
        assert np.allclose(a[:, :6], b[:, :6])
        assert not np.allclose(a[:, 7], b[:, 7])


def test_standing_mesh_is_human_sized_with_feet_on_the_ground():
    vertices, indices = standing_arrays(2)
    assert indices.max() < len(vertices)
    assert abs(vertices[:, 1].min()) < 0.03
    assert 1.6 < vertices[:, 1].max() < 1.9
    assert np.allclose(np.linalg.norm(vertices[:, 3:6], axis=1), 1.0, atol=1e-4)


def test_given_heading_overrides_turning():
    gait = Gait(heading=0.0)
    gait.step(1 / 60, (0.0, -5.0), False, False, heading=-45.0)
    assert gait.heading == -45.0


def test_walking_figure_swings_its_legs_and_a_stopped_one_stands():
    figure, agent = _figure(), _agent(speed=1.3)
    # x of the left thigh's bone axis: the leg points forward (+X) and back as it swings.
    thigh_x = []
    for _ in range(90):
        agent.rx += agent.speed / 60
        figure.animate(1 / 60, agent, near=True)
        thigh_x.append(-figure.parts[BONE["thigh_l"]].model[0, 1])
    assert min(thigh_x) < -0.2 and max(thigh_x) > 0.2
    assert abs(figure.parts[BONE["pelvis"]].model[0, 3] - agent.rx) < 1e-3

    agent.speed = 0.0
    for _ in range(120):
        figure.animate(1 / 60, agent, near=True)
    assert figure.gait.speed < 0.01


def test_near_figures_are_jointed_and_far_ones_rigid():
    near, far = _agent(x=5.0), _agent(x=config.PED_ANIM_DISTANCE + 10.0, yaw=math.pi / 2)
    entity, (near_fig, far_fig) = _entity([near, far])
    entity._sync_objects(1 / 60, (0.0, 0.0))
    assert _jointed(near_fig) and _rigid(far_fig)
    x, y, z, yaw = far_fig.far.poses[-1]
    assert (x, y, z) == (far.x, 0.0, far.z) and yaw == -90.0
    assert len(entity.drawables()) == 2 * (len(SKELETON) + 1)


def test_only_the_nearest_figures_get_jointed():
    agents = [_agent(x=1.0 + i * 0.5) for i in range(config.PED_ANIM_MAX + 5)]
    entity, figures = _entity(agents)
    entity._sync_objects(1 / 60, (0.0, 0.0))
    assert sum(_jointed(f) for f in figures) == config.PED_ANIM_MAX
    assert all(_jointed(f) for f in figures[:config.PED_ANIM_MAX])


def test_hidden_agent_hides_every_part():
    agent = _agent(x=2.0)
    entity, (figure,) = _entity([agent])
    entity._sync_objects(1 / 60, (0.0, 0.0))
    agent.hidden = True
    entity._sync_objects(1 / 60, (0.0, 0.0))
    assert not any(d.visible for d in figure.drawables())
    agent.hidden = False
    entity._sync_objects(1 / 60, (0.0, 0.0))
    assert _jointed(figure)
