import numpy as np

from scene.light import DirectionalLight


def test_light_advances_automatically():
    light = DirectionalLight()
    start_phase = light.phase
    start_direction = light.direction.copy()

    light.advance(10.0)

    assert light.phase != start_phase
    assert not np.allclose(light.direction, start_direction)
    assert ":" in light.time_label
