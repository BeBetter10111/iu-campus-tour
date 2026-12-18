import math

from scene.avatar import Gait, apply_pose, build_parts, pose_matrices_batch, standing_arrays


def build_far(outfit, palette, mesh_cache):
    from graphics.mesh import Mesh
    from scene.scene import DynamicObject

    if (outfit, "far") not in mesh_cache:
        mesh_cache[(outfit, "far")] = Mesh(*standing_arrays(outfit))
    return DynamicObject(mesh_cache[(outfit, "far")], palette, specular=0.08, shininess=16.0)


# The render object for one pedestrian Agent: a jointed, walking body when near the player,
# one rigid idle-pose mesh when far. TrafficEntity picks which via animate(..., near).
class PedestrianFigure:

    def __init__(self, outfit=1, palette=None, mesh_cache=None, parts=None, far=None):
        cache = mesh_cache if mesh_cache is not None else {}
        self.parts = list(parts) if parts is not None else build_parts(outfit, palette, cache)
        self.far = far if far is not None else build_far(outfit, palette or self.parts[0].texture, cache)
        self.gait = Gait()
        self.near = False
        self._visible = True
        self._show()

    @property
    def visible(self):
        return self._visible

    @visible.setter
    def visible(self, value):
        self._visible = bool(value)
        self._show()

    def _show(self):
        for part in self.parts:
            part.visible = self._visible and self.near
        self.far.visible = self._visible and not self.near

    def drawables(self):
        return self.parts + [self.far]

    # Moves a far figure now; for a near one advances the walk cycle and returns (feet, heading, angles)
    # so animate_figures can pose every near body in one batch.
    def step(self, dt, agent, near):
        if near != self.near:
            self.near = near
            self._show()
        heading = -math.degrees(agent.ryaw)
        if not near:
            self.far.set_pose(agent.rx, 0.0, agent.rz, heading)
            return None
        velocity = (math.cos(agent.ryaw) * agent.speed, math.sin(agent.ryaw) * agent.speed)
        angles = self.gait.step(dt, velocity, False, False, heading=heading)
        return (agent.rx, 0.0, agent.rz), heading, angles

    def animate(self, dt, agent, near):
        animate_figures(dt, [(self, agent, near)])


# jobs: (figure, agent, near) triples.
def animate_figures(dt, jobs):
    posed = []
    for figure, agent, near in jobs:
        pose = figure.step(dt, agent, near)
        if pose is not None:
            posed.append((figure, pose))
    if not posed:
        return
    feet, headings, angles = zip(*(pose for _figure, pose in posed))
    for (figure, _pose), matrices in zip(posed, pose_matrices_batch(feet, headings, angles, plant=True)):
        apply_pose(figure.parts, matrices)
