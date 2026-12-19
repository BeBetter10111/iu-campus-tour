import config
from scene.pedestrian_figure import animate_figures
from scene.scene import NO_CIRCLES


# Binds the TrafficSystem simulation to its render objects as one scene Entity.
# objects[i] is drawn for system.agents[i]: a DynamicObject posed with set_pose, or a figure with
# animate()/drawables() (see scene.pedestrian_figure). It may be empty when only the simulation is
# needed (e.g. in tests).
class TrafficEntity:

    culled = True

    def __init__(self, system, objects=()):
        self.system = system
        self.objects = list(objects)
        self._drawables = [d for obj in self.objects
                           for d in (obj.drawables() if hasattr(obj, "drawables") else [obj])]
        self._sync_objects()

    @property
    def moving(self):
        return bool(self.objects)

    def update(self, dt, tick):
        self.system.set_open(tick.campus_open, closing=tick.campus_closing)
        self.system.update(dt, tick.player_xz, tick.player_circles)
        self._sync_objects(dt, tick.player_xz)

    # Indices of the animated figures close enough to the player to get jointed bodies.
    def _near_figures(self, player_xz):
        if player_xz is None:
            return set()
        px, pz = player_xz
        max_dist_sq = config.PED_ANIM_DISTANCE ** 2
        ranked = []
        for i, (agent, obj) in enumerate(zip(self.system.agents, self.objects)):
            if agent.hidden or not hasattr(obj, "animate"):
                continue
            dist_sq = (agent.x - px) ** 2 + (agent.z - pz) ** 2
            if dist_sq <= max_dist_sq:
                ranked.append((dist_sq, i))
        ranked.sort()
        return {i for _dist, i in ranked[:config.PED_ANIM_MAX]}

    def _sync_objects(self, dt=0.0, player_xz=None):
        near = self._near_figures(player_xz)
        figures = []
        for i, (agent, obj) in enumerate(zip(self.system.agents, self.objects)):
            obj.visible = not agent.hidden
            if hasattr(obj, "animate"):
                if not agent.hidden:
                    figures.append((obj, agent, i in near))
            else:
                obj.set_pose(*agent.pose())
        animate_figures(dt, figures)

    def drawables(self):
        return self._drawables

    def map_marker(self):
        return None

    def circles(self):
        circles = self.system.circles()
        return circles if len(circles) else NO_CIRCLES
