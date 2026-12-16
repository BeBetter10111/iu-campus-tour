from scene.scene import NO_CIRCLES


# Binds the TrafficSystem simulation to its render objects as one scene Entity.
# objects[i] is the DynamicObject drawn for system.agents[i]; it may be empty
# when only the simulation is needed (e.g. in tests).
class TrafficEntity:

    culled = True

    def __init__(self, system, objects=()):
        self.system = system
        self.objects = list(objects)
        self._sync_objects()

    @property
    def moving(self):
        return bool(self.objects)

    def update(self, dt, tick):
        self.system.set_open(tick.campus_open, closing=tick.campus_closing)
        self.system.update(dt, tick.player_xz)
        self._sync_objects()

    def _sync_objects(self):
        for agent, obj in zip(self.system.agents, self.objects):
            obj.visible = not agent.hidden
            obj.set_pose(*agent.pose())

    def drawables(self):
        return self.objects

    def map_marker(self):
        return None

    def circles(self):
        circles = self.system.circles()
        return circles if len(circles) else NO_CIRCLES
