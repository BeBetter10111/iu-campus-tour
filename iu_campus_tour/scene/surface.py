import numpy as np

from scene.geometry2d import points_in_edges
from scene.landscape import _point_segment_dist

# Pavement past the road edge that still sounds like road (metres).
ROAD_EDGE_MARGIN = 0.5
CAR_MIN_SPEED = 0.5


# walk_areas: (road segments [x0, z0, x1, z1, half_width], list of paved / parking edge arrays).
def surface_at(walk_areas, x, z):
    if walk_areas is None:
        return "road"
    road_segs, paved = walk_areas
    point = np.array([[x, z]], float)
    if len(road_segs):
        x0, z0, x1, z1, half_width = np.asarray(road_segs, float).T
        if np.any(_point_segment_dist(point, x0, z0, x1, z1)[0] <= half_width + ROAD_EDGE_MARGIN):
            return "road"
    if any(points_in_edges(point, edges)[0] for edges in paved):
        return "road"
    return "grass"


def nearest_car_distance(traffic, x, z):
    if traffic is None:
        return None
    best = None
    for agent in traffic.agents:
        if agent.kind != "car" or agent.hidden or agent.speed < CAR_MIN_SPEED:
            continue
        distance = float(np.hypot(agent.x - x, agent.z - z))
        best = distance if best is None else min(best, distance)
    return best
