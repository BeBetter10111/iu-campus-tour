import math

import numpy as np

from scene.scene import NO_CIRCLES

CAR_CIRCLE_RADIUS = 0.9
# Circle centres sit this far ahead of and behind the car's centre.
CAR_CIRCLE_OFFSET = 1.2
CAR_TOP = 1.5
CAR_Y = 0.04


def car_circles(x, z, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * CAR_CIRCLE_OFFSET, z + s * CAR_CIRCLE_OFFSET, CAR_CIRCLE_RADIUS),
            (x - c * CAR_CIRCLE_OFFSET, z - s * CAR_CIRCLE_OFFSET, CAR_CIRCLE_RADIUS)]


# Distance from (x, z) to the outline of a car at (cx, cz, yaw); 0 inside it.
def distance_to_car(x, z, cx, cz, yaw):
    return max(0.0, min(math.hypot(x - px, z - pz) - r for px, pz, r in car_circles(cx, cz, yaw)))


class ParkedCar:

    def __init__(self, x, z, yaw, variant, obj):
        self.x, self.z, self.yaw, self.variant, self.obj = x, z, yaw, variant, obj
        # Body lean in degrees while driven: pitch nose down, roll towards the car's right side.
        self.pitch = self.roll = 0.0
        # Set once the player has driven it: it may now stand on a road, where traffic must see it.
        self.moved = False
        self.pose()

    def pose(self):
        if self.obj is not None:
            self.obj.set_pose(self.x, CAR_Y, self.z, -math.degrees(self.yaw), self.roll, -self.pitch)

    def circles(self):
        return car_circles(self.x, self.z, self.yaw)


# Cars standing still: the ones in parking lots and any the player got out of. yaw uses the traffic
# Agent convention, heading (cos yaw, sin yaw). make_object(variant) builds a car's render object.
class ParkedCars:

    culled = True

    def __init__(self, make_object=None):
        self.make_object = make_object or (lambda variant: None)
        self.cars = []
        # The car the player is in, or None. It is drawn but left out of circles().
        self.driven = None
        # A car was added, taken or parked since the last update; moving reports it for one frame.
        self._changed = False
        self._moved_this_frame = False

    @property
    def moving(self):
        return self._moved_this_frame or self.driven is not None

    def add(self, x, z, yaw, variant):
        car = ParkedCar(x, z, yaw, variant, self.make_object(variant))
        self.cars.append(car)
        self._changed = True
        return car

    # The nearest standing car whose outline is within reach of (x, z), or None.
    def nearest(self, x, z, reach):
        best, best_dist = None, reach
        for car in self.cars:
            if car is self.driven:
                continue
            dist = distance_to_car(x, z, car.x, car.z, car.yaw)
            if dist <= best_dist:
                best, best_dist = car, dist
        return best

    def take(self, car):
        self.driven = car
        car.moved = True
        self._changed = True

    def set_driven_pose(self, x, z, yaw, pitch=0.0, roll=0.0):
        car = self.driven
        car.x, car.z, car.yaw, car.pitch, car.roll = x, z, yaw, pitch, roll
        car.pose()

    def park(self):
        car = self.driven
        if car is not None and (car.pitch or car.roll):
            car.pitch = car.roll = 0.0
            car.pose()
        self.driven = None
        self._changed = True

    def set_driven_visible(self, visible):
        if self.driven is not None and self.driven.obj is not None:
            self.driven.obj.visible = visible

    def _rows(self, cars):
        rows = [(x, z, r, CAR_TOP) for car in cars for (x, z, r) in car.circles()]
        return np.array(rows, np.float32).reshape(-1, 4) if rows else NO_CIRCLES

    def circles(self):
        return self._rows(car for car in self.cars if car is not self.driven)

    def driven_circles(self):
        return self.driven.circles() if self.driven is not None else []

    # (x, z, r) of standing cars the player has moved, for traffic to stop behind.
    def on_road_circles(self):
        return [c for car in self.cars if car.moved and car is not self.driven for c in car.circles()]

    def update(self, dt, tick):
        self._moved_this_frame, self._changed = self._changed, False

    def drawables(self):
        return [car.obj for car in self.cars if car.obj is not None]

    def map_marker(self):
        return None
