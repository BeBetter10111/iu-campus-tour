import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene.parked_cars import ParkedCars


def test_circles_leave_out_the_driven_car():
    parked = ParkedCars()
    a = parked.add(0.0, 0.0, 0.0, 1)
    parked.add(10.0, 0.0, 0.0, 2)
    assert parked.circles().shape == (4, 4)
    parked.take(a)
    assert parked.circles().shape == (2, 4)
    assert len(parked.driven_circles()) == 2


def test_take_and_park_mark_the_car_as_moved():
    parked = ParkedCars()
    car = parked.add(0.0, 0.0, 0.0, 1)
    assert parked.on_road_circles() == []
    parked.take(car)
    parked.set_driven_pose(30.0, 4.0, 1.0)
    assert parked.on_road_circles() == []
    parked.park()
    assert parked.driven is None and (car.x, car.z, car.yaw) == (30.0, 4.0, 1.0)
    assert len(parked.on_road_circles()) == 2


def test_nearest_respects_the_reach():
    parked = ParkedCars()
    near = parked.add(0.0, 0.0, 0.0, 1)
    parked.add(20.0, 0.0, 0.0, 2)
    assert parked.nearest(0.0, 2.5, 2.0) is near
    assert parked.nearest(0.0, 5.0, 2.0) is None
