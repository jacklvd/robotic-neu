"""Checks for the pure logic. Run: cd src/final_project && python3 -m pytest test"""
import math

from final_project.follower import follow_cmd, image_bearing, range_at
from final_project.gestures import Hold, classify
from final_project.leader_filter import filter_ranges


def hand(extended):
    """21 fake landmarks: wrist at origin, each finger's tip beyond (or inside) its PIP."""
    lm = [(0.0, 0.0)] * 21
    for (tip, pip), ext in zip(((8, 6), (12, 10), (16, 14), (20, 18)), extended):
        lm[pip] = (0.0, -0.10)
        lm[tip] = (0.0, -0.20 if ext else -0.05)
    return lm


def test_classify():
    assert classify(hand([True] * 4)) == 'palm'
    assert classify(hand([False] * 4)) == 'fist'
    assert classify(hand([True, True, False, False])) is None


def test_hold():
    h = Hold(1.0)
    assert h.update('palm', 0.0) is None
    assert h.update('palm', 0.5) is None
    assert h.update('palm', 1.0) == 'palm'
    assert h.update('palm', 2.0) is None  # fires only once per hold
    assert h.update(None, 2.1) is None
    assert h.update('palm', 2.2) is None
    assert h.update('palm', 3.2) == 'palm'  # released and held again


def test_bearing_and_range():
    hfov = math.radians(60)
    assert image_bearing(0.5, hfov) == 0.0
    assert image_bearing(0.0, hfov) > 0  # left edge of the image = left of the robot
    # lidar turned +90 deg: straight ahead of the robot is lidar angle -90 deg
    n = 360
    ranges = [5.0] * n
    ranges[90] = 1.2  # lidar angle -90 deg
    hit = range_at(ranges, -math.pi, 2 * math.pi / n, 0.1, 12.0, 0.0, math.pi / 2, math.radians(5))
    assert hit[0] == 1.2 and abs(hit[1] + math.pi / 2) < 1e-9
    assert range_at([math.inf] * n, -math.pi, 2 * math.pi / n, 0.1, 12.0, 0.0,
                    math.pi / 2, math.radians(5)) is None


def test_follow_cmd():
    assert follow_cmd(1.0, 0.0, 1.0, 0.6, 1.2, 0.3, 1.0) == (0.0, 0.0)
    assert follow_cmd(5.0, 0.0, 1.0, 0.6, 1.2, 0.3, 1.0)[0] == 0.3  # speed cap
    assert follow_cmd(0.5, 0.0, 1.0, 0.6, 1.2, 0.3, 1.0)[0] == 0.0  # too close: stop, no reversing
    assert follow_cmd(1.0, 2.0, 1.0, 0.6, 1.2, 0.3, 1.0)[1] == 1.0  # turn cap


def test_filter_ranges():
    # rays at 0 and 90 deg, leader at (1, 0): only the first is removed
    out = filter_ranges([1.0, 1.0, math.inf], 0.0, math.pi / 2, 1.0, 0.0, 0.4)
    assert out[0] == math.inf and out[1] == 1.0
