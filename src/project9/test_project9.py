"""Tests for the parts of Project 9 that run without the robot.

Run from this folder with:  python3 -m pytest test_project9.py
"""
import math
from types import SimpleNamespace

import numpy as np

import cones
from cones import (CAMERA_K, COLORS, approach_distance, cone_shape, find_cone, ground_point,
                   image_to_bgr, merge_same_cone, pixel_bearing, tip_gap, to_odom)

FX, FY, CX, CY = CAMERA_K


def grey():
    """A blank 250x250 grey image, the size of the OAK-D preview."""
    return np.full((250, 250, 3), 128, np.uint8)


def test_find_cone_picks_the_right_colour_and_column():
    """A coloured patch on the floor is found at its column and base row; other colours are not."""
    img = grey()
    img[160:200, 180:200] = (0, 128, 255)  # orange in BGR, centred at column 189.5
    u, v, area, clipped, top, width = find_cone(img, 'orange')
    assert abs(u - 189.5) < 0.01 and v == 199 and area == 40 * 20 and not clipped
    assert top == 160 and width == 20
    assert all(find_cone(img, c) is None for c in COLORS if c != 'orange')


def test_find_cone_ignores_background_and_tape():
    """A blob above the horizon (a table) and a flat strip (floor tape) are not cones."""
    img = grey()
    img[60:110, 20:120] = (0, 0, 220)  # red table top, above the image centre row
    img[200:206, 0:250] = (220, 60, 0)  # blue tape across the floor
    assert find_cone(img, 'red') is None
    assert find_cone(img, 'blue') is None


def test_find_cone_reports_a_base_below_the_image():
    """A cone reaching the bottom edge is found but marked clipped."""
    img = grey()
    img[150:250, 100:150] = (0, 200, 0)
    assert find_cone(img, 'green')[3]


def test_each_colour_is_found_and_only_by_itself():
    """A patch of each colour (BGR) is found by its own range and by no other."""
    patches = {'red': (0, 0, 220), 'orange': (0, 128, 255), 'yellow': (0, 220, 255),
               'green': (0, 200, 0), 'blue': (220, 60, 0), 'purple': (160, 0, 120)}
    assert set(patches) == set(COLORS)
    for name, bgr in patches.items():
        img = grey()
        img[160:200, 100:140] = bgr
        found = [c for c in COLORS if find_cone(img, c) is not None]
        assert found == [name], (name, found)


def test_ground_point_geometry():
    """A floor point 1 m ahead of the camera, straight on, is at the expected row; off-centre goes right."""
    v = CY + FY * cones.CAMERA_HEIGHT / 1.0
    x, y = ground_point(CX, v)
    assert abs(x - (cones.CAMERA_X + 1.0)) < 1e-9 and abs(y) < 1e-9
    _, y = ground_point(CX + 50, v)
    assert y < 0  # right of centre is the robot's right
    assert ground_point(CX, CY - 5) is None  # above the horizon


def test_pixel_bearing_signs():
    """Left of centre is a positive (left) angle, centre is 0."""
    assert pixel_bearing(CX) == 0
    assert pixel_bearing(CX - 50) > 0 > pixel_bearing(CX + 50)


def test_approach_and_to_odom():
    """The drive leaves STOP_GAP; base points rotate into odom correctly."""
    d = approach_distance((1.0, 0.0))
    assert abs(d + cones.ROBOT_RADIUS + cones.STOP_GAP - 1.0) < 1e-9
    x, y = to_odom((1.0, 2.0, math.pi / 2), (1.0, 0.0))
    assert abs(x - 1.0) < 1e-9 and abs(y - 3.0) < 1e-9


def test_merge_same_cone_keeps_the_bigger_blob():
    """Red and orange at almost the same bearing are one cone; a far-off yellow is kept."""
    best = {'red': (0.0, 1.00, 300), 'orange': (0.0, 1.05, 900), 'yellow': (0.0, -2.0, 200)}
    assert merge_same_cone(best) == ['orange', 'yellow']


def test_image_to_bgr_handles_rgb_and_row_padding():
    """rgb8 is flipped to BGR and padding at the end of each row is dropped."""
    w, h, step = 2, 2, 8  # 6 bytes of pixels + 2 bytes of padding per row
    rows = [bytes([255, 0, 0, 0, 255, 0, 9, 9])] * h  # red, green in RGB
    msg = SimpleNamespace(width=w, height=h, step=step, encoding='rgb8', data=b''.join(rows))
    img = image_to_bgr(msg)
    assert img.shape == (2, 2, 3)
    assert tuple(img[0, 0]) == (0, 0, 255) and tuple(img[0, 1]) == (0, 255, 0)


def project(x_centre, height, radius):
    """Image rows and width (pixels) of an ideal cone straight ahead, centre x_centre m from base_link."""
    z_centre = x_centre - cones.CAMERA_X
    z_near = z_centre - radius
    v = CY + FY * cones.CAMERA_HEIGHT / z_near
    top = CY + FY * (cones.CAMERA_HEIGHT - height) / z_centre
    width = 2 * radius * FX / z_near
    return v, top, width


def test_cone_shape_and_tip_gap_recover_the_true_gap():
    """Learn a cone's shape far away, then measure the bumper gap from the tip alone up close."""
    height, radius = 0.18, 0.07
    v, top, width = project(0.9, height, radius)
    base = ground_point(CX, v)
    drop, r = cone_shape(base, top, width)
    assert abs(r - radius) < 1e-9 and abs(drop - (cones.CAMERA_HEIGHT - height)) < 1e-9
    true_gap = 0.04
    x_centre = cones.ROBOT_RADIUS + true_gap + radius
    _, top_close, _ = project(x_centre, height, radius)
    assert abs(tip_gap(top_close, drop, r) - true_gap) < 1e-9


def test_tip_gap_refuses_a_tip_level_with_the_camera():
    """A tip on the image centre row gives no distance."""
    assert tip_gap(CY + 2, 0.06, 0.07) is None
