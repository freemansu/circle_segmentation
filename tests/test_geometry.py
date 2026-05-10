import numpy as np

from circle_det_seg.utils.geometry import generate_circle_polygon, make_padded_bbox


def test_polygon_lies_on_circle():
    cx, cy, r = 5.0, -3.0, 2.0
    poly = generate_circle_polygon(cx, cy, r, num_sides=64)
    assert len(poly) == 64
    for x, y in poly:
        assert np.isclose(np.hypot(x - cx, y - cy), r)


def test_padded_bbox_is_square():
    x1, y1, x2, y2 = make_padded_bbox(10, 20, radius=5, padding=2)
    assert (x2 - x1) == (y2 - y1) == 14
