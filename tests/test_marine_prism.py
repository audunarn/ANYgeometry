import numpy as np
import pytest

from anygeometry.marine_prism import WetPrism, prism_boundary


def test_geometry_sections_and_waterline():
    shape = WetPrism(10., 4., 2., 1., 0., 0., np.eye(3), [0, 0, -1])
    assert shape.section(1.) == (-4., 1.)
    for x, y in shape.plan:
        assert shape.world(x, y, shape.waterline_height(x, y))[2] == 0
    with pytest.raises(ValueError):
        WetPrism(10., 4., 2., 1., 0., 0., np.eye(3), [0, 0, 0])
    with pytest.raises(ValueError):
        WetPrism(10., 4., 2., 1., 1., 0., np.eye(3), [0, 0, -1])


def test_prism_boundary_outward():
    points, loops = prism_boundary([(0, 0), (0, 1), (1, 1), (1, 0)], -1, 1)
    for loop in loops:
        a, b, c = points[list(loop[:3])]
        assert np.cross(b-a, c-a) @ (a-points.mean(axis=0)) > 0
    with pytest.raises(ValueError):
        prism_boundary([(0, 0), (0, 1), (1, 0), (1, 1)], -1, 1)
