"""Two cylinders of equal radius crossing with segmented walls (refused since PR #70: isolated_correspondence).

Neighbouring faces may share only one corner point. The refused record listed no contact there."""
import math

import pytest

from anygeometry import (IntersectionBatchPolicy, apply_intersections, plan_intersections,
                         query_trimmed_surface_charts)
from anygeometry.generators import cylinder


def _crossing(radius, first, second, degrees):
    angle = math.radians(degrees)
    axis = (0., 1., 0.) if degrees == 90 else (0., math.sin(angle), math.cos(angle))
    model = cylinder(radius, 3., origin=(0., 0., -1.5), circumferential_segments=first)
    model.insert_model(cylinder(radius, 3., origin=tuple(-1.5*x for x in axis), axis=axis,
                                radial_direction=(1., 0., 0.), circumferential_segments=second))
    return model


@pytest.mark.parametrize("radius,first,second,degrees,faces,joints", [
    (1., 8, 8, 90, 48, 32), (1., 4, 4, 90, 24, 16), (1., 8, 4, 90, 36, 32), (1., 5, 5, 90, 32, 20),
    (.7, 8, 8, 90, 48, 32), (1., 8, 8, 60, 48, 32), (1., 8, 8, 45, 40, 28)])
def test_equal_crossing_cylinders_are_planned_and_applied(radius, first, second, degrees, faces, joints):
    model = _crossing(radius, first, second, degrees)
    policy = IntersectionBatchPolicy()
    result = apply_intersections(model, plan_intersections(model, tuple(model.faces), policy=policy), policy=policy)
    assert (len(model.faces), len(result.joint_edges), model.validate_topology()) == (faces, joints, ())
    area = sum(chart.material_area for chart in query_trimmed_surface_charts(model).charts)
    assert area == pytest.approx(12*math.pi*radius, abs=1e-12)
