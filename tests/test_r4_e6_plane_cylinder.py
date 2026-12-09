"""R4 E6: the default plane/cylinder records are certified against the exact stored supports or refused."""
import math

import numpy as np
import pytest

from anygeometry.analytic_supports import plane_cylinder_support
from anygeometry.r4_legacy_plane_cylinder import LegacyPlaneCylinderRefusal
from anygeometry.surfaces import Cylinder, Plane


@pytest.mark.parametrize("offset,exact_rulings", [(2.**-55, 2), (-2.**-55, 0)])
def test_float_tangency_shortcut_is_not_a_certificate(offset, exact_rulings):
    # The rounded centre offset equals the radius in both cases, but the stored doubles are secant or disjoint.
    cylinder = Cylinder((offset, 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2.)
    plane = Plane((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
    with pytest.raises(LegacyPlaneCylinderRefusal, match=f"ruling_count .published 1, exact {exact_rulings}"):
        plane_cylinder_support(plane, cylinder)


def test_section_just_below_the_patch_is_not_admitted_by_slack():
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2.)
    plane = Plane((0., 0., -1e-11), (1., 0., 0.), (0., 1., 0.))
    with pytest.raises(LegacyPlaneCylinderRefusal, match="interval_classification"):
        plane_cylinder_support(plane, cylinder)


def test_section_on_the_cap_and_oblique_sections_keep_their_records():
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2.)
    assert len(plane_cylinder_support(Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), cylinder).curves) == 2
    tilted = Plane((0., 0., 1.), (1., 0., .3), (0., 1., 0.))
    result = plane_cylinder_support(tilted, cylinder)
    assert len(result.curves) == 2 and not result.points
    steep = Plane((0., 0., 1.), (1., 0., 3.), (0., 1., 0.))
    result = plane_cylinder_support(steep, cylinder)
    assert len(result.curves) == 2 and not result.points


def test_axial_plane_through_an_odd_multiple_of_a_quarter_turn():
    cylinder = Cylinder(np.zeros(3), (0., 0., 1.), (1., 0., 0.), 2., 3., 0., .5*np.pi)
    radial = np.asarray((1., 1., 0.))/math.sqrt(2.)
    plane = Plane(tuple(-3.*radial), tuple(6.*radial), (0., 0., 3.))
    assert len(plane_cylinder_support(plane, cylinder).segments) == 1
