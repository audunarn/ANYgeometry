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


X, Z = (1., 0., 0.), (0., 0., 1.)


def test_route_bound_is_a_distance_to_the_intersection():
    # Codex E6 r1 F1: within 2.6e-5 of both supports, but at least 90 from their intersection along the axis.
    a = d = 1+2**-27
    c = 1+2**-26-2**-30
    plane = Plane((0., 0., 2.**32), (a, 1., 1.), (c, d, 0.))
    cylinder = Cylinder((0., 0., 0.), Z, (c, d, 0.), 1., 2.**33, 0., math.pi)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="route_bound_off_the_intersection"):
        plane_cylinder_support(plane, cylinder, tolerance=.01)


def test_angle_rounding_of_a_far_start_cannot_retrace():
    # Codex E6 r1 F2: at start 2**51 the published arcs span 6.5 rad of a window shorter than one turn.
    cylinder = Cylinder((0., 0., 0.), Z, X, 1., 2., 2.**51, math.tau)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="published_angle_rounding"):
        plane_cylinder_support(Plane((0., 0., 1.), X, (0., 1., 0.)), cylinder, tolerance=.5)


def test_plane_chart_fallback_does_not_drop_a_real_seam_gap():
    # Codex E6 r1 F3: the fallback treats a sweep within 1e-12 of 2 pi as closed and joins across the gap.
    cylinder = Cylinder((44., 0., 0.), (1e-8, 0., 1.), X, 5., 4., math.acos((1-2e-8)/5), math.tau-5e-13)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="plane_chart_seam_drop"):
        plane_cylinder_support(Plane((45., -10., 0.), (0., 1., 0.), Z), cylinder, tolerance=1e-10)


def test_collapsed_ruling_is_not_a_segment():
    # Codex E6 r1 F4: at z = 2**53 both ends of a 0.75 long ruling round to one point.
    cylinder = Cylinder((0., 0., 2.**53), Z, X, 1., .75, 0., 1.)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="published_rulings_collapse"):
        plane_cylinder_support(Plane((1., 0., 0.), (0., 1., 0.), Z), cylinder, tolerance=1.)


def test_distinct_rulings_cannot_share_a_published_endpoint():
    # Codex E6 r2 F4: at y, z = 2**30 two disjoint exact rulings round to one shared top end.
    y = 2.**30
    plane = Plane((5-2*math.ulp(5), 0., 0.), (0., 1., 0.), Z)
    cylinder = Cylinder((0., y, y), (0., 3., 4.), X, 5., 5., -1., 2.)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="published_rulings_collapse"):
        plane_cylinder_support(plane, cylinder, tolerance=1.5e-7)
