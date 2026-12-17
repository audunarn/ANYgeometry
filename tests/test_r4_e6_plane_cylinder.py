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
    # Tangent plate, owner decision 2026-12-17: with an R4 context on both refuse. With both off the secant case still
    # refuses (the exact supports have two rulings), and the disjoint case (2^-55 apart, within the tolerance)
    # publishes the pre-R4 tangent ruling, unproved.
    from anygeometry.r4_trim_membership import experimental_trim_membership
    cylinder = Cylinder((offset, 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2.)
    plane = Plane((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
    with experimental_trim_membership():
        with pytest.raises(LegacyPlaneCylinderRefusal, match=f"ruling_count .published 1, exact {exact_rulings}"):
            plane_cylinder_support(plane, cylinder)
    if exact_rulings:
        with pytest.raises(LegacyPlaneCylinderRefusal, match=f"ruling_count .published 1, exact {exact_rulings}"):
            plane_cylinder_support(plane, cylinder)
    else:
        assert len(plane_cylinder_support(plane, cylinder).segments) == 1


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
    # Codex E6 r1 F3: the fallback treats a sweep within 1e-12 of 2 pi as closed and joins across the gap; the
    # slice 1b certificate finds the published curve crossing the exact seam gap.
    cylinder = Cylinder((44., 0., 0.), (1e-8, 0., 1.), X, 5., 4., math.acos((1-2e-8)/5), math.tau-5e-13)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="published_outside_patch"):
        plane_cylinder_support(Plane((45., -10., 0.), (0., 1., 0.), Z), cylinder, tolerance=1e-10)


@pytest.mark.parametrize("sweep", [math.tau, -math.tau])
def test_closed_turn_elliptic_section_starting_on_a_cap_event(sweep):
    # |sweep| == fl(2 pi) is the closed turn: its end is the start point (a cap event at angle 0), not an angle
    # 2.4e-16 short of it (base read the window literally and refused).
    cylinder = Cylinder((0., 0., 0.), Z, X, 1., 2., 0., sweep)
    result = plane_cylinder_support(Plane((0., 0., 0.), X, (0., 1., 1.)), cylinder)
    assert len(result.curves) == 1 and not result.points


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


@pytest.mark.parametrize("d,sweep", [(-2.**-77, math.tau), (2.**-77, -math.tau)])
def test_closed_turn_keeps_a_root_next_to_the_zero_root(d, sweep):
    # Codex E6 1b r1 F3: cos t + d sin t = 1 has the root 0 and a distinct root 2^-76 rad from the seam; the
    # closed-turn lift may drop only the zero root's own copy.
    cylinder = Cylinder((0., 0., 0.), Z, X, 1., 2., 0., sweep)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="ruling_count .published 1, exact 2"):
        plane_cylinder_support(Plane((1., 0., 0.), (-d, 1., 0.), Z), cylinder)
    tall = Cylinder((0., 0., 0.), Z, X, 1., 3., 0., sweep)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="event_correspondence"):
        plane_cylinder_support(Plane((0., 0., 1.), (1., 0., -1.), (0., 1., -d)), tall)


@pytest.mark.parametrize("sweep", [math.tau, -math.tau])
def test_closed_turn_point_published_at_both_seam_ends_refuses(sweep):
    # Codex E6 1b r1 F5: the exact section is the single point (1, 0, 0); the legacy producer emits it at both
    # ends of the closed turn (two published points for one exact point), so the certificate refuses.
    cylinder = Cylinder((0., 0., 0.), Z, X, 1., 3., 0., sweep)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="isolated_point"):
        plane_cylinder_support(Plane((0., 0., -1.), (1., 0., 1.), (0., 1., 0.)), cylinder)


@pytest.mark.parametrize("sweep", [math.tau-4e-13, -(math.tau-4e-13)])
def test_partial_arc_ends_cannot_share_a_published_point(sweep):
    # Codex E6 1b r2 #1: at radius 1e-4 the two distinct ends of a nearly full partial arc round to one point.
    cylinder = Cylinder((0., 1., 0.), Z, X, 1e-4, 2., 0., sweep)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="published_incidence"):
        plane_cylinder_support(Plane((0., 1., 1.), X, (0., 1., 0.)), cylinder, tolerance=2e-13)


@pytest.mark.parametrize("sweep", [math.tau, -math.tau])
def test_closed_turn_counts_an_exact_zero_root_once(sweep):
    # Codex E6 1b r2 #3: a cap tangency exactly at angle 0 of a closed turn whose section is all material.
    cylinder = Cylinder((0., 0., 0.), Z, X, 1., 3., 0., sweep)
    result = plane_cylinder_support(Plane((0., 0., 1.), (1., 0., -1.), (0., 1., 0.)), cylinder, tolerance=1e-10)
    assert len(result.curves) == 2



@pytest.mark.parametrize("radius,gap", [(1e-6, 1e-8), (1e-3, 1e-11)])
@pytest.mark.parametrize("sign", [1, -1])
def test_arc_ends_across_an_unseparated_seam_gap_refuse(radius, gap, sign):
    # Codex E6 1b r3 #1, owner decision 42: the exact seam gap's chord (1e-14 m) is within the 2e-13 tolerance, so
    # the run's two ends are not separated (radius well above the tolerance: not the decision 45 scale refusal).
    start = gap/2 if sign > 0 else math.tau-gap/2
    cylinder = Cylinder((0., 1., 0.), (0., 0., 1.), (1., 0., 0.), radius, 2., start, sign*(math.tau-gap))
    with pytest.raises(LegacyPlaneCylinderRefusal, match="features_not_separated"):
        plane_cylinder_support(Plane((0., 1., 1.), (1., 0., 0.), (0., 1., 0.)), cylinder, tolerance=2e-13)


@pytest.mark.parametrize("start,sweep", [(-.5, .500002), (1e-6, math.tau-3e-6), (math.tau-2e-6, -(math.tau-3e-6))])
def test_run_below_the_tolerance_scale_refuses(start, sweep):
    # Codex E6 1b r3 #1 and r4 #1, owner decision 45: at radius 1e-12 (tolerance 2e-13) a run's own far points lie
    # within the tolerance (r4 #1: the published end equals an interior evaluation 4e-6 rad away).
    cylinder = Cylinder((0., 1., 0.), (0., 0., 1.), (1., 0., 0.), 1e-12, 2., start, sweep)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="run_below_tolerance_scale"):
        plane_cylinder_support(Plane((0., 1., 1.), (1., 0., 0.), (0., 1., 0.)), cylinder, tolerance=2e-13)


def test_exact_semicircle_of_a_tiny_cylinder_refuses():
    # Codex E6 1b r4 #2: one run [0, pi] whose only gap is exactly pi; radius 1e-3 against tolerance 2e-3 is the
    # decision 45 scale refusal (above 9 tolerances the gap's chord 2 r passes the separation test).
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1e-3, .2, 0., math.tau)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="run_below_tolerance_scale"):
        plane_cylinder_support(Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 100.)), cylinder, tolerance=.002)
