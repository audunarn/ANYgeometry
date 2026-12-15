"""R4 final fix G3: with both R4 contexts off, the legacy support producers publish main's answers where the
R4 certificate supports or certifies them (owner decision 111; findings A7, A8, C5, C7 and the end-contact
station of the elliptic member family). Each test fails on a1881d9 (A7 is a strict xfail, see there).
"""

import math
from fractions import Fraction

import pytest

from anygeometry.analytic_supports import cylinder_cylinder_support
from anygeometry.exact_predicates import Box
from anygeometry.quadric_algebra import QuadricSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.quadric_supports import cone_support
from anygeometry.r4_legacy_member_support import R4MemberSupportRefusal, _match
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.surfaces import Cone, Cylinder, Plane


# A7: decision 111 asks for main's parallel record with the contexts off, but the r4 producer's record on exactly
# orthonormal frames is the default route pinned by test_r4_parallel_cylinders.py
# (test_default_distinguishes_parallel_axial_gap_contact_and_overlap, ..._radial_gap_tangency_and_two_generators,
# test_exact_finite_generators_opposite_axes_and_offset_origin). Decision 112: kept; strict xfail until decided.
@pytest.mark.xfail(strict=True, reason="decision 112: r4 parallel producer route pinned by existing tests")
def test_a7_parallel_generators_keep_main_order_and_bits():
    def unit(origin):
        return Cylinder(origin, (0, 0, 1), (1, 0, 0), 1, 1)
    result = cylinder_cylinder_support(unit((0, 0, 0)), unit((.5, .5, 0)))
    first, second = .9114378277661477, -.4114378277661475
    assert result.segments == (((first, second, 0.), (first, second, 1.)), ((second, first, 0.), (second, first, 1.)))
    assert all(type(x).__name__ == "float64" for segment in result.segments for end in segment for x in end)


def test_a8_coaxial_cone_ring_keeps_main_center():
    frame = ((0, 0, 0), (0, 0, 1), (1, 0, 0))
    (ring,) = cone_support(Cone(*frame, 1., 2.1, 1.3), Cylinder(*frame, 1.7, 1.3)).curves
    assert tuple(map(float, ring.center)) == (0., 0., .8272727272727273)
    assert tuple(map(float, ring.u_vector)) == (1.7, 0., 0.)
    assert (ring.start_angle, ring.sweep_angle) == (0., 2*math.pi)


def test_c5_descending_full_turn_keeps_main_curves():
    first = Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4, 0, -math.tau)
    second = Cylinder((-2, 0, 0), (1, 0, 0), (0, 1, 0), 2, 4)
    result = cylinder_cylinder_support(first, second, tolerance=1e-8)
    half = -math.pi
    assert [(c.start_angle, c.sweep_angle, c.branch, c.parameterization) for c in result.curves] == [
        (0., half, -1, "linear"), (0., half, 1, "linear"), (half, half, -1, "linear"), (half, half, 1, "linear")]


def _sphere(radius):
    return QuadricSupport("general", matrix=(1, 0, 0, 0, 1, 0, 0, 0, 1), linear=(0, 0, 0), constant=-radius*radius)


def _equator():
    return QuadricIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2), Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)),
                                    0, 1)


def test_c7_branch_on_a_general_quadric_is_proved_by_main_first_order_band():
    assert _equator().roots_on(_sphere(1.)) is None


def test_c7_general_quadric_band_still_refuses_off_the_band_and_with_a_context_on():
    # fail-closed parts: a branch 1e-6 off the sphere at tol 1e-10, and any context on
    from anygeometry.r4_legacy_member_support import certify_branch_support
    with pytest.raises(R4MemberSupportRefusal, match="first-order tolerance band"):
        certify_branch_support(_equator(), _sphere(1.+1e-6), 1e-10, None, lambda: None)   # main's None, 1e-6 off
    with experimental_trim_membership(), pytest.raises(R4MemberSupportRefusal, match="declared identity"):
        _equator().roots_on(_sphere(1.))


def _beyond_end_station():
    # a contact 2^-60 past the curve end 1, published by main's float root at 1 - 2 ulp, its point 0 from the
    # contact (the residual stub); main's clamp station would be 1
    root = Box(1+Fraction(1, 2**60), 1+Fraction(1, 2**60))
    _match((math.nextafter(math.nextafter(1., 0.), 0.),), (root,), Fraction(1, 10**9), Fraction(0),
           lambda station, box: (Fraction(0), Fraction(1)), lambda: None)


def test_a_station_may_stand_for_a_contact_wholly_beyond_the_end_with_the_contexts_off():
    _beyond_end_station()
    with experimental_trim_membership(), pytest.raises(R4MemberSupportRefusal, match="do not correspond"):
        _beyond_end_station()
