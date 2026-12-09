"""R4 E2: main's member/cylinder and member/quadric support answers are kept and proved.

Notation of the Codex repros (R4-E2-HANDOVER-20261209): C is the cylinder of
radius 1 about +z through the origin; L(a, b; y, z) the line (a,y,z)->(b,y,z);
B(xs; y, z) the Bezier path with control x values xs; A(c, u, v, s, w) the arc
with centre (c,0,0), vectors (u,0,0), (0,v,0), start s and sweep w.
"""
import math
import random

import pytest

from anygeometry.arrangement_geometry import BezierPath, LinePath, ellipse_on_branch_supports
from anygeometry.bezier_intersections import bezier_branch_junctions
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc
from anygeometry.member_arrangements import _legacy_cylinder_roots, _support_roots
from anygeometry.r4_legacy_member_support import R4MemberSupportRefusal
from anygeometry.surfaces import Cone, Cylinder

C = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 2.0)
TILTED = Cylinder((.25, -.5, .75), (1, 2, 3), (1, 0, 0), 1.25, 2.0)
CONE = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), .5, 1.5, 1.0)
TILTED_CONE = Cone((.25, -.5, .75), (1, 2, 3), (1, 0, 0), 1.25, .25, 2.0)
E = 2.**-30


def L(a, b, y=0., z=0.):
    return LinePath((a, y, z), (b, y, z))


def B(xs, y=0., z=0.):
    return BezierPath(tuple((x, y, z) for x in xs))


def A(c, u, v, s, w):
    return EllipticArc((c, 0, 0), (u, 0, 0), (0, v, 0), s, w)


def roots(curve, support=C, tolerance=0.):
    result = _support_roots(curve, support, tolerance, lambda: None)
    return result if result is None else tuple(result)


@pytest.mark.parametrize("curve, tolerance, expected", [
    # end windows: main clamps a root within 32 eps of an end onto the end
    (L(1+2**-50, 2), 0., (0.,)),
    (L(0, 1-2**-50), 0., (1.,)),
    (B([0, .5, math.nextafter(1, 0)]), 0., (1.,)),
    (A(0, 2, 1, 0, math.pi/2), 0., (1.,)),
    (A(0, 2, 1, math.pi/2, -math.pi/2), 0., (0.,)),
    (A(0, 1, 2, 0, math.tau), 0., (0., .5, 1.)),
    (A(0, 1, 2, 0, -math.tau), 0., (0., .5, 1.)),
    (L(0, 1, 2**-30), 0., (1.,)),
    (L(.99, 1.01), .02, (0.5000000000000003,)),
    (B([1.09375, 1.1875, 1]), .125, (0.9999999999999998,)),
    (B([0, .25, .5, .75, 2], 0, .5), 1e-10, (0.7244919590005154,)),
    # whole-curve answers that are proved
    (EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, 0), 0., 1.), 1e-9, None),
    (LinePath((1, 0, 0), (1, 0, 1)), 1e-9, None),
])
def test_main_answers_are_kept_bit_identical(curve, tolerance, expected):
    assert roots(curve, tolerance=tolerance) == expected


@pytest.mark.parametrize("curve, tolerance", [
    # main publishes a station 2.2e-16 whose world point is x = 2.8e14, not the contact x = 1
    (L(math.nextafter(1, 0), 2.**100, 0, .5), 1e-12),
    # main's None: radial error exceeds tol by 2**-61 (squared band absorbed it)
    (LinePath((1+E, E, 0), (1+E, E, 1)), E),
    # main's None: radial error .14 > tol .125 on the inner side
    (LinePath((.86, 0, 0), (.86, 0, 1)), .125),
    # rounded tangency: main publishes one station, the exact line crosses twice
    (L(-2, 2, math.nextafter(1, 0)), 0.),
    (L(-2.**40, 2.**40, math.nextafter(1, 0)), 0.),
])
def test_unproved_cylinder_answers_are_typed_refusals(curve, tolerance):
    with pytest.raises(R4MemberSupportRefusal):
        roots(curve, tolerance=tolerance)


def test_cone_nine_samples_are_not_a_whole_curve_certificate():
    # main sampled nine stations (peak .12433); t = .5625 reaches .12570 > tol .125
    with pytest.raises(R4MemberSupportRefusal):
        roots(B([1.020159, 1.301409, 1.082659], 0, .5), CONE, .125)


@pytest.mark.parametrize("curve, expected", [
    (LinePath((.5, 0, 0), (1.5, 0, 1)), None),
    (EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, 0), 0., 2.), None),
    (L(-2, 2, 0, .5), (.25, .75)),
    (B([-2, 0, 3], .1, .5), (0.23718853986278524, 0.6448038560745141)),
])
def test_cone_answers_are_kept(curve, expected):
    assert roots(curve, CONE, 1e-9) == expected


def _junction_branch():
    second = Cylinder((0, 0, -.5), (1, 0, 0), (0, 0, 1), 1.0, 2.0)
    return CylinderIntersectionCurve(C, second, -.2, .4, 1)


def test_branch_callers_keep_main_answers():
    branch = _junction_branch()
    assert bezier_branch_junctions(B([.99, 1, 1.01], 0, .5), branch, tolerance=.02) == ((0.49999999999999967, .5),)
    assert bezier_branch_junctions(B([0, .25, .5, .75, 2], 0, .5), branch,
                                   tolerance=1e-10) == ((0.7244919590005154, .5),)
    assert bezier_branch_junctions(B([0, .5, 1-2**-50], 0, .5), branch, tolerance=1e-12) == ((1., .5),)
    assert ellipse_on_branch_supports(EllipticArc((-.125, 0, 0), (1.25, 0, 0), (0, 1, 0), -.1, .2),
                                      branch, .125) is False


def test_none_only_callers_skip_the_root_proof():
    # main's float tuple goes back unchecked: those callers reject any tuple as before
    curve = L(-2, 2, math.nextafter(1, 0))
    assert (_support_roots(curve, C, 0., lambda: None, certify_roots=False)
            == _legacy_cylinder_roots(curve, C, 0., lambda: None))
    with pytest.raises(R4MemberSupportRefusal):
        _support_roots(LinePath((1+E, E, 0), (1+E, E, 1)), C, E, lambda: None, certify_roots=False)


def _random_cases():
    for seed in range(32):
        r = random.Random(seed)

        def p():
            return tuple(r.uniform(-2.5, 2.5) for _ in range(3))
        curves = [LinePath(p(), p()), BezierPath(tuple(p() for _ in range(4)))]
        c, u, v = p(), p(), p()
        s = r.uniform(-math.pi, math.pi)
        w = r.choice((1, -1))*r.uniform(.05, math.tau)
        curves.append(EllipticArc(c, u, v, s, w))
        for curve in curves:
            for support in (C, TILTED, CONE, TILTED_CONE):
                for tolerance in (0., 1e-12, 1e-6, .03):
                    yield curve, support, tolerance


def test_random_differential_answers_are_main_or_refused_at_zero_tolerance():
    """1536 seeded cases (the handover's 768 plus two cones): identical to main or refused.

    Every refusal is at tolerance 0, where main's float root misses the exact one
    by more than 64 ulp of the contact (measured: at most 107 ulp).
    """
    from anygeometry.quadric_events import _legacy_curve_quadric_roots
    from anygeometry.quadric_algebra import QuadricSupport

    refused = 0
    for curve, support, tolerance in _random_cases():
        if type(support) is Cone:
            main = _legacy_curve_quadric_roots(curve, QuadricSupport.from_surface(support), tolerance, None)[0]
        else:
            main = _legacy_cylinder_roots(curve, support, tolerance, lambda: None)
        try:
            result = _support_roots(curve, support, tolerance, lambda: None)
        except R4MemberSupportRefusal:
            assert tolerance == 0
            refused += 1
            continue
        assert result == main
    assert refused == 18
