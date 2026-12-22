"""R4 E2: main's member/cylinder and member/quadric support answers are kept and proved.

Notation of the Codex repros (R4-E2-HANDOVER-20261209): C is the cylinder of
radius 1 about +z through the origin; L(a, b; y, z) the line (a,y,z)->(b,y,z);
B(xs; y, z) the Bezier path with control x values xs; A(c, u, v, s, w) the arc
with centre (c,0,0), vectors (u,0,0), (0,v,0), start s and sweep w.
"""
import math
import random
from dataclasses import replace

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


class _Refused:
    """Expected outcome: the typed refusal (owner decision 123)."""

    def __repr__(self):
        return "REFUSED"


REFUSED = _Refused()


@pytest.mark.parametrize("curve, tolerance, expected", [
    # end windows: main clamps a root within 32 eps of an end onto the end.
    # Owner decision 123 (rule S1-b, decisions 120-122): at tolerance exactly 0 main's stations, 1e-16..1e-15
    # off the exact contact's binary64 rounding cell, are typed refusals; main's answers were, in order:
    # (0.,), (1.,), (1.,), (1.,), (0.,), (0., .5, 1.), (0., .5, 1.), (1.,)
    (L(1+2**-50, 2), 0., REFUSED),
    (L(0, 1-2**-50), 0., REFUSED),
    (B([0, .5, math.nextafter(1, 0)]), 0., REFUSED),
    (A(0, 2, 1, 0, math.pi/2), 0., REFUSED),
    (A(0, 2, 1, math.pi/2, -math.pi/2), 0., REFUSED),
    (A(0, 1, 2, 0, math.tau), 0., REFUSED),
    (A(0, 1, 2, 0, -math.tau), 0., REFUSED),
    (L(0, 1, 2**-30), 0., REFUSED),
    (L(.99, 1.01), .02, (0.5000000000000003,)),
    (B([1.09375, 1.1875, 1]), .125, (0.9999999999999998,)),
    (B([0, .25, .5, .75, 2], 0, .5), 1e-10, (0.7244919590005154,)),
    # whole-curve answers that are proved
    (EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, 0), 0., 1.), 1e-9, None),
    (LinePath((1, 0, 0), (1, 0, 1)), 1e-9, None),
])
def test_main_answers_are_kept_bit_identical(curve, tolerance, expected):
    if expected is REFUSED:     # owner decision 123: tolerance 0 only
        with pytest.raises(R4MemberSupportRefusal, match="do not correspond"):
            roots(curve, tolerance=tolerance)
        return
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

    Every refusal is at tolerance exactly 0, and every case at tolerance > 0 equals
    main's answer.  Owner decision 123 / coordinator decision 124 (rule S1-b): at
    tolerance 0 main's station points lie off the exact contact's binary64 rounding
    cell, so they refuse (measured: 239 of the 240 tolerance-0 cases with stations;
    before S1-b the pin was 1 refusal).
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
    # decisions 123/124: the structural fact (refusals only at tolerance 0, checked above), not a count
    assert refused > 0


# -- Codex round 1 (GPT 6.2 Sol) repros ------------------------------------------------------------

TINY = 2.**-600
D = 2.**-48


def general(matrix=(0.,)*9, linear=(0., 0., 0.), constant=0.):
    from anygeometry.quadric_algebra import QuadricSupport
    return QuadricSupport("general", matrix=matrix, linear=linear, constant=constant)


def quadric_roots(curve, quadric, tolerance):
    from anygeometry.quadric_events import curve_quadric_roots
    result = curve_quadric_roots(curve, quadric, tolerance=tolerance)
    return result if result is None else tuple(result)


def _diagonal(a):
    return (a, 0., 0., 0., 0., 0., 0., 0., 0.)


@pytest.mark.parametrize("curve, quadric, tolerance", [
    # a root at (or within 2**-140 inside) the end is unresolved, not optional
    (L(0, 1), general(_diagonal(TINY), (-2.5*TINY, 0., 0.), 4*TINY), 0.),
    (LinePath((0, 0, 0), (1, 2.**-140, 0)), general(_diagonal(TINY), (-2.5*TINY, -.5*TINY, 0.), 4*TINY), 0.),
    (A(0, 1, 1, math.pi/2, 6.123233995736767e-17), general(linear=(TINY/2, TINY/2, 0.), constant=-TINY), 0.),
    # a nonsymmetric matrix: main's expansion assumes symmetry
    (LinePath((0, 1, 0), (2, 2, 0)), general((0., 1., 0., -1., 0., 0., 0., 0., 0.), (.5, 0., 0.), -1.), 0.),
    (L(1, 2), general((0., 1., 0., -1., 0., 0., 0., 0., 0.), constant=1.), 1.),
    # equal stations for distinct roots; exterior roots matched by an interior station
    (L(2.**52, math.nextafter(1., 0.), 0, .5), CONE, 4.),
    (L(0, 1), general(_diagonal(TINY), (-TINY/2, 0., 0.), -.3125*TINY), .8),
    # proof failures are the typed refusal, not a plain GeometryError
    (LinePath((-1, 0, -1e308), (2, 0, 1e308)), general(linear=(.5, 0., 0.)), 0.),
])
def test_codex_r1_quadric_answers_are_refused(curve, quadric, tolerance):
    with pytest.raises(R4MemberSupportRefusal):
        quadric_roots(curve, quadric, tolerance)


@pytest.mark.parametrize("curve, support, tolerance", [
    # Bezier speed bounded on [0,1] does not hold at a clamped exterior root
    (BezierPath(((0, 0, 0), (.5, 0, 0), (1, 0, 1))), Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1+D, 2.0),
     D-3.5*D*D),
    # the rounding allowance needs a lower bound of the contact magnitude
    (LinePath((-D, 2.**-80, 3.5), (1-D, 2.**-80, 1.5)), C, math.nextafter(4*D*D, 0.)),
    (A(0, 1, 2, 2.**80, 1), C, 0.),
    (L(0, 2), C, math.inf),
])
def test_codex_r1_cylinder_answers_are_refused(curve, support, tolerance):
    with pytest.raises(R4MemberSupportRefusal):
        roots(curve, support, tolerance)


def test_codex_r1_answers_that_are_kept():
    # an exterior root at -1/16 must not take main's station 0 from the interior root +1/16
    assert quadric_roots(L(0, 1), general(_diagonal(TINY), constant=-TINY/256), .07) == (0.,)
    # the None-only skip also holds on the cone arm
    assert _support_roots(L(-2.**100, 2.**100, 0, .5), CONE, .01, lambda: None, certify_roots=False) == (.5,)
    # a line passing 1.2e-16 from the cone apex: two exact roots 1.4e-17 apart, one station
    from anygeometry.quadric_algebra import QuadricSupport
    apex = QuadricSupport("cone", (0., 2., 0.), (1., 0., 0.), 0., 1/3)
    line = LinePath((1.2246467991473532e-16, 2., -3.), (1.2246467991473532e-16, 2., 3.))
    assert quadric_roots(line, apex, 1e-9) == (.5,)


# -- Codex round 2 repros ---------------------------------------------------------------------------

def test_codex_r2_a_cluster_may_not_hide_an_excursion():
    # two crossings 0.89 apart both fit the station's bound, but the arc leaves the band by ~0.5 between them
    r = 1.-2**-35
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), r, 2.)
    s = (math.acos((1.-1024.5)/1024.)+math.acos((r-1024.5)/1024.))/2
    with pytest.raises(R4MemberSupportRefusal):
        roots(A(1024.5, 1024., 2**-20, s, .07), support, 1e-6)


def test_codex_r2_a_root_box_ending_at_zero_only_matches_the_clamp_station():
    with pytest.raises(R4MemberSupportRefusal):
        roots(EllipticArc((2.**-140, 0, 0), (1, 0, 0), (.1, 1, 0), 0., .2), C, 1e-10)


def test_codex_r2_unproved_tuples_are_remembered_for_none_only_callers():
    from anygeometry import quadric_events
    q = general(linear=(.5, 0., 0.), constant=-.2)
    curve = B([-1., 0., 2.])
    quadric_events._MEMO.clear()
    first = quadric_events.curve_quadric_roots(curve, q, tolerance=0., certify_roots=False)
    second = quadric_events.curve_quadric_roots(curve, q, tolerance=0., certify_roots=False,
                                                cancellation_check=lambda: True)
    assert first == second and first is not None


def test_codex_r2_cancellation_keeps_its_cause():
    from anygeometry.errors import GeometryError
    from anygeometry.r4_legacy_member_support import _proved
    cause = ValueError("why")

    def stop():
        raise GeometryError("cancel") from cause
    with pytest.raises(GeometryError, match="cancel") as caught:
        _proved(lambda poll: poll(), stop)
    assert caught.value.__cause__ is cause and type(caught.value) is GeometryError


# -- Codex round 3 repros ---------------------------------------------------------------------------

def test_codex_r3_a_root_box_straddling_zero_only_matches_the_clamp_station():
    with pytest.raises(R4MemberSupportRefusal):
        roots(EllipticArc((2.**-140, 0, 0), (1, 0, 0), (.1, 1, 0), -2.**-150, .2), C, 1e-10)


def test_codex_r3_a_failed_span_enclosure_does_not_abort_the_matching():
    a = .7071067811865474
    curve = EllipticArc((0, 0, 0), (a, 1.225, 0), (a, -1.225, 0), .5, .5)
    assert roots(curve, C, 1e-7) == _legacy_cylinder_roots(curve, C, 1e-7, lambda: None)


# -- R4 decision 40: the cone is the authored radii/height, not the rounded slope -------------------

THIRD_CONE = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0., 1., 3.)         # exact slope 1/3, stored fl(1/3)
ROUNDED_CONE = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0., 1/3, 1.)      # exact slope fl(1/3): same QuadricSupport
RULING = LinePath((1/3, 0, 1), (2/3, 0, 2))                             # on the rounded cone, 2^-54/3 off the authored


@pytest.mark.parametrize("tolerance", [0., 1e-17])
def test_decision_40_whole_curve_answer_is_proved_on_the_authored_cone(tolerance):
    with pytest.raises(R4MemberSupportRefusal):
        roots(RULING, THIRD_CONE, tolerance)


def test_decision_40_the_authored_cone_keeps_main_within_tolerance():
    assert roots(RULING, THIRD_CONE, 1e-15) is None
    assert roots(RULING, ROUNDED_CONE, 0.) is None


def test_decision_40_the_memo_separates_cones_that_share_a_rounded_slope():
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_events import curve_quadric_roots
    assert QuadricSupport.from_surface(THIRD_CONE) == QuadricSupport.from_surface(ROUNDED_CONE)
    assert curve_quadric_roots(RULING, ROUNDED_CONE, tolerance=0.) is None
    with pytest.raises(R4MemberSupportRefusal):
        curve_quadric_roots(RULING, THIRD_CONE, tolerance=0.)


def test_decision_40_a_negative_height_cone_is_proved_not_refused():
    # Codex r1 (decision 40): a signed height is a valid Cone; the ruling lies exactly on it
    cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., -1.)
    assert roots(LinePath((1, 0, 0), (0, 0, -1)), cone, 0.) is None


# -- slice 2: branch curves (QuadricIntersectionCurve, BezierQuadricCurve) roots_on --------------

def _bezier_branches(second, controls=((0., 0., 0.), (1., 2., 0.), (2., -1., 0.), (3., 1., 0.)),
                     vector=(.25, 0., 1.5)):
    from anygeometry.branch_supports import bezier_quadric_support
    from anygeometry.extrusions import BezierDirectrix
    from anygeometry.surfaces import ExtrudedSurface
    return list(bezier_quadric_support(ExtrudedSurface(BezierDirectrix(controls), vector), second).curves)


def test_slice2_whole_branch_answers_need_identity_or_a_proved_band():
    from anygeometry.r4_legacy_member_support import certify_branch_support
    second = Cylinder((-2., .4, .6), (1., 0., 0.), (0., 1., 0.), .7, 8.)
    near = Cylinder((-2., .4, .6), (1., 0., 0.), (0., 1., 0.), .7+3e-11, 8.)
    off = Cylinder((-2., .4, .6), (1., 0., 0.), (0., 1., 0.), .7+5e-10, 8.)
    cone = Cone((-2., .4, .6), (1., 0., 0.), (0., 1., 0.), .7, .7+1e-12, 8.)
    wide = Cone((-2., .4, .6), (1., 0., 0.), (0., 1., 0.), .7, .7+1e-8, 8.)
    for curve in _bezier_branches(second):
        assert curve.roots_on(second) is None                  # declared identity
        assert curve.roots_on(near) is None                    # proved within the 1e-10 band
        with pytest.raises(R4MemberSupportRefusal, match="band"):
            certify_branch_support(curve, off, 1e-10, None, lambda: None)
        # decision 64: against an authored cone, None is main's first-order band |Q|/|grad Q| <= tol,
        # proved at every branch point (the cone is at most 1e-12 off the cylinder here, 1e-8 for wide)
        assert certify_branch_support(curve, cone, 1e-10, None, lambda: None) is None
        with pytest.raises(R4MemberSupportRefusal, match="first-order tolerance band of the authored cone"):
            certify_branch_support(curve, wide, 1e-10, None, lambda: None)


def test_slice2_decision_49_main_duplicate_station_of_one_root_is_kept():
    # main publishes two stations 3.3e-10 apart for one simple root at tol 1e-10 (2.6 tol, L1)
    from anygeometry.surfaces import Plane
    import numpy as np
    pipe = Cylinder((-2., .5, .7), (math.cos(.17), 0., math.sin(.17)), (0., 1., 0.), .4, 8.)
    controls = ((0., 0., 0.), (1., 2., 0.), (2., -1., 0.), (3., 2., 0.), (4., 0., 0.))
    curve = [c for c in _bezier_branches(pipe, controls)
             if (c.start, c.sweep) == (0.01313455638033778, 0.0408458570316661)][0]
    rng = np.random.default_rng(5)
    for c in _bezier_branches(pipe, controls):
        point = c.evaluate(rng.uniform(.2, .8))
        normal = rng.normal(size=3)
        normal /= np.linalg.norm(normal)
        u = np.cross(normal, rng.normal(size=3))
        u /= np.linalg.norm(u)
        if c is curve:
            break
    assert curve.roots_on(Plane(point, u, np.cross(normal, u))) == (0.22716511634146708, 0.22716511666869388)


def test_cylinder_roots_common_branch_is_exact_identity_not_tolerance():
    from anygeometry.cylinder_curve_events import cylinder_roots
    branch = _junction_branch()
    second = Cylinder((0, 0, -.5), (1, 0, 0), (0, 0, 1), 1.0, 2.0)
    assert cylinder_roots(branch, second) is None
    assert cylinder_roots(branch, Cylinder((3., 0, -.5), (-1, 0, 0), (0, 0, 1), 1.0, 2.0)) is None  # same infinite cylinder
    with pytest.raises(R4MemberSupportRefusal, match="declared identity"):
        cylinder_roots(branch, Cylinder((0, 0, -.5), (1, 0, 0), (0, 0, 1), 1.0+5e-11, 2.0))  # main: None by tolerance


def _parallel_ruling_case(apex, radius, start, offset):
    # The cone x^2 + y^2 = z^2 meets a cone about the x axis of slope 1, whose rulings are parallel to the
    # first cone's ruling at u = 0 and u = pi: there the leading coefficients A2 and A3 vanish together and
    # the resultant has a root for the common root at infinity.  ``other`` is a third such cone ``offset``
    # (2^-34) from the branch's first point.
    from anygeometry.quadric_supports import charts_support
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 4., 4.)
    second = Cone(apex, (1., 0., 0.), (0., 1., 0.), radius, radius+4., 4.)
    curve = [c for c in charts_support(cone, second).curves if c.start_angle == start][0]
    x, y, z = curve.evaluate(0.)
    other = Cone((x, y+.5, z), (1., 0., 0.), (0., 0., 1.), .5+offset, .5+offset+4., 4.)
    return curve, other


@pytest.mark.parametrize("offset", [2.**-34, -2.**-34])
def test_slice2_an_exactly_isolated_contact_root_is_decided_exactly(offset):
    # The root at u = 0 (x = tan(u/2) = 0) is isolated exactly; the exact decision evaluated the factor there
    # through an interval root isolation that rejects equal endpoints (a GeometryError, so a refusal).
    curve, other = _parallel_ruling_case((.5, 0., 2.), .5, 0., offset)
    published = curve._legacy_roots_on(other, tolerance=1e-10)
    assert curve.roots_on(other, tolerance=1e-10) == published


def test_slice2_a_common_root_at_infinity_is_no_contact():
    # At u = pi (the chart starts at fl(pi)) A2 = A3 = 0 and B2 C3 - B3 C2 != 0: the resultant root is the
    # common root at infinity, not a contact of the bounded branch, so it needs no station; main's station
    # 0 publishes the exact contact 1.7e-11 of a chart before the start.
    curve, other = _parallel_ruling_case((-2., 0., 1.), .25, math.pi, -2.**-34)
    assert curve._legacy_roots_on(other, tolerance=1e-10) == (0.0,)
    assert curve.roots_on(other, tolerance=1e-10) == (0.0,)


def test_slice2_a_zero_d_array_scalar_field_is_read_as_main_reads_it():
    # Codex r10 container-valued fields: a branch whose sweep is np.array(1.) is main's sweep 1.0; the
    # certifier read it with Fraction() and refused with a TypeError (16 calls in the union probe)
    import numpy as np
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.branch_algebra import BezierRuledSupport
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.surfaces import Plane
    curve = BezierQuadricCurve(BezierRuledSupport(((0., 0., 0.), (.5, 0., 0.), (1., 1., 0.)), (0., 0., 1.)),
                               QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.)), 0., 1.)
    object.__setattr__(curve, "sweep", np.array(1.))
    assert curve.roots_on(Plane((.5, 0., 0.), (0., 1., 0.), (0., 0., 1.)), tolerance=1e-9) == (.5,)


def _fold_end_case(controls, direction, second, start, sweep, branch, parameterization, plane):
    from anygeometry.branch_algebra import BezierRuledSupport
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.quadric_algebra import QuadricSupport
    curve = BezierQuadricCurve(BezierRuledSupport(controls, direction), QuadricSupport(*second), start, sweep,
                               branch, parameterization)
    return curve, QuadricSupport("plane", *plane)


@pytest.mark.parametrize("case,station", [
    # branch_models "a second pipe splits an earlier joint": a cap plane through the chart-end fold; the
    # exact common root is on the sibling branch just past the fold, main's station -0.0 is the fold
    (((((0., 0., 0.), (1., 2., 0.), (2., -1., 0.), (3., 1., 0.)), (.25, 0., 1.5),
       ("cylinder", (-2., .4, .5), (1., 0., 0.), .5), .9825838304708499, -0.028843074579665284, 1,
       "left_square", ((0., 0., 0.4999999999999999), (0., 0., 1.)))), -0.0),
    # branch_models "a cone whose apex is off the wall": the resultant root lies just past the fold, where
    # the branch's ruling has only complex points (B^2 - 4AC < 0, Q3 proportional to Q2 on that ruling)
    (((((0., 0., 0.), (1., 2., 0.), (2., 2., 0.), (3., 0., 0.)), (0., 0., 2.),
       ("cone", (1.5, 1.2, 1.), (0., 1., 0.), 0., 0.3333333333333333), .5233139976541188, 0.009309794470807375,
       -1, "right_square", ((.99, -.33, 0.), (0.9486832980505138, -0.31622776601683794, 0.)))), 1.0),
])
def test_slice2_decision_62_a_fold_end_station_may_stand_for_a_contact_just_past_the_fold(case, station):
    from anygeometry.r4_legacy_member_support import certify_branch_support
    curve, plane = _fold_end_case(*case)
    assert curve._legacy_roots_on(plane, tolerance=1e-9) == (station,)
    assert curve.roots_on(plane, tolerance=1e-9) == (station,)
    # the contact is no contact of this branch: it needs no station, and an interior station never
    # stands for it
    assert certify_branch_support(curve, plane, 1e-9, (), lambda: None) == ()
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        certify_branch_support(curve, plane, 1e-9, (.5,), lambda: None)


def _exact_instead(curve, other, tol, stations, expected):
    """Main's ``stations`` do not correspond to the contacts (the matcher's refusal is unchanged); decision 207
    publishes the exact contacts instead, each one on the curve's support and on ``other`` within ``tol``."""
    from unittest.mock import patch
    from anygeometry import r4_legacy_member_support as support
    with patch.object(support, "_exact_branch_stations", return_value=None), \
            pytest.raises(R4MemberSupportRefusal, match="correspond"):
        support.certify_branch_support(curve, other, tol, stations, lambda: None)
    answer = support.certify_branch_support(curve, other, tol, stations, lambda: None)
    assert answer == pytest.approx(expected, abs=1e-15) and len(answer) == len(expected)
    for station in answer:
        point = curve.evaluate(station)
        for quadric in (curve.second, other):
            assert abs(float(quadric.value(point))) <= tol*float(quadric.gradient_norm(point))


def test_slice2_a_nonsymmetric_general_quadric_is_read_by_its_symmetric_part():
    # Codex r1 (c05ee7d): Q = x - 1/2 stored with antisymmetric x/z matrix entries, which cancel in Q but
    # not in the ruling expansion 2 P.M D; the proof saw only a sibling ghost and certified main's (),
    # missing the contact at u = pi/3 on the chart [0.6, 1.5] of the unit circle at z = 1
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_legacy_member_support import certify_branch_support
    from anygeometry.surfaces import Plane
    curve = QuadricIntersectionCurve(Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.),
                                     Plane((0., 0., 1.), (1., 0., 0.), (0., 1., 0.)), .6, .9, 1)
    other = QuadricSupport("general", matrix=(0., 0., -1., 0., 0., 0., 1., 0., 0.), linear=(.5, 0., 0.),
                           constant=-.5)
    station = ((math.pi/3-.6)/.9,)
    _exact_instead(curve, other, 1e-9, (), station)
    assert certify_branch_support(curve, other, 1e-9, station, lambda: None) == station


def test_slice2_branch_scalars_are_read_exactly():
    # Codex r1: a tolerance just below 1 was rounded to 1.0 by float(); 0-d arrays are unwrapped, not rounded
    from fractions import Fraction
    import numpy as np
    from anygeometry.r4_legacy_member_support import _scalar
    assert _scalar(Fraction(1)-Fraction(1, 2**56)) == Fraction(1)-Fraction(1, 2**56)
    assert _scalar(np.array(.1)) == Fraction(.1)


def test_slice2_codex_r2_nonsymmetric_parent_support_and_a_ghost_inside_a_run():
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_legacy_member_support import certify_branch_support
    cyl = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    # z^2 + 1 = 0 stored with antisymmetric x/z entries: main's plan admits a chart, but the exact branch has
    # no real point, so the parent-identity None is no certificate
    bad = QuadricSupport("general", matrix=(0., 0., 2.**40, 0., 0., 0., -2.**40, 0., 1.), linear=(0., 0., 0.),
                         constant=1.)
    with pytest.raises(R4MemberSupportRefusal, match="nonsymmetric"):
        QuadricIntersectionCurve(cyl, bad, .2, .5, 1).roots_on(bad)
    # branch z = 1 of the unit cylinder: the contacts x = +-d of x^2 - d^2 (z+1)/2 have the sibling's ghost
    # contact x = 0 between them; main's one station stands for the run (span within 3.2e-15)
    two = QuadricSupport("general", matrix=(0., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(0., 0., 0.), constant=-1.)
    curve = QuadricIntersectionCurve(cyl, two, 1., 1., 1)
    d = 2.**-49
    other = QuadricSupport("general", matrix=(1., 0., 0., 0., 0., 0., 0., 0., 0.), linear=(0., 0., -d*d/4),
                           constant=-d*d/2)
    published = curve._legacy_roots_on(other, tolerance=1e-10)
    assert published == (0.5707963267948952,)
    assert certify_branch_support(curve, other, 1e-10, published, lambda: None) == published
    # with d = 0.1 the contacts are far apart: one station at the first contact cannot stand for the run
    # across the ghost, and both contacts need their station
    d = .1
    other = QuadricSupport("general", matrix=(1., 0., 0., 0., 0., 0., 0., 0., 0.), linear=(0., 0., -d*d/4),
                           constant=-d*d/2)
    first, second = math.acos(d)-1., math.acos(-d)-1.
    _exact_instead(curve, other, 1e-10, (first,), (first, second))
    assert certify_branch_support(curve, other, 1e-10, (first, second), lambda: None) == (first, second)


@pytest.mark.parametrize("case,station", [
    # branch_models "a cone whose apex is off the wall": 8-10 tol from the contact just past the fold
    (((((0., 0., 0.), (1., 2., 0.), (2., 2., 0.), (3., 0., 0.)), (0., 0., 2.),
       ("cone", (1.5, 1.2, 1.), (0., 1., 0.), 0., 0.3333333333333333), .5326237921249262, -0.009309794470807375,
       1, "left_square", ((0.9900000000000004, -0.3300000000000001, -0.), (-0.9486832980505138, 0.3162277660168379, 0.)))),
     -0.0),
])
def test_slice2_decision_67_a_fold_end_station_is_published_within_16_tol_and_no_further(case, station):
    from anygeometry.r4_legacy_member_support import certify_branch_support
    curve, plane = _fold_end_case(*case)
    assert curve._legacy_roots_on(plane, tolerance=1e-9) == (station,)
    assert curve.roots_on(plane, tolerance=1e-9) == (station,)
    _exact_instead(curve, plane, 5e-10, (station,), (0.,))         # 16-20 tol: the end itself is on both supports


def _shallow_circle(sine, start=-.5):
    # The circle u in [-1/2, 1/2] (station u + 1/2) of the unit cylinder at z = 1 crosses the plane through
    # (1, 0, 1) with normal (cos, sin, 0) at u = 0 and at u = 2 asin(sine); at u = 0 the tangent is the y axis,
    # so a station k*tol from the contact is k*tol away in L1, at implicit distance about k*tol*sine.
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    cyl = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    level = QuadricSupport("general", matrix=(0., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(0., 0., 0.), constant=-1.)
    curve = QuadricIntersectionCurve(cyl, level, start, 1., 1)
    cosine = math.sqrt(1.-sine*sine)
    return curve, QuadricSupport("plane", (1., 0., 1.), (cosine, sine, 0.))


@pytest.mark.parametrize("multiple,published", [(6, True), (10, True), (14, True), (-14, True),
                                                (17, False), (20, False), (-17, False)])
def test_slice2_decision_67_a_grazing_station_is_published_within_16_tol(multiple, published):
    from anygeometry.r4_legacy_member_support import certify_branch_support
    tol = 1e-8
    curve, plane = _shallow_circle(.05)                  # the station stays within .7 tol of the plane
    stations = (.5+multiple*tol, .5+2*math.asin(.05))
    if published:
        assert certify_branch_support(curve, plane, tol, stations, lambda: None) == stations
    else:
        _exact_instead(curve, plane, tol, stations, (.5, stations[1]))


def test_slice2_decision_67_a_station_outside_the_support_band_keeps_4_tol():
    # a square crossing: 10 tol along the curve is 10 tol off the plane, no grazing station
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.r4_legacy_member_support import certify_branch_support
    tol = 1e-8
    curve, _shallow = _shallow_circle(.05)
    plane = QuadricSupport("plane", (1., 0., 1.), (0., 1., 0.))
    assert certify_branch_support(curve, plane, tol, (.5+3*tol,), lambda: None) == (.5+3*tol,)
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        certify_branch_support(curve, plane, tol, (.5+10*tol,), lambda: None)


@pytest.mark.parametrize("gap", [10, 14, 30])
def test_slice2_decision_67_the_wider_reach_never_covers_a_second_contact(gap):
    # two contacts gap*tol apart: every station between them is within 16 tol of both, but one station
    # stands for one of them only; the missed contact is published exactly (decision 207, was a refusal)
    from anygeometry.r4_legacy_member_support import certify_branch_support
    tol = 1e-8
    curve, plane = _shallow_circle(gap*tol/2)
    first, second = .5, .5+gap*tol
    for station in (first, (first+second)/2, second):
        _exact_instead(curve, plane, tol, (station,), (first, second))
    assert certify_branch_support(curve, plane, tol, (first, second), lambda: None) == (first, second)


def test_slice2_decision_67_a_second_station_of_one_root_keeps_decision_49():
    from anygeometry.r4_legacy_member_support import certify_branch_support
    tol = 1e-8
    curve, plane = _shallow_circle(.05)
    other = .5+2*math.asin(.05)
    close = (.5-3*tol, .5+3*tol, other)
    assert certify_branch_support(curve, plane, tol, close, lambda: None) == close
    _exact_instead(curve, plane, tol, (.5-10*tol, .5+10*tol, other), (.5, other))
    # decision 192 (amends this pin): a 10 tol grazing station beside main's station at the contact is dropped
    for pair in ((.5, .5+10*tol), (.5-10*tol, .5)):
        assert certify_branch_support(curve, plane, tol, (*pair, other), lambda: None) == (.5, other)


@pytest.mark.parametrize("before,gap", [(.1, 12), (2, 14), (5, 15), (4.98, 10)])
def test_slice2_decision_67_a_station_of_a_nearer_contact_outside_the_chart_covers_no_other(before, gap):
    # Codex: the contact `before`*tol before the chart start needs no station, so the start station was
    # counted for the missed contact (gap - before)*tol inside the chart
    tol = 1e-8
    curve, plane = _shallow_circle(gap*tol/2, start=before*tol)
    _exact_instead(curve, plane, tol, (0.,), (0., (gap-before)*tol))


def test_slice2_decision_67_a_second_station_beside_one_contact_covers_no_other():
    tol = 1e-8
    curve, plane = _shallow_circle(7*tol)                       # contacts 14 tol apart
    for pair in ((.5, .5+5*tol), (.5+9*tol, .5+14*tol)):
        _exact_instead(curve, plane, tol, pair, (.5, .5+14*tol))


def test_slice2_decision_67_contacts_equally_far_either_side_of_a_chart_end():
    # branch_models "a cone": the end station is as far from the contact inside the chart as from the one
    # beyond the end, so it is the publication of the one inside
    from anygeometry.r4_legacy_member_support import certify_branch_support
    tol = 1e-8
    curve, plane = _shallow_circle(5*tol, start=5*tol)          # contacts at -5 tol and +5 tol
    assert certify_branch_support(curve, plane, tol, (0.,), lambda: None) == (0.,)


def _apart_case(curve, other):
    from fractions import Fraction
    from anygeometry import r4_legacy_member_support as R
    data = R._Branch(curve)
    other_form = R._reference_form(other, curve.transform, data.origin, None)
    second, third = data.abc_polynomials(data.second_form), data.abc_polynomials(other_form)
    data.linear2, data.linear3 = R._pzero(second[0]), R._pzero(third[0])
    polynomial, _factors = R._resultant_polynomial(*second, *third)
    sources = [(Fraction(r.lower), Fraction(r.upper))
               for r in R.isolate_real_roots(R._ptrim(polynomial), tolerance=Fraction(1, 2**112))]

    def apart(point, paired):
        reach = Fraction(1, 10**7)
        return [R._apart(data, R.exact_vector(point), source, other_form, reach, lambda: None, paired=paired)
                for source in sources]
    return apart


def test_slice2_decision_67_the_second_common_point_of_the_paired_ruling_competes():
    # Codex: the plane y = 0 meets z^2 = 1/4 twice on the ruling u = 0; the sibling's point (1, 0, -1/2)
    # shares the resultant root of the branch's own contact (1, 0, 1/2)
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    cyl = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    level = QuadricSupport("general", matrix=(0., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(0., 0., 0.), constant=-.25)
    apart = _apart_case(QuadricIntersectionCurve(cyl, level, -.5, 1., 1),
                        QuadricSupport("plane", (0., 0., 0.), (0., 1., 0.)))
    assert not all(apart((1., 0., -.5), True))      # near the sibling's point
    assert all(apart((1., 0., .5), True))           # near the paired contact itself


def test_slice2_decision_67_a_complex_pair_competes_by_its_real_part():
    # z^2 = y on the unit cylinder meets the plane y = -1/4 only in complex points, real part (x, -1/4, 0)
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    cyl = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    parent = QuadricSupport("general", matrix=(0., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(0., -.5, 0.), constant=0.)
    apart = _apart_case(QuadricIntersectionCurve(cyl, parent, .5, 1., 1),
                        QuadricSupport("plane", (0., -.25, 0.), (0., 1., 0.)))
    assert not all(apart((math.sqrt(.9375), -.25, 0.), False))
    assert all(apart((0., 1., 0.), False))


def test_slice2_decision_67_a_ruling_without_a_finite_point_is_no_competitor():
    # Codex: on the parent xz = 1 the rulings x = 0 have no point, yet the resultant of a vertical plane has
    # roots there
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_legacy_member_support import certify_branch_support
    tol = 1e-8
    cyl = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    parent = QuadricSupport("general", matrix=(0., 0., .5, 0., 0., 0., .5, 0., 0.), linear=(0., 0., 0.), constant=-1.)
    curve = QuadricIntersectionCurve(cyl, parent, -.5, 1., 1)
    _circle, plane = _shallow_circle(.05)
    stations = (.5+10*tol, .5+2*math.asin(.05))
    assert certify_branch_support(curve, plane, tol, stations, lambda: None) == stations


def test_slice2_decision_67_a_fold_ruling_has_one_point():
    # Codex: z^2 = y meets the plane y = 0 in the double point (1, 0, 0), 8 tol from the chart's start
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_legacy_member_support import certify_branch_support
    cyl = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    parent = QuadricSupport("general", matrix=(0., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(0., -.5, 0.), constant=0.)
    curve = QuadricIntersectionCurve(cyl, parent, 8e-13**2, 1., 1)
    plane = QuadricSupport("plane", (0., 0., 0.), (0., 1., 0.))
    assert certify_branch_support(curve, plane, 1e-13, (0.,), lambda: None) == (0.,)


# -- recorded limits of the E2 slice 1 contract ------------------------------------------------------

def test_quadric_cylinder_none_is_the_first_order_band_not_the_length_band():
    # publication approximation: |Q| <= tol*|grad Q| reaches rho = sqrt(1+tol^2)+tol > 1+tol
    tol = 2.**-9
    line = LinePath((1+tol+tol*tol/4, 0, 0), (1+tol+tol*tol/4, 0, 1))
    assert quadric_roots(line, C, tol) is None
    assert roots(line, C, tol) == ()                   # the cylinder route's length band is not met


def test_short_arc_clamped_contact_beyond_the_root_extension_is_refused():
    # fail-closed limit: the contact (angle 0) lies 1536 sweeps before the start; main clamps it to 0
    curve = EllipticArc((1, 0, 0), (0, 0, 1), (1, 0, 0), 3*2.**-52, 2.**-61)
    assert _legacy_cylinder_roots(curve, C, 2.**-51, lambda: None) == (0.,)
    for solve in (roots, quadric_roots):
        with pytest.raises(R4MemberSupportRefusal):
            solve(curve, C, 2.**-51)


def _plane_ruled_branch(base, directrix, ruling, t0, length, origin, axis, radius, start, sweep):
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.plane_ruled import PlaneRuledSupport
    from anygeometry.quadric_algebra import QuadricSupport
    second = QuadricSupport(kind='cylinder', origin=origin, axis=axis, radius=radius, slope=0.0, matrix=(),
                            linear=(), constant=0.0, u_vector=(), v_vector=())
    return BezierQuadricCurve(first=PlaneRuledSupport(base=base, directrix_vector=directrix, ruling=ruling, t0=t0,
                                                      length=length),
                              second=second, start=start, sweep=sweep, branch=-1, parameterization='linear')


def _plane(origin, normal):
    from anygeometry.quadric_algebra import QuadricSupport
    return QuadricSupport(kind='plane', origin=origin, axis=normal, radius=0.0, slope=0.0, matrix=(), linear=(),
                          constant=0.0, u_vector=(), v_vector=())


def test_decision_61_a_plane_ruled_branch_in_a_boundary_plane_is_certified_by_the_resultant_band():
    """The prepared web root (face:39/face:43) and the f550 fixture: main's ``None`` for a plane-ruled
    cylinder branch against a boundary-line plane that is not one of its supports.  The exact branch lies
    9.4e-15 and 1.7e-15 from the plane (tolerance 1e-9); the direct enclosure of ``Q3`` at the branch
    points loses the dependence of the ruling parameter on the chart parameter and refused at every depth.
    The resultant quotient ``Res / (A2 Q3(sibling))`` proves it; 5 tolerances off is a proved refusal."""
    from anygeometry.r4_legacy_member_support import certify_branch_support
    web = _plane_ruled_branch((51.63815572471545, 2.0521208599540124, 5.820681942187218),
                              (-13.81747378252824, 0.0, 13.817473782528232),
                              (-0.2819077862357773, -0.10260604299770049, -0.11677002839743267),
                              -0.5390178035491616, 1.8390081836525787,
                              (50.94974746830583, 0.0, -1.4644660940672614),
                              (-0.7071067811865477, 0.0, 0.7071067811865475), 6.0,
                              0.29310244964684273, 0.5437713702903879)
    f550 = _plane_ruled_branch((-28.24999999999999, 48.93043531382079, -17.5),
                               (0.003559144950707572, -0.006164619886127848, 0.9999746646535),
                               (0.4999873323267622, -0.8660034627307489, -0.007118289901415011),
                               -7.42079004099684, 36.12596908964011,
                               (-24.99999999999999, 43.30127018922194, -24.5), (0.0, 0.0, 1.0), 6.5,
                               0.20541428307662782, 0.6611357918870504)
    cases = ((web, (28.729418833451327, -0.0, 28.72941883345134), (0.7071067811865475, -0.0, 0.7071067811865478)),
             (f550, (-0.0, 48.93043531382079, -0.0), (0.0, -1.0, 0.0)))
    for curve, origin, normal in cases:
        plane = _plane(origin, normal)
        assert curve._legacy_roots_on(plane, tolerance=1e-9) is None
        assert curve.roots_on(plane, tolerance=1e-9) is None
        shifted = _plane(tuple(o+5e-9*n for o, n in zip(origin, normal)), normal)
        with pytest.raises(R4MemberSupportRefusal, match="proved outside the residual tolerance band"):
            certify_branch_support(curve, shifted, 1e-9, None, lambda: None)


def test_decision_61_codex_r1_a_proved_band_violation_needs_a_real_branch_point():
    """Codex r1 (medium): rulings ``(1+7h-t, 6t+s, 0)`` on ``t in [0, 16h]`` against the unit cylinder about
    ``(0, -1, z)``; branch -1 is real only on ``[7h, 16h]``, where it lies within ``c`` of the plane
    ``y = -1-c``.  On ``[0, h]`` both roots are complex: the quotient's lower bound there is no witness, so
    the answer is the unproved refusal (a fold end keeps the sibling factor near zero), not a proved violation."""
    from anygeometry.branch_algebra import BezierRuledSupport
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.r4_legacy_member_support import certify_branch_support
    h = 2.**-48
    c = 4*math.sqrt(h)
    first = BezierRuledSupport(controls=((1+7*h, 0., 0.), (.5+7*h, 3., 0.), (7*h, 6., 0.)), direction=(0., 1., 0.))
    second = QuadricSupport(kind='cylinder', origin=(0., -1., 0.), axis=(0., 0., 1.), radius=1.0, slope=0.0,
                            matrix=(), linear=(), constant=0.0, u_vector=(), v_vector=())
    curve = BezierQuadricCurve(first=first, second=second, start=0.0, sweep=16*h, branch=-1,
                               parameterization='both_sine')
    plane = _plane((0., -1-c, 0.), (0., 1., 0.))
    assert curve._legacy_roots_on(plane, tolerance=c+h) is None
    with pytest.raises(R4MemberSupportRefusal, match="not proved within the tolerance band"):
        certify_branch_support(curve, plane, c+h, None, lambda: None)


def test_oblique_plane_cancellation_for_both_cylinder_branches():
    """Both siblings lie in the plane, so dividing by the sibling residual cannot prove membership."""
    from anygeometry.r4_legacy_member_support import certify_branch_support
    curve = _plane_ruled_branch((56.464392319893776, .6794350112397475, -17.5),
                                (-.007083671712961483, -.0007445238982637945, .9999746333178796),
                                (-.9944966676474915, -.10452581172735692, -.007122690557092655),
                                -7.424585283355499, 36.13361611880462,
                                (50., 0., -24.5), (0., 0., 1.), 6.5,
                                .2054758444032841, .6605876794881089)
    origin = (.5463099816548534, -5.197792270443955, 0.)
    normal = (.10452846326765297, -.9945218953682734, 0.)
    assert curve.roots_on(_plane(origin, normal), tolerance=1e-9) is None
    shifted = _plane(tuple(x + 5e-9*n for x, n in zip(origin, normal)), normal)
    with pytest.raises(R4MemberSupportRefusal):
        certify_branch_support(curve, shifted, 1e-9, None, lambda: None)


def _oblique_branch(branch):
    """The sector60 face:1 ruled branch and its oblique face:4 plane (which holds both sibling roots)."""
    curve = _plane_ruled_branch((56.464392319893776, .6794350112397475, -17.5),
                                (-.007083671712961483, -.0007445238982637945, .9999746333178796),
                                (-.9944966676474915, -.10452581172735692, -.007122690557092655),
                                -7.424585283355499, 36.13361611880462,
                                (50., 0., -24.5), (0., 0., 1.), 6.5,
                                .2054758444032841, .6605876794881089)
    return (replace(curve, branch=branch),
            (.5463099816548534, -5.197792270443955, 0.), (.10452846326765297, -.9945218953682734, 0.))


@pytest.mark.parametrize("branch", (1, -1))
@pytest.mark.parametrize("offset", (.9e-9, -.9e-9, 1.1e-9, -1.1e-9))
def test_oblique_plane_band_keeps_its_limit(branch, offset):
    from anygeometry.r4_legacy_member_support import certify_branch_support
    curve, origin, normal = _oblique_branch(branch)
    plane = _plane(tuple(x + offset*n for x, n in zip(origin, normal)), normal)
    if abs(offset) < 1e-9:
        assert certify_branch_support(curve, plane, 1e-9, None, lambda: None) is None
    else:
        with pytest.raises(R4MemberSupportRefusal):
            certify_branch_support(curve, plane, 1e-9, None, lambda: None)


@pytest.mark.parametrize("branch", (1, -1))
def test_oblique_plane_leaving_the_band_at_one_end_refuses(branch):
    from anygeometry.r4_legacy_member_support import certify_branch_support
    curve, _origin, normal = _oblique_branch(branch)
    start, end = (tuple(map(float, curve.evaluate(u))) for u in (0., 1.))
    # turn the plane about the line through the start point so that only the far end leaves the band
    along = tuple(b-a for a, b in zip(start, end))
    lean = sum(a*a for a in along)
    tilted = tuple(n + 1.5e-9*a/lean for n, a in zip(normal, along))
    plane = _plane(start, tilted)
    distance = [abs(sum(n*(p-o) for n, p, o in zip(tilted, curve.evaluate(k/64), start))) for k in range(65)]
    assert distance[0] < 1e-12 and max(distance) > 1.2e-9
    with pytest.raises(R4MemberSupportRefusal):
        certify_branch_support(curve, plane, 1e-9, None, lambda: None)


def test_a_fold_chart_is_not_read_on_the_unanchored_plane_identity():
    """A fold chart stores sqrt(Delta(t) - Delta(anchor)); Q3 = b s + c(u) with s from sqrt(Delta(t)) is another
    curve. This stored curve is outside the band at 9/16 while the unanchored one is inside (Codex L54 r1)."""
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.plane_ruled import PlaneRuledSupport
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.r4_legacy_member_support import certify_branch_support
    h, stretch, tol = 2.**-40, 2.**37, 1.2455255166228694e-17
    second = QuadricSupport(kind='cylinder', origin=(0., 0., 0.), axis=(0., 0., 1.), radius=1., slope=0.,
                            matrix=(), linear=(), constant=0., u_vector=(), v_vector=())
    curve = BezierQuadricCurve(first=PlaneRuledSupport(base=(1+h, 1., 0.), directrix_vector=(-1., 4., stretch),
                                                       ruling=(0., 1., 0.), t0=0., length=1.),
                               second=second, start=0., sweep=4*h, branch=1, parameterization='left_square')
    origin, normal = (1+h, -math.sqrt(h), 0.), (stretch+5/(8*math.sqrt(h)), 1., 1.)
    point = tuple(map(float, curve.evaluate(9/16)))
    assert abs(sum(n*(p-o) for n, p, o in zip(normal, point, origin)))/math.hypot(*normal) > tol
    with pytest.raises(R4MemberSupportRefusal):
        certify_branch_support(curve, _plane(origin, normal), tol, None, lambda: None)


def test_a_linear_slice_with_a_clamped_stretch_is_not_read_on_the_plane_identity():
    """A slice of a fold chart is linear but keeps a stretch of negative discriminant, where the evaluator
    clamps the radical and the band proof skips the box; the identity must not prove the rest (Codex L54 r2)."""
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.plane_ruled import PlaneRuledSupport
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.r4_legacy_member_support import certify_branch_support
    h, stretch = 2.**-40, 2.**37
    tol = 1.2*h/(stretch+1)
    second = QuadricSupport(kind='cylinder', origin=(0., 0., 0.), axis=(0., 0., 1.), radius=1., slope=0.,
                            matrix=(), linear=(), constant=0., u_vector=(), v_vector=())
    whole = BezierQuadricCurve(first=PlaneRuledSupport(base=(1+h, 1., 0.), directrix_vector=(-1., 4., stretch),
                                                       ruling=(0., 1., 0.), t0=0., length=1.),
                               second=second, start=0., sweep=4*h, branch=1, parameterization='left_square')
    curve = whole.subcurve(.125, .875).transformed(((1, 0, 0, 0), (0, 1, 0, 1), (0, 0, 1, 0), (0, 0, 0, 1)))
    assert curve.parameterization == 'linear'
    origin, normal = (1+h, 0., -65*h/32), (stretch+1, 0., 1.)
    worst = max(abs(sum(n*(float(p)-o) for n, p, o in zip(normal, curve.evaluate(u), origin))) for u in (0., 1.))
    assert worst/math.hypot(*normal) > 1.5*tol
    with pytest.raises(R4MemberSupportRefusal):
        certify_branch_support(curve, _plane(origin, normal), tol, None, lambda: None)
