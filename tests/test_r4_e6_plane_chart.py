"""R4 E6 slice 1b: the plane-chart fallback's records are certified against the exact round section or refused
(owner decision 33)."""
import math

import pytest

from anygeometry.analytic_supports import plane_cylinder_support
from anygeometry.r4_legacy_plane_cylinder import LegacyPlaneCylinderRefusal
from anygeometry.surfaces import Cylinder, Plane

X, Z = (1., 0., 0.), (0., 0., 1.)
# x = 45 against a radius-5 cylinder at x = 44 whose axis is tilted 1e-8: the elliptic route is not admitted.
PLANE = Plane((45., -10., 0.), (0., 1., 0.), Z)
TILTED = (1e-8, 0., 1.)


@pytest.mark.parametrize("sweep", [math.tau, -math.tau])
def test_closed_turn_keeps_the_two_fallback_curves(sweep):
    # Codex E6 r2 F3 at |sweep| == fl(2 pi): a closed turn, so dropping the seam is no gap; two components.
    cylinder = Cylinder((44., 0., 0.), TILTED, X, 5., 4., math.acos((1-2e-8)/5), sweep)
    result = plane_cylinder_support(PLANE, cylinder, tolerance=1e-10)
    assert len(result.curves) == 2 and not result.points


def test_near_full_seam_gap_off_the_section_is_certified():
    # The fallback drops the seam of a sweep within 1e-12 of 2 pi; here the exact 5e-13 rad seam gap lies at angle 0,
    # off the section (x = 49 there), so the topology is unchanged and the records are kept (base refused).
    cylinder = Cylinder((44., 0., 0.), TILTED, X, 5., 4., 0., math.tau-5e-13)
    result = plane_cylinder_support(PLANE, cylinder, tolerance=1e-10)
    assert len(result.curves) == 2 and not result.points


def test_short_piece_is_not_published_as_a_point():
    # Codex E6 r2 #3: an exact positive-length arc shorter than the tolerance; the fallback publishes one point.
    cylinder = Cylinder((44., 0., 0.), TILTED, X, 5., 8e-7, 1., 1.)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="published_gap"):
        plane_cylinder_support(PLANE, cylinder, tolerance=1e-6)


def test_partial_window_keeps_the_fallback_records():
    cylinder = Cylinder((44., 0., 0.), TILTED, X, 5., 4., -2., 4.)
    result = plane_cylinder_support(PLANE, cylinder, tolerance=1e-10)
    assert len(result.curves) == 2 and not result.points


Y = (0., 1., 0.)


@pytest.mark.parametrize("start,sweep", [(-1., 2.), (1., -2.), (.1, -math.tau)])
def test_shared_fold_cannot_bridge_an_exact_cap_gap(start, sweep):
    # Codex E6 1b r1 F1: the exact height at angle 0 is negative, so the section has two components; the fallback
    # joins two charts at their shared fold end, which lies in the gap.
    plane = Plane((math.nextafter(1., 0.), 0., 0.), Y, Z)
    cylinder = Cylinder((0., 0., 0.), (2.**-26, 0., 1.), X, 1., 4., start, sweep)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="published_junction"):
        plane_cylinder_support(plane, cylinder, tolerance=1e-7)


def test_dropped_interior_piece_is_not_a_junction():
    # Codex E6 1b r1 F2: one exact cap-to-cap arc; the fallback drops a 2e-7 m piece between two distinct cuts.
    cylinder = Cylinder((44., 0., 0.), (1e-8, 1e-5, 1.), X, 5., 4., 4.511031059594559, -3.3)
    with pytest.raises(LegacyPlaneCylinderRefusal, match="published_gap"):
        plane_cylinder_support(PLANE, cylinder, tolerance=1e-6)


@pytest.mark.parametrize("sweep", [math.tau, -math.tau])
def test_fold_exactly_on_the_closed_seam_is_certified(sweep):
    # Codex E6 1b r1 F4: psi is exactly 0, so the fold of x = 1 is the start point of the closed turn.
    cylinder = Cylinder((0., 0., 0.), (1e-8, 0., 1.), X, 1., 4., 0., sweep)
    result = plane_cylinder_support(Plane((1., 0., 0.), Y, Z), cylinder, tolerance=1e-7)
    assert len(result.curves) == 2 and not result.points


def _certify_records(curves, points=()):
    from anygeometry.analytic_supports import SupportIntersection
    from anygeometry.r4_legacy_plane_cylinder import certify_plane_chart
    cylinder = Cylinder((44., 0., 0.), TILTED, X, 5., 4., -2., 4.)
    certify_plane_chart(PLANE, cylinder, SupportIntersection(curves=tuple(curves), points=tuple(points)), 1e-6,
                        lambda: None)


def _fallback_curves():
    from anygeometry.plane_ruled_support import plane_ruled_cylinder_support
    cylinder = Cylinder((44., 0., 0.), TILTED, X, 5., 4., -2., 4.)
    return list(plane_ruled_cylinder_support(PLANE, cylinder, tolerance=1e-6).curves)


def test_nested_chart_is_an_overlap():
    # Codex E6 1b r1 F2 (certificate only): a short same-branch chart inside a retained one covers it twice.
    curves = _fallback_curves()
    _certify_records(curves)
    host = next(curve for curve in curves if curve.parameterization == "linear")
    middle = host.start+.5*host.sweep
    nested = host._derived(middle, 1e-8, "linear")
    with pytest.raises(LegacyPlaneCylinderRefusal, match="published_overlap"):
        _certify_records(curves+[nested])


def test_split_at_one_binary64_chart_value_is_a_junction():
    # Codex E6 1b r1 F6: two halves sharing the exact same chart value are one exact point (equal identity keys).
    curves = _fallback_curves()
    host = next(curve for curve in curves if curve.parameterization == "linear")
    middle = host.start+.5*host.sweep
    halves = [host._derived(host.start, middle-host.start, "linear"),
              host._derived(middle, host.start+host.sweep-middle, "linear")]
    _certify_records([curve for curve in curves if curve is not host]+halves)


def test_isolated_point_inside_a_chart_is_refused():
    # Codex E6 1b r2 #2 (certificate only): the exact isolated point (1, 0, 0) is followed by a 6e-8 rad gap; a
    # chart starting before the gap passes over the isolated point.
    from anygeometry.analytic_supports import SupportIntersection
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.plane_ruled import PlaneRuledSupport
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.r4_legacy_plane_cylinder import certify_plane_chart
    d = 2.**-25
    plane = Plane((1., 0., 0.), (1., 0., -1.), (1., 1., -1-d))
    cylinder = Cylinder((0., 0., 0.), Z, X, 1., 2., 0., 1.)
    support = PlaneRuledSupport(plane.origin, (1., 0., -1.), (1., 1., -1-d), -2., 4.)
    start, end = .5+d/4, (1+math.cos(1)-math.sin(1))/4
    chart = BezierQuadricCurve._make(support, QuadricSupport.from_surface(cylinder), start, end-start, 1, "linear")
    with pytest.raises(LegacyPlaneCylinderRefusal, match="published_outside_patch"):
        certify_plane_chart(plane, cylinder, SupportIntersection(curves=(chart,), points=((1., 0., 0.),)), 1e-6,
                            lambda: None)


@pytest.mark.parametrize("sweep", [math.tau, -math.tau])
def test_shared_fold_order_does_not_depend_on_the_sweep_sign(sweep):
    # Codex E6 1b r2 #4: equal fold keys share one canonical enclosure, so F sorts before S for either sign.
    cylinder = Cylinder((0., 0., 0.), Z, X, 1., 4., .1, sweep)
    result = plane_cylinder_support(Plane((1., 0., 0.), Y, (-1e-8, 0., 1.)), cylinder, tolerance=1e-7)
    assert len(result.curves) == 2 and not result.points


def test_fold_exactly_at_a_partial_window_end_is_certified():
    # Codex E6 1b r2 #5: the exact fold at angle 0 is the window event's own point.
    cylinder = Cylinder((0., 0., 0.), Z, X, 1., 4., 0., 1.)
    result = plane_cylinder_support(Plane((1., 0., 0.), Y, (-1e-8, 0., 1.)), cylinder, tolerance=1e-7)
    assert len(result.curves) == 1 and not result.points


@pytest.mark.parametrize("sweep", [math.tau, -math.tau])
def test_lone_isolated_point_of_a_closed_turn_is_certified(sweep):
    # Codex E6 1b r3 #3: the only sweep mark of a closed turn closes on itself (no pair to compare).
    cylinder = Cylinder((0., 0., 0.), Z, X, 1., 4., 0., sweep)
    result = plane_cylinder_support(Plane((1., 0., 0.), Y, (1e-8, 0., 1.)), cylinder, tolerance=1e-7)
    assert not result.curves and len(result.points) == 1


def test_published_point_on_a_chart_across_a_short_gap_is_refused():
    # Codex E6 1b r3 #2 (certificate only), owner decision 42: the exact isolated point (1, 0, 0) and the exact run
    # after it are 6e-8 m apart, within the 1e-6 tolerance; the published point is a point of the published chart.
    from anygeometry.analytic_supports import SupportIntersection
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.plane_ruled import PlaneRuledSupport
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.r4_legacy_plane_cylinder import certify_plane_chart
    import numpy as np
    d = 2.**-25
    plane = Plane((1., 0., 0.), (1., 0., -1.), (1., 1., -1-d))
    cylinder = Cylinder((0., 0., 0.), Z, X, 1., 2., 0., 1.)
    support = PlaneRuledSupport(plane.origin, (1., 0., -1.), (1., 1., -1-d), -2., 4.)
    start, end = .5-d, (1+math.cos(1)-math.sin(1))/4
    chart = BezierQuadricCurve._make(support, QuadricSupport.from_surface(cylinder), start, end-start, 1, "linear")
    point = tuple(float(v) for v in chart.evaluate(np.asarray([-d/(end-start)]))[0])
    with pytest.raises(LegacyPlaneCylinderRefusal, match="features_not_separated"):
        certify_plane_chart(plane, cylinder, SupportIntersection(curves=(chart,), points=(point,)), 1e-6,
                            lambda: None)


def test_exact_chart_cuts_on_cap_events_are_certified():
    # Codex E6 1b r3 #4: the fallback's chart cuts 0.25 and 0.75 are exactly the cap events (one exact point).
    cylinder = Cylinder((0., 0., 0.), Z, X, math.nextafter(98., 0.), 2., -2., 4.)
    result = plane_cylinder_support(Plane((0., 0., 0.), Y, (2.**-61, 0., 1.)), cylinder, tolerance=1e-7)
    assert len(result.curves) == 2 and not result.points


@pytest.mark.parametrize("point", [(3, 4), (3, -4), (-3, 4), (-3, -4), (4, 3), (-4, -3)])
def test_exact_cap_identity_picks_the_branch_of_the_arc_key_angle(point):
    # r3 #4 fix, distinct chart and cap lines: the rational point (X, Y) = (3/5, 4/5) etc. of the unit section circle
    # is the chart point of exactly one branch, the one whose key angle psi + b side gamma is the point's angle.
    from fractions import Fraction
    from anygeometry import r4_legacy_plane_cylinder as module
    from anygeometry.plane_ruled import PlaneRuledSupport
    d = 2.**-25
    plane = Plane((1., 0., 0.), (1., 0., -1.), (1., 1., -1-d))
    cylinder = Cylinder((0., 0., 0.), Z, X, 1., 2., 0., 1.)
    round_, n, c0, slope = module._source(plane, cylinder)
    chart_map = module._ChartMap(plane, cylinder, round_, n, c0, slope,
                                 PlaneRuledSupport(plane.origin, (1., 0., -1.), (1., 1., -1-d), -2., 4.))
    _rho2, y, x = round_.harmonic(n)
    px, py = Fraction(point[0], 5), Fraction(point[1], 5)
    assert chart_map.pt*y-chart_map.qt*x
    tau = (chart_map.pt*px+chart_map.qt*py-chart_map.shift)/chart_map.length
    c1 = x*px+y*py
    matches = [b for b in (1, -1) if chart_map.on_cap(b, tau, x, y, c1)]
    assert len(matches) == 1
    u = float(chart_map.u(tau))
    psi = math.atan2(float(chart_map.qt), float(chart_map.pt))
    gamma = math.atan2(math.sqrt(float(chart_map.r2)-u*u), u)
    angle = psi+matches[0]*chart_map.side*gamma
    assert abs(math.remainder(angle-math.atan2(point[1], point[0]), math.tau)) < 1e-9
    assert not chart_map.on_cap(matches[0], tau, x, y, c1+Fraction(1, 2**80))


@pytest.mark.parametrize("start,sweep", [(0., 1.), (0., math.tau), (0., -math.tau)])
def test_regular_chart_end_on_a_cap_event_at_angle_zero_is_a_known_limit(start, sweep):
    # Codex E6 1b r4 #3, owner decision 45: KNOWN FAIL-CLOSED LIMIT. The chart begins exactly on the lower cap at
    # angle 0 (the window end / closed seam); the event's "zero" identity and the chart end's regular identity are
    # not unified, so the certificate refuses a valid record. No ordinary test reaches it; moving the window accepts.
    cylinder = Cylinder((0., 0., 0.), Z, (0., -1., 0.), 97.849170460188, 2.0000000004656613, start, sweep)
    plane = Plane((0., 0., 0.), Y, (2.**-16, 0., 1.))
    with pytest.raises(LegacyPlaneCylinderRefusal, match="plane_chart_isolation"):
        plane_cylinder_support(plane, cylinder, tolerance=1e-7)
    moved = Cylinder((0., 0., 0.), Z, (0., -1., 0.), 97.849170460188, 2.0000000004656613, -.1, 1.1)
    assert plane_cylinder_support(plane, moved, tolerance=1e-7).curves
