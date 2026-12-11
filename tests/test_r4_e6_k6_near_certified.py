"""R4 E6 contract A slice 5, Codex r8: the K6 near test and gates decide FAR / admitted only when certified.

HIGH 2: the 1.25 chord allowance of ``_boundary_within`` discarded an interval the curve passes within the radius.
MEDIUM (one class): float decisions that can lose a witness -- the float segment projection, the float norm at the
box and sample exits, the outside-gate box distance, and the K6 scale and mitre gates. Every float NEAR (and every
float refusal of admission) is kept; a float FAR (or admission) must also hold exactly or by outward-rounded bounds.
"""
import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import analytic_supports
from anygeometry.arrangement_geometry import LinePath
from anygeometry.batch_intersections import _boundary_within, _required_contact_points
from anygeometry.exact_curves import EllipticArc
from anygeometry.surfaces import Cylinder


def _domain(*curves):
    return SimpleNamespace(boundaries=(tuple(SimpleNamespace(curve=curve, source_edge=None) for curve in curves),))


def test_the_chord_allowance_never_reports_far():
    # Codex r8 HIGH 2: an ellipse on the unit cylinder with semi-axis 2^24; the interval [0, 1/64] was discarded
    # with a purported lower bound .127 although c(1/256) is .001000000125 from the point.
    a = 2.**24
    curve = EllipticArc((0., a, 0.), (0., -a, 1.), (1., 0., 0.), -math.pi/256, math.pi)
    point = np.array([.001, 0., math.sqrt(1-.001**2)])
    assert float(np.linalg.norm(curve.evaluate(1/256)-point)) < .002
    assert _boundary_within(_domain(curve), point, .002)


def test_the_float_segment_projection_never_reports_far():
    # Codex r8 MEDIUM: the segment contains the query point; the float projection and evaluation miss it by more
    # than the radius 1e-12.
    assert _boundary_within(_domain(LinePath((9e5, 0., 0.), (-5e5, 0., 0.))), np.zeros(3), 1e-12)


def test_the_float_norm_never_reports_far():
    # Codex r8 MEDIUM: the float norm of this displacement exceeds the radius; its exact square is within.
    d = (.7932953288219052, .18403460206286515, .012918646616886353)
    radius = .8144649193903344
    assert float(np.linalg.norm(d)) > radius and sum(Fraction(x)**2 for x in d) <= Fraction(radius)**2
    assert _boundary_within(_domain(LinePath(d, d)), np.zeros(3), radius)


def test_a_certified_far_curve_is_still_far():
    # The certification keeps FAR where it holds (a unit circle 3 away; a segment 2 away).
    circle = EllipticArc((3., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., math.tau)
    segment = LinePath((0., 2., -1.), (0., 2., 1.))
    assert not _boundary_within(_domain(circle, segment), np.zeros(3), .5)


def test_the_outside_gate_box_distance_is_exact():
    # Codex r8 MEDIUM (box exits): the box of a degenerate segment at d is nextafter(d, -inf) on the low side; the
    # float norm of the gap exceeds the radius, its exact square does not.
    d = (.8531764808367001, .36925498759967745, .11136304967149382)
    radius = .9363018114648018
    lo = np.nextafter(np.array(d), -np.inf)
    assert float(np.linalg.norm(lo)) > radius and sum(Fraction(float(x))**2 for x in lo) <= Fraction(radius)**2
    domain = _domain(LinePath(d, d))
    contact = SimpleNamespace(admitted=False, points=((0., 0., 0.),), reaches=(math.inf,), near_radius=radius)
    assert _required_contact_points(domain, domain, contact, 1e-10) == [((0., 0., 0.), None)]


def _separated_pair(radius, second_axis=(1., 0., 0.)):
    return (Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, 4.),
            Cylinder((0., 5.*radius, 0.), second_axis, (0., 1., 0.) if second_axis == (1., 0., 0.) else (0., 0., 1.),
                     radius, 4.))


def _stub_orders(monkeypatch, entries, signs=(1,)):
    calls = []

    def orders(first, second, tolerance):
        calls.append(1)
        return ({sign: 1 for sign in signs}, list(entries)) if len(calls) == 1 else None
    monkeypatch.setattr(analytic_supports, "_order_contacts", orders)


def test_the_reach_gate_is_exact(monkeypatch):
    # fl(1e-3 r) rounds above the exact product of the stored doubles: a reach equal to it is outside the gate.
    radius = 1.771150605405849
    reach = analytic_supports._REACH_LIMIT*radius
    assert Fraction(reach) > Fraction(analytic_supports._REACH_LIMIT)*Fraction(radius)
    _stub_orders(monkeypatch, [((0., 0., 0.), reach)])
    contact = analytic_supports.undecidable_contact(*_separated_pair(radius), tolerance=1e-10)
    assert contact is not None and not contact.admitted


def test_the_coordinate_gate_is_exact(monkeypatch):
    radius = 1.4773894590841445
    largest = analytic_supports._COORDINATE_LIMIT*radius
    assert Fraction(largest) > Fraction(analytic_supports._COORDINATE_LIMIT)*Fraction(radius)
    _stub_orders(monkeypatch, [((largest, 0., 0.), 0.)])
    contact = analytic_supports.undecidable_contact(*_separated_pair(radius), tolerance=1e-10)
    assert contact is not None and not contact.admitted


def test_the_tolerance_gate_is_exact(monkeypatch):
    radius = 0.8826035386091325
    tolerance = analytic_supports._TOLERANCE_FLOOR*radius
    assert Fraction(tolerance) < Fraction(analytic_supports._TOLERANCE_FLOOR)*Fraction(radius)
    _stub_orders(monkeypatch, [((0., 0., 0.), 0.)])
    contact = analytic_supports.undecidable_contact(*_separated_pair(radius), tolerance=tolerance)
    assert contact is not None and not contact.admitted


def _exact_cross_squared(first, second):
    a, b = ([Fraction(float(x)) for x in cylinder.axis] for cylinder in (first, second))
    return sum(x*x for x in (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]))


def test_the_mitre_condition_gate_is_exact(monkeypatch):
    # The float |a1 x a2|^2 reaches 2^-8, the exact one of the stored axes does not.
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    second = Cylinder((0., 5., 0.), (-0.02825762938580925, -0.05574725447494476, 0.998044963916957),
                      (0., 1., 0.), 1., 4.)
    magnitude = float(np.linalg.norm(np.cross(first.axis, second.axis)))
    if not (magnitude*magnitude >= analytic_supports._MITRE_CONDITION_LIMIT
            and _exact_cross_squared(first, second) < Fraction(analytic_supports._MITRE_CONDITION_LIMIT)):
        pytest.fail("precondition: the stored axes no longer straddle the mitre condition limit")
    _stub_orders(monkeypatch, [((0., 0., 0.), 0.), ((0., 0., 0.), 0.)], signs=(1, -1))
    monkeypatch.setattr(analytic_supports, "_ellipse_cylinder_residual", lambda ellipse, cylinder: 0.)
    contact = analytic_supports.undecidable_contact(first, second, tolerance=1e-10)
    assert contact is not None and contact.admitted and contact.support is None


def test_the_mitre_residual_is_compared_upward_against_a_lower_sine(monkeypatch):
    # A residual bound equal to the float product tolerance*|a1 x a2| is not certified below tolerance*sin.
    first, second = _separated_pair(1.)
    tolerance = 1e-10
    magnitude = float(np.linalg.norm(np.cross(first.axis, second.axis)))
    _stub_orders(monkeypatch, [((0., 0., 0.), 0.), ((0., 0., 0.), 0.)], signs=(1, -1))
    monkeypatch.setattr(analytic_supports, "_ellipse_cylinder_residual",
                        lambda ellipse, cylinder: tolerance*magnitude)
    contact = analytic_supports.undecidable_contact(first, second, tolerance=tolerance)
    assert contact is not None and contact.admitted and contact.support is None


# ---- Codex r9 (the same class): exceptions of the float hint, outward boxes, the sine of the stored axes.

def test_a_float_hint_exception_counts_as_within():
    # Codex r9: a NaN radius raised from the inverse instead of requiring the witness.
    circle = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., math.tau)
    assert _boundary_within(_domain(circle), np.zeros(3), math.nan)


def test_the_outside_gate_box_holds_the_stored_line_ends():
    # Codex r9: evaluate(1) of LinePath((1,0,0),(-1e-17,0,0)) is 0 in x, so its box excludes the stored end.
    end = (-1e-17, 0., 0.)
    domain = _domain(LinePath((1., 0., 0.), end))
    contact = SimpleNamespace(admitted=False, points=(end,), reaches=(math.inf,), near_radius=1e-18)
    assert _required_contact_points(domain, domain, contact, 1e-19) == [(end, None)]


def test_the_outside_gate_box_of_an_arc_covers_its_angle_rounding():
    # Codex r9: start 32768, sweep 2^-39: both float end angles collapse to the start, so the float box misses the
    # far end of the arc by about 1.8e-12.
    start, sweep = 32768., 2.**-39
    arc = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), start, sweep)
    c, s = math.cos(start), math.sin(start)
    query = (c*math.cos(sweep)-s*math.sin(sweep), s*math.cos(sweep)+c*math.sin(sweep), 0.)
    domain = _domain(arc)
    contact = SimpleNamespace(admitted=False, points=(query,), reaches=(math.inf,), near_radius=sweep/10)
    assert _required_contact_points(domain, domain, contact, 1e-30) == [(query, None)]


def test_the_mitre_condition_is_the_sine_of_the_stored_axes():
    # Codex r9: on the decision-43 fixture with this second axis the exact cross square is 2^-8 but the exact
    # normalised sine square is below it.
    first = Cylinder((0., 0., -2.), (0., 0., 1.), (0., 1., 0.), 1., 4., -.2, .4)
    second = Cylinder((-2., 0., 0.), (.9999999999999987, 0., 15.968719422671292), (0., 1., 0.),
                      float(np.nextafter(1., 2.)), 4., -.2, .4)
    cross2, first2, second2 = (_exact_cross_squared(first, second), *(
        sum(Fraction(float(x))**2 for x in cylinder.axis) for cylinder in (first, second)))
    limit = Fraction(analytic_supports._MITRE_CONDITION_LIMIT)
    if not (cross2 >= limit and cross2 < limit*first2*second2):
        pytest.fail("precondition: the stored axes no longer separate the cross square from the sine square")
    contact = analytic_supports.undecidable_contact(first, second, tolerance=5e-10)
    assert contact is None or contact.support is None


def test_the_mitre_residual_needs_unit_stored_axes():
    # Codex r9: the residual bound projects with the stored axis as if it were unit; an input axis (0, 0, 2e-162)
    # is stored with z about .8998, and a circle off the cylinder by about .018 was admitted at 1e-10.
    from anygeometry.analytic_supports import _ellipse_cylinder_residual, _residual_admitted
    z = float(Cylinder((0., 0., 0.), (0., 0., 2e-162), (1., 0., 0.), 1., 4.).axis[2])
    cylinder = Cylinder((0., 0., 0.), (0., 0., 2e-162), (1., 0., 0.), math.hypot(1., 1.-z*z), 4.)
    other = Cylinder((0., 5., 0.), (1., 0., 0.), (0., 1., 0.), 1., 4.)
    circle = EllipticArc((0., 0., 1.), (1., 0., 0.), (0., 1., 0.), 0., math.tau)
    magnitude = float(np.linalg.norm(np.cross(cylinder.axis, other.axis)))
    residual = _ellipse_cylinder_residual(circle, cylinder)
    assert not _residual_admitted(residual, 1e-10, magnitude, cylinder, other)


def test_an_outside_gate_bounds_exception_counts_as_near():
    # Codex r10: bounds() of this curve raises (its rounded angle span exceeds a full turn); the outside-gate box
    # must then require the witness, not propagate the exception.
    from anygeometry.exact_curves import CylinderIntersectionCurve
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    second = Cylinder((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 3., 4.)
    domain = _domain(CylinderIntersectionCurve(first, second, float(2**55), 6., 1))
    contact = SimpleNamespace(admitted=False, points=((50., 50., 50.),), reaches=(math.inf,), near_radius=1e-3)
    assert _required_contact_points(domain, domain, contact, 1e-10) == [((50., 50., 50.), None)]
