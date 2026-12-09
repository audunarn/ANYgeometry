from fractions import Fraction as F
from math import atan2, pi, tau

import pytest

from anygeometry import Cone, Cylinder, Plane
from anygeometry import material_arrangement
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.r4_angular_patch import AngularPatchRefusal
from anygeometry.r4_default_ordering import StoredChart, order_outgoing, require_plane_seam
from anygeometry.r4_trim_membership import TrimMembershipRefusal


def cylinder(sweep=tau):
    return Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, sweep)


@pytest.mark.parametrize("sign", [1, -1])
def test_full_turn_arc_keeps_separate_lifts_for_the_two_seam_ends(sign):
    domain = MaterialDomain(1, cylinder(sign*tau), ())
    arc = EllipticArc((0, 0, .25), (1, 0, 0), (0, 1, 0), 0, sign*tau)
    assert tuple(domain.uv(arc, 0)) == (0, .25)
    assert tuple(domain.uv(arc, 1)) == (1, .25)
    reversed_arc = arc.subcurve(1, 0)
    assert tuple(domain.uv(reversed_arc, 0)) == (1, .25)
    assert tuple(domain.uv(reversed_arc, 1)) == (0, .25)


def test_full_turn_arc_crossing_seam_uses_one_lift():
    domain = MaterialDomain(1, cylinder(), ())
    arc = EllipticArc((0, 0, .25), (1, 0, 0), (0, 1, 0), -.5, .75)
    first = domain.uv(arc, 0)[0]
    last = domain.uv(arc, 1)[0]
    assert first > .9
    assert last > 1
    assert last-first == pytest.approx(.75/tau)


def test_full_turn_rejects_axis_crossing_line():
    domain = MaterialDomain(1, cylinder(), ())
    with pytest.raises(TrimMembershipRefusal, match="azimuth axis"):
        domain.uv(LinePath((1, 0, 0), (-1, 0, 1)), 0)


def _azimuth(arc, t):
    x, y, _ = arc.evaluate(t)
    return atan2(y, x) % tau / tau


def test_full_turn_lifts_an_off_axis_ellipse_by_its_continuous_azimuth():
    # Regression (R4 seam lift): an arc that is not an exact circle about the
    # axis was refused as "no certified circular transverse source chart".
    domain = MaterialDomain(1, cylinder(), ())
    arc = EllipticArc((.25, 0, .25), (1, 0, 0), (0, 1, 0), 0, pi/4)
    for t in (0, .5, 1):
        assert tuple(domain.uv(arc, t)) == pytest.approx((_azimuth(arc, t), .25), abs=1e-15)


def test_rotated_hub_cap_seam_arc_lifts_to_one_chart_copy():
    # The hub faces 3/4 cap arc: transverse center offset 8.47e-17 and unequal
    # squared radial lengths (6 against 5.999999999999999).
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 6, 14, 0, tau)
    domain = MaterialDomain(3, support, ())
    arc = EllipticArc((0, 8.47255289054177e-17, 7), (6, 0, 0), (0, 5.999999999999999, 0), 0, pi)
    first, middle, last = (tuple(domain.uv(arc, t)) for t in (0, .5, 1))
    assert 0 <= first[0] < 1e-15
    assert middle == pytest.approx((.25, .5), abs=1e-15)
    assert last == pytest.approx((.5, .5), abs=1e-15)
    reversed_arc = arc.subcurve(1, 0)
    assert domain.uv(reversed_arc, 0)[0] == pytest.approx(.5, abs=1e-15)
    assert 0 <= domain.uv(reversed_arc, 1)[0] < 1e-15


@pytest.mark.parametrize("sign", [1, -1])
def test_off_axis_ellipse_crossing_the_seam_keeps_one_continuous_lift(sign):
    domain = MaterialDomain(1, cylinder(sign*tau), ())
    arc = EllipticArc((.25, 0, .25), (1, 0, 0), (0, 1, 0), -sign*.5, sign*.75)
    first, last = domain.uv(arc, 0)[0], domain.uv(arc, 1)[0]
    assert first > .9 and last > 1
    assert last-first == pytest.approx((sign*(_azimuth(arc, 1)-_azimuth(arc, 0))) % 1, abs=1e-15)


def test_off_axis_full_turn_ellipse_winds_once_about_the_axis():
    domain = MaterialDomain(1, cylinder(), ())
    arc = EllipticArc((.25, .125, .5), (1, 0, 0), (0, .75, 0), 0, tau)
    first, last = domain.uv(arc, 0)[0], domain.uv(arc, 1)[0]
    assert last-first == pytest.approx(1, abs=1e-15)


def test_ellipse_through_the_axis_is_refused():
    domain = MaterialDomain(1, cylinder(), ())
    # The station at parameter 0 is exactly the axis point (-1+1, 0).
    arc = EllipticArc((-1, 0, .25), (1, 0, 0), (0, 1, 0), 0, 1)
    with pytest.raises(TrimMembershipRefusal, match="azimuth axis"):
        domain.uv(arc, 0)


def test_periodic_cone_line_inherits_outgoing_ray_at_apex():
    support = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0, 1, 1, 0, tau)
    domain = MaterialDomain(1, support, ())
    line = LinePath((0, 0, 0), (0, 1, 1))
    assert tuple(domain.uv(line, 0)) == pytest.approx((.25, 0))
    assert tuple(domain.uv(line, 1)) == pytest.approx((.25, 1))


def test_default_cycle_order_separates_rays_below_old_angle_group():
    chart = StoredChart.bind(1, cylinder(pi/2))
    gap = 2**-52
    edges = [ArrangementPath(LinePath((1, 0, 0), (1, shift, 1))) for shift in (-gap, 0, gap)]
    outgoing = [[(None, None, i, True) for i in range(3)]]
    order_outgoing(chart, edges, outgoing, lambda: None)
    assert [item[2] for item in outgoing[0]] == [2, 1, 0]
    edges[2] = ArrangementPath(LinePath((1, 0, 0), (1, 0, .5)))
    with pytest.raises(TrimMembershipRefusal, match="tie is not separable"):
        order_outgoing(chart, edges, outgoing, lambda: None)


def test_default_cycle_walk_uses_certified_cylinder_order(monkeypatch):
    support = cylinder(pi/2)
    def ring(z):
        return EllipticArc((0, 0, z), (1, 0, 0), (0, 1, 0), 0, pi/2)

    lower, upper = ring(0), ring(1)
    boundaries = tuple(ArrangementPath(curve) for curve in (
        lower, LinePath(lower.evaluate(1), upper.evaluate(1)),
        upper.subcurve(1, 0), LinePath(upper.evaluate(0), lower.evaluate(0)),
    ))
    domain = MaterialDomain(1, support, (boundaries,))

    def rounded_order(*args):
        pytest.fail("default cylindrical cycle required a rounded tangent")

    monkeypatch.setattr(material_arrangement, "_outgoing_entries", rounded_order)
    result = arrange_material(domain, (ArrangementPath(ring(.5)),), tolerance=1e-8, area_tolerance=1e-8)
    assert len(result.cells) == 2
    assert result.area == pytest.approx(1)


def test_plane_seam_distinguishes_exact_incidence_and_unproved_close_ruling():
    support = cylinder(pi/2)
    exact_plane = Plane((0, 0, 0), (1, 0, 0), (0, 0, 1))
    separated = Plane((0, 1e-4, 0), (1, 0, 0), (0, 0, 1))
    unresolved = Plane((0, 1e-14, 0), (1, 0, 0), (0, 0, 1))
    require_plane_seam(exact_plane, support, 1e-9, (1, 2))
    require_plane_seam(separated, support, 1e-9, (1, 2))
    with pytest.raises(AngularPatchRefusal, match="uncertified_seam_ruling"):
        require_plane_seam(unresolved, support, 1e-9, (1, 2))



@pytest.mark.parametrize("sign", [1, -1])
def test_default_cone_orders_the_limiting_rays_at_an_apex(sign):
    support = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0, 1, 1, 0, sign*pi/2)
    chart = StoredChart.bind(1, support)
    rays = ((1, 0, 1), (1, sign, 1), (0, sign, 1))
    edges = [ArrangementPath(LinePath((0, 0, 0), ray)) for ray in rays]
    edges[1] = ArrangementPath(LinePath(rays[1], (0, 0, 0)))
    outgoing = [[(None, None, 0, True), (None, None, 2, True), (None, None, 1, False)]]
    order_outgoing(chart, edges, outgoing, lambda: None)
    assert [item[2] for item in outgoing[0]] == [2, 1, 0]
    edges[2] = ArrangementPath(LinePath((0, 0, 0), (2, 2*sign, 2)))
    with pytest.raises(TrimMembershipRefusal, match="azimuths cannot be separated"):
        order_outgoing(chart, edges, outgoing, lambda: None)
    edges[2] = ArrangementPath(LinePath((0, sign, 1), (0, sign, 2)))
    with pytest.raises(TrimMembershipRefusal, match="mixes regular and collapsed"):
        order_outgoing(chart, edges, outgoing, lambda: None)


def test_default_rotated_cone_membership_proves_the_band(monkeypatch):
    from anygeometry import GeometryModel
    from test_cone_material_arrangement import _facet

    model, face, domain = _facet((.3, -.5, .8), (1, 0, 0))
    tolerance = model.tolerance.length

    def rounded(*args):
        pytest.fail("admitted cone membership used the rounded chart winding")

    monkeypatch.setattr(MaterialDomain, "uv", rounded)
    monkeypatch.setattr(GeometryModel, "face_trim_loops_uv", rounded)
    assert model.face_contains_uv(face, (.5, .5))
    assert not model.face_contains_uv(face, (-.05, .5))
    assert domain.contains_loop(domain.boundaries[0], (0, .5), tolerance, boundary=True)
    assert not domain.contains_loop(domain.boundaries[0], (0, .5), tolerance, boundary=False)
    point = domain.support.evaluate(.5, .5)
    assert domain.contains(LinePath(point, point), 0, tolerance)
    with pytest.raises(TrimMembershipRefusal, match="error exceeds the membership band"):
        domain.contains_loop(domain.boundaries[0], (0, .5), 0)


def test_proved_default_cone_cycle_walk_skips_rounded_order(monkeypatch):
    from test_cone_material_arrangement import _facet, _generator, _ring

    model, _, domain = _facet((.3, -.5, .8), (1, 0, 0))

    def rounded(*args):
        pytest.fail("default conical cycle required a rounded endpoint order")

    monkeypatch.setattr(material_arrangement, "_outgoing_entries", rounded)
    result = arrange_material(domain, (_generator(domain.support, .3), _ring(domain.support, .6)),
                              tolerance=model.tolerance.length, area_tolerance=1e-8)
    assert len(result.cells) == 4


def test_near_axis_ellipse_station_resolves_its_seam_side():
    # Codex review of 2043da9: the station box at low precision spanned the
    # seam and its midpoint fell on the wrong side.
    domain = MaterialDomain(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 2.3, tau), ())
    arc = EllipticArc((-1, 0, .25), (1, 0, 0), (0, 2**-41, 1), 2**-40, 1)
    assert domain.uv(arc, 0)[0] == pytest.approx(0.008943630888640756, abs=1e-15)


def test_turn_budget_is_retried_at_a_finer_level():
    # Transverse projection (sin(2**-100+t), 0) stays on the positive x ray.
    domain = MaterialDomain(1, cylinder(), ())
    arc = EllipticArc((0, 0, 0), (0, 0, 1), (1, 0, 0), 2**-100, 1)
    assert tuple(domain.uv(arc, 0)) == (0, 1)
    assert domain.uv(arc, 1)[0] == 0


def _branch():
    from anygeometry.branch_algebra import BezierRuledSupport
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.quadric_algebra import QuadricSupport

    first = BezierRuledSupport(((0., 0., 0.), (.5, 0., 0.), (1., 0., 0.)), (0., 0., 1.))
    second = QuadricSupport("general", matrix=(1., 0., 0., 0., 0., 0., 0., 0., 1.),
                            linear=(-.5, 0., 0.), constant=0.)
    return BezierQuadricCurve(first, second, 0., 1., parameterization="both_sine")


def test_periodic_bezier_quadric_branch_lifts_across_its_fold_join():
    curve = _branch()
    origin = (.5, -1, 0)
    domain = MaterialDomain(1, Cylinder(origin, (0, 0, 1), (1, 0, 0), 1, 1, 0, tau), ())
    for t in (0, .25, .5, .75, 1):
        x, y, z = curve.evaluate(t)
        expected = atan2(y-origin[1], x-origin[0]) % tau / tau
        assert tuple(domain.uv(curve, t)) == pytest.approx((expected, z), abs=1e-15)


def test_periodic_bezier_quadric_branch_through_the_axis_is_refused():
    curve = _branch()
    domain = MaterialDomain(1, Cylinder((.25, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, tau), ())
    with pytest.raises(TrimMembershipRefusal, match="azimuth axis"):
        domain.uv(curve, 0)


@pytest.mark.parametrize("side", [1, -1])
def test_station_next_to_the_seam_keeps_its_certified_side(side):
    # Codex review round 2: a narrow box straddling the seam returned u == 0
    # for stations on opposite sides of it.
    domain = MaterialDomain(1, cylinder(), ())
    arc = EllipticArc((.25, side*2**-110, .25), (1, 0, 0), (0, 1, 0), 0, .25)
    u = domain.uv(arc, 0)[0]
    assert side*u > 0 and abs(u) < 1e-33


def test_station_exactly_on_the_seam_ray_is_on_the_seam():
    domain = MaterialDomain(1, cylinder(), ())
    arc = EllipticArc((.25, 0, .25), (1, 0, 0), (0, 1, 0), 0, .25)
    assert domain.uv(arc, 0)[0] == 0


def _synthetic_circle(fails):
    from fractions import Fraction

    from anygeometry.exact_predicates import Box, _BudgetExhausted

    # Exact rational points of the unit circle, t -> ((1-s**2)/(1+s**2), 2s/(1+s**2)), s = t.
    def point(t):
        return Fraction(1-t*t)/(1+t*t), Fraction(2*t)/(1+t*t)

    def enclose(engine, lower, upper):
        if fails(lower, upper):
            raise _BudgetExhausted()
        (ax, ay), (bx, by) = point(lower), point(upper)
        return Box(min(ax, bx), max(ax, bx)), Box(min(ay, by), max(ay, by)), Box(0, 0)
    return enclose


def test_unevaluable_wide_enclosure_is_split():
    # Codex review round 2 (low): splitting on an unevaluable enclosure was untested.
    from fractions import Fraction

    from anygeometry.exact_predicates import Canonical
    from anygeometry.r4_default_ordering import StoredChart, _source_turn

    chart = StoredChart.bind(1, cylinder())
    enclose = _synthetic_circle(lambda lower, upper: upper-lower > Fraction(1, 4))
    engine = Canonical(1)
    turn = _source_turn(engine, chart, enclose, Fraction(0), Fraction(1))
    quarter = engine.div(engine.pi(), 2)
    assert turn.lo <= quarter.hi and quarter.lo <= turn.hi and turn.hi-turn.lo < 1e-20


def test_unevaluable_endpoint_goes_to_the_next_level_without_splitting():
    from fractions import Fraction

    from anygeometry.exact_predicates import Canonical, _BudgetExhausted
    from anygeometry.r4_default_ordering import StoredChart, _TurnBudget, _source_turn

    chart = StoredChart.bind(1, cylinder())
    calls = []

    def fails(lower, upper):
        calls.append((lower, upper))
        return lower == upper == 0
    with pytest.raises(_BudgetExhausted) as raised:
        _source_turn(Canonical(1), chart, _synthetic_circle(fails), Fraction(0), Fraction(1))
    assert not isinstance(raised.value, _TurnBudget)
    assert calls.count((0, 0)) == 1


def test_refusal_names_the_finest_level_outcome():
    # Codex review round 2: a turn-budget failure at a coarse level masked the
    # finest level, which certifies the turn but not a 2**-60 coordinate.
    domain = MaterialDomain(1, cylinder(), ())
    e = 2**-155
    arc = EllipticArc((0, -e, 0), (0, 0, 1), (1, 2, 0), e, 1)
    with pytest.raises(TrimMembershipRefusal, match="within 2"):
        domain.uv(arc, 0)


def test_station_on_the_second_seam_copy_takes_the_true_seam_coordinate():
    # Codex review round 3 (high): the seam of a binary64 full turn is at
    # 2*pi/sweep, not 1. The arc runs backwards from the +x ray, so its station
    # at t = 0 is on the seam at the end of the chart copy its midpoint selects.
    from fractions import Fraction

    from anygeometry.exact_predicates import Canonical, exact
    from anygeometry.r4_default_ordering import StoredChart, periodic_coordinates

    chart = StoredChart.bind(1, cylinder())
    arc = EllipticArc((.25, 0, .25), (1, 0, 0), (0, 1, 0), 0, -.25)
    u, _ = periodic_coordinates(chart, arc, Fraction(0))
    pi = Canonical(4).pi()
    seam = (2*pi.lo/exact(tau), 2*pi.hi/exact(tau))
    assert seam[0] > 1
    assert u.lo <= seam[1] and seam[0] <= u.hi and u.hi-u.lo < Fraction(1, 2**60)


@pytest.mark.parametrize("offset", [2**-60, 2**-51])
def test_station_just_below_the_true_seam_is_refused(offset):
    # Codex review round 3 (high): a station 2**-60 below the seam at 2*pi lies
    # above u = 1 but below the seam; one 2**-51 below has a float midpoint of
    # 1.0. Neither float keeps the side, so both are refused.
    domain = MaterialDomain(1, cylinder(), ())
    arc = EllipticArc((.25, -offset, .25), (1, 0, 0), (0, 1, 0), 0, -.25)
    with pytest.raises(TrimMembershipRefusal, match="within 2"):
        domain.uv(arc, 0)


def test_endpoint_is_probed_before_the_pieces():
    # Codex review round 3 (medium): an enclosure that is never evaluable from
    # t = 0 spent the piece budget without probing the end station.
    from fractions import Fraction

    from anygeometry.exact_predicates import Canonical, _BudgetExhausted
    from anygeometry.r4_default_ordering import StoredChart, _TurnBudget, _source_turn

    chart = StoredChart.bind(1, cylinder())
    calls = []

    def fails(lower, upper):
        calls.append((lower, upper))
        return lower == 0
    with pytest.raises(_BudgetExhausted) as raised:
        _source_turn(Canonical(1), chart, _synthetic_circle(fails), Fraction(0), Fraction(1))
    assert not isinstance(raised.value, _TurnBudget)
    assert calls == [(0, 0)]


def _apex_on_cylinder_branch(start_angle, sweep_angle, shift=0.):
    from anygeometry.quadric_algebra import QuadricSupport, RuledSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    transform = tuple(tuple(float(i == j) + (shift if (i, j) == (2, 3) else 0.) for j in range(4)) for i in range(4))
    return QuadricIntersectionCurve(
        first=RuledSupport((0., 2., 0.), (1., 0., 0.), (0., 1., 0.), 0., 1/3),
        second=QuadricSupport("cylinder", (0., 0., -3.), (0., 0., 1.), 2., 0., (), (), 0., (), ()),
        start_angle=start_angle, sweep_angle=sweep_angle, branch=1, parameterization="linear", transform=transform)


def test_default_cone_orders_a_branch_that_leaves_the_apex_on_its_quadric():
    """The apex lies exactly on the cylinder: the stored branch root at the float angle pi/2 is
    exactly 0 (sign of b equals the branch), so the endpoint is the apex although no interval
    station shrinks to it; the curve leaves along the generator bracketed past pi/2."""
    support = Cone((0, 2, 0), (1, 0, 0), (0, 1, 0), 0, 1, 3, pi/3, pi/3)
    chart = StoredChart.bind(2, support)
    branch = _apex_on_cylinder_branch(pi/2, pi/6)
    rim = [tuple(float(v) for v in (3, 2+cos_a, sin_a)) for cos_a, sin_a in ((.5, .75**.5), (-.5, .75**.5))]
    edges = [ArrangementPath(LinePath((0, 2, 0), rim[0])), ArrangementPath(branch),
             ArrangementPath(LinePath(rim[1], (0, 2, 0)))]
    outgoing = [[(None, None, 0, True), (None, None, 1, True), (None, None, 2, False)]]
    order_outgoing(chart, edges, outgoing, lambda: None)
    assert [item[2] for item in outgoing[0]] == [2, 1, 0]


def test_default_cone_refuses_a_regular_branch_end_merged_into_the_apex():
    """At the float angle 3*pi/2 the same branch ends 2.6e-16 off the apex, a regular cone point:
    a junction with exact apex rays is a mixed junction and stays a typed refusal."""
    support = Cone((0, 2, 0), (1, 0, 0), (0, 1, 0), 0, 1, 3, 4*pi/3, pi/3)
    chart = StoredChart.bind(5, support)
    branch = _apex_on_cylinder_branch(4*pi/3, pi/6)
    rim = [(3., 2-.5, -.75**.5), (3., 2+.5, -.75**.5)]
    edges = [ArrangementPath(LinePath((0, 2, 0), rim[0])), ArrangementPath(branch),
             ArrangementPath(LinePath(rim[1], (0, 2, 0)))]
    outgoing = [[(None, None, 0, True), (None, None, 1, False), (None, None, 2, False)]]
    with pytest.raises(TrimMembershipRefusal, match="mixes regular and collapsed"):
        order_outgoing(chart, edges, outgoing, lambda: None)


def test_default_cone_refuses_a_ray_inside_the_departure_bracket():
    """A ruling at the float angle pi/2 lies inside the certified bracket of the departure
    generator: the two directions are not separated and the order is refused, not guessed."""
    from math import cos, sin
    support = Cone((0, 2, 0), (1, 0, 0), (0, 1, 0), 0, 1, 3, pi/3, pi/3)
    chart = StoredChart.bind(2, support)
    edges = [ArrangementPath(LinePath((0, 2, 0), (3., 2+.5, .75**.5))),
             ArrangementPath(_apex_on_cylinder_branch(pi/2, pi/6)),
             ArrangementPath(LinePath((0, 2, 0), (3., 2+cos(pi/2), sin(pi/2))))]
    outgoing = [[(None, None, 0, True), (None, None, 1, True), (None, None, 2, True)]]
    with pytest.raises(TrimMembershipRefusal, match="azimuths cannot be separated"):
        order_outgoing(chart, edges, outgoing, lambda: None)


class _StubOrdering:
    face_id = 13

    def refuse(self, predicate, reason):
        raise TrimMembershipRefusal(self.face_id, predicate, reason)


class _StubRay:
    """A chart ray whose components are enclosures; ``loose`` y never shrinks to its exact 0."""

    def __init__(self, x, y, loose=False):
        self.ordering, self.x, self.y, self.loose = _StubOrdering(), F(x), F(y), loose

    def jet(self, engine):
        from anygeometry.exact_predicates import Box
        width = F(1, 2**(60+engine.level)) if self.loose else 0
        zero = Box(F(0), F(0))
        return (Box(self.x, self.x), Box(self.y-width, self.y+width)), (zero, zero)


def _sorted(rays, cut=None):
    from functools import cmp_to_key
    from anygeometry.r4_cylinder_ordering import compare_endpoints
    return sorted(range(len(rays)), key=cmp_to_key(lambda a, b: compare_endpoints(rays[a], rays[b], cut)))


def test_ray_on_the_x_cut_is_ordered_from_a_junction_cut_in_the_widest_gap():
    """cone_cylinder_variants[10.0-1.5-segments3]: an axial rate that is exactly 0 is only enclosed
    (+-1e-63), so the +x cut cannot place the ray; one cut in the widest gap orders the junction
    with certified decisions and the same cyclic order."""
    from anygeometry.r4_cylinder_ordering import junction_cut
    rays = [_StubRay(-1, 0), _StubRay(F(449, 10000), 0, loose=True), _StubRay(F(-1, 10**16), 1)]
    with pytest.raises(TrimMembershipRefusal, match="not separable"):
        _sorted(rays)
    cut = junction_cut(rays)
    order = _sorted(rays, cut)
    start = order.index(1)
    assert order[start:]+order[:start] == [1, 2, 0]          # counterclockwise from the +x ray


def test_junction_cut_still_refuses_a_true_ray_tie():
    from anygeometry.r4_cylinder_ordering import junction_cut
    rays = [_StubRay(1, 0, loose=True), _StubRay(2, 0, loose=True), _StubRay(0, 1)]
    with pytest.raises(TrimMembershipRefusal, match="not separable"):
        _sorted(rays, junction_cut(rays))


@pytest.mark.parametrize("shift", [0., 5.])
def test_default_cone_orders_a_branch_that_arrives_at_the_apex_at_its_end(shift):
    """The same branch traversed from 2*pi/3 down to just below pi/2: its end (parameter 1) is the
    apex, the departure is bracketed against the traversal, and a translated stored transform
    moves the apex with the chart."""
    support = Cone((0, 2, shift), (1, 0, 0), (0, 1, 0), 0, 1, 3, pi/3, pi/3)
    chart = StoredChart.bind(2, support)
    branch = _apex_on_cylinder_branch(2*pi/3, -(pi/6+1e-12), shift)
    apex = (0, 2, shift)
    edges = [ArrangementPath(LinePath(apex, (3., 2.5, .75**.5+shift))), ArrangementPath(branch),
             ArrangementPath(LinePath((3., 1.5, .75**.5+shift), apex))]
    outgoing = [[(None, None, 0, True), (None, None, 1, False), (None, None, 2, False)]]
    order_outgoing(chart, edges, outgoing, lambda: None)
    assert [item[2] for item in outgoing[0]] == [2, 1, 0]


def test_branch_at_the_origin_of_a_frustum_is_not_an_apex_endpoint():
    """Codex r1 (high): with a nonzero start radius the chart origin is on the axis, not on the
    cone; a branch meeting there is not a collapsed endpoint and stays refused."""
    support = Cone((0, 2, 0), (1, 0, 0), (0, 1, 0), 1, 2, 3, pi/3, pi/3)
    chart = StoredChart.bind(2, support)
    edges = [ArrangementPath(_apex_on_cylinder_branch(pi/2, pi/6)) for _ in range(3)]
    outgoing = [[(None, None, i, True) for i in range(3)]]
    with pytest.raises(TrimMembershipRefusal, match="no proved regular or collapsed cone chart"):
        order_outgoing(chart, edges, outgoing, lambda: None)


def _cylinder_junction(monkeypatch, rays):
    """A default cylinder junction whose endpoint jets are the given stub rays (by edge index)."""
    from anygeometry import r4_cylinder_ordering as order
    chart = StoredChart.bind(1, cylinder(pi/2))
    edges = [ArrangementPath(LinePath((1, 0, i/8), (0, 1, i/8+.1))) for i in range(len(rays))]
    by_curve = {id(edge.curve): ray for edge, ray in zip(edges, rays, strict=True)}
    monkeypatch.setattr(order.Endpoint, "jet", lambda self, engine: by_curve[id(self.curve)].jet(engine))
    return chart, edges, [[(None, None, i, True) for i in range(len(rays))]]


def test_default_junction_retries_an_undecidable_x_cut_ray_from_the_widest_gap(monkeypatch):
    rays = [_StubRay(-1, 0), _StubRay(F(449, 10000), 0, loose=True), _StubRay(F(-1, 10**16), 1)]
    chart, edges, outgoing = _cylinder_junction(monkeypatch, rays)
    order_outgoing(chart, edges, outgoing, lambda: None)
    order = [item[2] for item in outgoing[0]]
    start = order.index(1)
    assert order[start:]+order[:start] == [1, 2, 0]


def test_default_junction_keeps_the_original_refusal_when_the_retry_fails(monkeypatch):
    from anygeometry import r4_cylinder_ordering as order
    rays = [_StubRay(-1, 0), _StubRay(F(449, 10000), 0, loose=True), _StubRay(F(-1, 10**16), 1)]
    chart, edges, outgoing = _cylinder_junction(monkeypatch, rays)

    def failing(endpoints):
        raise TrimMembershipRefusal(1, "probe", "a different refusal")
    monkeypatch.setattr(order, "junction_cut", failing)
    with pytest.raises(TrimMembershipRefusal, match="not separable"):
        order_outgoing(chart, edges, outgoing, lambda: None)
    def overflowing(endpoints):
        return float(10**400)                               # a rate beyond binary64
    monkeypatch.setattr(order, "junction_cut", overflowing)
    with pytest.raises(TrimMembershipRefusal, match="not separable"):
        order_outgoing(chart, edges, outgoing, lambda: None)


def test_default_junction_refuses_a_proved_ray_tie_after_the_retry(monkeypatch):
    # The exact tie (0, 1) / (0, 2) is away from the loose +x ray, so only the tie can refuse the retry.
    rays = [_StubRay(-1, 0), _StubRay(0, 1), _StubRay(0, 2), _StubRay(F(449, 10000), 0, loose=True)]
    chart, edges, outgoing = _cylinder_junction(monkeypatch, rays)
    with pytest.raises(TrimMembershipRefusal, match="not separable"):
        order_outgoing(chart, edges, outgoing, lambda: None)
