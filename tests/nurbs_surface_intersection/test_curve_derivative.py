"""Derivatives of NURBS x NURBS curves against the exact curve.

A segment runs evenly along one coordinate, the free one, from its first station to its last. The expected values
follow from that definition alone: ``Exact`` finds the stations and the point with Newton's method in rational
numbers and differentiates the two surface equations. It reads the surfaces and the stored segments. The stored box
of a station only starts the search and shows that the right point was found; no root search or derivative of the
library is used.
"""
from fractions import Fraction as Q
import json
import math

import numpy as np
import pytest

from anygeometry import GeometryError
from anygeometry.nurbs import NurbsSurface
from anygeometry.nurbs_intersection_curve import NurbsSurfaceIntersectionCurve, intersection_curve_operation
from anygeometry.nurbs_surface_intersection import (
    IntersectionStatus, NurbsIntersectionCurve, decode_curve, encode_curve, query_nurbs_surface_intersection)
from anygeometry.tolerance import TolerancePolicy

BITS = 200


def snap(x):
    return Q(round(x*(1 << BITS)), 1 << BITS)


def solve(columns, rhs):
    """Cramer's rule for three equations; ``columns`` are the matrix columns."""
    def det(a, b, c):
        return (a[0]*(b[1]*c[2]-b[2]*c[1])-b[0]*(a[1]*c[2]-a[2]*c[1])+c[0]*(a[1]*b[2]-a[2]*b[1]))
    whole = det(*columns)
    return [snap(det(*(rhs if j == k else column for j, column in enumerate(columns)))/whole) for k in range(3)]


class Surface:
    def __init__(self, surface):
        self.degrees = surface.degree_u, surface.degree_v
        self.knots = tuple([Q(k) for k in row] for row in (surface.knots_u, surface.knots_v))
        weights = surface.weights or tuple((1.,)*len(row) for row in surface.controls)
        self.net = [[[Q(c)*Q(w) for c in point]+[Q(w)] for point, w in zip(row, line)]
                    for row, line in zip(surface.controls, weights)]
        self.ranges = tuple(Q(b)-Q(a) for a, b in (surface.u_range, surface.v_range))

    def span(self, axis, low, high):
        middle = (low+high)/2
        return next(i for i, (a, b) in enumerate(zip(self.knots[axis], self.knots[axis][1:])) if a <= middle < b)

    def line(self, axis, points, at, span):
        """De Boor on one polynomial piece: the value and the derivative of a homogeneous row."""
        p, knots = self.degrees[axis], self.knots[axis]
        row = [points[span-p+j] for j in range(p+1)]
        for r in range(1, p+1):
            last = row
            row = [None]*r+[[(1-a)*x+a*y for x, y in zip(last[j-1], last[j])] for j in range(r, p+1)
                            for a in ((at-knots[j+span-p])/(knots[j+1+span-r]-knots[j+span-p]),)]
        rate = [p*(y-x)/(knots[span+1]-knots[span]) for x, y in zip(last[p-1], last[p])]
        return row[p], rate

    def jet(self, u, v, spans):
        rows = [self.line(1, points, v, spans[1]) for points in self.net]
        value, du = self.line(0, [row[0] for row in rows], u, spans[0])
        dv = self.line(0, [row[1] for row in rows], u, spans[0])[0]
        point = [value[k]/value[3] for k in range(3)]
        return point, *([(d[k]-point[k]*d[3])/value[3] for k in range(3)] for d in (du, dv))


class Exact:
    def __init__(self, curve, first, second):
        self.surfaces, self.segments, self.closed = (Surface(first), Surface(second)), curve.segments, curve.closed
        self.stations = {}

    def system(self, x, spans):
        a, b = self.surfaces[0].jet(*x[:2], spans[:2]), self.surfaces[1].jet(*x[2:], spans[2:])
        return [p-q for p, q in zip(a[0], b[0])], [a[1], a[2], [-d for d in b[1]], [-d for d in b[2]]], a

    def point(self, x, fixed, value, spans):
        x = list(x)
        x[fixed] = value
        rest = [k for k in range(4) if k != fixed]
        for _ in range(40):
            gap, partials, _ = self.system(x, spans)
            step = solve([partials[k] for k in rest], gap)
            for k, d in zip(rest, step):
                x[k] -= d
            if max(map(abs, step)) < Q(1, 1 << (BITS-20)):
                return x
        raise AssertionError('Newton did not converge')

    def spans(self, i):
        return [self.surfaces[k//2].span(k % 2, *line) for k, line in enumerate(self.segments[i][1])]

    def station(self, i, end):
        if (i, end) not in self.stations:
            _, fixed, value, box, side = self.segments[i][5][end]
            owner = i+end-1+side
            owner = owner % len(self.segments) if self.closed else owner
            x = self.point([(a+b)/2 for a, b in box], fixed, value, self.spans(owner))
            assert all(a-Q(1, 1 << 150) <= y <= b+Q(1, 1 << 150) for y, (a, b) in zip(x, box))
            self.stations[i, end] = x
        return self.stations[i, end]

    def rates(self, i, at):
        """d/dT of the two charts and the world point on segment ``i`` at the fraction ``at`` of it."""
        free = self.segments[i][3]
        start, end = self.station(i, 0), self.station(i, 1)
        spans, speed = self.spans(i), end[free]-start[free]
        x = self.point([a+(b-a)*at for a, b in zip(start, end)], free, start[free]+speed*at, spans)
        _, partials, jet = self.system(x, spans)
        rest = [k for k in range(4) if k != free]
        native = [speed]*4
        for k, d in zip(rest, solve([partials[k] for k in rest], [-speed*d for d in partials[free]])):
            native[k] = d
        chart = [d/r for d, r in zip(native, self.surfaces[0].ranges+self.surfaces[1].ranges)]
        return chart[:2], chart[2:], [jet[1][k]*native[0]+jet[2][k]*native[1] for k in range(3)]

    def expected(self, domain, t):
        """The derivatives in the parameter of the piece ``domain`` of the curve, at its parameter ``t``."""
        n = len(self.segments)
        a, b = (Q(x)*n for x in domain)
        at = a+(b-a)*Q(t)
        i = min(int(at), n-1)
        if at == i and at == max(a, b):
            i -= 1                                          # the piece ends here: the next segment is not on it
        return [[(b-a)*x for x in row] for row in self.rates(i, at-i)]


def off(found, wanted):
    size = math.sqrt(sum(float(x)**2 for x in wanted))
    return math.sqrt(sum(float(Q(float(x))-y)**2 for x, y in zip(found, wanted)))/size


def knots(degree):
    return (0.,)*(degree+1)+(1.,)*(degree+1)


def sheet_and_wall():
    """The free coordinate changes at stations whose stored boxes are 2 % of their segment."""
    heights = ((-.375, .25, .125), (-.375, .375, -.25), (.5, .25, -.25))
    sheet = NurbsSurface(2, 2, knots(2), knots(2), tuple(
        tuple((x, y, z) for y, z in zip((0., .5, 1.), row)) for x, row in zip((0., .5, 1.), heights)))
    wall = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, .25, -1.), (x, .25, .25)) for x in (1., .75, .25)),
                        ((1., 1.), (.5, .5), (1., 1.)))
    return sheet, wall


def wall_and_sheet():
    return sheet_and_wall()[::-1]


def bow_and_bulkhead():
    """The curve ends in a corner of the bow; both of its ends lie on edges."""
    from anygeometry.bow_example import bow_two_patch
    return bow_two_patch()[0], NurbsSurface(2, 1, knots(2), knots(1), tuple(
        ((x, y, -1.), (x, y, 3.)) for x, y in ((16.5, 0.), (17.5, 3.), (16.5, 7.))))


PAIRS = (sheet_and_wall, wall_and_sheet, bow_and_bulkhead)
_KNOWN = {}


def known(pair):
    """The curve and its exact counterpart, once for all tests."""
    if pair not in _KNOWN:
        first, second = pair()
        result = query_nurbs_surface_intersection(first, second, tolerances=TolerancePolicy())
        assert result.status is IntersectionStatus.CERTIFIED, result.reason
        owner = NurbsIntersectionCurve.from_result(result, 0)
        assert owner.segments[0][0] == 'generic'
        _KNOWN[pair] = first, second, owner, Exact(owner, first, second)
    return _KNOWN[pair]


def compare(owner, exact, domain, stations):
    """The largest relative error of ``derivative``, ``chart_derivative`` and ``chart_derivative_witness``."""
    worst = [0., 0., 0.]
    with intersection_curve_operation():
        for t in stations:
            *charts, world = exact.expected(domain, t)
            for support, chart in enumerate(charts):
                curve = NurbsSurfaceIntersectionCurve(owner, domain=domain, chart_support=support)
                worst = list(map(max, worst, (off(curve.derivative(t), world), off(curve.chart_derivative(t), chart),
                                              off(curve.chart_derivative_witness(t), chart))))
    return worst


RIGHT = (1e-15, 1e-15, 1e-11)


@pytest.mark.parametrize('pair', PAIRS)
@pytest.mark.parametrize('domain', ((0, 1), (1, 0)))
def test_derivatives_are_those_of_the_exact_curve(pair, domain):
    _, _, owner, exact = known(pair)
    n = len(owner.segments)
    inside = [(i+z)/n for i in range(n) for z in (.3, .9)]
    assert np.less(compare(owner, exact, domain, inside), RIGHT).all()


@pytest.mark.parametrize('pair', PAIRS)
def test_ends_and_joints_use_a_segment_of_the_curve(pair):
    """An edge may stop at any station. The next segment has another speed, and is not on the edge.

    At a joint inside the curve every derivative is that of the same segment, the later one of the stored curve.
    """
    _, _, owner, exact = known(pair)
    n = len(owner.segments)
    for joint in {1, n//2, n-1}:
        middle = Q(joint, n)
        for domain in ((0, middle), (middle, 1), (middle, 0), (1, middle)):
            assert np.less(compare(owner, exact, domain, (0., 1.)), RIGHT).all(), domain
    # The joints of these pieces are at 1/2, which float64 holds.
    for joint in {1, n//2, n-1}:
        k = min(joint, n-joint)
        for domain in ((Q(joint-k, n), Q(joint+k, n)), (Q(joint+k, n), Q(joint-k, n))):
            assert np.less(compare(owner, exact, domain, (.5,)), RIGHT).all(), domain


@pytest.mark.parametrize('pair', PAIRS)
def test_a_rounded_station_is_the_station(pair):
    """``breakpoints`` gives rounded stations. The side of the joint must not depend on the way they were rounded."""
    _, _, owner, exact = known(pair)
    n = len(owner.segments)
    below = 0
    with intersection_curve_operation():
        for domain in ((0, 1), (1, 0), (0, Q(n-1, n))):
            for support in (0, 1):
                curve = NurbsSurfaceIntersectionCurve(owner, domain=domain, chart_support=support)
                a, b = curve.domain
                stations = [(Q(k, n)-a)/(b-a) for k in range(1, n)]
                stations = sorted(t for t in stations if 0 < t < 1)
                assert curve.breakpoints() == tuple(map(float, stations)) or domain == (1, 0)
                for t in stations:
                    below += Q(float(t)) < t
                    *charts, world = exact.expected(domain, t)
                    for given in (t, float(t)):
                        assert off(curve.derivative(given), world) < 1e-15
                        assert off(curve.chart_derivative(given), charts[support]) < 1e-15
                        assert off(curve.chart_derivative_witness(given), charts[support]) < 1e-11
                    before = np.nextafter(float(t), 0.)     # any other number is itself
                    assert off(curve.derivative(before), exact.expected(domain, before)[2]) < 1e-15
    assert below or n < 3


@pytest.mark.parametrize('pair', (sheet_and_wall, bow_and_bulkhead))
def test_an_end_of_a_piece_is_not_the_station_beside_it(pair):
    """A station can be so near an end of the piece that its rounded value is 0 or 1. The end keeps its own segment."""
    _, _, owner, exact = known(pair)
    station = Q(1, len(owner.segments))
    for domain, t in (((1, station-Q(1, 1 << 60)), 1.), ((0, station+Q(1, 1 << 60)), 1.),
                      ((station-Q(1, 1 << 1080), 1), 0.), ((station+Q(1, 1 << 1080), 0), 0.)):
        assert np.less(compare(owner, exact, domain, (t,)), RIGHT).all(), domain


def test_the_witness_keeps_the_sign_of_zero():
    """A rate that is exactly zero needs no other rounding: it is the product of the rate and the piece, as before."""
    flat, wall = (NurbsSurface(1, 1, knots(1), knots(1), points) for points in (
        (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., 0.))),
        (((0., .5, -1.), (0., .5, 1.)), ((1., .5, -1.), (1., .5, 1.)))))
    result = query_nurbs_surface_intersection(flat, wall, tolerances=TolerancePolicy())
    curve = NurbsSurfaceIntersectionCurve(NurbsIntersectionCurve.from_result(result, 0), domain=(1, 0))
    found = curve.chart_derivative_witness(.3)
    assert abs(found[0]) == 1. and found[1] == 0. and np.signbit(found[1])


def test_the_witness_answers_on_a_chart_with_a_very_wide_knot_range():
    """Rates are judged in the parameters in which they are published, not in the knots of the surface."""
    sheet, wall = sheet_and_wall()
    wide = NurbsSurface(2, 1, (-2.**40,)*3+(2.**40,)*3, knots(1), wall.controls, wall.weights)
    result = query_nurbs_surface_intersection(sheet, wide, tolerances=TolerancePolicy())
    assert result.status is IntersectionStatus.CERTIFIED, result.reason
    curve = NurbsSurfaceIntersectionCurve(NurbsIntersectionCurve.from_result(result, 0), chart_support=1)
    stations = (np.arange(31)+1.)/32
    with intersection_curve_operation():
        np.testing.assert_allclose(curve.chart_derivative_witness(stations), curve.chart_derivative(stations), rtol=1e-11)


@pytest.mark.parametrize('swap', (False, True))
def test_the_witness_answers_beside_a_near_tangency(swap):
    """Two sheets with one chart, whose curve v*v+v/2**14 = u*u/2+1/2**24 starts almost where they touch."""
    def height(i, j):
        return j//2+j*2.**-15-i//2*.5-2.**-24
    sheets = [NurbsSurface(2, 2, knots(2), knots(2), tuple(tuple((i/2, j/2, z(i, j)) for j in range(3)) for i in range(3)))
              for z in (lambda i, j: 0., height)][::-1 if swap else 1]
    result = query_nurbs_surface_intersection(*sheets, tolerances=TolerancePolicy())
    assert result.status is IntersectionStatus.CERTIFIED and result.algorithm != 'generic-atlas'
    curve = NurbsSurfaceIntersectionCurve(NurbsIntersectionCurve.from_result(result, 0))
    assert len(curve.owner.segments) == 1
    stations = np.array([0., 1e-5, 1e-4, 1e-3, .3, 1.])
    with intersection_curve_operation():
        found = curve.chart_derivative_witness(stations)
        np.testing.assert_allclose(found, curve.chart_derivative(stations), rtol=1e-11, atol=1e-20)
        first, last = curve.chart(np.array([0., 1.]))[:, 0]
    # u runs evenly from edge to edge; the slope follows from the equation above.
    direction = np.sign(last-first)
    u = stations if direction > 0 else 1.-stations
    v = (np.sqrt(2.**-28+2.*u*u+2.**-22)-2.**-14)/2.
    np.testing.assert_allclose(found, direction*np.stack((np.ones(6), u/(2.*v+2.**-14)), 1), rtol=1e-10)


@pytest.mark.parametrize('swap', (False, True))
@pytest.mark.parametrize('exponent, shear', ((28, 0.), (45, 0.), (16, 16.)))
def test_derivatives_at_ends_beside_a_near_tangency(exponent, shear, swap):
    """v*v+eps*v = z(u) on two sheets with one chart: 3*eps*eps at u=0 and 0 at u=1. The shear is added to both.

    The point is only found in many steps, and with the shear the world rate is less certain than those of the charts.
    """
    eps = 2.**-exponent
    along, across = (3*eps**2, eps/8, .125, eps/8, 0.), (0., eps/2, 1.+eps)
    sheets = [NurbsSurface(4, 2, knots(4), knots(2), tuple(
        tuple((i/4, j/2, z(i, j)+shear*(j/2+i/8)) for j in range(3)) for i in range(5)))
        for z in (lambda i, j: along[i], lambda i, j: across[j])][::-1 if swap else 1]
    result = query_nurbs_surface_intersection(*sheets, tolerances=TolerancePolicy())
    assert result.status is IntersectionStatus.CERTIFIED, result.reason
    owner = NurbsIntersectionCurve.from_result(result, 0)
    assert len(owner.segments) == 1 and owner.segments[0][0] != 'generic'
    with intersection_curve_operation():
        first, last = NurbsSurfaceIntersectionCurve(owner).chart(np.array([0., 1.]))[:, 0]
        way = np.sign(last-first)
        for u, slope, rise in ((0., (.5-12*eps)/math.sqrt(13), eps/2-12*eps**2), (1., -.5, -eps/2)):
            t = u if way > 0 else 1.-u
            for support in (0, 1):
                curve = NurbsSurfaceIntersectionCurve(owner, chart_support=support)
                for found in (curve.chart_derivative(t), curve.chart_derivative_witness(t)):
                    np.testing.assert_allclose(found, (way, way*slope), rtol=1e-12)
            np.testing.assert_allclose(curve.derivative(t), (way, way*slope, way*(rise+shear*(slope+.5))),
                                       rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('swap', (False, True))
def test_a_steep_curve_is_contracted_as_far_as_its_world_rate_needs(swap):
    """v*v+eps*v = z(u) again, on sheets so long across u that the last bits of v show in the world rate."""
    eps, size = 9*2.**-31, 2.**25
    along, across = (3*eps**2, eps/8, .125, eps/8, 0.), (0., eps/2, 1.+eps)
    sheets = [NurbsSurface(4, 2, knots(4), knots(2), tuple(
        tuple((i/4, size*(j/2+i/8), size*z(i, j)) for j in range(3)) for i in range(5)))
        for z in (lambda i, j: along[i], lambda i, j: across[j])][::-1 if swap else 1]
    result = query_nurbs_surface_intersection(*sheets, tolerances=TolerancePolicy())
    assert result.status is IntersectionStatus.CERTIFIED, result.reason
    curve = NurbsSurfaceIntersectionCurve(NurbsIntersectionCurve.from_result(result, 0))
    with intersection_curve_operation():
        way = np.sign(curve.chart_derivative(.5)[0])
        found = curve.derivative(1. if way > 0 else 0.)
    np.testing.assert_allclose(found, (way, 0., -way*size*eps/2), rtol=1e-12, atol=1e-12)


def test_the_witness_of_a_piece_is_rounded_once():
    """At the bottom of the float64 range a second rounding could double the rate, or make one out of nothing."""
    _, _, owner, exact = known(sheet_and_wall)
    for size in (Q(1, 1 << 1074), Q(1, 1 << 1060), Q(1, 3)):
        for share in (Q(1, 5), Q(1), Q(13, 8)):
            domain = (0, size*share/len(owner.segments))
            for support in (0, 1):
                curve = NurbsSurfaceIntersectionCurve(owner, domain=domain, chart_support=support)
                wanted = [float(x) for x in exact.expected(domain, 0)[support]]
                with intersection_curve_operation():
                    np.testing.assert_allclose(curve.chart_derivative(0.), wanted, rtol=1e-15, atol=0.)
                    try:
                        found = curve.chart_derivative_witness(0.)
                    except GeometryError as error:          # it may refuse, but not answer something else
                        assert size*share < Q(1, 1 << 1074) and 'not representable' in str(error)
                    else:
                        np.testing.assert_allclose(found, wanted, rtol=1e-13, atol=1e-13*max(map(abs, wanted)))


@pytest.mark.parametrize('pair', PAIRS)
def test_a_loaded_curve_has_the_same_derivatives(pair):
    _, _, owner, exact = known(pair)
    loaded = decode_curve(json.loads(json.dumps(encode_curve(owner))))
    stations = np.array([0., .15, .62, 1.])
    assert np.less(compare(loaded, exact, (0, 1), stations), RIGHT).all()
    for method in ('derivative', 'chart_derivative', 'chart_derivative_witness'):
        assert (getattr(NurbsSurfaceIntersectionCurve(loaded), method)(stations)
                == getattr(NurbsSurfaceIntersectionCurve(owner), method)(stations)).all()


@pytest.mark.parametrize('pair', PAIRS)
def test_derivative_intervals_hold_the_exact_value(pair):
    first, second, owner, exact = known(pair)
    n = len(owner.segments)
    shape = owner.prepare(first=first, second=second, tolerances=TolerancePolicy()).shape()
    slack = Q(1, 1 << 150)                                  # of the exact values themselves
    for i in range(n):
        t = (i+Q(1, 3))/n
        wanted = exact.expected((0, 1), t)
        bound, = shape.enclose(t, t)
        stated = bound.first_chart_derivative, bound.second_chart_derivative, bound.world_derivative
        for intervals in (stated, shape._rates(t)):
            assert all(x.lo-slack <= y <= x.hi+slack for row, values in zip(intervals, wanted)
                       for x, y in zip(row, values))
        for row in shape._rates(t):
            assert max(x.width for x in row) <= max(abs(x.mid) for x in row)/(1 << 60)


@pytest.mark.parametrize('pair', PAIRS)
def test_rates_integrate_to_the_distance_travelled(pair):
    """No exact curve is needed here: Gauss sums over a segment against the points at its two ends."""
    first, _, owner, _ = known(pair)
    n = len(owner.segments)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    curve = NurbsSurfaceIntersectionCurve(owner).for_support(first)
    with intersection_curve_operation():
        for i in range(n):
            t = (i+(nodes+1)/2)/n
            ends = curve.chart(np.array([i/n, (i+1)/n]))
            for rates in (curve.chart_derivative(t), curve.chart_derivative_witness(t)):
                assert np.linalg.norm(weights @ rates/(2*n)-(ends[1]-ends[0])) < 2e-9    # the points are within 1e-9


def test_a_derivative_that_is_not_known_closely_is_refused():
    """The middle of a wide interval is no value: 2**-40 of the largest rate is the most it may be unsure."""
    from anygeometry.nurbs_surface_intersection._curve_bounds import known_rate
    from anygeometry.nurbs_surface_intersection._intervals import Interval
    from anygeometry.nurbs_surface_intersection._source import NurbsSurfaceIntersectionRefused
    narrow, wide, zero = Interval(1, 1+Q(1, 1 << 41)), Interval(1, 1+Q(1, 1 << 30)), Interval(0)
    for row in ((narrow, zero), (zero, zero), (zero, Interval(0, Q(1, 1 << 41)), narrow)):
        assert known_rate(row) is row
    for row in ((wide, zero), (narrow, wide), (Interval(-1, 1), zero)):
        with pytest.raises(NurbsSurfaceIntersectionRefused, match='not known closely enough'):
            known_rate(row)
