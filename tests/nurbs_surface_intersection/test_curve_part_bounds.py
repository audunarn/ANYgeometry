"""Boxes of the chart curve and its derivative over a part of one segment, against the exact curve.

``Exact`` (see test_curve_derivative.py) solves the two surface equations in rational numbers of its own; no root
search, box or derivative of the library is used for the expected values.
"""
from dataclasses import replace
from fractions import Fraction as Q
import random

import pytest

from anygeometry import GeometryError
from anygeometry.nurbs import NurbsSurface
from anygeometry.nurbs_surface_intersection import (
    IntersectionStatus, NurbsIntersectionCurve, query_nurbs_surface_intersection)
from anygeometry.tolerance import TolerancePolicy
from test_curve_derivative import Exact, bow_and_bulkhead, knots, sheet_and_wall

SLACK = Q(1, 1 << 150)                                      # of the exact values themselves


class Curve(Exact):
    """Also for the scalar route, and with the chart points."""

    def __init__(self, curve, first, second):
        super().__init__(curve, first, second)
        self.start = [Q(r[0]) for s in (first, second) for r in (s.u_range, s.v_range)]
        self.segments = tuple(self.general(s) if s[0] == 'scalar' else s for s in self.segments)

    @staticmethod
    def general(segment):
        """A scalar segment in the form of a general one: both charts have the same parameters."""
        _, u, v, _, _, slicing, roots = segment

        def station(root, end):
            _, axis, value, lo, hi, *_ = root
            box = [None, None]
            box[axis], box[1-axis] = (Q(value), Q(value)), (Q(lo), Q(hi))
            return None, axis, Q(value), tuple(box)*2, 1-end
        return 'scalar', (u, v)*2, None, slicing, None, tuple(station(r, end) for end, r in enumerate(roots))

    def at(self, domain, t):
        """Both chart points and both chart derivatives in the parameter of the piece ``domain``."""
        a, b = (Q(x)*len(self.segments) for x in domain)
        at = a+(b-a)*Q(t)
        i = min(int(at), len(self.segments)-1)
        if at == i and at == max(a, b):
            i -= 1
        free = self.segments[i][3]
        start, end = self.station(i, 0), self.station(i, 1)
        x = self.point([p+(q-p)*(at-i) for p, q in zip(start, end)], free,
                       start[free]+(end[free]-start[free])*(at-i), self.spans(i))
        ranges = self.surfaces[0].ranges+self.surfaces[1].ranges
        chart = [(x-s)/r for x, s, r in zip(x, self.start, ranges)]
        return (chart[:2], chart[2:]), self.expected(domain, t)[:2]


def corner_deck():
    """The curve ends on two edges at both ends."""
    from anygeometry.bow_example import bow_two_patch
    return bow_two_patch()[0], NurbsSurface(1, 2, knots(1), knots(2), tuple(
        ((x, 0., 2.6), (x, 3.5, 2.6), (x, 7., 2.4)) for x in (15., 21.)))


def arch_and_floor():
    """Two curves with three segments each, mirror images of each other."""
    arch = NurbsSurface(2, 2, knots(2), knots(2), tuple(
        tuple((x, y, z+.1*(y == .5)) for y in (0., .5, 1.)) for x, z in ((0., 0.), (.5, 1.), (1., 0.))))
    floor = NurbsSurface(2, 1, knots(2), knots(1), tuple(
        ((x, -.5, z), (x, 1.5, z+.05)) for x, z in ((0., .2), (.5, .3), (1., .2))))
    return arch, floor


def tunnel():
    """A closed curve of the general route."""
    hill = NurbsSurface(2, 2, knots(2), knots(2), tuple(
        tuple((x, y, 2.*(x == y == .5)) for y in (0., .5, 1.)) for x in (0., .5, 1.)))
    lid = NurbsSurface(1, 1, knots(1), knots(1), (((-.2, -.2, .2), (-.2, 1.2, .24)), ((1.2, -.2, .28), (1.2, 1.2, .2))))
    return hill, lid


SQUARE = 1., -1., 1.


def scalar_pair(*heights):
    return tuple(NurbsSurface(2, 2, knots(2), knots(2), tuple(tuple(
        (float(i-1), float(j-1), z(i, j)) for j in range(3)) for i in range(3))) for z in heights)


def scalar_circle():
    return scalar_pair(lambda i, j: SQUARE[i]+SQUARE[j], lambda i, j: 2.*(SQUARE[i]+SQUARE[j])-.3)


def scalar_two():
    return scalar_pair(lambda i, j: SQUARE[i]+SQUARE[j], lambda i, j: 2.*SQUARE[i]+SQUARE[j]+.05*(j-1)-.3)


def scalar_other_ranges():
    """The second chart is a part of its surface and runs backwards in u."""
    first, second = scalar_two()
    return first, replace(second, u_range=(1., .125))


def bulkhead_other_ranges():
    """Parts of both surfaces: the curve ends on their new edges."""
    first, second = bow_and_bulkhead()
    return replace(first, v_range=(.8, .1)), replace(second, u_range=(.1, .95))


PAIRS = {'bulkhead': (bow_and_bulkhead, 0), 'corner deck': (corner_deck, 0), 'joints change direction': (sheet_and_wall, 0),
         'first of two': (arch_and_floor, 0), 'second of two': (arch_and_floor, 1), 'closed': (tunnel, 0),
         'scalar': (scalar_circle, 0), 'first of two scalar': (scalar_two, 0), 'second of two scalar': (scalar_two, 1),
         'scalar, other ranges': (scalar_other_ranges, 0), 'other ranges': (bulkhead_other_ranges, 0)}
CASES = [(name, swap) for name in PAIRS for swap in (False, True)]
_KNOWN = {}


def known(name, swap):
    """The curve with its supports and its exact counterpart, once for all tests."""
    if (name, swap) not in _KNOWN:
        make, index = PAIRS[name]
        first, second = make()[::-1] if swap else make()
        result = query_nurbs_surface_intersection(first, second, tolerances=TolerancePolicy())
        assert result.status is IntersectionStatus.CERTIFIED, result.reason
        owner = NurbsIntersectionCurve.from_result(result, index)
        assert owner.segments[0][0] == ('scalar' if 'scalar' in name else 'generic')
        assert owner.closed == (name in ('closed', 'scalar'))
        _KNOWN[name, swap] = first, second, owner, Curve(owner, first, second)
    return _KNOWN[name, swap]


def shape_of(first, second, owner, check=None):
    return owner.prepare(first=first, second=second, tolerances=TolerancePolicy(), cancellation_check=check).shape()


def parts(owner, seed):
    """Random parts of some segments, in the owner's parameter from 0 to 1: whole, large and small."""
    random.seed(seed)
    n = len(owner.segments)
    for i in sorted({0, n-1, *random.sample(range(n), min(n, 3))}):
        yield Q(i, n), Q(i+1, n), 1
        for size in (Q(1, 3), Q(1, 100)):
            at = Q(random.randrange(1000), 1000)*(1-size)
            yield (i+at)/n, (i+at+size)/n, size


def holds(box, values):
    return all(lo-SLACK <= y <= hi+SLACK for (lo, hi), y in zip(box, values, strict=True))


@pytest.mark.parametrize('name, swap', CASES)
def test_a_part_holds_the_exact_curve_and_its_derivative(name, swap):
    first, second, owner, exact = known(name, swap)
    whole = shape_of(first, second, owner)
    for lo, hi, size in parts(owner, name):
        seen = [exact.at((lo, hi), Q(k, 4)) for k in range(5)]                  # both ends are in it
        # the whole curve, the same reversed, and a piece of it that is a little longer than the part
        a, b = max(Q(0), lo-Q(1, 50)), min(Q(1), hi+Q(1, 70))
        for p, q in ((0, 1), (1, 0), (a, b), (b, a)):
            view = whole.subcurve(p, q)
            charts, rates = view._chart_part(*sorted(((lo-p)/(q-p), (hi-p)/(q-p))))
            for support in (0, 1):
                box, rate = charts[support], [(x.lo, x.hi) for x in rates[support]]
                for point, derivative in seen:
                    assert holds(box, point[support])
                    assert holds(rate, [d*(q-p)/(hi-lo) for d in derivative[support]])
                if size < 1:                                # and is not much larger than needed
                    reach = max(max(p[support][k] for p, _ in seen)-min(p[support][k] for p, _ in seen) for k in (0, 1))
                    assert max(y-x for x, y in box) <= 3*reach


@pytest.mark.parametrize('name, swap', CASES)
def test_a_single_point_is_known_closely(name, swap):
    first, second, owner, exact = known(name, swap)
    n = len(owner.segments)
    shape = shape_of(first, second, owner)
    for i in sorted({0, n//2, n-1}):
        for t in {Q(i, n), (i+Q(1, 3))/n, Q(i+1, n)}:
            charts, rates = shape._chart_part(t, t)
            for box, rate, point, derivative in zip(charts, rates, *exact.at((0, 1), t), strict=True):
                assert holds(box, point) and holds([(x.lo, x.hi) for x in rate], derivative)
                assert max(hi-lo for lo, hi in box) <= 1e-9
                assert max(x.width for x in rate) <= 1e-9*max(abs(x.mid) for x in rate)


def test_a_point_at_a_joint_has_the_rate_of_one_segment():
    """As for ``derivative``: of the next segment of the owner, at an end of the curve of the curve's own."""
    first, second, owner, exact = known('joints change direction', False)
    joint = Q(1, len(owner.segments))
    whole = shape_of(first, second, owner)
    for p, q in ((0, 1), (1, 0), (0, joint), (joint, 1), (joint, 0), (1, joint)):
        charts, rates = whole.subcurve(p, q)._chart_part(*((joint-p)/(q-p),)*2)
        points, derivatives = exact.at((p, q), (joint-p)/(q-p))
        for box, rate, point, derivative in zip(charts, rates, points, derivatives, strict=True):
            assert holds(box, point) and holds([(x.lo, x.hi) for x in rate], derivative)


def test_a_part_lies_in_one_segment():
    first, second, owner, _ = known('bulkhead', False)
    n = len(owner.segments)
    shape = shape_of(first, second, owner)
    for bad in ((Q(1, 2*n), Q(3, 2*n)), (0, 1), (Q(1, n)-Q(1, 1 << 200), Q(1, n)+Q(1, 1 << 200))):
        with pytest.raises(GeometryError, match='one segment'):
            shape._chart_part(*bad)
        with pytest.raises(GeometryError, match='one segment'):
            shape.subcurve(1, 0)._chart_part(*(1-x for x in bad[::-1]))
    with pytest.raises(GeometryError, match='reversed'):
        shape._chart_part(Q(1, 2*n), 0)
    for bad in ((-Q(1, 100), 0), (1, Q(101, 100))):
        with pytest.raises(GeometryError, match='leaves'):
            shape._chart_part(*bad)


@pytest.mark.parametrize('name', ('corner deck', 'scalar'))
def test_a_part_leaves_the_other_answers_alone(name):
    first, second, owner, _ = known(name, False)
    n = len(owner.segments)
    asked = [(Q(0), Q(1, 2)), (Q(1, 3*n), Q(1, 3*n)), (Q(1, n), Q(1, n))]

    def answers(shape):
        return [(shape.enclose(*x), shape._chart_bounds(*x), shape._world_bounds(*x), shape.chart(first, x[0]),
                 shape._rates(x[0])) for x in asked]
    fresh, used = (shape_of(first, second, owner) for _ in range(2))
    for i in range(n):
        used._chart_part(Q(i, n), Q(i+1, n))
        used._chart_part(Q(i, n), Q(i, n))
    assert answers(used) == answers(fresh)


@pytest.mark.parametrize('name', ('corner deck', 'scalar'))
def test_a_part_can_be_cancelled_and_asked_again(name):
    first, second, owner, _ = known(name, False)
    n = len(owner.segments)
    part = Q(1, 3*n), Q(1, 2*n)

    class Stop(Exception):
        pass
    left = [None]

    def check():
        if left[0] is not None:
            left[0] -= 1
            if left[0] < 0:
                raise Stop
    expected = shape_of(first, second, owner)._chart_part(*part)
    shape = shape_of(first, second, owner, check)
    stopped = 0
    for allowed in range(1000):
        left[0] = allowed
        try:
            found = shape._chart_part(*part)
            break
        except Stop:
            stopped += 1
    assert stopped > 5 and found == expected


@pytest.mark.parametrize('at', (0, 1))
def test_the_callers_check_may_ask_for_other_parts(at):
    """It runs before an answer is looked up and before it is given, and can empty the full cache there."""
    first, second, owner, _ = known('first of two scalar', False)
    calls = []

    def check():
        if armed and not calls.append(None) and len(calls) == at+1:
            shape._chart_part(0, Q(2049, 4096))
    armed = False
    shape = shape_of(first, second, owner, check)
    expected = shape._chart_part(0, Q(1, 2))
    for i in range(1, 2048):
        shape._chart_part(0, Q(i, 4096))
    armed = True
    assert shape._chart_part(0, Q(1, 2)) == expected
    assert len(calls) > at+1


# From main 81512e2d, before the query of a part was added: over the first half of the first segment and at one third
# of it, the first chart, its derivative and that of the world curve.
BEFORE = {
    'corner deck': (
        (0., 0.03183785375797888, 0.8929258709593931, 0.8981251339306948, 0.4196628040772937, 0.4698109459905223,
         0.06149602379698757, 0.07599281005265895, -1.0540047169903284, -0.829488791800775, 3.9531749989147182,
         4.5448281728738715, -0.06629069624336788, 0.05625614559467524),
        (0.02106289391335595, 0.021062893913355953, 0.8963546013109116, 0.8963546013109117, 0.44568686266825547,
         0.44568686266825547, 0.06669286405209006, 0.06669286405209006, -0.9588412944435722, -0.9588412944435722,
         4.23862154423745, 4.23862154423745, -0.006983833856277505, -0.006983833856277505)),
    'scalar': (
        (0.75, 0.7685660545034539, 0.5559016994374947, 0.6118033988749895, 0.46543484518588774, 0.9999999999999981,
         -2.2360679774997876, -2.2360679774997876, 0.9308696903717755, 1.9999999999999962, -4.472135954999575,
         -4.472135954999575, -1.0691303096282208, 1.1485284360276293),
        (0.7635231383473648, 0.763523138347365, 0.5745355992499929, 0.574535599249993, 0.6324555320336748,
         0.6324555320336748, -2.2360679774997876, -2.2360679774997876, 1.2649110640673495, 1.2649110640673495,
         -4.472135954999575, -4.472135954999575, 0., 0.))}


@pytest.mark.parametrize('name', sorted(BEFORE))
def test_the_public_enclosures_are_those_of_before(name):
    """As numbers, not as bits: the contraction starts from an inverse in float64, which may differ between computers."""
    first, second, owner, _ = known(name, False)
    n = len(owner.segments)
    shape = shape_of(first, second, owner)
    for part, wanted in zip(((Q(0), Q(1, 2*n)), (Q(1, 3*n), Q(1, 3*n))), BEFORE[name]):
        bound, = shape.enclose(*part)
        found = [v for row in bound.first_chart for v in row]
        found += [v for x in bound.first_chart_derivative+bound.world_derivative for v in (x.lo, x.hi)]
        assert [float(v) for v in found] == pytest.approx(wanted, rel=1e-12, abs=1e-12)
