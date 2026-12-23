"""A saved general-route curve proves itself from its own data (N3a)."""
from dataclasses import replace
from fractions import Fraction as Q
from importlib import import_module
import json
import math
import re

import pytest

from anygeometry import GeometryError, GeometryModel
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
from anygeometry.nurbs_surface_intersection import (
    IntersectionStatus, NurbsIntersectionCurve, NurbsSurfaceIntersectionCancelled,
    NurbsSurfaceIntersectionIntegrityError, SourceDefinition, _atlas, decode_curve, encode_curve,
    query_nurbs_surface_intersection)
from anygeometry.tolerance import TolerancePolicy

TEXT = r'this saved intersection curve cannot be proved from its own data \(.+\); compute the intersection again'
UNIT = (Q(0), Q(1))


def knots(degree, spans=1):
    return (0.,)*(degree+1)+tuple(i/spans for i in range(1, spans))+(1.,)*(degree+1)


def ruled(p, q, r, s):
    return NurbsSurface(1, 1, knots(1), knots(1), ((p, q), (r, s)))


def quarter_pipe():
    w = math.sqrt(.5)
    ring = ((1., 0.), (1., 1.), (0., 1.))
    return NurbsSurface(2, 1, knots(2), knots(1), tuple(tuple((2.+.7*x, 2.+.7*y, h) for h in (-3., 3.)) for x, y in ring),
                        ((1., 1.), (w, w), (1., 1.)))


def wavy_sheet():
    def height(s, t):
        return .5*(math.sin(3*s)+math.cos(2.5*t)-1)
    grid = [i/5 for i in range(6)]
    return NurbsSurface(3, 3, knots(3, 3), knots(3, 3), tuple(tuple(
        (4.*(s+.3*s*(1-s)*(.5+t)), 4.*(t+.3*t*(1-t)*s), height(s, t)) for t in grid) for s in grid))


def hump():
    return (NurbsSurface(2, 2, knots(2, 2), knots(2), tuple(tuple((x+.1*y, y, z*w) for y, w in ((0., 0.), (1., 2.), (2., 0.)))
                                                         for x, z in ((0., 0.), (1., 2.), (3., 2.), (4., 0.)))),
            ruled((-1., -1., .6), (-1., 5., .65), (5., -1., .7), (5., 5., .6)))


def arch_and_deck():
    """Two common curves: the deck cuts both legs of the arch."""
    arch = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, -1., z), (x+.1*z, 1., z))
                                                      for x, z in ((-1., 0.), (.1, 2.), (1., 0.))))
    deck = NurbsSurface(1, 2, knots(1), knots(2), tuple(tuple((x, y, z) for y, z in ((-.8, .4), (0., .5), (.8, .4)))
                                                      for x in (-2., 2.)))
    return arch, deck


PAIRS = {'open': lambda: (wavy_sheet(), quarter_pipe()), 'open swapped': lambda: (quarter_pipe(), wavy_sheet()),
         'closed': hump, 'two curves': arch_and_deck}
_computed = {}


def computed(name):
    if name not in _computed:
        first, second = PAIRS[name]()
        result = query_nurbs_surface_intersection(first, second, tolerances=TolerancePolicy())
        assert result.status is IntersectionStatus.CERTIFIED and result.algorithm == 'generic-atlas'
        _computed[name] = first, second, tuple(NurbsIntersectionCurve.from_result(result, i)
                                              for i in range(len(result.components)))
    return _computed[name]


def reload(curve, change=None):
    payload = json.loads(json.dumps(encode_curve(curve)))
    if change is not None:
        change(payload)
    return decode_curve(payload)


def as_v1(payload):
    """The file as earlier versions wrote it."""
    payload['schema'] = payload['schema'].replace('.v2', '.v1')
    for segment in payload['segments']:
        for end in segment[5]:
            del end[4:]
    del payload['anchor'][4:]


def prepare(curve, **settings):
    first, second = curve.first_source.rebuild(), curve.second_source.rebuild()
    return curve.prepare(first=first, second=second, tolerances=TolerancePolicy(), **settings)


def values(context):
    """Everything a consumer reads, at stations and between them."""
    n = context.domain[1]
    stations = sorted({Q(i) for i in range(int(n)+1)} | {n*Q(i, 9) for i in range(10)})
    points = tuple((p.witness, p.first_parameters, p.second_parameters, p.world_lo, p.world_hi)
                   for p in context.evaluate_many(stations))
    # By value: intervals compare by identity.
    bounds = tuple(tuple(tuple((x.lo, x.hi) if hasattr(x, 'lo') else x for x in value) for value in
                   (bound.world_lo, bound.world_hi, bound.world_derivative, bound.world_second_derivative,
                    bound.first_chart, bound.second_chart, bound.first_chart_derivative, bound.second_chart_derivative))
                   for a, b in zip(stations, stations[1:]) for bound in context.enclose(a, b))
    return points, bounds


def other_subdivision(monkeypatch):
    """A later engine that cuts cells at 7/16 instead of the middle."""
    split = _atlas._Surface.split

    def changed(self, box, axis=None):
        low, high = split(self, box, axis)
        k = next(k for k in range(2) if low[k] != high[k])
        if low[k][1] in self.knots[k]:
            return low, high
        at = box[k][0]+(box[k][1]-box[k][0])*Q(7, 16)
        low, high = list(box), list(box)
        low[k], high[k] = (box[k][0], at), (at, box[k][1])
        return tuple(low), tuple(high)
    monkeypatch.setattr(_atlas._Surface, 'split', changed)


# ---- what loads ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize('name', PAIRS)
def test_a_saved_curve_keeps_every_value_after_the_subdivision_changed(monkeypatch, name):
    first, second, curves = computed(name)
    before = [values(prepare(curve)) for curve in curves]
    saved = [json.dumps(encode_curve(curve)) for curve in curves]
    other_subdivision(monkeypatch)
    fresh = query_nurbs_surface_intersection(first, second, tolerances=TolerancePolicy())
    assert fresh.status is IntersectionStatus.CERTIFIED
    assert all(NurbsIntersectionCurve.from_result(fresh, i) not in curves for i in range(len(fresh.components)))
    for text, curve, expected in zip(saved, curves, before):
        restored = decode_curve(json.loads(text))
        assert restored == curve
        context = prepare(restored)
        assert context.domain == (0, len(curve.segments))
        assert values(context) == expected


def test_the_values_are_those_of_the_computed_result():
    """The points of the result itself, not only of its captured curve."""
    from anygeometry.nurbs_surface_intersection import evaluate_arcs
    first, second, curves = computed('open')
    result = query_nurbs_surface_intersection(first, second, tolerances=TolerancePolicy())
    requests = [(0, i, s) for i in range(len(curves[0].segments)) for s in (Q(0), Q(1, 3), Q(1))]
    direct = evaluate_arcs(result, requests, first=first, second=second, tolerances=TolerancePolicy())
    loaded = prepare(reload(curves[0])).evaluate_many([i+s for _, i, s in requests])
    assert [(p.witness, p.first_parameters, p.second_parameters) for p in loaded] == [
        (p.witness, p.first_parameters, p.second_parameters) for p in direct]


@pytest.mark.parametrize('name', ['open', 'closed'])
def test_a_piece_of_a_saved_curve_keeps_its_ends_after_the_subdivision_changed(monkeypatch, name):
    from anygeometry.nurbs_intersection_curve import intersection_curve_from_record, intersection_curve_record
    curve = NurbsSurfaceIntersectionCurve(computed(name)[2][0], (Q(1, 7), Q(5, 7)))
    ends, identity = curve.evaluate((0., .4, 1.)).tolist(), curve.point_identity(1)
    record = json.loads(json.dumps(intersection_curve_record(curve)))
    other_subdivision(monkeypatch)
    restored = intersection_curve_from_record(record)
    assert restored == curve and restored.point_identity(1) == identity
    assert restored.evaluate((0., .4, 1.)).tolist() == ends


def backwards(curve):
    def turned(end):
        return end[:4]+(1-end[4],)
    segments = tuple(s[:4]+(-s[4], (turned(s[5][1]), turned(s[5][0]))) for s in reversed(curve.segments))
    return replace(curve, segments=segments, branch_anchor=segments[0][5][0])


@pytest.mark.parametrize('name', PAIRS)
def test_a_file_may_state_the_curve_backwards(name):
    """The file states the direction (owner question 1)."""
    for curve in computed(name)[2]:
        n = len(curve.segments)
        stations = [n*Q(i, 9) for i in range(10)]
        forward = prepare(curve).evaluate_many(stations)
        turned = prepare(reload(backwards(curve))).evaluate_many([n-t for t in stations])
        for a, b in zip(forward, turned):
            assert max(abs(x-y) for x, y in zip(a.witness, b.witness)) <= 1e-14


@pytest.mark.parametrize('name', ['open', 'closed'])
def test_a_station_may_name_either_of_its_segments(name):
    """Both name the same exact point; only where the evaluation starts differs."""
    curve = computed(name)[2][0]
    for j in range(1, len(curve.segments)):
        old = curve.segments[j][5][0]
        try:
            other = prepare(moved(curve, j, old[:4]+(1-old[4],)))
        except NurbsSurfaceIntersectionIntegrityError as error:
            assert 'outside its segment' in str(error)
            continue
        a, b = other.evaluate(j).witness, prepare(curve).evaluate(j).witness
        assert max(abs(x-y) for x, y in zip(a, b)) <= 1e-14


@pytest.mark.parametrize('name', PAIRS)
def test_a_v1_file_of_the_general_route_still_loads_and_is_written_as_v2(name):
    for curve in computed(name)[2]:
        restored = reload(curve, as_v1)
        assert [s[:5] for s in restored.segments] == [s[:5] for s in curve.segments]
        assert [[e[:4] for e in s[5]] for s in restored.segments] == [[e[:4] for e in s[5]] for s in curve.segments]
        assert encode_curve(restored)['schema'] == 'anygeometry.nurbs-intersection-curve.v2'
        stations = [Q(i) for i in range(len(curve.segments)+1)]
        for old, new in zip(prepare(curve).evaluate_many(stations), prepare(restored).evaluate_many(stations)):
            assert max(abs(x-y) for x, y in zip(old.witness, new.witness)) <= 1e-14


def test_the_format_names():
    general = encode_curve(computed('open')[2][0])
    assert general['schema'] == 'anygeometry.nurbs-intersection-curve.v2'
    square = (1., -1., 1.)
    bowls = [NurbsSurface(2, 2, knots(2), knots(2), tuple(tuple(
        (i-1., j-1., square[i]+square[j]+k*(square[i]+square[j]-.25)) for j in range(3)) for i in range(3))) for k in (0, 1)]
    result = query_nurbs_surface_intersection(*bowls, tolerances=TolerancePolicy())
    scalar = NurbsIntersectionCurve.from_result(result)
    payload = encode_curve(scalar)
    assert payload['schema'] == 'anygeometry.nurbs-intersection-curve.v1' and scalar.segments[0][0] == 'scalar'
    assert decode_curve(json.loads(json.dumps(payload))) == scalar
    payload['schema'] = 'anygeometry.nurbs-intersection-curve.v2'
    with pytest.raises(GeometryError, match='unsupported curve encoding'):
        decode_curve(payload)


def test_loading_runs_no_query_and_cancels(monkeypatch):
    curve = reload(computed('open')[2][0])
    module = import_module('anygeometry.nurbs_surface_intersection.query')

    def refused(*args, **settings):
        raise AssertionError('a query ran')
    monkeypatch.setattr(module, 'query_nurbs_surface_intersection', refused)
    calls = []
    prepare(curve, cancellation_check=lambda: calls.append(1))
    assert len(calls) > len(curve.segments)
    for stop in (1, 2, len(calls)//2, len(calls)-1):
        count = []

        def check():
            count.append(1)
            return len(count) >= stop
        with pytest.raises(NurbsSurfaceIntersectionCancelled):
            prepare(curve, cancellation_check=check)
    own = NurbsSurfaceIntersectionIntegrityError('from the caller')
    count = []

    def fail():
        count.append(1)
        if len(count) > len(calls)//2:
            raise own
    with pytest.raises(NurbsSurfaceIntersectionIntegrityError) as caught:
        prepare(curve, cancellation_check=fail)
    assert caught.value is own


# ---- damage ----------------------------------------------------------------------------------------------------


def changed(curve, i, **fields):
    names = ('kind', 'knots', 'region', 'free', 'direction', 'ends')
    segment = dict(zip(names, curve.segments[i]))
    segment.update(fields)
    segments = list(curve.segments)
    segments[i] = tuple(segment[name] for name in names)
    return replace(curve, segments=tuple(segments))


def moved(curve, j, station):
    """Station ``j`` replaced everywhere it is stated."""
    old, made = curve.segments[j][5][0], curve
    for i, segment in enumerate(curve.segments):
        if old in segment[5]:
            made = changed(made, i, ends=tuple(station if end == old else end for end in segment[5]))
    return replace(made, branch_anchor=station) if curve.branch_anchor == old else made


def shifted(station, by, only=None):
    kind, k, value, native, *rest = station
    if only is None:
        value = value+by
    return (kind, k, value, tuple((a+by, b+by) if only in (None, m) else (a, b)
                                  for m, (a, b) in enumerate(native)), *rest)


def damaged(curve):
    s, n = curve.segments, len(curve.segments)
    yield 'one direction flipped', changed(curve, 1, direction=-s[1][4])
    yield 'one segment left out', replace(curve, segments=s[:1]+s[2:])
    yield 'two segments swapped', replace(curve, segments=s[:1]+(s[2], s[1])+s[3:])
    yield 'last segment left out', replace(curve, segments=s[:-1])
    yield 'closed flag changed', replace(curve, closed=not curve.closed)
    yield 'one station moved off the curve', moved(curve, 2, shifted(s[2][5][0], Q(1, 1000)))
    yield 'one box widened to the whole patch', changed(curve, 1, region=(UNIT,)*4)
    yield 'one box squeezed', changed(curve, 1, region=tuple(
        (a, b) if k == s[1][3] else (a+(b-a)*Q(7, 16), b-(b-a)*Q(7, 16)) for k, (a, b) in enumerate(s[1][2])))
    yield 'wrong free coordinate', changed(curve, 1, free=(s[1][3]+1) % 4)
    yield 'anchor of another station', replace(curve, branch_anchor=s[1][5][0])
    yield 'long fraction', moved(curve, 1, shifted(s[1][5][0], Q(1, 1 << 4096), only=(s[1][5][0][1]+1) % 4))
    yield 'number that is not a fraction', changed(curve, 1, region=((0., 1.),)+s[1][2][1:])
    for m in range(4):
        if m != s[2][5][0][1]:
            a, b = s[2][5][0][3][m]
            yield f'station box just misses its point in {m}', moved(
                curve, 2, shifted(s[2][5][0], b-a+Q(1, 1 << 46), only=m))
    if curve.closed:
        yield 'twice round: it passes its first station again', replace(curve, segments=s+s)
    else:
        yield 'end cut back to the first joint', replace(curve, segments=s[1:], branch_anchor=s[1][5][0])
        yield 'end cut back to the last joint', replace(curve, segments=s[:n-1])


@pytest.mark.parametrize('name', ['open', 'open swapped', 'closed'])
def test_damaged_data_is_refused_with_the_same_words(name):
    curve = computed(name)[2][0]
    assert len(curve.segments) > 3
    for what, bad in damaged(curve):
        assert bad != curve, what
        try:
            prepare(bad)
        except NurbsSurfaceIntersectionIntegrityError as error:
            assert re.fullmatch(TEXT, str(error)) and what.partition(': ')[2] in str(error), (what, str(error))
        else:
            pytest.fail(what+' was accepted')


def test_a_v1_file_whose_station_is_outside_its_segments_is_refused_while_reading():
    curve = moved(computed('open')[2][0], 2, shifted(computed('open')[2][0].segments[2][5][0], Q(40)))
    with pytest.raises(GeometryError, match=TEXT):
        reload(curve, as_v1)


def test_boxes_that_do_not_fit_the_knot_spans_are_refused():
    curve = computed('open')[2][0]
    domain = [tuple(sorted(map(Q, r))) for s in (curve.first_source, curve.second_source)
              for r in (s.rebuild().u_range, s.rebuild().v_range)]
    found = set()
    for i, (_, spans, region, free, _, _) in enumerate(curve.segments):
        for k, side in ((k, side) for k in range(4) for side in (0, 1)):
            inner = domain[k][0] < spans[k][side] < domain[k][1]
            if abs(region[k][side]-side) >= Q(1, 100) or not inner and k != free:
                continue
            by = Q(1, 1000)*(1 if side else -1)
            wide = tuple(tuple(Q(side)+by if (m, e) == (k, side) else x for e, x in enumerate(row))
                         for m, row in enumerate(region))
            with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='knot line' if inner and k != free else TEXT):
                prepare(changed(curve, i, region=wide))
            found.add((inner, k == free))
    assert {(True, True), (False, True)} <= found
    i, k = next((i, k) for i, s in enumerate(curve.segments) for k in range(4) if s[1][k] != domain[k])
    spans, region = curve.segments[i][1:3]
    low, high = spans[k]
    with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='knot spans'):
        prepare(changed(curve, i, knots=spans[:k]+((low, high+(high-low)/8),)+spans[k+1:],
                        region=region[:k]+(tuple(x*Q(8, 9) for x in region[k]),)+region[k+1:]))


# ---- files written by hand -------------------------------------------------------------------------------------


SMALL = Q(1, 1000)


def station(at, box, side=1):
    """``at`` = (coordinate, value); side 1: defined by the segment after it. Each box entry is an exact value ``(x,)`` or the middle of a small interval."""
    k, value = at[0], Q(at[1])
    native = tuple((Q(x[0]),)*2 if isinstance(x, tuple) else (Q(x)-SMALL, Q(x)+SMALL) for x in box)
    return ('graph-section', k, value, native[:k]+((value, value),)+native[k+1:], side)


def by_hand(first, second, *segments, closed=False):
    made = tuple(('generic', tuple(spans), tuple(tuple(map(Q, row)) for row in region), free, direction, ends)
                 for spans, region, free, direction, ends in segments)
    curve = NurbsIntersectionCurve(SourceDefinition.capture(first), SourceDefinition.capture(second),
                                   made[0][5][0], made, closed)
    return decode_curve(json.loads(json.dumps(encode_curve(curve))))


FLOOR = ruled((0., 0., 0.), (0., 1., 0.), (1., 0., 0.), (1., 1., 0.))


def wall_beside_the_edge(middle, skew=0.):
    """One segment whose box passes the floor's edge x = 1, for a wall that bulges towards it."""
    ends = (.85, .85+skew)
    wall = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, y, -.5), (x, y, .5))
                                                      for x, y in ((ends[0], .1), (middle, .5), (ends[1], .9))))
    return by_hand(FLOOR, wall, ((UNIT,)*4, ((Q(1, 2), Q(7, 5)), (Q(1, 20), Q(19, 20)), UNIT, (Q(3, 10), Q(7, 10))), 2, 1,
                                (station((2, 0), (ends[0], .1, 0, .5)), station((2, 1), (ends[1], .9, 1, .5), 0))))


def test_a_segment_box_may_pass_an_edge_only_while_the_curve_stays_inside():
    # The wall itself ends inside the floor, so its curve ends on the wall's edges; the floor's edge is only passed by
    # the proof box. The largest x is (0.85+middle)/2.
    for middle in (1., 1.1498):
        assert prepare(wall_beside_the_edge(middle)).domain == (0, 1)
    for middle in (1.1502, 1.25):                                       # 1.25: two real curves joined into one
        with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='leaves a surface'):
            prepare(wall_beside_the_edge(middle))
    with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='surface'):
        prepare(wall_beside_the_edge(1.15))                             # touches the edge
    with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='surface'):
        prepare(wall_beside_the_edge(1.05, .2))                         # one station is outside


def gutter_and_deck(shift=0., start=(0,)):
    """z = x**2 over 0 <= y <= 1 and a flat deck at z = 1/2: the curve x = sqrt(1/2) ends on two edges at both ends."""
    gutter = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, 0., z), (x, 1., z)) for x, z in ((0., 0.), (.5, 0.), (1., 1.))))
    deck = ruled((0., shift, .5), (0., 1., .5), (1., shift, .5), (1., 1., .5))
    x = math.sqrt(.5)
    region = ((Q(1, 2), Q(9, 10)), (Q(-1, 4), Q(5, 4)), (Q(1, 2), Q(9, 10)), UNIT)
    return by_hand(gutter, deck, ((UNIT,)*4, region, 3, 1,
                                  (station((3, 0), (x, start, x, 0)), station((3, 1), (x, (1,), x, 1), 0))))


def test_an_end_on_two_edges_is_proved_in_their_common_plane():
    context = prepare(gutter_and_deck())
    for point, y in zip(context.evaluate_many((0, 1)), (0., 1.)):
        assert point.witness == pytest.approx((math.sqrt(.5), y, .5), abs=1e-15)
    prepare(gutter_and_deck(start=0))           # the file states one edge; the other is found and proved
    # A gap of 1e-15 between the two edges, far below the box: the exact value is a false claim.
    for shift in (1e-15, -1e-15):
        with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='exact coordinate of station 0'):
            prepare(gutter_and_deck(shift))


def test_a_common_plane_proves_only_a_crossing_in_the_box():
    from anygeometry.nurbs_surface_intersection._section_points import meets_both
    from anygeometry.nurbs_surface_intersection._saved_curve import _Chain
    from anygeometry.nurbs_surface_intersection._source import Limits
    pair = _Chain(gutter_and_deck(), Limits(), lambda: None).graphs.pair(0)

    def proved(x, second=(3, 0), near=(Q(-1, 100), Q(1, 100))):
        box = ((x-Q(1, 100), x+Q(1, 100)), (Q(0), Q(0)), (x-Q(1, 100), x+Q(1, 100)), near)
        return meets_both(pair, box, box, (1, Q(0)), second)
    x = Q(math.sqrt(.5))
    assert proved(x)
    assert not proved(x-Q(1, 50)) and not proved(x+Q(1, 50))        # the edges cross outside the box
    assert not proved(x, near=(Q(1, 1000), Q(1, 100)))              # the value is outside the box
    assert not proved(x, second=(1, Q(0)))                          # the same coordinate twice says nothing


def test_an_exact_point_needs_no_common_plane():
    """The edge (3u, 3u**2, 3u**3) lies in no plane; at u = 1/2 a wall's edge meets it, or passes it by 2**-50."""
    from anygeometry.nurbs_surface_intersection._saved_curve import _Chain
    from anygeometry.nurbs_surface_intersection._section_points import meets_both
    from anygeometry.nurbs_surface_intersection._source import Limits
    twisted = NurbsSurface(3, 1, knots(3), knots(1), tuple(((x, y, z), (x, y+1., z)) for x, y, z in (
        (0., 0., 0.), (1., 0., 0.), (2., 1., 0.), (3., 3., 3.))))
    box = ((Q(2, 5), Q(3, 5)), (Q(0), Q(0)), (Q(2, 5), Q(3, 5)), (Q(-1, 100), Q(1, 100)))
    for gap in (0., 2.**-50):
        wall = ruled((1.5+gap, .75, 0.), (2.5, .75, 0.), (1.5+gap, .75, .75), (2.5, .75, .75))
        curve = by_hand(twisted, wall, ((UNIT,)*4, (UNIT,)*4, 0, 1, (station((1, 0), (.5, 0, .5, 0)),)*2))
        pair = _Chain(curve, Limits(), lambda: None).graphs.pair(0)
        assert meets_both(pair, box, box, (1, Q(0)), (3, Q(0))) == (not gap)


def ridge_and_wall(tilt, ends):
    """The roof z = -|x| with its ridge on a knot line, and a wall whose upper edge is z = tilt*x."""
    roof = NurbsSurface(1, 1, knots(1, 2), knots(1), tuple(((x, -.875, z), (x, 1.25, z))
                                                         for x, z in ((-1., -1.), (0., 0.), (1., -1.))))
    wall = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, y, -1.), (x, y, tilt*x))
                                                      for x, y in zip((ends[0], (ends[0]+ends[1])/2, ends[1]), (0., .5, 0.))))
    return roof, wall


def ridge_segment(tilt, ends, side, ridge=None):
    """The curve over one half of the roof, from the ridge outwards (side 1: x > 0)."""
    x0, x1 = map(Q, ends)

    def at(x):
        u = (x-x0)/(x1-x0)
        y = u*(1-u)
        return (1+x)/2, (y+Q(7, 8))/Q(17, 8), u, (1-abs(x))/(1+Q(tilt)*x)
    end, spans = (x1 if side else x0), ((Q(side, 2), Q(side+1, 2)), UNIT, UNIT, UNIT)
    centre, outer = at(Q(0)), at(end)
    s = abs(end)
    along = (centre[2]-Q(1, 20), Q(21, 20)) if side else (Q(-1, 20), centre[2]+Q(1, 20))
    region = ((0, s) if side else (1-s, 1), (Q(-1, 4), Q(5, 4)), along, (outer[3]-Q(1, 4), Q(5, 4)))
    ridge = ridge or station((0, Q(1, 2)), (0, centre[1], centre[2], (1,)))
    return spans, region, 0, 1 if side else -1, (ridge, station((0, outer[0]), (0, outer[1], (outer[2],), outer[3]), 0))


def test_an_end_where_an_edge_meets_a_knot_line_needs_nothing_across_it():
    # Upper edge steeper than the roof: across the ridge the roof is above the wall, and the curve ends there.
    ends = (-.25, .25)
    roof, wall = ridge_and_wall(1.5, ends)
    assert prepare(by_hand(roof, wall, ridge_segment(1.5, ends, 1))).domain == (0, 1)
    # Upper edge flat or slightly tilted: a second piece starts in the same point.
    for tilt in (0., .25):
        ends = (-.75, .75)
        roof, wall = ridge_and_wall(tilt, ends)
        for side in (0, 1):
            with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='go on across'):
                prepare(by_hand(roof, wall, ridge_segment(tilt, ends, side)))


def test_a_file_cannot_hold_a_surface_with_a_gap():
    """The proof goes across knot lines: the two sides of one must be the same edge."""
    payload = encode_curve(straight(WHOLE))
    floor = payload['first']
    floor[2] = [0., 0., .5, .5, 1., 1.]
    floor[4] = [floor[4][i] for i in (0, 0, 1, 1)]
    with pytest.raises(GeometryError, match='multiplicity'):
        prepare(decode_curve(payload))


def wall_beside_the_lower_edge(middle):
    wall = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, y, -.5), (x, y, .5)) for x, y in ((.15, .1), (middle, .5), (.15, .9))))
    return by_hand(FLOOR, wall, ((UNIT,)*4, ((Q(-2, 5), HALF), (Q(1, 20), Q(19, 20)), UNIT, (Q(3, 10), Q(7, 10))), 2, 1,
                                 (station((2, 0), (.15, .1, 0, .5)), station((2, 1), (.15, .9, 1, .5), 0))))


def test_a_curve_may_not_leave_over_a_lower_edge():
    assert prepare(wall_beside_the_lower_edge(-.1498)).evaluate(HALF).witness[0] == pytest.approx(1e-4)
    for middle in (-.1502, -.25):
        with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='segment 0 leaves a surface'):
            prepare(wall_beside_the_lower_edge(middle))


@pytest.mark.parametrize('by', ['knot line', 'edge'])
def test_two_pieces_that_meet_on_an_edge_are_not_one_curve(by):
    ends = (-.75, .75)
    roof, wall = ridge_and_wall(0., ends)
    middle = (Q(1, 4)+Q(7, 8))/Q(17, 8)                                  # y = 1/4 at u = 1/2
    joint = {'knot line': station((0, Q(1, 2)), (0, middle, .5, (1,))),
             'edge': station((3, 1), ((Q(1, 2),), middle, .5, 0))}[by]
    left, right = ridge_segment(0., ends, 0, joint), ridge_segment(0., ends, 1, joint)
    left = left[:3]+(1, (left[4][1][:4]+(1,), joint))
    with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='strictly inside|does not contain'):
        prepare(by_hand(roof, wall, left, right))


def straight(*rows, floor=FLOOR, first=1, bend=0., low=0., closed=False):
    """The line x = 1/2 over the floor, against an upright wall; rows are (from, to, direction, stations)."""
    wall = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, y, -.5), (x, y, .5))
                                                      for x, y in ((.5, low), (.5+bend, (1.+low)/2), (.5, 1.))))
    segments = []
    for i, (a, b, direction, stations) in enumerate(rows):
        a, b = Q(a), Q(b)
        ends = tuple(station((2, y), (.5, (y,) if y in (0, 1) and not low else y, 0, .5), first if i+j == 0 else 0)
                     for j, y in enumerate(map(Q, stations)))
        segments.append(((UNIT,)*4, ((Q(1, 4), Q(3, 4)), (a-Q(1, 4), b+Q(1, 4)), (a, b), (Q(1, 4), Q(3, 4))), 2, direction, ends))
    return by_hand(floor, wall, *segments, closed=closed)


HALF = Q(1, 2)
WHOLE = (0, 1, 1, (0, 1))


def bulge(*stations):
    """x = 0.85 + 0.3 s (1-s): the section x = 0.90625 meets the wall at s = 1/4 and at s = 3/4."""
    wall = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, y, -.5), (x, y, .5)) for x, y in ((.85, .1), (1., .5), (.85, .9))))
    return by_hand(FLOOR, wall, ((UNIT,)*4, ((HALF, Q(7, 5)), (Q(1, 20), Q(19, 20)), UNIT, (Q(3, 10), Q(7, 10))), 2, 1, stations))


def test_the_straight_line_loads():
    assert prepare(straight(WHOLE)).evaluate(HALF).witness == pytest.approx((.5, .5, 0.))
    assert prepare(straight((0, HALF, 1, (0, HALF)), (HALF, 1, 1, (HALF, 1)))).domain == (0, 2)


CLAIMS = {
    'the stations of segment 0 are not in order': lambda: straight((0, 1, -1, (0, 1))),
    'segment 0 does not contain its stations': lambda: _short_of_its_joint(),
    'station 0 names no segment': lambda: straight(WHOLE, first=0),
    'station 1 is outside its segment': lambda: straight((0, Q(2, 5), 1, (0, HALF)), (HALF, 1, 1, (HALF, 1))),
    'the direction changes at joint 1': lambda: straight((0, HALF, 1, (0, HALF)), (0, HALF, -1, (HALF, 0))),
    'its end is not on an edge of a surface': lambda: straight((0, HALF, 1, (0, HALF))),
    'its start is not on an edge of a surface': lambda: straight((HALF, 1, 1, (HALF, 1))),
    'its start is not separated from an edge or a knot line': lambda: straight(WHOLE, low=1e-40),
    'it does not leave the surfaces at its end': lambda: _touching_end(),
    'station 1 is not proved to be one point': lambda: bulge(
        station((2, 0), (.85, .1, 0, .5)),
        ('graph-section', 0, Q(29, 32), ((Q(29, 32),)*2, (Q(1, 5), Q(4, 5)), (Q(1, 5), Q(4, 5)), (Q(2, 5), Q(3, 5))), 0)),
    'segments 0 and 1 do not share a station': lambda: straight((0, HALF, 1, (0, HALF)), (0, 1, 1, (Q(1, 4), 1))),
    'it does not return to its first station': lambda: straight(WHOLE, closed=True),
    'segment 0 is not proved to be one curve in its box': lambda: changed(straight(WHOLE), 0, region=(
        (Q(5, 8), Q(3, 4)), (Q(-1, 4), Q(5, 4)), UNIT, (Q(1, 4), Q(3, 4)))),
    'segment 0 leaves a surface along its free coordinate': lambda: changed(straight(WHOLE), 0, region=(
        (Q(1, 4), Q(3, 4)), (Q(-1, 4), Q(5, 4)), (Q(0), Q(9, 8)), (Q(1, 4), Q(3, 4)))),
    'it does not say whether it is closed': lambda: replace(straight(WHOLE), closed=0),
    'its anchor is not its first station': lambda: replace(straight(WHOLE), branch_anchor=straight(WHOLE).segments[0][5][1]),
}


def _short_of_its_joint():
    """Segment 0 ends at s = 2/5; the joint at s = 1/2 is a proved point of segment 1."""
    curve = straight((0, Q(2, 5), 1, (0, HALF)), (HALF, 1, 1, (HALF, 1)))
    joint = curve.segments[1][5][0]
    return moved(curve, 1, joint[:4]+(1,))


def _touching_end():
    """The wall's curve touches the floor's edge x = 1 at s = 1/2. It goes on there."""
    wall = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, y, -.5), (x, y, .5))
                                                      for x, y in ((.75, .125), (1.25, .5), (.75, .875))))
    return by_hand(FLOOR, wall, ((UNIT,)*4, ((HALF, Q(3, 2)), (Q(0), Q(9, 10)), (Q(0), HALF), (Q(1, 4), Q(3, 4))), 2, 1,
                                (station((2, 0), (.75, .125, 0, .5)), station((2, HALF), ((1,), (HALF,), 0, .5), 0))))


@pytest.mark.parametrize('reason', CLAIMS)
def test_each_false_claim_is_named(reason):
    with pytest.raises(NurbsSurfaceIntersectionIntegrityError) as caught:
        prepare(CLAIMS[reason]())
    assert str(caught.value) == ('this saved intersection curve cannot be proved from its own data ('+reason+'); '
                                 'compute the intersection again')


MALFORMED = {
    'a value is not a fraction': dict(region=((.25, Q(3, 4)),)),
    'a box does not have four intervals': dict(region=(UNIT,)*3),
    'an interval is reversed': dict(region=((Q(3, 4), Q(1, 4)), UNIT, UNIT, UNIT)),
    'a segment is malformed': None,
    'a knot span is empty': dict(knots=((Q(0), Q(0)), UNIT, UNIT, UNIT)),
    'a segment has no free coordinate': dict(free=4),
    "a segment's free interval is empty": dict(region=(UNIT, UNIT, (Q(1), Q(1)), UNIT)),
    'a segment has no direction': dict(direction=0),
    'a segment does not have two ends': dict(ends=()),
}


@pytest.mark.parametrize('version', ['.v1', '.v2'])
@pytest.mark.parametrize('reason', MALFORMED)
def test_a_malformed_segment_is_named_in_both_formats(reason, version):
    curve = straight(WHOLE)
    if MALFORMED[reason] is None:
        curve = replace(curve, segments=(curve.segments[0][:5],))
    else:
        fields = dict(MALFORMED[reason])
        if reason == 'a value is not a fraction':
            fields['region'] += curve.segments[0][2][1:]
        curve = changed(curve, 0, **fields)
    with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match=re.escape('('+reason+')')):
        payload = json.loads(json.dumps(encode_curve(curve)))
        if version == '.v1':
            payload['schema'] = payload['schema'].replace('.v2', '.v1')
            for segment in payload['segments']:
                for end in segment[5] if len(segment) == 6 else ():
                    del end[4:]
        prepare(decode_curve(payload))


@pytest.mark.parametrize('reason, change', [
    ('a station is malformed', lambda s: s[:4]), ('a station has no coordinate', lambda s: s[:1]+(4,)+s[2:]),
    ("a station's box differs from its value", lambda s: s[:2]+(Q(1, 8),)+s[3:]),
    ('a station does not name its segment', lambda s: s[:4]+(2,)),
    ('a fraction is longer than 4096 bits', lambda s: s[:2]+(Q(1, 1 << 4096),)+s[3:])])
def test_a_malformed_station_is_named(reason, change):
    curve = straight(WHOLE)
    first, last = curve.segments[0][5]
    with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match=re.escape('('+reason+')')):
        prepare(changed(curve, 0, ends=(change(first), last)))


@pytest.mark.parametrize('segments', [[], {'rational': ['1', '2']}, 3, None, [['generic']], {'rational': ['1', '0']},
                                      {'rational': ['x', '1']}, {'rational': ['1']}, {'rational': [math.inf, 1]}, 'nested'])
@pytest.mark.parametrize('version', [1, 2])
def test_text_that_is_no_curve_gives_a_typed_error(segments, version):
    if segments == 'nested':
        segments = []
        for _ in range(5000):
            segments = [segments]
    payload = encode_curve(computed('open')[2][0])      # a pair whose query is complete
    payload.update(schema=payload['schema'][:-1]+str(version), segments=segments)
    with pytest.raises(GeometryError):
        prepare(decode_curve(payload))


def test_the_work_is_limited():
    from types import SimpleNamespace
    curve = straight((0, HALF, 1, (0, HALF)), (HALF, 1, 1, (HALF, 1)))
    prepare(curve, qualification=SimpleNamespace(max_trace_segments=2))
    with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='too many segments'):
        prepare(curve, qualification=SimpleNamespace(max_trace_segments=1))
    with pytest.raises(GeometryError, match=TEXT):
        prepare(curve, qualification=SimpleNamespace(max_boxes_per_pair=3))


@pytest.mark.parametrize('kind', [ZeroDivisionError, OverflowError, GeometryError, NurbsSurfaceIntersectionIntegrityError, KeyboardInterrupt])
def test_an_error_of_the_callers_own_check_comes_through(kind):
    curve, total = straight(WHOLE), []
    prepare(curve, cancellation_check=lambda: total.append(0) and False)
    for stop in range(1, len(total)+1):
        left, own = [stop], kind('mine')

        def check():
            left[0] -= 1
            if not left[0]:
                raise own
            return False
        with pytest.raises(kind) as caught:
            prepare(curve, cancellation_check=check)
        assert caught.value is own


def test_the_search_for_an_exact_point_ends():
    from anygeometry.nurbs_surface_intersection._section_points import _dyadic, _simplest
    third, tiny = Q(1, 3), Q(1, 1 << 4000)
    assert _dyadic(third, third) == _simplest(third, third) == third
    assert third <= _dyadic(third, third+tiny) <= third+tiny
    assert (_simplest(Q(3, 10), Q(4, 10)), _simplest(Q(-5, 2), Q(-7, 3)), _simplest(Q(0), Q(1, 9))) == (third, Q(-5, 2), 0)
    a, b = 1, 1
    while b.bit_length() < 4096:                # the longest continued fraction for its length
        a, b = b, a+b
    golden = Q(a, b)
    assert _simplest(golden, golden) == golden
    assert golden-tiny <= _simplest(golden-tiny, golden) <= golden


def test_an_exact_third_beside_an_edge_is_refused_in_time():
    """The wall's upper edge is 2**-120 above the floor: the curve is not on it."""
    top = 2.**-120
    wall = ruled((-1., .5, top-3.), (-1., .5, top), (2., .5, top-3.), (2., .5, top))
    region = (UNIT, (Q(1, 4), Q(3, 4)), (Q(1, 4), Q(3, 4)), (HALF, Q(3, 2)))
    for s in (((Q(1, 3),), (Q(2, 3),)), (Q(1, 3), Q(2, 3))):
        curve = by_hand(FLOOR, wall, ((UNIT,)*4, region, 0, 1,
                                      (station((0, 0), (0, .5, s[0], 1)), station((0, 1), (1, .5, s[1], 1), 0))))
        with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='not separated from an edge'):
            prepare(curve)


# ---- a loaded curve is not taken as the only one (decision 266) ---------------------------------------------------


def two_faces(supports):
    model, faces = GeometryModel(), []
    corners = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    for support in supports:
        vertices = [model.add_point(*map(float, support.exact_point(*uv))) for uv in corners]
        edges = [model.add_curve(vertices[i], vertices[(i+1) % 4], CurveOnSurface(support, NurbsCurve(
            1, (0., 0., 1., 1.), (corners[i], corners[(i+1) % 4])))) for i in range(4)]
        faces.append(model.add_face(edges, surface=support))
    return model, tuple(faces)


def model_with_one_loaded_curve():
    first, second, curves = computed('two curves')
    model, faces = two_faces((first, second))
    loaded = NurbsSurfaceIntersectionCurve(reload(curves[0]))
    ends = [model.add_point(*map(float, p)) for p in loaded.evaluate((0., 1.))]
    model.add_curve(*ends, loaded)
    return model, faces, loaded


def test_a_proved_curve_says_nothing_about_other_curves():
    from anygeometry.nurbs_surface_intersection._saved_curve import prove
    from anygeometry.nurbs_surface_intersection._source import Limits
    record = prove(reload(computed('two curves')[2][0]), Limits(), lambda: None)
    assert record.status is None and record.cover_complete is False and record.structural is None
    assert len(record.components) == 1


def test_the_query_still_finds_both_curves_beside_a_loaded_one():
    from anygeometry.intersections import query_intersection
    model, faces, loaded = model_with_one_loaded_curve()
    result = query_intersection(model, *faces)
    owners = [c.analytic_curve.owner for c in result.components]
    assert len(owners) == 2 and loaded.owner in owners


@pytest.mark.parametrize('policy', ['imprint', 'connect'])
def test_cutting_imprint_and_connect_ask_for_all_curves(monkeypatch, policy):
    from anygeometry import nurbs_pair_imprint
    from anygeometry.intersections import plan_imprint
    from anygeometry.serialization import to_dict
    model, faces, _ = model_with_one_loaded_curve()
    before, found = to_dict(model), []
    query = nurbs_pair_imprint.query_nurbs_surface_intersection

    def seen(*args, **settings):
        found.append(query(*args, **settings))
        return found[-1]
    monkeypatch.setattr(nurbs_pair_imprint, 'query_nurbs_surface_intersection', seen)
    with pytest.raises(GeometryError):
        plan_imprint(model, *faces, policy=policy)
    assert found and all(len(r.components) == 2 for r in found)
    assert to_dict(model) == before


def test_contact_transport_asks_for_all_curves(monkeypatch):
    """Its stars come from a query of the whole pair, which refuses the general route; a loaded curve cannot stand in."""
    from anygeometry import _local_contact_stars as stars
    model, faces, _ = model_with_one_loaded_curve()
    found, query = [], stars.query_nurbs_surface_intersection

    def seen(*args, **settings):
        found.append(query(*args, **settings))
        return found[-1]
    monkeypatch.setattr(stars, 'query_nurbs_surface_intersection', seen)
    with pytest.raises(GeometryError, match='complete polynomial common-projection component coverage'):
        stars.query_local_contact_stars(model, faces, connect_intent=True)
    assert [len(r.components) for r in found] == [2]


def test_the_sign_shortcut_for_containment_needs_a_complete_query():
    """That shortcut reads "one closed curve, hence inside and outside". A loaded curve must go the winding way."""
    from anygeometry.intersection_chart import _closed_sign_contains, contains_owner_loop
    owner = reload(computed('closed')[2][0])
    context = prepare(owner)
    assert context._closed_sign_membership((Q(1, 2), Q(1, 2)), Q(0)) is None
    whole = NurbsSurfaceIntersectionCurve(owner)
    loop = tuple(whole.subcurve(Q(i, 3), Q(i+1, 3)) for i in range(3))
    support = owner.first_source.rebuild()
    assert _closed_sign_contains(loop, support, (Q(1, 2), Q(1, 2)), Q(0)) is None
    assert contains_owner_loop(loop, support, (Q(1, 2), Q(1, 2))) is True
    assert contains_owner_loop(loop, support, (Q(1, 100), Q(1, 100))) is False
