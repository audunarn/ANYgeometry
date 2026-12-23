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
        yield 'twice round', replace(curve, segments=s+s)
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
            assert re.fullmatch(TEXT, str(error)), (what, str(error))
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


def gutter_and_deck(shift=0.):
    """z = x**2 over 0 <= y <= 1 and a flat deck at z = 1/2: the curve x = sqrt(1/2) ends on two edges at both ends."""
    gutter = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, 0., z), (x, 1., z)) for x, z in ((0., 0.), (.5, 0.), (1., 1.))))
    deck = ruled((0., shift, .5), (0., 1., .5), (1., shift, .5), (1., 1., .5))
    x = math.sqrt(.5)
    region = ((Q(1, 2), Q(9, 10)), (Q(-1, 4), Q(5, 4)), (Q(1, 2), Q(9, 10)), UNIT)
    return by_hand(gutter, deck, ((UNIT,)*4, region, 3, 1,
                                  (station((3, 0), (x, (0,), x, 0)), station((3, 1), (x, (1,), x, 1), 0))))


def test_an_end_on_two_edges_is_proved_in_their_common_plane():
    context = prepare(gutter_and_deck())
    for point, y in zip(context.evaluate_many((0, 1)), (0., 1.)):
        assert point.witness == pytest.approx((math.sqrt(.5), y, .5), abs=1e-15)
    # A gap of 1e-15 between the two edges, far below the box: the exact value is a false claim.
    for shift in (1e-15, -1e-15):
        with pytest.raises(NurbsSurfaceIntersectionIntegrityError, match='exact coordinate of station 0'):
            prepare(gutter_and_deck(shift))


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
