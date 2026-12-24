"""Intersection curves that end on two edges at once, in a corner of a surface (N3b)."""
from fractions import Fraction as Q
import json
import math

import pytest

from anygeometry.bow_example import bow_two_patch
from anygeometry.nurbs import NurbsSurface
from anygeometry.nurbs_surface_intersection import (
    IntersectionStatus, NurbsIntersectionCurve, NurbsSurfaceIntersectionCancelled, _atlas, _continuation, _corner,
    decode_curve, encode_curve, query_nurbs_surface_intersection)
from anygeometry.nurbs_surface_intersection._certificate import _Pair
from anygeometry.nurbs_surface_intersection._source import SourceDefinition, WorkCounters
from anygeometry.tolerance import TolerancePolicy

W = math.sqrt(.5)
SINGLE = 'the surfaces touch in a single point where edges meet'
KNOT = 'an edge meets a knot line in a point of both surfaces'


def knots(degree, spans=1, multiplicity=1):
    inner = tuple(i/spans for i in range(1, spans) for _ in range(multiplicity))
    return (0.,)*(degree+1)+inner+(1.,)*(degree+1)


def bow():
    return bow_two_patch()[0]


def deck(aft=15., centre=0.):
    """A cambered half deck: its aft edge and its centre edge meet the bow's own edges."""
    return NurbsSurface(1, 2, knots(1), knots(2), tuple(
        ((x, centre, 2.6), (x, 3.5, 2.6), (x, 7., 2.4)) for x in (aft, 21.)))


def bulkhead(centre=0., top=3.):
    return NurbsSurface(2, 1, knots(2), knots(1), tuple(
        ((x, y, -1.), (x, y, top)) for x, y in ((16.5, centre), (17.5, 3.), (16.5, 7.))))


def camber(centre, side, aft):
    return NurbsSurface(1, 2, knots(1), knots(2), tuple(
        ((x, -7., side), (x, 0., 2*centre-side), (x, 7., side)) for x in (aft, 21.)))


def pipe(centre, radius, axis, low, high, quarters):
    k = 'xyz'.index(axis)
    a, b = ((1, 2), (2, 0), (0, 1))[k]
    ring = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
    rows, weights = [], []
    for i in range(2*quarters+1):
        s, t = ring[i % 8]
        row = []
        for h in (low, high):
            p = [0.]*3
            p[a], p[b], p[k] = centre[a]+radius*s, centre[b]+radius*t, h
            row.append(tuple(p))
        rows.append(tuple(row))
        weights.append((W, W) if i % 2 else (1., 1.))
    return NurbsSurface(2, 1, knots(2, quarters, 2), knots(1), tuple(rows), tuple(weights))


def shell():
    low, high = ((0., 6., 0.), (5.4, 6., 0.), (5.4, 0., 0.)), ((0., 7.5, 4.), (6., 7.5, 4.), (6., 0., 4.))
    return NurbsSurface(2, 1, knots(2), knots(1), tuple(zip(low, high)), ((1., 1.), (W, W), (1., 1.)))


def sheet():
    """Over the unit square; its edges x = 0 and y = 0 are straight or plane."""
    grid = (0., .5, 1.)
    return NurbsSurface(2, 2, knots(2), knots(2),
                        tuple(tuple((x, y, .3*x*y+.1*x*x) for y in grid) for x in grid))


def wall(x, y, dx, dy, bend=.1, bulge=.05):
    """A vertical curved wall from (x, y) in direction (dx, dy)."""
    foot = ((x, y), (x+dx/2+bend*dy, y+dy/2-bend*dx), (x+dx, y+dy))
    return NurbsSurface(2, 1, knots(2), knots(1), tuple(
        ((px, py, -1.), (px+bulge*(i == 1), py, 1.)) for i, (px, py) in enumerate(foot)))


def roof(spans=2):
    return NurbsSurface(1, 1, knots(1, spans), knots(1), tuple(
        ((x, -.875, z), (x, 1.25, z)) for x, z in ((-1., -1.), (0., 0.), (1., -1.))))


def ask(first, second, **options):
    return query_nurbs_surface_intersection(first, second, tolerances=TolerancePolicy(), **options)


def both_orders(make):
    first, second = make()
    return ((first, second), (second, first))


PAIRS = {
    'half deck': lambda: (bow(), deck()),
    'half bulkhead': lambda: (bow(), bulkhead()),
    'quarter pipes': lambda: (pipe((0., 0., 0.), 1., 'x', -3., 3., 1), pipe((0., 0., 0.), .5, 'z', 0., 3., 1)),
    'tunnel': lambda: (shell(), pipe((3., 0., 2.), .6, 'y', 3., 9., 4)),
    'cambered deck': lambda: (bow(), camber(2.6, 2.4, 15.5)),
    'cambered deck, aft edge outside': lambda: (bow(), camber(2.6, 2.4, 14.)),
    'low cambered deck': lambda: (bow(), camber(1.6, 1.4, 15.5)),
}
_answers = {}


def answer(name, order):
    if (name, order) not in _answers:
        first, second = both_orders(PAIRS[name])[order]
        _answers[name, order] = first, second, ask(first, second)
    return _answers[name, order]


def end_values(result, component=0):
    """For each end of an open curve: the point's box and the coordinates that have an exact value."""
    component = result.components[component]
    surfaces = tuple(_atlas._Surface(s, WorkCounters()) for s in (result.first_source, result.second_source))
    made = []
    for ident in (component.root_ids[0], component.root_ids[-1]):
        root = result.roots[ident]
        spans = result.atlas.witnesses[root.witness].spans
        lines = [surfaces[j].spans[k][spans[j][k]] for j in range(2) for k in range(2)]
        native = [(a+x*(b-a), a+y*(b-a)) for (x, y), (a, b) in zip(root.region, lines)]
        made.append((native, {k: x for k, (x, y) in enumerate(native) if x == y}))
    return made


def on_edges(result, order):
    """The edges each end lies on, as (surface, axis, value), whatever the order of the surfaces."""
    return {frozenset(((k//2) ^ order, k % 2, int(x)) for k, x in exact.items()) for _, exact in end_values(result)}


# ---- curves that end in a corner --------------------------------------------------------------------------------


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('name', PAIRS)
def test_a_curve_that_ends_on_edges_of_both_surfaces_is_certified(name, order):
    result = answer(name, order)[2]
    assert result.status is IntersectionStatus.CERTIFIED and result.cover_complete, result.reason
    assert len(result.components) == 1 and not result.components[0].closed


@pytest.mark.parametrize('order', [0, 1])
def test_the_half_deck_ends_on_both_aft_edges_and_both_centre_edges(order):
    first, second, result = answer('half deck', order)
    curve = NurbsIntersectionCurve.from_result(result)
    shape = curve.prepare(first=first, second=second, tolerances=TolerancePolicy()).shape()
    ends = sorted(tuple(shape.evaluate(t)) for t in (Q(0), Q(1)))
    assert ends[0] == pytest.approx((15., 5.5, 2.476531), abs=1e-6)
    assert ends[1] == pytest.approx((19.839510, 0., 2.6), abs=1e-6)
    assert ends[0][0] == 15. and ends[1][1] == 0.
    assert all(len(edges) == 2 and {surface for surface, _, _ in edges} == {0, 1} for edges in on_edges(result, order))


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('shift, surfaces', [(1e-6, {1}), (-1e-6, {0}), (2.**-49, {1}), (-2.**-49, {0})])
def test_of_two_nearly_equal_edges_the_inner_one_ends_the_curve(shift, surfaces, order):
    """The aft edge alone is moved: the centre edges still coincide."""
    first, second = both_orders(lambda: (bow(), deck(15.+shift)))[order]
    result = ask(first, second)
    assert result.status is IntersectionStatus.CERTIFIED, result.reason
    ends = on_edges(result, order)
    assert {surface for surface, _, _ in min(ends, key=len)} == surfaces
    assert sorted(len(edges) for edges in ends) == [1, 2]
    if abs(shift) == 1e-6:
        assert_loads(first, second, result)


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('shift, surfaces', [(0., {0, 1}), (1e-16, {1}), (-1e-16, {0})])
def test_edges_a_rounding_error_apart_are_ordered(shift, surfaces, order):
    result = ask(*both_orders(lambda: (sheet(), wall(shift, .4, 1.2, .1)))[order])
    assert result.status is IntersectionStatus.CERTIFIED and len(result.components) == 1, result.reason
    start = next(edges for edges in on_edges(result, order) if any(edge[1:] == (0, 0) for edge in edges))
    assert {surface for surface, _, _ in start} == surfaces


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('length', [1e-9, 2.**-50])
def test_a_very_short_curve_between_two_edges_is_found(length, order):
    result = ask(*both_orders(lambda: (sheet(), wall(length, .4, -1., .1)))[order])
    assert result.status is IntersectionStatus.CERTIFIED and len(result.components) == 1, result.reason
    assert on_edges(result, order) == {frozenset({(0, 0, 0)}), frozenset({(1, 0, 0)})}


@pytest.mark.parametrize('order', [0, 1])
def test_a_curve_from_a_corner_of_one_surface_on_an_edge_of_the_other(order):
    result = ask(*both_orders(lambda: (sheet(), wall(0., 0., 1.2, .9)))[order])
    assert result.status is IntersectionStatus.CERTIFIED and len(result.components) == 1, result.reason
    assert frozenset({(0, 0, 0), (0, 1, 0), (1, 0, 0)}) in on_edges(result, order)


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('heights, foot, start, end', [
    (((-.375, -.5, -.25), (-.375, .5, .25), (-.25, .25, .125)), ((1., 1.), (.5, .25), (0., -.5)), 0., .5051958553831272)])
def test_pieces_that_begin_on_the_same_edge_are_one_curve(heights, foot, start, end, order):
    """Overlapping proof boxes, of which only some come from the corner proof, end on one edge.

    Found among random pairs. The ends are the roots of polynomials in the wall's own parameter.
    """
    grid = (0., .5, 1.)
    curved = NurbsSurface(2, 2, knots(2), knots(2), tuple(
        tuple((x, y, z) for y, z in zip(grid, row)) for x, row in zip(grid, heights)))
    cut = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, y, -.125), (x, y, .5)) for x, y in foot))
    result = ask(*((curved, cut), (cut, curved))[order])
    assert result.status is IntersectionStatus.CERTIFIED and len(result.components) == 1, result.reason
    along = sorted(native[2-2*order] for native, _ in end_values(result))
    assert all(low-Q(1, 10**9) <= Q(value) <= high+Q(1, 10**9) for (low, high), value in zip(along, (start, end)))


# ---- what stays refused -----------------------------------------------------------------------------------------


REFUSED = {
    'touches in one point on two edges': (lambda: (sheet(), wall(0., .4, -1., .1)), SINGLE),
    'touches in a corner': (lambda: (sheet(), wall(0., 0., -1., .5)), SINGLE),
    'crosses only the corner': (lambda: (sheet(), wall(-.5, .5, 1., -1., 0., 0.)), SINGLE),
    'an edge lies on the other surface': (lambda: (sheet(), wall(0., -.5, 0., 2., 0., 0.)), ''),
    'the curve touches an edge from inside': (lambda: (sheet(), NurbsSurface(2, 1, knots(2), knots(1), tuple(
        ((x, y, -1.), (x, y, 1.)) for x, y in ((.2, -.2), (-.2, .5), (.2, 1.2))))), ''),
    'a quarter pipe ends on a knot line of a half pipe': (lambda: (
        pipe((0., 0., 0.), 1., 'x', -3., 3., 2), pipe((0., 0., 0.), .5, 'z', 0., 3., 1)), KNOT),
    'a full bulkhead with a knot on the bow\'s edge': (lambda: (bow(), NurbsSurface(2, 1, knots(2, 2), knots(1), tuple(
        ((x, y, -1.), (x, y, 3.)) for x, y in zip((16.5, 17.5, 17.5, 16.5), (-7., -3., 3., 7.))))), KNOT),
    'an edge touches a ridge from below': (lambda: (NurbsSurface(1, 1, knots(1), knots(1), (
        ((-.75, 0., -1.), (-.75, 0., 0.)), ((1.125, 0., -1.), (1.125, 0., 0.)))), roof()), KNOT),
    'an edge touches a ridge from above': (lambda: (NurbsSurface(1, 1, knots(1), knots(1), (
        ((-.75, 0., 0.), (-.75, 0., 1.)), ((1.125, 0., 0.), (1.125, 0., 1.)))), roof()), KNOT),
}


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('name', REFUSED)
def test_what_the_corner_proof_cannot_decide_is_refused(name, order):
    make, text = REFUSED[name]
    result = ask(*both_orders(make)[order])
    assert result.status is IntersectionStatus.UNCLASSIFIED and not result.components and not result.cover_complete
    assert text in result.reason, result.reason


def test_a_wall_that_just_misses_the_edge_is_apart():
    for pair in both_orders(lambda: (sheet(), wall(-1e-9, .4, -1., .1))):
        assert ask(*pair).status is IntersectionStatus.DISJOINT


# ---- using the curves -------------------------------------------------------------------------------------------


def values(context, n):
    stations = [Q(i, 2) for i in range(2*n+1)]
    points = [(p.witness, p.first_parameters, p.second_parameters, p.world_lo, p.world_hi)
              for p in context.evaluate_many(stations)]
    bounds = [(b.world_lo, b.world_hi, b.first_chart, b.second_chart, tuple((x.lo, x.hi) for x in b.world_derivative),
               b.first_native, b.second_native)
              for a, b in zip(stations, stations[1:]) for b in context.enclose(a, b)]
    return points, bounds


def reload(result):
    curve = NurbsIntersectionCurve.from_result(result)
    return curve, decode_curve(json.loads(json.dumps(encode_curve(curve))))


def assert_loads(first, second, result):
    """The file proves itself, and the curve ends in the same points."""
    before, after = (tuple((p.witness, p.first_parameters, p.second_parameters) for p in curve.prepare(
        first=first, second=second, tolerances=TolerancePolicy()).evaluate_many((Q(0), Q(len(curve.segments)))))
        for curve in reload(result))
    assert before == after


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('name', PAIRS)
def test_every_point_derivative_and_bound_is_available_and_survives_saving(name, order):
    first, second, result = answer(name, order)
    curve, loaded = reload(result)
    before, after = (values(c.prepare(first=first, second=second, tolerances=TolerancePolicy()), len(c.segments))
                     for c in (curve, loaded))
    assert before == after
    points, bounds = before
    # The boxes of parameters are cut at the edges, though the proof boxes may pass them.
    assert all(0. <= low <= high <= 1. for b in bounds for chart in b[2:4]+b[5:] for low, high in chart)
    shape = curve.prepare(first=first, second=second, tolerances=TolerancePolicy()).shape()
    n = len(curve.segments)
    for i in range(2*n+1):
        point, u, v = shape.evaluate(Q(i, 2*n)), shape.chart(first, Q(i, 2*n)), shape.chart(second, Q(i, 2*n))
        assert max(abs(c) for c in shape.derivative(Q(i, 2*n))) > 0.
        for surface, (s, t) in ((first, u), (second, v)):
            assert math.dist(surface.evaluate(s, t), point) < 1e-9


@pytest.mark.parametrize('shift', [2.**-50, -2.**-50, 2.**-60, -2.**-60])
@pytest.mark.parametrize('order', [0, 1])
def test_near_misses_can_be_saved(shift, order):
    first, second = both_orders(lambda: (sheet(), wall(shift, .4, 1.2, .1)))[order]
    result = ask(first, second)
    assert result.status is IntersectionStatus.CERTIFIED, result.reason
    assert_loads(first, second, result)


# ---- the engine -------------------------------------------------------------------------------------------------


CERTIFIED_BEFORE = {
    'deck past both edges': lambda: (bow(), deck(14.9, -.1)),
    'bulkhead past both edges': lambda: (bow(), bulkhead(-.1, 3.1)),
    'cambered deck, bow first': lambda: (bow(), camber(2.6, 2.4, 15.5)),
}


@pytest.mark.parametrize('name', CERTIFIED_BEFORE)
def test_a_pair_that_needs_no_corner_proof_is_answered_without_it(monkeypatch, name):
    used, stitch = [], _continuation.stitch
    monkeypatch.setattr(_continuation, 'stitch', lambda *args: used.append(args[-1]) or stitch(*args))
    with_proof = ask(*CERTIFIED_BEFORE[name]())
    assert used == [None]                       # the pieces are joined by the rules that held before
    monkeypatch.setattr(_corner, 'prove', lambda *args, **options: _corner.UNDECIDED)
    without = ask(*CERTIFIED_BEFORE[name]())
    assert without.status is IntersectionStatus.CERTIFIED
    assert (with_proof.atlas, with_proof.descriptor_digest) == (without.atlas, without.descriptor_digest)


def test_a_pair_that_stays_undecided_does_not_try_the_proof_in_every_cell(monkeypatch):
    """An edge that lies on the other surface: no cell along it can be decided."""
    tried, prove = [], _corner.prove
    monkeypatch.setattr(_corner, 'prove', lambda *args, **options: tried.append(None) or prove(*args, **options))
    result = ask(*REFUSED['an edge lies on the other surface'][0]())
    assert result.status is IntersectionStatus.UNCLASSIFIED and 0 < len(tried) <= 25


@pytest.mark.parametrize('order', [0, 1])
def test_edges_that_meet_at_an_irrational_point_are_refused_without_repeating_the_proof(order, monkeypatch):
    """The wall begins on the curve x = 3/8 (t*t - 1/2)(1 + t), z = 3/4 (t*t - 1/2), which meets the sheet's edge x = 0
    where t = sqrt(1/2). No plane holds both edges, so nothing proves that they meet, and each try costs the same."""
    foot = ((-3/16, -3/8), (-1/4, -3/8), (-3/16, -1/8), (3/8, 3/8))     # Bernstein coefficients in t, all exact
    slanted = NurbsSurface(1, 3, knots(1), knots(3), tuple(tuple((x+s, .375+s/8, z) for x, z in foot) for s in (0., 1.5)))
    tried, prove = [], _corner.prove
    monkeypatch.setattr(_corner, 'prove', lambda *args, **options: tried.append(None) or prove(*args, **options))
    result = ask(*both_orders(lambda: (sheet(), slanted))[order])
    assert result.status is IntersectionStatus.UNCLASSIFIED and _corner.UNORDERED in result.reason, result.reason
    assert len(tried) <= 10


def test_where_many_proofs_decide_nothing_one_cell_in_four_is_tried_once(monkeypatch):
    tried = []
    monkeypatch.setattr(_corner, 'prove', lambda *args, **options: tried.append(args[-1]) or _corner.UNDECIDED)
    first, second = crossing_planes(0.)
    a, b = (_atlas._Surface(SourceDefinition.capture(s), WorkCounters()) for s in (first, second))
    cell, clips = cell_at(0., Q(1, 16)), ((Q(0), Q(1)),)*4
    corners, pair = _corner.Corners(a, b, 'filtered', lambda: None), pair_of(first, second, cell)
    corners.active, corners.undecided = True, _corner._TRIES
    for _ in range(8):
        assert corners.at_cell(pair, ((0, 0), (0, 0)), cell, clips, (2, 0, 1), False) is None
    assert tried == [2, 2]
    corners.at_cell(pair, ((0, 0), (0, 0)), cell, clips, (2, 0, 1), True)
    assert tried == [2, 2, 2, 0, 1]             # a cell that cannot be split


def test_the_surfaces_are_only_evaluated_inside_their_edges(monkeypatch):
    """The proof boxes pass the edges, but the bounds of the curve come from the surfaces themselves."""
    boxes, hull = [], _atlas._Surface.hull
    monkeypatch.setattr(_atlas._Surface, 'hull', lambda self, box: boxes.append(box) or hull(self, box))
    result = ask(bow(), deck())
    assert any(low < 0 or high > 1 for w in result.atlas.witnesses for low, high in w.region)
    assert all(0 <= low <= high <= 1 for box in boxes for low, high in box)


def test_the_witness_limit_and_cancellation_hold_with_the_corner_proof():
    from types import SimpleNamespace
    first, second = bow(), deck()
    result = ask(first, second, qualification=SimpleNamespace(max_trace_segments=2))
    assert result.status is IntersectionStatus.UNCLASSIFIED and len(result.atlas.witnesses) <= 2
    # Also when the piece that is one too many comes from the corner proof: here it is found first or last.
    for start in (0., 1.):
        pair = sheet(), wall(start, .4, 1.2-2.4*start, .1)
        needed = len(ask(*pair).atlas.witnesses)
        for allowed in range(1, needed+1):
            result = ask(*pair, qualification=SimpleNamespace(max_trace_segments=allowed))
            assert len(result.atlas.witnesses) <= allowed
            assert (result.status is IntersectionStatus.CERTIFIED) == (allowed == needed)
            assert allowed == needed or 'witness limit exhausted' in result.reason
    calls = []

    def stop():
        calls.append(None)
        return len(calls) > 40
    with pytest.raises(NurbsSurfaceIntersectionCancelled):
        ask(first, second, cancellation_check=stop)


# ---- the proof on one cell --------------------------------------------------------------------------------------


def plane(points):
    return NurbsSurface(1, 1, knots(1), knots(1), points)


def pair_of(first, second, cell):
    a, b = (_atlas._Surface(SourceDefinition.capture(s), WorkCounters()) for s in (first, second))
    return _Pair.from_pieces(a.piece(0, 0), b.piece(0, 0)).anchored(cell)


def prove_cell(first, second, cell, free, clips=((Q(0), Q(1)),)*4, edges=None):
    pair = pair_of(first, second, cell)
    edges = [(k, s) for k in range(4) for s in (0, 1)] if edges is None else edges
    return _corner.prove(pair, cell, clips, [_corner.Face(k, s, clips[k][s]) for k, s in edges], free)


def crossing_planes(start):
    """The floor z = 0 over the unit square and a wall along y = x/2 + 1/4 that begins at x = start."""
    floor = plane((((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., 0.))))
    low, high = (start, .25+start/2), (start+1., .75+start/2)
    return floor, plane(tuple(((x, y, -1.), (x, y, 1.)) for x, y in (low, high)))


def cell_at(start, half):
    """Around the wall's first edge: u = x, v = y, s from the edge, t = 1/2."""
    x = Q(start)
    return ((max(Q(0), x-half), x+half), (Q(1, 4)+x/2-half, Q(1, 4)+x/2+half), (Q(0), half), (Q(1, 2)-half, Q(1, 2)+half))


@pytest.mark.parametrize('free', [0, 1, 2])
@pytest.mark.parametrize('start, faces', [(0., {(0, 0), (2, 0)}), (2.**-50, {(2, 0)}), (-2.**-50, {(0, 0)})])
def test_an_edge_at_the_end_of_the_free_interval(start, faces, free):
    """The curve meets the other edge exactly at that end, or misses it by 1e-15 on either side.

    With the third choice neither edge bounds the free interval.
    """
    proof = prove_cell(*crossing_planes(start), cell_at(start, Q(1, 16)), free)
    assert proof.kind == 'graph', proof
    ended, box = proof.ends[0]
    assert {face[:2] for face in ended} == faces and proof.ends[1] is None
    assert all(box[k] == (0, 0) for k, _ in faces)


@pytest.mark.parametrize('power', [8, 40, 53, 60])
@pytest.mark.parametrize('point', [False, True])
def test_the_size_of_the_cell_does_not_decide(power, point):
    """Narrowing may leave a cell that has only one value of the free coordinate."""
    cell = list(cell_at(0., Q(1, 1 << power)))
    if point:
        cell[2] = (Q(0), Q(0))
    proof = prove_cell(*crossing_planes(0.), tuple(cell), 2)
    assert proof.kind == 'graph' and {face[:2] for face in proof.ends[0][0]} == {(0, 0), (2, 0)}


def test_a_curve_outside_one_surface_is_excluded_and_a_single_point_is_refused():
    floor, _ = crossing_planes(0.)
    # The wall ends at x = 0 instead of starting there.
    away = plane(tuple(((x, y, -1.), (x, y, 1.)) for x, y in ((-1., -.25), (0., .25))))
    cell = ((Q(0), Q(1, 16)), (Q(3, 16), Q(5, 16)), (Q(15, 16), Q(1)), (Q(7, 16), Q(9, 16)))
    proof = prove_cell(floor, away, cell, 2)
    assert proof.kind == 'refused' and proof.reason == SINGLE
    short = plane(tuple(((x, y, -1.), (x, y, 1.)) for x, y in ((-1., -.25), (-2.**-40, .25))))
    assert prove_cell(floor, short, cell, 2).kind == 'empty'


def test_an_end_on_a_knot_line_is_not_an_end():
    """The same corner, with the wall's first edge read as a knot line: only the floor's edge ends the curve."""
    edges = [(k, s) for k in range(4) for s in (0, 1) if (k, s) != (2, 0)]
    proof = prove_cell(*crossing_planes(0.), cell_at(0., Q(1, 16)), 2, edges=edges)
    assert proof.kind == 'refused' and KNOT in proof.reason


@pytest.mark.parametrize('coordinate, free', [(0, 2), (2, 0), (0, 1), (2, 1)])
def test_a_proof_box_stops_at_a_knot_line(coordinate, free):
    """Beyond a knot line the surface is another polynomial, so nothing about it is proved here."""
    edges = [(k, s) for k in range(4) for s in (0, 1) if (k, s) != (coordinate, 0)]
    assert prove_cell(*crossing_planes(0.), cell_at(0., Q(1, 16)), free, edges=edges).kind != 'graph'


def corner_cutter(offset):
    """The floor over the unit square and a wall along x + y = offset, across the corner at the origin."""
    ends = (offset/2-.5, offset/2+.5), (offset/2+.5, offset/2-.5)
    return crossing_planes(0.)[0], plane(tuple(((x, y, -1.), (x, y, 1.)) for x, y in ends))


@pytest.mark.parametrize('free', [0, 1, 2])
@pytest.mark.parametrize('offset, kind', [(0., 'refused'), (2.**-50, 'graph'), (-2.**-50, 'empty')])
def test_a_curve_across_a_corner(offset, kind, free):
    """It cuts the corner off, touches it in one point, or passes outside, 1e-15 from it."""
    half = Q(1, 16)
    cell = ((Q(0), half), (Q(0), half), (Q(1, 2)-half, Q(1, 2)+half), (Q(1, 2)-half, Q(1, 2)+half))
    proof = prove_cell(*corner_cutter(offset), cell, free)
    assert proof.kind == kind and (kind != 'refused' or proof.reason == SINGLE), proof
    if kind == 'graph':
        assert sorted(tuple(face[:2] for face in end[0]) for end in proof.ends) == [((0, 0),), ((1, 0),)]


def test_a_curve_beside_an_edge_is_outside():
    """It runs parallel to the edge, so it has no direction through it."""
    floor, _ = crossing_planes(0.)
    beside = plane(tuple(((x, -2.**-20, -1.), (x, -2.**-20, 1.)) for x in (0., 1.)))
    half = Q(1, 16)
    cell = ((Q(1, 4), Q(1, 4)+half), (Q(0), half), (Q(1, 4), Q(1, 4)+half), (Q(1, 2)-half, Q(1, 2)+half))
    assert prove_cell(floor, beside, cell, 0).kind == 'empty'


@pytest.mark.parametrize('free', [0, 1, 2])
@pytest.mark.parametrize('height, kind', [(0., 'refused'), (2.**-50, 'refused'), (-2.**-50, 'empty')])
def test_a_single_point_counts_only_inside_all_edges(height, kind, free):
    """The wall ends on the edge x = 0 at y = height; the floor begins at y = 0."""
    away = plane(tuple(((x, y, -1.), (x, y, 1.)) for x, y in ((-1., height-.5), (0., height))))
    half = Q(1, 16)
    cell = ((Q(0), half), (Q(0), half), (1-half, Q(1)), (Q(1, 2)-half, Q(1, 2)+half))
    proof = prove_cell(crossing_planes(0.)[0], away, cell, free)
    assert proof.kind == kind and (kind != 'refused' or proof.reason == SINGLE), proof


ROOT_HALF = Q(math.isqrt(1 << 299), 1 << 150)      # sqrt(1/2), an irrational number, to 150 binary places


def beyond_square_root(length, slope):
    """The floor z = 0 and a wall over x in [-1/2, length] whose curve passes x = 0 at t = sqrt(1/2) exactly.

    There z = t*t - 1/2 - slope*x, so t grows with x.
    """
    def row(x):
        low = -.5-slope*x
        return (x, .5+x/4, low), (x, .5+x/4, low), (x, .5+x/4, low+1.)
    return crossing_planes(0.)[0], NurbsSurface(1, 2, knots(1), knots(2), (row(-.5), row(length)))


def near_square_root(offset, side, length=.5, slope=.125):
    """A cell around that point; the wall has a bound on t at sqrt(1/2) + offset, on the given side."""
    s, half = Q(1, 2)/(Q(1, 2)+Q(length)), Q(1, 64)
    at = ROOT_HALF+offset
    clips = ((Q(0), Q(1)),)*3+(((at, Q(1)), (Q(0), at))[side],)
    cell = ((Q(0), half), (Q(1, 2)-half, Q(1, 2)+half), (s-half, min(Q(1), s+half)),
            ((at, at+half), (at-half, at))[side])
    return (*beyond_square_root(length, slope), cell), clips


@pytest.mark.parametrize('free', [0, 1, 2])
@pytest.mark.parametrize('side, offset, kind, faces', [
    (0, Q(0), 'refused', ()), (0, Q(1, 1 << 60), 'graph', {(3, 0)}), (0, -Q(1, 1 << 60), 'graph', {(0, 0)}),
    (1, Q(0), 'refused', ()), (1, Q(1, 1 << 60), 'graph', {(0, 0), (3, 1)}), (1, -Q(1, 1 << 60), 'empty', ())])
def test_edges_that_cannot_be_ordered_are_refused(side, offset, kind, faces, free):
    """The curve meets x = 0 at an irrational t. A bound on t lies there to 45 places, or 1e-18 off."""
    pair, clips = near_square_root(offset, side)
    proof = prove_cell(*pair, free, clips=clips)
    assert proof.kind == kind, proof
    if kind == 'refused':
        assert proof.reason == _corner.UNORDERED
    assert {face[:2] for end in proof.ends if end is not None for face in end[0]} == set(faces)


@pytest.mark.parametrize('offset, kind, reason', [
    (Q(0), 'refused', _corner.SINGLE_POINT_OPEN), (Q(1, 1 << 60), 'refused', _corner.SINGLE_POINT),
    (-Q(1, 1 << 60), 'empty', '')])
def test_a_single_point_that_may_lie_outside_a_bound_is_not_called_a_touch(offset, kind, reason):
    """The wall ends on the edge x = 0, at an irrational t. A bound on t lies there to 45 places, or 1e-18 off."""
    (first, second, cell), clips = near_square_root(offset, 1, length=0., slope=0.)
    cell = (*cell[:3], (cell[3][0], clips[3][1]+Q(1, 64)))      # it holds the point, also outside the bound
    proof = _corner._single_point(pair_of(first, second, cell), cell, (_corner.Face(0, 0, Q(0)), _corner.Face(2, 1, Q(1))),
                                  cell, clips, {(k, side) for k in range(4) for side in (0, 1)}, lambda: None)
    assert (proof.kind, proof.reason) == (kind, reason)


def test_only_a_proved_common_point_on_two_faces_changes_the_route():
    refused = _corner._refused
    assert all(_corner.Corners.certain(refused(text)) for text in (
        _corner.SINGLE_POINT, _corner.SINGLE_POINT_OPEN, _corner.ON_KNOT_LINE))
    assert not _corner.Corners.certain(refused(_corner.UNORDERED)) and not _corner.Corners.certain(_corner.EMPTY)


@pytest.mark.parametrize('start, used', [(0., True), (2.**-10, False)])
def test_the_route_changes_only_for_an_end_on_two_edges(start, used, monkeypatch):
    """Else a pair that is certified without the corner proof could get other proof boxes."""
    first, second = crossing_planes(start)
    a, b = (_atlas._Surface(SourceDefinition.capture(s), WorkCounters()) for s in (first, second))
    cell, clips, spans = cell_at(start, Q(1, 16)), ((Q(0), Q(1)),)*4, ((0, 0), (0, 0))
    pair = pair_of(first, second, cell)
    corners = _corner.Corners(a, b, 'filtered', lambda: None)
    monkeypatch.setattr(_corner.Corners, 'may_end', staticmethod(lambda *args: True))     # the cheap test in front
    proof = corners.at_cell(pair, spans, cell, clips, (2, 0, 1), False)
    assert (proof is not None) == used == corners.active
    assert bool(corners.settled) != used
    corners.active = True
    assert corners.at_cell(pair, spans, cell, clips, (2, 0, 1), False).kind == 'graph'


def test_surfaces_of_very_different_size_leave_the_cell_undecided():
    """The slope of the curve in local coordinates is beyond the largest float."""
    size = 2.**500
    wide = NurbsSurface(1, 2, knots(1), knots(2), tuple(((x, 0., 0.), (x, .5, .125), (x, 1., 0.)) for x in (0., size)))
    narrow = plane(tuple(((x, y, -1.), (x, y, 1.)) for x, y in ((1/size, .25), ((1+2.**-52)/size, .75))))
    cell = ((Q(0), 2/Q(size)**2), (Q(1, 4), Q(3, 4)), (Q(0), Q(1)), (Q(1, 2), Q(5, 8)))
    assert prove_cell(wide, narrow, cell, 0).kind == 'undecided'
