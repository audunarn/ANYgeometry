"""Undecidable pairs refuse at once; close pairs are proved apart by exact separating planes."""
from fractions import Fraction as Q
import math
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry.nurbs import NurbsSurface
from anygeometry.nurbs_surface_intersection import query_nurbs_surface_intersection
from anygeometry.nurbs_surface_intersection import _separation
from anygeometry.nurbs_surface_intersection._atlas import _Surface
from anygeometry.nurbs_surface_intersection._source import (IntersectionStatus, NurbsSurfaceIntersectionCancelled,
                                                            SourceDefinition, WorkCounters)
from anygeometry.tolerance import TolerancePolicy

W = math.sqrt(.5)


def knots(degree, spans=1):
    return (0.,)*(degree+1)+tuple(i/spans for i in range(1, spans))+(1.,)*(degree+1)


def sheet(lift=0., spans=1, weights=None):
    n = 3+spans
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            s, t = i/(n-1), j/(n-1)
            row.append((4.*(s+.3*s*(1-s)*(.5+t)), 4.*(t+.3*t*(1-t)*s),
                        .5*(math.sin(3*s)+math.cos(2.5*t)-1)+lift))
        rows.append(tuple(row))
    return NurbsSurface(3, 3, knots(3, spans), knots(3, spans), tuple(rows),
                        None if weights is None else tuple(tuple(weights(i, j) for j in range(n)) for i in range(n)))


def uneven(i, j):
    return 1.+.25*((i+2*j) % 3)


def pipe(axis, radius, quarters=1, centre=0., low=-3., high=3.):
    ring = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)][:2*quarters+1]
    rows, weights = [], []
    for i, (s, t) in enumerate(ring):
        s, t = radius*s, radius*t
        rows.append(tuple((h, s, t) if axis == 'x' else (s, t, h) for h in (low, high)))
        weights.append((W, W) if i % 2 else (1., 1.))
    k = (0., 0., 0.)+tuple(x for i in range(1, quarters) for x in (i/quarters,)*2)+(1., 1., 1.)
    return NurbsSurface(2, 1, k, knots(1), tuple(rows), tuple(weights))


def flat(z=0., size=2.):
    return NurbsSurface(1, 1, knots(1), knots(1), (((-size, -size, z), (-size, size, z)),
                                                   ((size, -size, z), (size, size, z))))


def bowl(lift=0.):
    """z = lift - (s**2 + t**2)/2 with s, t in [-1, 1] on a skewed chart, highest at one interior point."""
    square = (1., -1., 1.)
    return NurbsSurface(2, 2, knots(2), knots(2), tuple(tuple(
        (float(i-1)+.25*(i == 1)*(j-1), float(j-1), -(square[i]+square[j])/2+lift) for j in range(3))
        for i in range(3)))


def shell():
    low = ((0., 6., 0.), (5.4, 6., 0.), (5.4, 0., 0.))
    high = ((0., 7.5, 4.), (6., 7.5, 4.), (6., 0., 4.))
    return NurbsSurface(2, 1, knots(2), knots(1), tuple(zip(low, high)), ((1., 1.), (W, W), (1., 1.)))


def plate_edge_on_shell():
    outer, inner = ((0., 6.75, 2.), (5.7, 6.75, 2.), (5.7, 0., 2.)), ((0., 3., 2.), (3., 3., 2.), (3., 0., 2.))
    return NurbsSurface(2, 1, knots(2), knots(1), tuple(zip(outer, inner)), ((1., 1.), (W, W), (1., 1.)))


def ask(a, b, **limits):
    return query_nurbs_surface_intersection(a, b, tolerances=TolerancePolicy(),
                                            qualification=SimpleNamespace(**limits) if limits else None)


def prove(a, b, limit=20000, tick=lambda: None, depth=32):
    return _separation.prove_separated(*(_Surface(SourceDefinition.capture(s), WorkCounters()) for s in (a, b)),
                                       limit, depth, tick)


def cells_of(surface):
    return _separation._cells(surface, [_separation._selected(surface, axis) for axis in (0, 1)], lambda: None)


@pytest.mark.parametrize('a, b', [(shell(), plate_edge_on_shell()), (pipe('x', 1., 2), pipe('z', 1., 2)),
                                  (bowl(), flat())], ids=['edge on shell', 'equal pipes', 'touch'])
@pytest.mark.parametrize('swap', [False, True])
def test_undecidable_pairs_stop_at_the_first_cell_that_cannot_be_split(a, b, swap):
    result = ask(*((b, a) if swap else (a, b)))
    assert result.status is IntersectionStatus.UNCLASSIFIED and not result.components
    assert result.atlas.unresolved == 1 and result.atlas.frontier_remaining > 0
    assert result.stats.boxes_visited < 200
    assert not result.atlas.complete_local_cover and not result.cover_complete
    assert '1 cells unresolved' in result.reason and 'cells not examined' in result.reason


def test_a_mix_of_certified_and_undecided_cells_publishes_no_curve():
    """A curved wall that touches an edge of a sheet from inside. (Once this pair is decided, use another mixed pair.)"""
    grid = (0., .5, 1.)
    curved = NurbsSurface(2, 2, knots(2), knots(2), tuple(tuple((x, y, .3*x*y+.1*x*x) for y in grid) for x in grid))
    wall = NurbsSurface(2, 1, knots(2), knots(1), tuple(
        ((x, y, -1.), (x, y, 1.)) for x, y in ((.2, -.2), (-.2, .5), (.2, 1.2))))
    result = ask(curved, wall)
    assert result.atlas.covered > 0 and result.atlas.unresolved == 1
    assert result.status is IntersectionStatus.UNCLASSIFIED
    assert not result.components and not result.atlas.components and not result.atlas.complete_local_cover


@pytest.mark.parametrize('gap', [.1, .01, -.01])
@pytest.mark.parametrize('spans, weights', [(1, None), (3, None), (1, uneven)])
def test_close_sheets_are_proved_apart(gap, spans, weights):
    result = ask(sheet(0., spans, weights), sheet(gap, spans, weights))
    assert result.status is IntersectionStatus.DISJOINT and result.cover_complete and not result.components
    assert 'separating planes' in result.atlas.reason or result.stats.boxes_visited <= 64


def test_touching_and_crossing_surfaces_are_never_proved_apart():
    assert prove(bowl(), flat()) == 0                       # one common point
    assert prove(bowl(1e-9), flat()) == 0                   # a loop of about 4.5e-5 in s and t
    assert prove(flat(), flat()) == 0
    assert prove(shell(), plate_edge_on_shell()) == 0
    assert prove(sheet(), sheet()) == 0
    side = NurbsSurface(1, 1, knots(1), knots(1), (((2., -2., 0.), (2., 2., 0.)), ((4., -2., 1.), (4., 2., 1.))))
    assert prove(flat(), side) == 0                         # a common edge: the best plane only ties
    assert prove(flat(), flat(1e-9)) > 0


@pytest.mark.parametrize('gap', [0., 1e-15, -1e-15])
def test_the_float_proposal_has_no_authority(monkeypatch, gap):
    """Every proposed plane is wrong or ties: the exact check must reject the whole proof."""
    first, second = flat(), flat(gap)
    a, b = (_Surface(SourceDefinition.capture(s), WorkCounters()) for s in (first, second))
    cells = [(x, y, np.array(_separation._AXES[2])) for x in cells_of(a) for y in cells_of(b)]
    monkeypatch.setattr(_separation, '_propose', lambda *args: cells)
    assert bool(_separation.prove_separated(a, b, 100, 32, lambda: None)) is (gap > 0)        # a tie proves nothing
    monkeypatch.setattr(_separation, '_propose', lambda *args: [(x, y, -d) for x, y, d in cells])
    assert bool(_separation.prove_separated(a, b, 100, 32, lambda: None)) is (gap < 0)        # the reverse is true there


@pytest.mark.parametrize('swap', [False, True])
def test_the_final_check_is_exact(monkeypatch, swap):
    """The sheet starts exactly on the plane z = .1, but in float64 its weighted points look 1.4e-17 above it."""
    sheet_up = NurbsSurface(1, 1, knots(1), knots(1), tuple(tuple((x, y, z) for y in (-2., 2.))
                                                            for x, z in ((-2., .1), (2., .2))), ((.1, .1), (1., 1.)))
    a, b = (_Surface(SourceDefinition.capture(s), WorkCounters()) for s in (flat(.1), sheet_up))
    (low,), (high,) = cells_of(a), cells_of(b)
    up = np.array(_separation._AXES[2])
    assert (high.points @ up).min() > (low.points @ up).max()               # what a float check would accept
    pair = (b, a, [(high, low, -up)]) if swap else (a, b, [(low, high, up)])
    monkeypatch.setattr(_separation, '_propose', lambda *args: pair[2])
    assert _separation.prove_separated(*pair[:2], 100, 32, lambda: None) == 0


def strip(weight=1.):
    return NurbsSurface(1, 1, knots(1, 6), knots(1), tuple(tuple(
        (4.*i/6, float(y), 4.*i/6) for y in (0, 1)) for i in range(7)), ((weight, weight),)*7)


def plane_across():
    return NurbsSurface(1, 1, knots(1), knots(1), tuple(tuple((x, y, z) for y in (-1., 2.))
                                                        for x, z in ((-1., -.895), (5., 4.955))))


@pytest.mark.parametrize('error', [OverflowError, ZeroDivisionError])
def test_an_exception_of_the_callers_check_is_never_swallowed(monkeypatch, error):
    inside = []
    run = _separation.prove_separated

    def watched(*args):
        inside.append(1)
        try:
            return run(*args)
        finally:
            inside.append(0)
    monkeypatch.setattr(_separation, 'prove_separated', watched)

    def ask_until(position):
        inside.clear()
        polls = [0]

        def check():
            if inside and inside[-1]:
                polls[0] += 1
                if polls[0] == position:
                    raise error('from the caller')
            return False
        query_nurbs_surface_intersection(strip(), plane_across(), tolerances=TolerancePolicy(), cancellation_check=check)
        return polls[0]
    total = ask_until(None)
    assert total >= 8
    for position in range(1, total+1):
        with pytest.raises(error, match='from the caller'):
            ask_until(position)


def test_huge_weights_neither_break_a_certified_crossing_nor_a_saved_curve():
    """Homogeneous coordinates beyond the float64 range are valid: only their ratios matter."""
    from anygeometry.nurbs_surface_intersection import NurbsIntersectionCurve
    from anygeometry.nurbs_surface_intersection.curve import decode_curve, encode_curve

    plane = plane_across()
    result = ask(strip(1e308), plane)
    assert result.status is IntersectionStatus.CERTIFIED and result.stats.boxes_visited > 64
    curve = decode_curve(encode_curve(NurbsIntersectionCurve.from_result(result, 0)))
    context = curve.prepare(first=strip(1e308), second=plane, tolerances=TolerancePolicy())
    assert context.domain[1] == len(result.components[0].arcs)
    plain = ask(strip(1.), plane)
    assert len(plain.components) == len(result.components) == 1


def test_proposed_cells_cover_every_pair_exactly_once():
    a, b = (_Surface(SourceDefinition.capture(s), WorkCounters()) for s in (sheet(0., 3), sheet(.05, 3)))
    found = _separation._propose(a, b, 20000, 32, lambda: None)

    def area(box):
        return (box[0][1]-box[0][0])*(box[1][1]-box[1][0])
    assert sum(area(x.box)*area(y.box) for x, y, _ in found) == 1
    for k, (x, y, _) in enumerate(found):
        for p, q, _ in found[:k]:
            assert any(max(s[0], t[0]) >= min(s[1], t[1]) for s, t in zip(x.box+y.box, p.box+q.box))


def test_separation_respects_the_box_limit_and_cancellation(monkeypatch):
    assert prove(sheet(), sheet(.01), limit=50) == 0
    calls = []

    def stop():
        calls.append(1)
        raise NurbsSurfaceIntersectionCancelled('stop')
    with pytest.raises(NurbsSurfaceIntersectionCancelled):
        prove(sheet(), sheet(.01), tick=stop)
    assert calls == [1]
    # Far too many span pairs are declined before any net is built; a large product is polled while it is built.
    many = [NurbsSurface(1, 1, knots(1, 16), knots(1, 16), tuple(tuple(
        (i/4., j/4., (i+j)/16.+lift) for j in range(17)) for i in range(17))) for lift in (0., .15)]
    calls.clear()
    assert prove(*many, limit=65535, tick=lambda: calls.append(1)) == 0 and not calls
    seen = []
    assert prove(sheet(0., 3), sheet(.05, 3), tick=lambda: seen.append(1)) > 0 and len(seen) >= 18
    # what the search may use is what the caller's limits leave
    evaluated = []
    run = _separation._gap

    def watched(a, b):
        part = math.prod(high-low for low, high in a.box+b.box)         # halved by every subdivision
        evaluated.append(round(-math.log2(part)))
        return run(a, b)
    monkeypatch.setattr(_separation, '_gap', watched)
    assert prove(sheet(), sheet(.01), depth=2) == 0 and max(evaluated) == 2
    evaluated.clear()
    needed = prove(sheet(), sheet(.1)) and len(evaluated)
    assert 1 < needed < 100
    for limit in (needed-1, needed):
        evaluated.clear()
        assert (prove(sheet(), sheet(.1), limit=limit) > 0) is (limit == needed) and len(evaluated) <= limit
    for boxes in (64+needed-1, 64+needed):                   # 64 boxes come first; the planes get the remainder
        reason = ask(sheet(), sheet(.1), max_boxes_per_pair=boxes).atlas.reason
        assert ('separating planes' in reason) is (boxes == 64+needed)
    # one cell against many: polled on the way, not only between rows
    row = NurbsSurface(1, 1, knots(1, 256), knots(1), tuple(tuple((i/64., y, 0.) for y in (0., 1.)) for i in range(257)))
    evaluated.clear()
    at_poll = []
    prove(flat(5.), row, tick=lambda: at_poll.append(len(evaluated)))
    assert max(y-x for x, y in zip(at_poll, at_poll[1:])) <= 64
    limited = ask(sheet(), sheet(.01), max_boxes_per_pair=40)
    assert limited.status is IntersectionStatus.UNCLASSIFIED and limited.atlas.frontier_remaining > 0
    assert 'box budget' in limited.reason


def test_trimmed_parameter_ranges_use_only_the_selected_part():
    whole = flat(0., 2.)
    part = NurbsSurface(1, 1, knots(1), knots(1), whole.controls, u_range=(0., .5))
    a = _Surface(SourceDefinition.capture(part), WorkCounters())
    assert [c.box for c in cells_of(a)] == [((Q(0), Q(1, 2)), (Q(0), Q(1)))]
