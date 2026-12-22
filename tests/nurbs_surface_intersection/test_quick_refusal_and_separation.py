"""Undecidable pairs refuse at once; close pairs are proved apart by exact separating planes."""
from fractions import Fraction as Q
import math
from types import SimpleNamespace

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
    """z = lift - x**2 - y**2 on a skewed chart, highest at one interior point."""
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


def prove(a, b, limit=20000, tick=lambda: None):
    return _separation.prove_separated(*(_Surface(SourceDefinition.capture(s), WorkCounters()) for s in (a, b)),
                                       limit, tick)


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
    """The bow crossed by a cambered deck, deck first. (Once this order certifies, use another mixed pair.)"""
    from anygeometry.bow_example import bow_two_patch
    deck = NurbsSurface(1, 2, knots(1), knots(2), tuple(
        ((x, -7., 2.4), (x, 0., 2.8000000000000003), (x, 7., 2.4)) for x in (14., 21.)))
    result = ask(deck, bow_two_patch()[0])
    assert result.atlas.covered > 0 and result.atlas.unresolved == 1
    assert result.status is IntersectionStatus.UNCLASSIFIED
    assert not result.components and not result.atlas.components and not result.atlas.complete_local_cover


@pytest.mark.parametrize('gap', [.1, .01, -.01])
@pytest.mark.parametrize('spans, weights', [(1, None), (3, None), (1, uneven)])
def test_close_sheets_are_proved_apart(gap, spans, weights):
    result = ask(sheet(0., spans, weights), sheet(gap, spans, weights))
    assert result.status is IntersectionStatus.DISJOINT and result.cover_complete and not result.components
    assert result.atlas.separated_cells > 0 or result.stats.boxes_visited <= 64


def test_touching_and_crossing_surfaces_are_never_proved_apart():
    assert prove(bowl(), flat()) == 0                       # one common point
    assert prove(bowl(1e-9), flat()) == 0                   # a loop of radius 3e-5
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
    cells = [(x, y, _separation._AXES[2]) for x in _separation._cells(a) for y in _separation._cells(b)]
    monkeypatch.setattr(_separation, '_propose', lambda *args: cells)
    assert bool(_separation.prove_separated(a, b, 100, lambda: None)) is (gap > 0)        # a tie proves nothing
    monkeypatch.setattr(_separation, '_propose', lambda *args: [(x, y, -d) for x, y, d in cells])
    assert bool(_separation.prove_separated(a, b, 100, lambda: None)) is (gap < 0)        # the reverse is true there


def test_proposed_cells_cover_every_pair_exactly_once():
    a, b = (_Surface(SourceDefinition.capture(s), WorkCounters()) for s in (sheet(0., 3), sheet(.05, 3)))
    found = _separation._propose(a, b, 20000, lambda: None)

    def area(box):
        return (box[0][1]-box[0][0])*(box[1][1]-box[1][0])
    assert sum(area(x.box)*area(y.box) for x, y, _ in found) == 1
    for k, (x, y, _) in enumerate(found):
        for p, q, _ in found[:k]:
            assert any(max(s[0], t[0]) >= min(s[1], t[1]) for s, t in zip(x.box+y.box, p.box+q.box))


def test_separation_respects_the_box_limit_and_cancellation():
    assert prove(sheet(), sheet(.01), limit=50) == 0
    calls = []

    def stop():
        calls.append(1)
        raise NurbsSurfaceIntersectionCancelled('stop')
    with pytest.raises(NurbsSurfaceIntersectionCancelled):
        prove(sheet(), sheet(.01), tick=stop)
    assert calls == [1]
    limited = ask(sheet(), sheet(.01), max_boxes_per_pair=40)
    assert limited.status is IntersectionStatus.UNCLASSIFIED and limited.atlas.frontier_remaining > 0
    assert 'box budget' in limited.reason


def test_trimmed_parameter_ranges_use_only_the_selected_part():
    whole = flat(0., 2.)
    part = NurbsSurface(1, 1, knots(1), knots(1), whole.controls, u_range=(0., .5))
    a = _Surface(SourceDefinition.capture(part), WorkCounters())
    assert [c.box for c in _separation._cells(a)] == [((Q(0), Q(1, 2)), (Q(0), Q(1)))]
