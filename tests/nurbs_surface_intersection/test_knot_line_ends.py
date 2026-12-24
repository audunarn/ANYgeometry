"""Intersection curves that end where an edge meets a knot line (N3c).

Such a point ends the curve only when the surfaces meet in nothing else across
the knot line. A second piece there, or a point without any curve, is refused.
"""
import json
import sys
from dataclasses import replace
from fractions import Fraction as Q

import pytest

from anygeometry.nurbs import NurbsSurface
from anygeometry.nurbs_surface_intersection import (
    IntersectionStatus, NurbsIntersectionCurve, _atlas, _corner, decode_curve, encode_curve)
from anygeometry.nurbs_surface_intersection._certificate import _Pair
from anygeometry.nurbs_surface_intersection._continuation import Graphs
from anygeometry.nurbs_surface_intersection._records import CoverWitness, SectionRoot
from anygeometry.nurbs_surface_intersection._source import Limits, SourceDefinition, WorkCounters
from anygeometry.tolerance import TolerancePolicy
from test_corner_ends import (
    ask, assert_loads, both_orders, bow, cell_at, crossing_planes, end_values, knots, pair_of, pipe, plane, prove_cell,
    reload, values)

HALF = Q(1, 2)
LIMIT = 'cells after a point where an edge meets a knot line'
ALONE = 'an edge meets a knot line in a point that no certified curve contains'
TWO = 'two curve pieces end in the same point where an edge meets a knot line'


def bulkhead(multiplicity):
    """Over the full width of the ship, with a knot at the centre plane y = 0."""
    across = ((16.5, -7.), (17.5, -3.))+((17.5, 0.),)*(multiplicity == 2)+((17.5, 3.), (16.5, 7.))
    return NurbsSurface(2, 1, knots(2, 2, multiplicity), knots(1), tuple(((x, y, -1.), (x, y, 3.)) for x, y in across))


def deck(multiplicity):
    across = ((-7., 2.4), (-3.5, 2.6))+((0., 2.6),)*(multiplicity == 2)+((3.5, 2.6), (7., 2.4))
    return NurbsSurface(1, 2, knots(1), knots(2, 2, multiplicity), tuple(
        tuple((x, y, z) for y, z in across) for x in (15., 21.)))


def half_deck():
    return NurbsSurface(1, 2, knots(1), knots(2), tuple(
        ((x, 0., 2.6), (x, 3.5, 2.6), (x, 7., 2.4)) for x in (14., 21.)))


def roof(degree=1, low=-.875, high=1.25):
    """z = -|x|, or lower with curved slopes; the ridge is a knot line."""
    line = ((-1., -1.), (0., 0.), (1., -1.)) if degree == 1 else ((-1., -1.), (-.5, -.25), (0., 0.), (.5, -.25), (1., -1.))
    return NurbsSurface(degree, 1, knots(degree, 2, degree), knots(1), tuple(((x, low, z), (x, high, z)) for x, z in line))


def upright(first, last, heights):
    """A plane wall between two points; the lower and the upper height at each."""
    return plane(tuple(tuple((*point, z) for z in pair) for point, pair in zip((first, last), heights)))


def above(tilt=0.):
    """Its lower edge z = tilt*x passes through the ridge."""
    return upright((-.75, 0.), (1.125, 0.), ((-.75*tilt, 1.), (1.125*tilt, 1.)))


def below(x0=-.75, x1=1.125, foot=-1., tilt=0., bulge=0.):
    """Its upper edge z = tilt*x touches or crosses the ridge."""
    if not bulge:
        return upright((x0, 0.), (x1, 0.), ((foot, tilt*x0), (foot, tilt*x1)))
    return NurbsSurface(2, 1, knots(2), knots(1), tuple(
        ((x, y, foot), (x, y, tilt*x)) for x, y in ((x0, 0.), ((x0+x1)/2, bulge), (x1, 0.))))


def slab(slope, x0=-.875, x1=.75):
    """The plane y = -slope*z."""
    return plane(tuple(tuple((x, slope*h, -h) for h in (-.25, 1.5)) for x in (x0, x1)))


def kite(twist=0., right=(.75, -.375), left=(-.75, -.375)):
    """Its corner lies on the ridge; the two edges go down on either side."""
    def at(u, v):
        return u*left[0]+v*right[0], .25+twist*u*v+.0625*(v-u), u*left[1]+v*right[1]
    return plane(tuple(tuple(at(u, v) for v in (0., 1.)) for u in (0., 1.)))


def across_the_ridge_end(shift=0.):
    """Through the end of the ridge (0, 0, 0), which is the middle of the wall when nothing is shifted."""
    return upright((-.5-shift, -.5-shift), (.5-shift, .5-shift), ((-1., 1.),)*2)


# name: surfaces, the point where an edge meets the knot line
ENDS = {
    'half pipe, quarter pipe': (lambda: (
        pipe((0., 0., 0.), 1., 'x', -3., 3., 2), pipe((0., 0., 0.), .5, 'z', 0., 3., 1)), None),
    'half bow, full bulkhead': (lambda: (bow(), bulkhead(1)), (None, 0., None)),
    'half bow, full bulkhead, double knot': (lambda: (bow(), bulkhead(2)), (17.5, 0., None)),
    'half bow, full deck': (lambda: (bow(), deck(1)), (None, 0., 2.6)),
    'half bow, full deck, double knot': (lambda: (bow(), deck(2)), (None, 0., 2.6)),
    'half deck, full bulkhead': (lambda: (half_deck(), bulkhead(1)), (17.5, 0., 2.6)),
    'half deck, full bulkhead, double knot': (lambda: (half_deck(), bulkhead(2)), (17.5, 0., 2.6)),
    'edge steeper than the roof': (lambda: (above(1.5), roof()), (0., 0., 0.)),
    'edge and knot line of one surface': (lambda: (roof(low=0.), slab(.5, 0.)), (0., 0., 0.)),
    'corner on the ridge': (lambda: (upright((0., .25), (.75, .375), ((-1., 0.),)*2), roof()), (0., .25, 0.)),
    'corner on the ridge, curved': (lambda: (upright((0., .25), (.75, .375), ((-1., 0.),)*2), roof(2)), (0., .25, 0.)),
    'wall through the end of the ridge': (lambda: (across_the_ridge_end(), roof(low=0.)), (0., 0., 0.)),
    'wall through the end of the ridge, curved': (lambda: (across_the_ridge_end(), roof(2, 0.)), (0., 0., 0.)),
    'wall through the end of the ridge, off its middle': (lambda: (across_the_ridge_end(.125), roof(low=0.)), (0., 0., 0.)),
}
_answers = {}


def answer(name, order):
    if (name, order) not in _answers:
        first, second = both_orders(ENDS[name][0])[order]
        _answers[name, order] = first, second, ask(first, second)
    return _answers[name, order]


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('name', ENDS)
def test_a_curve_may_end_where_an_edge_meets_a_knot_line(name, order):
    first, second, result = answer(name, order)
    assert result.status is IntersectionStatus.CERTIFIED and result.cover_complete, result.reason
    assert len(result.components) == 1 and not result.components[0].closed
    lines = [axis for s in (first, second) for axis in (s.knots_u, s.knots_v)]
    crossing = [exact for _, exact in end_values(result)
                if any(0 < x < 1 and x in lines[k] for k, x in exact.items()) and any(x in (0, 1) for x in exact.values())]
    assert len(crossing) == 1                   # one end lies on an edge and on an inner knot line, by exact value
    point = ENDS[name][1]
    if point is not None:
        shape = NurbsIntersectionCurve.from_result(result).prepare(
            first=first, second=second, tolerances=TolerancePolicy()).shape()
        ends = [shape.evaluate(t) for t in (Q(0), Q(1))]
        assert any(all(want is None or abs(have-want) < 1e-9 for have, want in zip(end, point)) for end in ends)


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('name', ENDS)
def test_such_a_curve_can_be_used_and_saved(name, order):
    first, second, result = answer(name, order)
    assert result.status is IntersectionStatus.CERTIFIED, result.reason
    before, after = (values(c.prepare(first=first, second=second, tolerances=TolerancePolicy()), len(c.segments))
                     for c in reload(result))
    assert before == after
    assert_loads(first, second, result)


def smooth():
    """The wall's upper edge passes exactly through the knot line of a smooth roof, and cuts it once more further on."""
    profile = NurbsSurface(2, 1, knots(2, 2, 1), knots(1), tuple(
        ((x, -1., z), (x, 1., z)) for x, z in ((-1., -1.), (-.5, 0.), (.5, .5), (1., -1.))))
    return profile, upright((-.75, 0.), (1.125, 0.), ((-4., .625), (-4., -.3125)))


def cropped():
    """The edge of the roof's reversed range 0.75 .. 0.25 meets the fold of the wall."""
    wall = NurbsSurface(1, 1, knots(1, 2), knots(1), tuple(
        ((x, y, .25), (x, y, 1.25)) for x, y in ((.75, .5), (-.125, -.25), (-1., -1.))))
    ridge = tuple(((x, -.75, z), (x, 0., z)) for x, z in ((-.75, -1.), (-.5, .5), (.25, 1.)))
    return wall, NurbsSurface(1, 1, knots(1, 2), knots(1), ridge, None, (.75, .25), None)


def cropped_corner():
    """No knot line: a corner end on an edge inside the knot span."""
    wall = NurbsSurface(1, 1, knots(1), knots(1), (
        ((.25, -.5, -.5), (-.75, 1.25, -1.2500000000000002)), ((.25, -.5, .5), (-.75, 1.25, -.5))), None, None, (1., 0.))
    return wall, NurbsSurface(1, 1, (0., 0., .875, 1., 1.), knots(1), tuple(((x, .25, z), (x, 1.25, z)) for x, z in (
        (-.75, -.7499999999990905), (.25, .75), (1., .5))), None, (0., .5), None)


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('make, count', [(smooth, 2), (cropped, 1), (cropped_corner, 1)])
def test_every_curve_of_a_certified_pair_can_be_used_and_saved(make, count, order):
    """The file's own proof failed for a wide end box, and for a box past a knot line outside the cropped surface."""
    first, second = make()[::-1] if order else make()
    result = ask(first, second)
    assert result.status is IntersectionStatus.CERTIFIED and len(result.components) == count, result.reason
    for i in range(count):
        curve = NurbsIntersectionCurve.from_result(result, i)
        before, after = (values(c.prepare(first=first, second=second, tolerances=TolerancePolicy()), len(c.segments))
                         for c in (curve, decode_curve(json.loads(json.dumps(encode_curve(curve))))))
        assert before == after


REFUSED = {
    'an edge touches the ridge from above': (lambda: (above(), roof()), ALONE),
    'an edge touches a double knot from above': (lambda: (above(), roof(2)), ALONE),
    'a tilted edge touches the ridge from above': (lambda: (above(.25), roof()), ALONE),
    'a corner touches the ridge from above': (lambda: (upright((0., .25), (.75, .375), ((0., 1.),)*2), roof()), ALONE),
    'a plane touches the end of the ridge': (lambda: (roof(low=0.), slab(-.5)), ALONE),
    'from below': (lambda: (below(), roof()), TWO),
    'from below, tilted': (lambda: (below(tilt=.25), roof()), TWO),
    'from below, tilted the other way': (lambda: (below(tilt=-.5), roof()), TWO),
    'from below, short': (lambda: (below(-.5, .5, -2.), roof()), TWO),
    'from below, bulged': (lambda: (below(bulge=.5), roof()), TWO),
    'from below, bulged and tilted': (lambda: (below(bulge=.5, tilt=.25), roof()), TWO),
    'from below, curved roof': (lambda: (below(), roof(2)), TWO),
    'from below, curved roof, bulged and tilted': (lambda: (below(bulge=.4, tilt=-.25), roof(2)), TWO),
    'from below, curved roof, short': (lambda: (below(-.5, .625, -2.), roof(2)), TWO),
    'two pieces from the end of the ridge': (lambda: (roof(low=0.), slab(.5)), TWO),
    'two pieces from the end of a curved ridge': (lambda: (roof(2, 0.), slab(.5)), TWO),
    'two pieces from a corner on the ridge': (lambda: (kite(), roof()), TWO),
    'two pieces from a twisted corner': (lambda: (kite(.25), roof()), TWO),
    'two pieces from an uneven corner': (lambda: (kite(0., (.75, -.25), (-.5, -.375)), roof()), TWO),
    'two pieces from a corner, curved roof': (lambda: (kite(), roof(2)), ''),
    'an edge and a knot line of each surface': (lambda: (NurbsSurface(1, 1, knots(1, 2), knots(1), tuple(
        ((x, y, -1.), (x, y, 0.)) for x, y in ((-.5, -.25), (0., .25), (.5, .5)))), roof()), ''),
    'the end of the ridge on a knot line of the wall': (lambda: (NurbsSurface(1, 1, knots(1, 2), knots(1), tuple(
        ((x, y, -1.), (x, y, 1.)) for x, y in ((-.5, -.25), (0., 0.), (.5, .5)))), roof(low=0.)), ''),
}


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('name', REFUSED)
def test_a_second_piece_or_a_point_alone_is_refused(name, order):
    make, text = REFUSED[name]
    result = ask(*both_orders(make)[order])
    assert result.status is IntersectionStatus.UNCLASSIFIED and not result.components and not result.cover_complete
    assert text in result.reason, result.reason


def test_a_point_alone_is_refused_also_beside_a_real_curve():
    """The roof has two ridges. The wall stands on the first and cuts through the second part."""
    line = ((-1., -1.), (0., 0.), (1., -1.), (2., 1.))
    folded = NurbsSurface(1, 1, (0., 0., .25, .5, 1., 1.), knots(1), tuple(((x, -1., z), (x, 1., z)) for x, z in line))
    wall = upright((-.75, 0.), (2.5, .5), ((0., 2.),)*2)
    for pair in ((folded, wall), (wall, folded)):
        result = ask(*pair)
        assert result.status is IntersectionStatus.UNCLASSIFIED and result.atlas.covered and ALONE in result.reason
    beside = upright((.5, 0.), (2.5, .5), ((0., 2.),)*2)        # it does not reach the first ridge
    assert ask(folded, beside).status is IntersectionStatus.CERTIFIED


@pytest.mark.parametrize('order', [0, 1])
def test_both_ends_may_lie_on_knot_lines(order):
    """An arch between two ridges; the wall stands on both ridges."""
    line = ((-1., -1.), (-.5, -.5), (0., 0.), (.5, .5), (1., 0.), (1.5, -.5), (2., -1.))
    arch = NurbsSurface(2, 1, (0., 0., 0., .25, .25, .5, .5, 1., 1., 1.), knots(1), tuple(
        ((x, -1., z), (x, 1., z)) for x, z in line))
    pair = arch, upright((-.75, 0.), (1.75, .5), ((0., 2.),)*2)
    result = ask(*(pair[::-1] if order else pair))
    assert result.status is IntersectionStatus.CERTIFIED and len(result.components) == 1, result.reason
    assert sorted(exact[2*order] for _, exact in end_values(result)) == [Q(1, 4), Q(1, 2)]


# ---- the work limit ---------------------------------------------------------------------------------------------


def beside_an_edge(corner):
    """The curve runs 1e-12 beside an edge of the roof: no cell is decided there before the box limit."""
    profile = NurbsSurface(1, 1, knots(1, 3), knots(1), tuple(
        ((x, -1.25, z), (x, .75, z)) for x, z in ((-.75, 1.25), (-.5, .25), (0., -.5), (.75, -.5))))
    return profile, upright((corner, -1.), (1.25, 1.25), ((-0.5000000000009095, .25), (-0.5000000000000001, 1.)))


def test_the_search_past_a_knot_line_is_limited(monkeypatch):
    """The search was refused at once at the knot line; without the limit it went on for 17 minutes."""
    monkeypatch.setattr(_atlas, '_PAST_KNOT_LINE', 60)
    boxes = Limits(max_boxes_per_pair=300)
    result = ask(*beside_an_edge(-.5), qualification=boxes)
    assert result.status is IntersectionStatus.UNCLASSIFIED and not result.components
    assert LIMIT in result.reason and result.atlas.frontier_remaining > 0
    assert 60 < result.stats.boxes_visited < 120
    same = ask(*beside_an_edge(-.5), qualification=Limits(max_boxes_per_pair=result.stats.boxes_visited))
    assert LIMIT not in same.reason and same.atlas.frontier_remaining == result.atlas.frontier_remaining
    # The limit belongs to the knot line: beside it the search has only its ordinary limits.
    result = ask(*beside_an_edge(-.4375), qualification=boxes)
    assert result.status is IntersectionStatus.UNCLASSIFIED and LIMIT not in result.reason
    assert result.stats.boxes_visited == 300


@pytest.mark.parametrize('name', ['edge steeper than the roof', 'half deck, full bulkhead'])
def test_the_limit_counts_from_the_first_point_on_the_knot_line(name, monkeypatch):
    first, second = ENDS[name][0]()
    seen, at_cell = [], _corner.Corners.at_cell

    def watched(self, *args):
        proof, stats = at_cell(self, *args), sys._getframe(1).f_locals['stats']
        seen.append((stats.boxes_visited, self.past_knot_line))
        return proof
    monkeypatch.setattr(_corner.Corners, 'at_cell', watched)
    whole = ask(first, second)
    needed = whole.stats.boxes_visited-next(boxes for boxes, past in seen if past)
    assert whole.status is IntersectionStatus.CERTIFIED and needed > 0
    for limit, status in ((needed, IntersectionStatus.CERTIFIED), (needed-1, IntersectionStatus.UNCLASSIFIED)):
        monkeypatch.setattr(_atlas, '_PAST_KNOT_LINE', limit)
        assert ask(first, second).status is status


@pytest.mark.parametrize('order', [0, 1])
def test_a_single_point_on_the_knot_line_starts_the_limit(order, monkeypatch):
    monkeypatch.setattr(_atlas, '_PAST_KNOT_LINE', 0)
    pair = (roof(), above()) if order else (above(), roof())
    result = ask(*pair)
    assert result.status is IntersectionStatus.UNCLASSIFIED and LIMIT in result.reason and not result.atlas.covered


def test_the_limit_never_starts_without_a_point_on_a_knot_line(monkeypatch):
    monkeypatch.setattr(_atlas, '_PAST_KNOT_LINE', 0)
    for make in (lambda: (bow(), half_deck()), cropped_corner):          # both end in a corner
        assert ask(*make()).status is IntersectionStatus.CERTIFIED


# ---- the rules --------------------------------------------------------------------------------------------------


def matched(result, first, second, contacts, curve_ends):
    a, b = (_atlas._Surface(SourceDefinition.capture(s), WorkCounters()) for s in (first, second))
    Graphs(a, b, result.atlas.witnesses, Limits(), WorkCounters(), lambda: None, curve_ends).match_knot_line_ends(contacts)


@pytest.fixture(scope='module')
def ridge_end():
    """The query of one curve that ends on the ridge, with what ``stitch`` was given."""
    from anygeometry.nurbs_surface_intersection import _continuation
    first, second = ENDS['edge steeper than the roof'][0]()
    given, stitch = [], _continuation.stitch
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_continuation, 'stitch', lambda *args: given.append(args[6:]) or stitch(*args))
        result = ask(first, second)
    (curve_ends, contacts), = given
    return result, first, second, curve_ends, contacts


def test_an_end_and_a_point_across_the_line_belong_together(ridge_end):
    result, first, second, curve_ends, contacts = ridge_end
    matched(result, first, second, contacts, curve_ends)
    (spans, (faces, box)), = {(spans, (faces, box)) for spans, (faces, box) in contacts}
    assert sorted(face[:2] for face in faces) in ([(1, 0), (2, 0)], [(1, 0), (2, 1)])

    def refused(changed, ends, text):
        with pytest.raises(_atlas.GeometryError, match=text):
            matched(result, first, second, changed, ends)
    refused([], curve_ends, TWO)
    refused(contacts, {}, ALONE)
    # The same point on another place of the ridge, or in the curve's own span, or on another line.
    aside = tuple((low+Q(1, 4), high+Q(1, 4)) if k == 3 else (low, high) for k, (low, high) in enumerate(box))
    refused([(spans, (faces, aside))], curve_ends, TWO)
    refused([*contacts, (spans, (faces, aside))], curve_ends, ALONE)
    own = next(iter({result.atlas.witnesses[wi].spans for wi in curve_ends}))
    assert own != spans
    refused([(own, (faces, box))], curve_ends, TWO)
    # The same place on the line, stated in the curve's own span: the box has the right native values.
    knot = next(face for face in faces if face.coordinate == 2)
    turned = tuple(_corner.Face(2, 1-knot.side, 1-knot.at) if face is knot else face for face in faces)
    refused([(own, (turned, box[:2]+((1-knot.at,)*2, box[3])))], curve_ends, TWO)
    # A point on the wall of the curve's box, or just inside it.
    wi, = curve_ends
    for low, fits in ((box[3][0], False), (box[3][0]-Q(1, 1 << 70), True)):
        region = tuple((low, high[1]) if k == 3 else high for k, high in enumerate(result.atlas.witnesses[wi].region))
        moved = replace(result, atlas=replace(result.atlas, witnesses=tuple(
            replace(w, region=region) if i == wi else w for i, w in enumerate(result.atlas.witnesses))))
        if fits:
            matched(moved, first, second, contacts, curve_ends)
        else:
            with pytest.raises(_atlas.GeometryError, match=TWO):
                matched(moved, first, second, contacts, curve_ends)
    # Without its knot line it is another kind of point.
    refused([(spans, (tuple(face for face in faces if face is not knot), box))], curve_ends, TWO)
    # Another free coordinate does not single out one point of the knot line.
    other = replace(result, atlas=replace(result.atlas, witnesses=tuple(
        replace(w, free_coordinate=0) for w in result.atlas.witnesses)))
    with pytest.raises(_atlas.GeometryError, match=TWO):
        matched(other, first, second, contacts, curve_ends)
    wide = tuple((low, high) if low == high else (Q(0), Q(1)) for low, high in box)
    refused([(spans, (faces, wide))], curve_ends, TWO)


def test_two_spans_share_a_knot_line_only_when_they_meet_there_in_one_edge(monkeypatch):
    grid = (0., .5, 1.)
    floor = NurbsSurface(1, 1, knots(1, 2), knots(1, 2), tuple(tuple((x, y, x*y) for y in grid) for x in grid))
    a, b = (_atlas._Surface(SourceDefinition.capture(s), WorkCounters()) for s in (floor, folded_wall(0.)[1]))
    here, east, north, diagonal = (((i, j), (0, 0)) for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)))

    def shares(*args):
        return Graphs(a, b, (), Limits(), WorkCounters(), lambda: None).shared_line(*args)
    half = Q(1, 2)
    assert shares(here, east, 0, half) and shares(east, here, 0, half) and shares(north, here, 1, half)
    assert not any(shares(*args) for args in (
        (here, here, 0, half), (here, diagonal, 0, half), (here, ((1, 0), (1, 0)), 0, half), (here, east, 1, half), (here, east, 0, Q(0)),
        (east, here, 0, Q(1))))
    piece = a.piece
    monkeypatch.setattr(a, 'piece', lambda i, j: piece(0, j))       # another edge on the other side
    assert not shares(here, east, 0, half)


def test_a_wide_box_is_not_on_a_seam():
    first, second = folded_wall(0.)
    a, b = (_atlas._Surface(SourceDefinition.capture(s), WorkCounters()) for s in (first, second))
    region = ((HALF-Q(1, 8), HALF+Q(1, 8)),)*4
    witnesses = tuple(CoverWitness(((0, 0), (i, 0)), region, 2, region) for i in (0, 1))
    graphs = Graphs(a, b, witnesses, Limits(), WorkCounters(), lambda: None)
    for low, found in ((Q(0), True), (-Q(1, 8), False), (Q(1, 8), False)):
        box = region[:2]+((min(low, 0), max(low, 0)),)+region[3:]
        assert graphs.seam_incidence(SectionRoot(1, 2, Q(0), box), 0) == found
        assert not graphs.seam_incidence(SectionRoot(1, 0, Q(0), box), 0)
        graphs.witnesses = (replace(witnesses[0], free_coordinate=0), witnesses[1])
        assert not graphs.seam_incidence(SectionRoot(1, 2, Q(0), box), 0)
        graphs.witnesses = witnesses


def folded_wall(start):
    """The floor over the unit square and a wall with a knot line at x = start; it crosses the floor's edge x = 0."""
    floor, _ = crossing_planes(0.)
    return floor, NurbsSurface(1, 1, knots(1, 2), knots(1), tuple(
        ((x, .25+x/2, -1.), (x, .25+x/2, 1.)) for x in (start-1., start, start+1.)))


@pytest.mark.parametrize('start, kind', [(0., 'graph'), (2.**-10, None)])
@pytest.mark.parametrize('order', [(0, 2, 1), (2, 0, 1)])
def test_the_knot_coordinate_counts_only_for_a_point_on_the_knot_line(start, kind, order, monkeypatch):
    """Else a pair that is certified without it could get other proof boxes."""
    first, second = folded_wall(start)
    a, b = (_atlas._Surface(SourceDefinition.capture(s), WorkCounters()) for s in (first, second))
    spans, clips, cell = ((0, 0), (1, 0)), ((Q(0), Q(1)),)*4, cell_at(start, Q(1, 16))
    cell = ((Q(0), cell[0][1]),)+cell[1:]
    pair = _Pair.from_pieces(a.piece(0, 0), b.piece(1, 0)).anchored(cell)
    corners, tried, prove = _corner.Corners(a, b, 'filtered', lambda: None), [], _corner.prove
    monkeypatch.setattr(_corner.Corners, 'may_end', staticmethod(lambda *args: True))     # the cheap test in front
    monkeypatch.setattr(_corner, 'prove', lambda *args, **options: tried.append(args[-1]) or prove(*args, **options))
    proof = corners.at_cell(pair, spans, cell, clips, order, False)
    assert (proof and proof.kind) == kind and corners.active == (kind is not None) and tried[0] == 2
    if kind is None:
        assert corners.beside[spans] == [cell] and tried.count(2) == 1
        smaller = tuple((low, (low+high)/2) for low, high in cell)
        assert corners.knot_lines(pair, spans, smaller, [_corner.Face(0, 0, Q(0)), _corner.Face(2, 0, Q(0))],
                                  corners.edges(spans, clips), False) == ()


def test_the_limit_also_starts_when_the_ordinary_attempt_finds_the_point(monkeypatch):
    first, second = folded_wall(0.)
    a, b = (_atlas._Surface(SourceDefinition.capture(s), WorkCounters()) for s in (first, second))
    spans, clips, cell = ((0, 0), (1, 0)), ((Q(0), Q(1)),)*4, ((Q(0), Q(1, 16)),)+cell_at(0., Q(1, 16))[1:]
    pair = _Pair.from_pieces(a.piece(0, 0), b.piece(1, 0)).anchored(cell)
    monkeypatch.setattr(_corner.Corners, 'knot_lines', lambda *args: ())
    corners = _corner.Corners(a, b, 'filtered', lambda: None)
    proof = corners.at_cell(pair, spans, cell, clips, (2, 0, 1), True)
    assert proof.kind == 'graph' and corners.past_knot_line
    monkeypatch.setattr(_corner, 'prove', lambda *args, **options: _corner.EMPTY)
    assert corners.at_cell(pair, spans, cell, clips, (2, 0, 1), True).kind == 'empty' and corners.past_knot_line


def test_the_knot_coordinate_is_not_tried_for_ever(monkeypatch):
    first, second = folded_wall(0.)
    a, b = (_atlas._Surface(SourceDefinition.capture(s), WorkCounters()) for s in (first, second))
    spans, clips, cell = ((0, 0), (1, 0)), ((Q(0), Q(1)),)*4, cell_at(0., Q(1, 16))
    pair = _Pair.from_pieces(a.piece(0, 0), b.piece(1, 0)).anchored(cell)
    corners = _corner.Corners(a, b, 'filtered', lambda: None)
    touched, edges = [_corner.Face(0, 0, Q(0)), _corner.Face(2, 0, Q(0))], corners.edges(spans, clips)
    assert corners.knot_lines(pair, spans, cell, touched, edges, False) == (2,)
    assert corners.knot_lines(pair, spans, cell, touched[1:], edges, False) == ()       # no edge near it
    monkeypatch.setattr(_corner, 'prove', lambda *args, **options: _corner.UNDECIDED)
    assert corners.at_cell(pair, spans, cell, clips, (0, 2, 1), False) is None
    assert corners.vain == 1 and not corners.beside                 # nothing is known, so a smaller cell is tried again
    assert corners.knot_lines(pair, spans, cell, touched, edges, False) == (2,)
    corners.vain = _corner._TRIES
    assert corners.knot_lines(pair, spans, cell, touched, edges, False) == ()
    assert corners.knot_lines(pair, spans, cell, touched, edges, True) == (2,)          # a cell that cannot be split


@pytest.mark.parametrize('start, kind', [(0., 'contact'), (2.**-50, 'graph'), (-2.**-50, 'empty')])
def test_a_point_on_an_edge_and_a_knot_line_is_a_contact(start, kind):
    """The wall comes from x < 0 and goes on in its next span at x = start; the floor begins at x = 0."""
    floor, _ = crossing_planes(0.)
    away = plane(tuple(((x, .25+x/2, -1.), (x, .25+x/2, 1.)) for x in (start-1., start)))
    half, edges = Q(1, 16), [(k, s) for k in range(4) for s in (0, 1) if (k, s) != (2, 1)]
    cell = ((Q(0), half), (Q(1, 4)-half, Q(1, 4)+half), (1-half, Q(1)), (Q(1, 2)-half, Q(1, 2)+half))
    proof = prove_cell(floor, away, cell, 2, edges=edges)
    assert proof.kind == kind, proof
    if kind == 'contact':
        (faces, box), = proof.ends
        assert {face[:2] for face in faces} == {(0, 0), (2, 1)}
        assert box[0] == (0, 0) and box[2] == (1, 1) and _corner._width(box) < _corner._CONTACT


def test_two_knot_lines_and_an_edge_in_one_point_are_refused():
    """The corner of the wall lies on the floor's edge; two of the three faces are read as knot lines."""
    wall = plane((((0., .25, 0.), (0., .25, 1.)), ((-1., -.25, 0.), (-1., -.25, 1.))))
    half = Q(1, 16)
    cell = ((Q(0), half), (Q(1, 4)-half, Q(1, 4)+half), (Q(0), half), (Q(0), half))
    edges = [(k, s) for k in range(4) for s in (0, 1) if (k, s) not in ((2, 0), (3, 0))]
    region = ((-half, half), (Q(1, 8), Q(3, 8)), (Q(0), half), (-half, half))
    faces = (_corner.Face(0, 0, Q(0)), _corner.Face(2, 0, Q(0)))
    proof = _corner._single_point(pair_of(crossing_planes(0.)[0], wall, cell), region, faces, region, ((Q(0), Q(1)),)*4,
                                  set(edges), lambda: None)
    assert (proof.kind, proof.reason) == ('refused', _corner.ON_KNOT_LINE)
