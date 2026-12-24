"""Boundary pieces certainly apart from a whole probe step are told by kept boxes (``r4_angular_loop._FarPieces``).

The references are the clearance walk (``_piece_clear``), which must clear every such piece where it decides at all, and rounded
points of the piece and the step."""
import math
import random
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import GeometryModel
from anygeometry import material_arrangement as ma
from anygeometry import r4_angular_loop as al
from anygeometry.arrangement_geometry import LinePath
from anygeometry.branch_curves import BezierQuadricCurve
from anygeometry.branch_supports import bezier_quadric_support
from anygeometry.exact_curves import EllipticArc
from anygeometry.extrusions import BezierDirectrix
from anygeometry.plane_ruled import PlaneRuledSupport
from anygeometry.errors import GeometryError
from anygeometry.quadric_algebra import QuadricSupport
from anygeometry.r4_angular_loop import Box
from anygeometry.r4_legacy_member_support import _arrangement_band_scope
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from anygeometry.surfaces import Cone, Cylinder, ExtrudedSurface

try:
    from tests import test_r4_loop_cover as base
except ImportError:
    import test_r4_loop_cover as base

TOLERANCE = 1e-9


def _box(low_u, high_u, low_v, high_v):
    return Box(Fraction(low_u), Fraction(high_u)), Box(Fraction(low_v), Fraction(high_v))


def _chart(sweep=math.tau, start=0., radius=1., height=2., support=None):
    support = support or Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, height, start_angle=start, sweep_angle=sweep)
    return ma._r4_default_order.StoredChart.bind(1, support)


def _far(chart, segment, piece, kept=None, check=None):
    far = al._FarPieces(chart, {} if kept is None else kept, None, check)
    far.at(segment)
    return far.far(0, piece)


def _clear(chart, segment, piece):
    """The clearance walk on the diagonal of the box ``segment``, or None (a refusal of the walk's own arithmetic)."""
    clearance = al.AngularLoop(chart, (), al._metric_error(chart.support))
    ends = [tuple(Box(value, value) for value in corner) for corner in ((segment[0].lo, segment[1].lo), (segment[0].hi, segment[1].hi))]
    return al._piece_clear(clearance, *ends, piece, None)


# ------------------------------------------------------------------------------------------------ fixed boxes

@pytest.mark.parametrize("sweep, period", ((math.tau, 1.), (-math.tau, 1.), (2., math.pi), (-2., math.pi)))
def test_apart_in_every_copy_of_the_chart(sweep, period):
    chart, piece = _chart(sweep), _box(.3, .4, .2, .6)
    for copy in (-2, -1, 0, 1, 2):
        for low, high, answer in ((.1, .2, True), (.45, .5, True), (.1, .35, False), (.32, .35, False), (.35, .5, False),
                                  (.25, .45, False), (.41, .29+period, True), (.41, .31+period, False),
                                  (.39, .29+period, False)):
            assert _far(chart, _box(low+copy*period, high+copy*period, .3, .5), piece) is answer, (copy, low, high)
    # Any angle, apart in height.
    assert _far(chart, _box(-1., 2., .7, .9), piece) and _far(chart, _box(-1., 2., 0., .1), piece)
    assert not _far(chart, _box(-1., 2., .5, .9), piece) and not _far(chart, _box(-1., 2., 0., .3), piece)


def test_a_gap_must_exceed_the_rounding_of_the_comparison():
    chart, piece, gap = _chart(), _box(.25, .5, .25, .5), Fraction(al._FAR_GAP)
    for part, answer in ((Fraction(1, 2), False), (Fraction(2), True)):
        step = float(part*gap)
        assert _far(chart, _box(.5+step, .75, .25, .5), piece) is answer
        assert _far(chart, _box(.1, .25-step, .25, .5), piece) is answer
        assert _far(chart, _box(.6, 1.25-step, .25, .5), piece) is answer
        assert _far(chart, _box(0., 1., .5+step, .75), piece) is answer
        assert _far(chart, _box(0., 1., .1, .25-step), piece) is answer
    # Numbers whose rounding could hide a gap are not compared.
    assert not _far(chart, _box(65., 65.1, .25, .5), piece) and not _far(chart, _box(0., 1., 70., 71.), piece)
    assert not _far(chart, _box(0., .1, .25, .5), _box(.2, .3, .25, 80.))
    huge = Fraction(10)**400                                                 # no binary64 number
    assert not _far(chart, _box(0., .1, .25, huge), piece) and not _far(chart, _box(0., .1, .1, .2), _box(.2, .3, -huge, 1.))


def test_only_cylinders_of_positive_radius_are_served():
    segment, piece = _box(.6, .7, .25, .5), _box(.2, .3, .7, .8)
    assert _far(_chart(), segment, piece)
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., .5, 2.)
    assert not _far(_chart(support=cone), segment, piece)
    assert not _far(_chart(sweep=.05), segment, piece)                       # a period beyond the compared numbers
    flat = _chart()
    wrong = SimpleNamespace(support=flat.support, sweep=flat.sweep, height=flat.height, frame=flat.frame, origin=flat.origin)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(al, "_metric_error", lambda support: Fraction(1))
        assert not _far(wrong, segment, piece)


def test_a_piece_without_a_box_is_left_to_the_walk():
    chart = _chart()
    connector = al._Connector(chart, None, None)
    connector._made = True
    assert not _far(chart, _box(.6, .7, .25, .5), connector)
    connector._box = _box(.2, .3, .7, .8)
    assert _far(chart, _box(.6, .7, .25, .5), connector)


# ------------------------------------------------------------------------------------------------ spans

def _arc(rng, radius=1.):
    slope, start = rng.uniform(-.6, .6), rng.uniform(-3., 3.)
    return EllipticArc((0., 0., rng.uniform(.4, 1.6)), (radius, 0., slope), (0., radius, rng.uniform(-.3, .3)), start,
                       rng.choice((1, -1))*rng.uniform(.1, 4.))


@pytest.mark.parametrize("seed", range(6))
def test_far_pieces_are_those_the_walk_clears(seed):
    rng = random.Random(seed)
    sweep = rng.choice((math.tau, -math.tau, 2.5))
    chart = _chart(sweep, rng.uniform(-3., 3.) if abs(sweep) > 6 else 0.)
    counts, period = {True: 0, False: 0}, math.tau/abs(sweep)
    for _ in range(25):
        if rng.random() < .3:
            angle = rng.uniform(.1, 2.4)
            x, y = math.cos(angle), math.sin(angle)
            curve = LinePath((x, y, rng.uniform(0., 1.)), (x, y, rng.uniform(1.1, 2.)))
        else:
            curve = _arc(rng) if abs(sweep) > 6 else EllipticArc((0., 0., 1.), (1., 0., .4), (0., 1., -.2), .2, rng.uniform(.2, 2.))
        span, kept = al._curve_spans(chart, curve)[0], {}
        points = np.asarray(curve.evaluate(np.linspace(0., 1., 400)))
        angles = (np.arctan2(points[:, 1], points[:, 0])-chart.support.start_angle)/sweep
        for turn in range(6):
            u, v = rng.uniform(0., 1.), rng.uniform(0., 1.)
            if turn % 2:                                        # close to the piece
                beside = rng.randrange(400)
                u, v = angles[beside]+rng.uniform(-.03, .03), points[beside, 2]/2.+rng.uniform(-.03, .03)
            segment = _box(u, u+rng.choice((1e-7, .01, .2)), v, v+rng.choice((1e-7, .01, .1)))
            found = _far(chart, segment, span, kept)
            counts[found] += 1
            if not found:
                continue
            assert _clear(chart, segment, span)
            low, high = float(segment[0].lo), float(segment[0].hi)
            beside = (angles-low) % period > high-low
            level = (points[:, 2]/2. < float(segment[1].lo)) | (points[:, 2]/2. > float(segment[1].hi))
            assert np.all(beside | level)
    assert min(counts.values()) > 15


def _cuts():
    """``(chart, spans)``: lines, arcs (reversed ones too) and Bezier cuts, with and without folds, on full-turn cylinders."""
    rng, chart = random.Random(5), _chart(start=.4)
    lines = [LinePath((math.cos(a), math.sin(a), .2), (math.cos(a), math.sin(a), 1.7)) for a in (.1, 2., -2.8)]
    yield chart, [span for curve in lines for span in al._curve_spans(chart, curve)]
    yield chart, [span for turn in range(8) for span in al._curve_spans(chart, _arc(rng), bool(turn % 2))]
    quadric = QuadricSupport.from_surface(chart.support)
    plates = [BezierQuadricCurve(PlaneRuledSupport((.2, y, .3), (0., 0., 1.5), (1., slope, tilt), 0., 1.), quadric, .1, .7, branch)
              for y, slope, tilt in ((.1, .2, .4), (-.6, -.1, -.3)) for branch in (-1, 1)]
    yield chart, [span for curve in plates for span in al._curve_spans(chart, curve)]
    pipe = Cylinder((-2., .5, .7), (1., 0., 0.), (0., 1., 0.), .3, 8.)
    wall = ExtrudedSurface(BezierDirectrix(((0., 0., 0.), (1., 2., 0.), (2., -1., 0.), (3., 1., 0.))), (.25, 0., 1.5))
    chart = _chart(support=pipe)
    yield chart, [span for curve in bezier_quadric_support(wall, pipe).curves for span in al._curve_spans(chart, curve)]


def test_the_box_of_a_part_holds_all_its_published_points():
    """The ends of the part too: the walk encloses them once more, the kept box is the one over the range."""
    kinds, boxes = set(), 0
    for chart, spans in _cuts():
        support, far = chart.support, al._FarPieces(chart, {}, None, None)
        frame = np.column_stack((support.radial_direction, np.cross(support.axis, support.radial_direction), support.axis))
        assert far.serves and spans
        for span in spans:
            kinds.add((span.kind, span.reverse, span.fold_side is None))
            for depth in (0, 2, 5):
                for index in range(0, 1 << depth, 2 if depth == 5 else 1):
                    box = al._rounded_box(far._box(span, Fraction(index, 1 << depth), Fraction(index+1, 1 << depth)))
                    if box is None:
                        continue
                    boxes += 1
                    t = (index+np.linspace(0., 1., 17))/(1 << depth)
                    t = 1-t if span.reverse else t
                    t = t if span.fold_side is None else (span.fold_side+t)/2
                    x, y, z = ((np.asarray(span.source.evaluate(t))-support.origin) @ frame).T
                    u, v = (np.arctan2(y, x)-support.start_angle)/support.sweep_angle, z/support.height
                    assert np.all((v >= box[2]-1e-13) & (v <= box[3]+1e-13)), (span.kind, depth, index)
                    assert np.all((u-box[0]+1e-13) % 1. <= box[1]-box[0]+2e-13), (span.kind, depth, index)
    assert {("polynomial", False, True), ("ellipse", False, True), ("ellipse", True, True), ("bezier_quadric", False, True),
            ("bezier_quadric", False, False)} <= kinds and boxes > 300


def test_a_slanted_arc_is_told_apart_by_its_parts():
    """The box of the whole arc holds the step; those of its halves and quarters do not."""
    chart = _chart()
    span = al._curve_spans(chart, EllipticArc((0., 0., 1.), (1., 0., .9), (0., 1., 0.), .1, 2.8))[0]
    kept = {}
    assert _far(chart, _box(.1, .11, .2, .21), span, kept)
    assert {depth for _, depth, _ in kept} > {0} and all(depth <= al._FAR_DEPTH for _, depth, _ in kept)
    on = np.asarray(EllipticArc((0., 0., 1.), (1., 0., .9), (0., 1., 0.), .1, 2.8).evaluate(.37))
    u, v = math.atan2(on[1], on[0])/math.tau, on[2]/2.
    kept.clear()
    assert not _far(chart, _box(u-1e-4, u+1e-4, v-1e-4, v+1e-4), span, kept)
    assert max(depth for _, depth, _ in kept) == al._FAR_DEPTH


def test_kept_boxes_are_formed_once_and_a_poll_stops_the_forming():
    chart = _chart()
    span = al._curve_spans(chart, EllipticArc((0., 0., 1.), (1., 0., .9), (0., 1., 0.), .1, 2.8))[0]
    kept, polls = {}, [0]

    def check():
        polls[0] += 1
        if polls[0] == 2:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        _far(chart, _box(.1, .11, .2, .21), span, kept, check)
    assert len(kept) == 1
    assert _far(chart, _box(.1, .11, .2, .21), span, kept, check)
    made = polls[0]
    assert _far(chart, _box(.1, .11, .2, .21), span, kept, check) and polls[0] == made == len(kept)+1


@pytest.mark.parametrize("refusal", (al._BudgetExhausted, GeometryError))
def test_a_refused_lift_is_no_box(monkeypatch, refusal):
    chart = _chart()
    span = al._curve_spans(chart, EllipticArc((0., 0., 1.), (1., 0., .1), (0., 1., 0.), .1, .4))[0]

    def refuse(*arguments):
        raise refusal
    monkeypatch.setattr(al, "_span_uv", refuse)
    kept = {}
    assert not _far(chart, _box(.6, .7, .9, .95), span, kept) and set(kept.values()) == {None}


# ------------------------------------------------------------------------------------------------ the probe

def _probe(domain, first, seen, serve=True):
    """Two probes of an edge as an arrangement makes them; ``serve=False``: of one with a predicate budget."""
    chart, loop = domain._stored_angular_chart(), domain.boundaries[0]
    pieces = al.probe_boundaries(chart, [(range(len(loop)), loop)])
    found = []
    for position in (first, first):
        def decide(point):
            seen.append(point)
            return len(seen) if len(seen) % 3 == 0 else None
        try:
            with _arrangement_band_scope(serve):
                found.append(al.certified_left_probe(chart, loop[position].curve, pieces, position, TOLERANCE, decide))
        except TrimMembershipRefusal as refusal:
            found.append(str(refusal))
    return found, pieces


@pytest.mark.parametrize("name", [name for name in base.SHAPES if name != "far from the origin"])
def test_a_probe_decides_as_with_every_piece_walked(monkeypatch, name):
    model, face, _ = base.panel(**base.SHAPES[name])
    domain = ma.MaterialDomain.from_model(model, face)
    for first in range(len(domain.boundaries[0])):
        seen, walked = [], []
        found, pieces = _probe(domain, first, seen)
        with monkeypatch.context() as patch:
            patch.setattr(al._FarPieces, "at", lambda self, segment: None)
            expected, _ = _probe(domain, first, walked)
        assert found == expected and seen == walked
        assert pieces._far_boxes and all(box is None or set(map(type, box)) == {float} for box in pieces._far_boxes.values())
        for (position, depth, index), box in pieces._far_boxes.items():         # each is that of its own piece and part
            alone, part = al._FarPieces(domain._stored_angular_chart(), {}, None, None), Fraction(1, 1 << depth)
            assert box == al._rounded_box(alone._box(pieces[position][1], index*part, (index+1)*part)), (position, depth, index)
        compared, far = set(), al._FarPieces.far
        with monkeypatch.context() as patch:
            patch.setattr(al._FarPieces, "far", lambda self, position, piece: compared.add(
                next(k for k, other in enumerate(pieces) if other[1] is piece)) or far(self, position, piece))
            patch.setattr(al, "probe_boundaries", lambda *arguments: pieces)
            _probe(domain, first, [])
        assert compared == {position for position, _, _ in pieces._far_boxes}
        assert _probe(domain, first, [], serve=False)[1]._far_boxes == {}


def test_most_pieces_of_a_long_boundary_are_not_walked(monkeypatch):
    """A tube cut out by 24 arcs in a zigzag: a probe walks only the few beside it, and tries the long step."""
    model = GeometryModel()
    angles = np.linspace(.3, 2.7, 13)
    low = [EllipticArc((0., 0., .5), (1., 0., .1), (0., 1., .05), float(a), float(b-a)) for a, b in zip(angles, angles[1:])]
    high = [EllipticArc((0., 0., 1.5), (1., 0., .1), (0., 1., .05), float(a), float(b-a)) for a, b in zip(angles, angles[1:])]
    edges, ends = [], []
    for arcs in (low, high):
        ids = [model.add_point(*map(float, np.asarray(arcs[0].evaluate(np.asarray((0.,)))[0])))]
        for arc in arcs:
            ids.append(model.add_point(*map(float, np.asarray(arc.evaluate(np.asarray((1.,)))[0]))))
            edges.append(model.add_curve(ids[-2], ids[-1], arc))
        ends.append((ids[0], ids[-1]))
    right, left = model.add_line(ends[0][1], ends[1][1]), model.add_line(ends[1][0], ends[0][0])
    face = model.add_face([*edges[:12], right, *edges[12:], left],
                          surface=Cylinder((0., 0., 0.), (0., 0., 1.), (0., -1., 0.), 1., 2., sweep_angle=math.tau))
    domain = ma.MaterialDomain.from_model(model, face)
    calls, clear = [], al._piece_clear
    monkeypatch.setattr(al, "_piece_clear", lambda *a: calls.append(1) or clear(*a))
    found, _ = _probe(domain, 5, [])
    here, calls[:] = len(calls), []
    monkeypatch.setattr(al._FarPieces, "at", lambda self, segment: None)
    assert _probe(domain, 5, [])[0] == found
    assert here*2 < len(calls)


def test_a_predicate_budget_that_was_enough_still_is():
    """An explicit ``max_predicates`` counts the polls of the walks: the boxes, which poll too, are not used with one."""
    model, face, _ = base.panel(**base.SHAPES["steep arcs"])
    domain = ma.MaterialDomain.from_model(model, face)
    options = dict(tolerance=1e-9, area_tolerance=1e-7)
    assert repr(ma.arrange_material(domain, (), max_predicates=175, **options).cells) == repr(ma.arrange_material(domain, (), **options).cells)
