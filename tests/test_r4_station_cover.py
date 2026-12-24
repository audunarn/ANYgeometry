"""Stations of a curve on a full-turn cylinder face are answered from kept boundary boxes (``r4_loop_cover.StationCover``).

The reference is the exact walk on the same question with the boxes set aside: where the walk answers, the answers are equal;
where it refuses, the kept answer is checked against the panel's own formula."""
import math
import random
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import GeometryError
from anygeometry import exact_predicates as ep
from anygeometry import material_arrangement as ma
from anygeometry import r4_angular_loop as al
from anygeometry import r4_loop_cover as lc
from anygeometry import r4_trim_membership as tm
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.r4_angular_loop import Box
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.runtime_diagnostics import collect_runtime_diagnostics, collect_runtime_records
from anygeometry.surfaces import Cylinder

try:
    from tests import test_r4_loop_cover as base
except ImportError:
    import test_r4_loop_cover as base

TOLERANCE = 1e-9
PARAMETERS = (Fraction(1, 2), 0.3)          # the second one publishes a rounded point


def _domain(shape):
    model, face, world = base.panel(**shape)
    return ma.MaterialDomain.from_model(model, face), world


def _through(point, turn=0.):
    """A line whose stations at both ``PARAMETERS`` are near ``point`` (at the first one: at it, up to rounding)."""
    way = np.array((math.cos(turn), math.sin(turn), .3))*1e-13*max(1., float(np.abs(point).max()))
    return LinePath(tuple(map(float, point-way)), tuple(map(float, point+way)))


def _ask(domain, curve, parameter=PARAMETERS[0], tolerance=TOLERANCE, boundary=True):
    try:
        return domain.contains(curve, parameter, tolerance, boundary=boundary)
    except (GeometryError, ArithmeticError) as error:
        return type(error).__name__


def _walked(monkeypatch, domain, *question, **options):
    with monkeypatch.context() as patch:
        patch.setattr(lc.StationCover, "of", classmethod(lambda cls, domain, tolerance: None))
        return _ask(domain, *question, **options)


def _state(domain):
    bound = al.AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0])
    return bound._memo.get(("stations", TOLERANCE))


def _warm(domain, world, angle=.9, level=1.):
    for _ in range(2):
        assert _ask(domain, _through(world(angle, level))) is True
    cover, confirmed = _state(domain)
    assert type(cover) is lc.LoopCover and confirmed
    return cover


def _true_side(shape, point):
    """``(inside, distance to the trim in height or arc length, at least)`` of an untilted panel, from its own formula."""
    angle = math.atan2(point[1], point[0])
    first, last = shape.get("first", .3), shape.get("last", 1.4)
    angle += math.tau*round(((first+last)/2-angle)/math.tau)
    radius = shape.get("radius", 1.)
    gaps = ((angle-first)*radius, (last-angle)*radius, point[2]-base.trim_level(shape, 0, angle),
            base.trim_level(shape, 1, angle)-point[2])
    return min(gaps) > 0, min(map(abs, gaps))


@pytest.mark.parametrize("name", base.SHAPES)
def test_every_answer_of_the_walk_is_given(monkeypatch, name):
    shape = base.SHAPES[name]
    domain, world = _domain(shape)
    served = decided = 0
    for index, point in enumerate(base.points_about(shape, world)):
        curve, parameter = _through(point, index), PARAMETERS[index % 2]
        for boundary in (True, False):
            reference = _walked(monkeypatch, domain, curve, parameter, boundary=boundary)
            with base.counting() as walks:
                found = _ask(domain, curve, parameter, boundary=boundary)
            served += not walks
            if type(reference) is bool:
                decided += 1
                assert found is reference, (index, boundary)
            elif type(found) is bool and not shape.get("tilt") and "origin" not in shape:
                inside, distance = _true_side(shape, point)
                assert found is (boundary if distance < TOLERANCE else inside), (index, boundary)
    assert decided > 40
    if name not in ("thin", "small", "far from the origin"):
        assert served > 50


@pytest.mark.parametrize("seed", range(4))
def test_random_panels_and_points(monkeypatch, seed):
    rng = random.Random(seed)
    first = rng.uniform(-3., 3.)
    shape = dict(first=first, last=first+rng.uniform(.2, 2.9), slopes=(rng.uniform(-.4, .4), rng.uniform(-.4, .4)),
                 sweep=rng.choice((math.tau, -math.tau)), start=rng.uniform(-3., 3.), reverse=rng.random() < .5,
                 pieces=(rng.randint(1, 3), rng.randint(1, 3)))
    domain, world = _domain(shape)
    seen = set()
    for index in range(60):
        angle = rng.uniform(first-.4, shape["last"]+.4)
        low, high = base.trim_level(shape, 0, angle), base.trim_level(shape, 1, angle)
        point = world(angle, low+rng.choice((rng.uniform(-.4, 1.4), 0., 1.))*(high-low))
        curve, parameter = _through(point, index), PARAMETERS[index % 2]
        reference, found = _walked(monkeypatch, domain, curve, parameter), _ask(domain, curve, parameter)
        if type(reference) is bool:
            assert found is reference
            seen.add(found)
    assert seen == {True, False}


def test_inside_outside_and_edge_are_answered_without_a_walk():
    domain, world = _domain({})
    _warm(domain, world)
    low = base.trim_level({}, 0, .8)
    with base.counting() as walks:
        for boundary in (True, False):
            for point, answer in ((world(.7, .95), True), (world(2.5, 1.), False), (world(-1., 1.), False),
                                  (world(.8, 1.95), False), (world(.8, .05), False), (world(.8, low), boundary),
                                  (world(.3, 1.), boundary), (world(1.4, .9), boundary),
                                  (world(.3, base.trim_level({}, 0, .3)), boundary)):
                assert _ask(domain, _through(point), boundary=boundary) is answer
        assert _ask(domain, _through(world(.3, 1.)), boundary=1) is True
        assert _ask(domain, _through(world(.3, 1.)), boundary=0) == 0
    assert walks == []


def test_near_the_trim_only_a_point_within_half_the_tolerance_is_an_edge_point():
    domain, world = _domain({})
    _warm(domain, world)
    asked = []
    for part in (.2, .45, .55, 2., 40.):
        for sign in (1, -1):
            with base.counting() as walks:
                _ask(domain, _through(world(.3-sign*part*TOLERANCE, 1.)))
            asked.append((part, not walks))
    assert asked == [(.2, True)]*2+[(.45, True)]*2+[(.55, False)]*2+[(2., False)]*2+[(40., False)]*2


def test_nothing_is_kept_before_a_walk_has_answered_and_the_first_answer_must_agree(monkeypatch):
    domain, world = _domain({})
    inside = _through(world(.9, 1.))
    with base.counting() as walks:
        assert _ask(domain, inside) is True
        assert len(walks) == 1 and type(_state(domain)[0]) is tuple
        assert _ask(domain, inside) is True
        assert len(walks) == 1
    other, world = _domain({})
    monkeypatch.setattr(al, "_walk_within_error", lambda *a: False)            # a walk that disagrees with the boxes
    assert _ask(other, inside) is False
    assert _ask(other, inside) is False
    assert _state(other) is False


def test_a_first_answer_the_boxes_do_not_decide_does_not_confirm_them():
    domain, world = _domain({})
    beside = _through(world(.3+4e-7, 1.))                                      # in the pads: only the walk decides
    with base.counting() as walks:
        for asked in range(1, 4):
            assert _ask(domain, beside) is True
            assert len(walks) == asked
        assert _state(domain)[1] is False
        assert _ask(domain, _through(world(2.5, 1.))) is False
        assert len(walks) == 4 and _state(domain)[1] is True
        assert _ask(domain, _through(world(2.6, 1.))) is False
        assert len(walks) == 4


def test_the_whole_box_and_the_error_must_be_decided():
    domain, world = _domain({})
    _warm(domain, world)
    use = lc.StationCover.of(domain, Fraction(TOLERANCE))
    left = .3/math.tau

    def box(low, high, v=(.5, .5)):
        return Box(Fraction(low), Fraction(high)), Box(*map(Fraction, v))

    def answer(uv, published=None, error=Fraction(0), boundary=True):
        return use.answer(uv, uv if published is None else published, error, boundary)
    assert answer(box(left+.01, left+.02)) is True
    assert answer(box(left-.02, left-.01)) is False
    # Across the left edge, whichever way the two lifts lie; around the whole panel; beyond the chart.
    assert answer(box(left-.01, left+.01)) is None
    assert answer(box(left-.01, left-.01), box(left+.01, left+.01)) is None
    assert answer(box(left+.01, left+.01), box(left-.01, left-.01)) is None
    assert answer(box(.01, .9)) is None
    assert answer(box(-1e-9, .01)) is None and answer(box(.99, 1+1e-9)) is None
    assert answer(box(left+.01, left+.01, (.3, 1.2))) is None
    # On the left edge: the error and the size of the box together at most a quarter of the tolerance.
    quarter = Fraction(TOLERANCE)/4
    assert answer(box(left, left)) is True and answer(box(left, left), boundary=False) is False
    assert answer(box(left, left), error=quarter) is True
    assert answer(box(left, left), error=quarter*Fraction(101, 100)) is None
    assert answer(box(left, left+float(quarter)/6)) is None
    assert answer(box(left, left, (.5, .5+float(quarter)))) is None
    # An error that the pads do not hold.
    assert answer(box(left+.1, left+.1), error=lc._PAD/1024) is True
    assert answer(box(left+.1, left+.1), error=lc._PAD/1000) is None


def test_counting_copies():
    square = ((.2, .2, .1, .9, .1, .9), (.2, .6, .9, .9, .9, .9), (.6, .6, .1, .9, .9, .1), (.2, .6, .1, .1, .1, .1))
    shifted = tuple((left+.1, right+.1, *rest) for left, right, *rest in square)
    one = lc.LoopCover((square,), (0, 1, 2, 3), (None,)*4, TOLERANCE, True)
    two = lc.LoopCover((square, shifted), (0, 1, 2, 3), (None,)*4, TOLERANCE, True)
    assert one.count(.3, .4, .3, .4) == 1 and one.count(.0, .1, .3, .4) == 0 and one.count(.7, .8, .3, .4) == 0
    assert one.count(.3, .4, .95, 1.) == 0 and one.count(.3, .4, 0., .05) == 0
    assert one.count(.1, .3, .3, .4) is None and one.count(.3, .4, .8, .95) is None and one.count(0., 1., 0., 1.) is None
    assert one.count(.2, .2, .3, .3) is None and one.count(.6, .7, .9, 1.) is None
    assert two.count(.4, .5, .3, .4) == 2 and two.count(.21, .29, .3, .4) == 1


@pytest.mark.parametrize("name", ("plain", "two and two arcs", "across the seam, tilted, negative", "nearly a full turn"))
def test_a_query_level_with_a_corner_of_the_counted_polygon(name):
    """The corners are rounded heights: at, just below and just above each, the count is that a little further away."""
    domain, world = _domain(base.SHAPES[name])
    shape = base.SHAPES[name]
    cover = _warm(domain, world, (shape.get("first", .3)+shape.get("last", 1.4))/2)
    rows, asked = [row for copy in cover.copies for row in copy], 0
    for height in {height for row in rows for height in row[4:]}:
        for v in (height, math.nextafter(height, math.inf), math.nextafter(height, -math.inf)):
            for k in range(0, 101):
                found, near = cover.count(k/100, k/100, v, v), [cover.count(k/100, k/100, v+d, v+d) for d in (1e-9, -1e-9)]
                if found is not None and None not in near:
                    assert [found]*2 == near, (height, v, k)
                    asked += 1
    assert asked > 300


def test_a_station_is_formed_once_and_a_frame_measured_once(monkeypatch):
    """Its enclosure serves its lift and its published distance; both are what separate calls give."""
    domain, world = _domain(base.SHAPES["two and two arcs"])
    chart, formed, enclose = domain._stored_angular_chart(), [], al._Span._enclose
    monkeypatch.setattr(al._Span, "_enclose", lambda self, engine, t: formed.append(t) or enclose(self, engine, t))
    support = chart.support
    for curve in (_through(world(.9, 1.)), LinePath(world(.5, .4), world(1.2, 1.5)), EllipticArc((0., 0., 1.), (1., 0., .2), (0., 1., 0.), .4, .8)):
        for t in (Fraction(1, 4), Fraction(1), Fraction(0)):
            kept, engine = [], al.Canonical(1)
            formed.clear()
            uv = al.station_uv(chart, curve, t, _kept=kept)
            error = al._publication_error(engine, chart, curve, t, *kept)
            assert len(kept) == len(formed) == 1
            assert uv == al.station_uv(chart, curve, t) and error == al._publication_error(al.Canonical(1), chart, curve, t)
    spans, error = [], al._publication_error
    monkeypatch.setattr(al, "_publication_error", lambda *a: spans.append(a[4:]) or error(*a))
    assert _ask(domain, _through(world(.9, 1.))) is True
    assert [type(span) for given in spans for span in given] == [al._Span]
    frame = support.radial_direction, support.circumferential_direction, support.axis
    assert al._metric_error(support) == max(sum(abs(al.exact_dot(a, b)-(i == j)) for j, b in enumerate(frame)) for i, a in enumerate(frame))
    before = al._frame_error.cache_info().misses
    assert al._metric_error(support) == al._metric_error(Cylinder((3., 0., 0.), support.axis, support.radial_direction, 9., 1.))
    assert al._frame_error.cache_info().misses == before


def test_a_station_far_off_the_chart_is_walked(monkeypatch):
    """Its height in the chart is no binary64 number."""
    model, face, world = base.panel(radius=.4, height=.5, levels=(.1, .4), slopes=(0., 0.))
    domain = ma.MaterialDomain.from_model(model, face)
    curve = LinePath((.2, .1, 1.7e308), (.2, .2, 1.7e308))
    expected = _walked(monkeypatch, domain, curve)
    assert [_ask(domain, curve) for _ in range(3)] == [expected]*3
    use = lc.StationCover.of(domain, Fraction(TOLERANCE))
    far = Box(Fraction(1, 4), Fraction(1, 4)), Box(Fraction(10)**309, Fraction(10)**309)
    use.walked(far, far, Fraction(0), True, False)
    assert use.answer(far, far, Fraction(0), True) is None


def test_a_point_in_two_copies_is_left_to_the_walk(monkeypatch):
    domain, world = _domain({})
    _warm(domain, world)
    monkeypatch.setattr(lc.LoopCover, "count", lambda self, *box: 2)
    with base.counting() as walks:
        assert _ask(domain, _through(world(.7, 1.))) is True
    assert walks


def test_changed_storage_drops_the_boxes():
    domain, world = _domain({})
    _warm(domain, world)
    outside, inside = _through(world(1.8, 1.)), _through(world(1.2, 1.))
    assert _ask(domain, outside) is False and _ask(domain, inside) is True
    moved, _ = _domain(dict(last=2.))
    for path, new in zip(domain.boundaries[0], moved.boundaries[0], strict=True):
        object.__setattr__(path, "curve", new.curve)
    with base.counting() as walks:
        assert _ask(domain, outside) is True
        assert walks


def test_contexts_recorders_and_limits_send_every_question_to_the_walk(monkeypatch):
    domain, world = _domain({})
    _warm(domain, world)

    def served():
        return lc.StationCover.of(domain, Fraction(TOLERANCE)) is not None
    assert served()
    with experimental_trim_membership():
        assert not served()
    with ep.collect_decisions():
        assert not served()
    # Inside an exact series of this thread, whose operations are being counted; not one of another thread.
    record = ep._begin_record(al.Canonical(1))
    try:
        assert not served()
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(served).result()
    finally:
        ep._end_record(record)
    other, _ = _domain({})
    for variable, value in ((al._CLOSURE, 0.), (al._STATION_ERROR, 0.), (ma._PREDICATE_LEDGER, []),
                            (ma._CONTEXTS_OFF_ROUTE, True), (tm._persisting, True), (tm._coverage, []),
                            (ma._CONTEXTS_OFF_ROUTE, ma._RouteFrame(domain, "main", None)),
                            (ma._CONTEXTS_OFF_ROUTE, ma._RouteFrame(domain, "callback", None)),
                            (ma._CONTEXTS_OFF_ROUTE, ma._RouteFrame(other, "r4", None))):
        token = variable.set(value)
        try:
            assert not served()
            assert variable.get() is value
        finally:
            variable.reset(token)
    frame = ma._RouteFrame(domain, "r4", None)
    token = ma._CONTEXTS_OFF_ROUTE.set(frame)
    try:
        assert served() and ma._CONTEXTS_OFF_ROUTE.get() is frame
        inner = tm._coverage.set([])
        try:
            assert not served()
        finally:
            tm._coverage.reset(inner)
    finally:
        ma._CONTEXTS_OFF_ROUTE.reset(token)
    for module, name in ((ep, "_MAX_OPERATIONS"), (al, "_RENEW_OPERATIONS"), (al, "_CLEARANCE_VISITS")):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, getattr(module, name)-1)
            assert not served()
    with monkeypatch.context() as patch:
        patch.setattr(al, "_hull", lambda *points: None)
        assert not served()


def test_the_planners_own_collectors_do_not_stop_the_boxes():
    """The planner always counts and records, and lists the stations that main's route answered."""
    domain, world = _domain({})
    _warm(domain, world)
    curve, answers = _through(world(.7, 1.)), []
    token = ma._MAIN_ANSWERS.set(answers)
    try:
        with collect_runtime_diagnostics() as counters, collect_runtime_records() as records, base.counting() as walks:
            assert _ask(domain, curve) is True
        assert walks == [] and answers == [] and records == {}
        assert ma._MAIN_ANSWERS.get() is answers
    finally:
        ma._MAIN_ANSWERS.reset(token)
    assert set(counters.values()) == {0}


def test_a_walk_makes_no_runtime_record(monkeypatch):
    """So a kept answer hides none."""
    domain, world = _domain({})
    with collect_runtime_records() as records:
        for point in (world(.7, 1.), world(2.5, 1.), world(.3, 1.)):
            assert type(_walked(monkeypatch, domain, _through(point))) is bool
    assert records == {}


def test_other_domains_and_tolerances_are_walked():
    domain, world = _domain(dict(sweep=6.))
    assert lc.StationCover.of(domain, Fraction(TOLERANCE)) is None                 # not a full turn
    domain, world = _domain({})
    _warm(domain, world)
    assert lc.StationCover.of(domain, Fraction(1, 3)) is None                      # no binary64 tolerance
    holed = ma.replace(domain, boundaries=domain.boundaries*2)
    assert lc.StationCover.of(holed, Fraction(TOLERANCE)) is None
    # Another tolerance has its own boxes.
    with base.counting() as walks:
        for _ in range(2):
            assert _ask(domain, _through(world(.9, 1.)), tolerance=1e-7) is True
    assert len(walks) == 1
    memo = al.AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0])._memo
    assert [memo["stations", tolerance][0].tolerance for tolerance in (TOLERANCE, 1e-7)] == [TOLERANCE, 1e-7]


def test_the_entrance_of_intersection_curves_is_answered_too():
    """The other entrance (``contains_cylinder_station``): the measured distance off the cylinder is part of the error."""
    domain, world = _domain({})
    _warm(domain, world)
    chart = domain._stored_angular_chart()
    for angle, answer in ((.8, True), (2.5, False)):
        uv = al.station_uv(chart, _through(world(angle, 1.)), Fraction(1, 2))
        with base.counting() as walks:
            found = al._within_error(domain, chart, uv, Fraction(1, 10**11), Fraction(TOLERANCE), True, "radial projection",
                                     published=uv)
        assert found is answer and walks == []


def test_the_arc_of_a_neighbour_through_the_panel(monkeypatch):
    domain, world = _domain(base.SHAPES["across the seam"])
    arc = EllipticArc((0., 0., 1.), (1., 0., .1), (0., 1., .05), -2., 4.)
    found = [_ask(domain, arc, k/64) for k in range(65)]
    assert found == [_walked(monkeypatch, domain, arc, k/64) for k in range(65)]
    assert {True, False} <= set(found)
