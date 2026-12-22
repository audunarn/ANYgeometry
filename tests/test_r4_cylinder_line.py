"""The fused line station of a default native walk (``_LineStation``) against the original statements.

``_Span._enclose`` of a two-control ``LinePath`` span forms, on ``Fraction``, the exact point, the published range of
``LinePath.evaluate``, its image under the chart, their hull and the radii.  In a default native walk
(``AngularLoop._classify``: no poll, not projected, no ledger, every helper and class member of the setup the import-time
object) the same numbers are formed on integers.  The station is NOT ambient: ``_classify`` forms the group's immutable
``_LineStation`` (``_line_owner``) after the first visit that does not clear and carries it on its own stack as the
``owner`` of ``_line_uv_rho``, which hands it to ``span.uv_rho`` as a private argument.  Everything that can be observed
must stay the original's: the values and their types, the identity of the lifted and the point box, the operations
charged at the same ``engine.sqrt`` call, the refusals, the memo entries and their order, and every case the station
does not serve.  The original statements are the reference: a call without an owner runs them, and so does a whole walk
with the station switched off (its ``enclose`` answering None, which no guard of the setup compares).
"""

import dataclasses
import math
import random
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import exact_predicates as ep
from anygeometry import r4_angular_loop as al
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_predicates import Box, Canonical
from anygeometry.r4_default_ordering import StoredChart
from anygeometry.surfaces import Cylinder

try:
    from tests import test_r4_elliptic_domain_reuse as base
except ImportError:                      # ``tests`` is not a package: its directory is on the path
    import test_r4_elliptic_domain_reuse as base

native_classes = base.native_classes     # the autouse fixture of the shared fixtures

# (origin, axis, radial direction): aligned, shifted, flipped and permuted signed frames, and a tilted one whose
# float entries are not exactly unit (its lines are oblique in binary64; the chart may refuse it, then it is skipped).
FRAMES = [
    ((0., 0., 0.), (0., 0., 1.), (1., 0., 0.)),
    ((.5, -1.25, .75), (0., 0., 1.), (1., 0., 0.)),
    ((0., 0., 0.), (0., 0., -1.), (1., 0., 0.)),
    ((1., 2., 3.), (1., 0., 0.), (0., 1., 0.)),
    ((0., 0., 0.), (0., -1., 0.), (0., 0., 1.)),
    ((-.5, .25, 2.), (0., 1., 0.), (-1., 0., 0.)),
    ((0., 0., 0.), (.6, 0., .8), (.8, 0., -.6)),
]
EXACT_FRAMES = range(6)


def make_chart(index):
    origin, axis, radial = FRAMES[index]
    try:
        return StoredChart.bind(1, Cylinder(origin, axis, radial, 1., 2.))
    except Exception:                                     # only the tilted frame may be refused
        if index in EXACT_FRAMES:
            raise
        pytest.skip("the tilted chart is refused")


def make_loop(chart):
    return al.AngularLoop(chart, (), al._metric_error(chart.support))


def make_span(chart, line):
    """A bound line span as ``AngularLoop.bind`` leaves it (scale and widths set), or None where binding refuses."""
    try:
        span = dataclasses.replace(al._Span.bind(chart, line),
                                   scale=Canonical(1).sqrt(1+al._metric_error(chart.support)).hi)
        return span.with_widths(Canonical(1))
    except Exception:
        return None


def world(chart, local):
    """The world point of chart-local coordinates (exact for the signed unit frames)."""
    frame = [[float(v) for v in row] for row in chart.frame]
    origin = [float(v) for v in chart.origin]
    return tuple(origin[j]+sum(local[k]*frame[k][j] for k in range(3)) for j in range(3))


def lines(chart):
    local = []
    for angle in (.3, 1.4, 2.9, -2.2, 4., 0., math.pi/2):
        c, s = math.cos(angle), math.sin(angle)
        local += [((c, s, .1), (c, s, 1.9)), ((c, s, 1.9), (c, s, .1)), ((c, s, .5), (c, s, .5))]     # true rulings
    ring = [(math.cos(a), math.sin(a)) for a in (.3, 1.1, 2., -1.7, 3.)]
    local += [((x0, y0, .25), (x1, y1, 1.75)) for (x0, y0), (x1, y1) in zip(ring, ring[1:]+ring[:1])]     # chords
    local += [((x0, y0, .75), (x1, y1, .75)) for (x0, y0), (x1, y1) in zip(ring, ring[2:]+ring[:2])]      # one level
    local += [((1., 0., .2), (-1., 0., 1.2)),                  # collinear with the axis, the ends on opposite sides
              ((0., 0., .5), (1., 0., .5)), ((1., 0., .5), (0., 0., 1.5)), ((0., 0., .2), (0., 0., 1.8)),   # on the axis
              ((1e-300, 1e-300, 0.), (1e300, -1e300, 1e300)), ((1., 1., 1.), (1.0000000000000002, 1., 1.))]
    rng = random.Random(20261222)
    local += [tuple(tuple(rng.uniform(-2, 2)*10.**rng.randint(-3, 3) for _ in range(3)) for _ in range(2))
              for _ in range(10)]
    out = [LinePath(world(chart, a), world(chart, b)) for a, b in local]
    out += [LinePath(tuple(map(np.float64, line.start)), tuple(map(np.float64, line.end))) for line in out[:6]]
    out += [LinePath(world(chart, (1., 0., 0.)), (1, 1, 2)), LinePath([0., 0., 0.], [1., 2., 3.])]      # not native rows
    return out


def boxes():
    out = [Box(Fraction(0), Fraction(1)), Box(Fraction(0), Fraction(0)), Box(Fraction(1), Fraction(1)),
           Box(Fraction(1, 2), Fraction(1, 2))]
    out += [Box(Fraction(k, 2**m), Fraction(k+1, 2**m)) for m, k in ((1, 0), (1, 1), (3, 5), (10, 17), (32, 12345),
                                                                     (54, 3**20))]
    for f in (.5, .75, 1-2.**-53, 2.**-30, 3*2.**-40):                      # rounding ties between adjacent floats
        up = math.nextafter(f, 1.)
        mid, gap = (Fraction(f)+Fraction(up))/2, Fraction(up)-Fraction(f)
        out += [Box(mid, mid), Box(mid, Fraction(up)), Box(Fraction(f), mid), Box(mid-gap, mid), Box(Fraction(f), Fraction(up))]
        if mid+gap <= 1:
            out.append(Box(mid, mid+gap))
    out += [Box(Fraction(1, 3), Fraction(2, 5)), Box(Fraction(1, 7), Fraction(1, 3)), Box(Fraction(1, 3), Fraction(1, 3)),
            Box(Fraction(1, 3**40), Fraction(2, 3**40)),
            Box(Fraction(1, 2**1074), Fraction(3, 2**1074)), Box(Fraction(0), Fraction(1, 2**1075)),
            Box(Fraction(1, 2**1075), Fraction(1, 2**1075)),
            Box(Fraction(-1, 2), Fraction(1, 2)), Box(Fraction(0), Fraction(3, 2)),           # outside [0, 1]
            Box(0.25, 0.75), Box(0, 1)]                                                       # not plain Fraction
    return [box for box in out if box.lo <= box.hi]


def shape(value):
    """The value with the types of its parts (``Box`` and tuples opened, everything else as ``(type name, value)``)."""
    if type(value) is tuple:
        return tuple(shape(v) for v in value)
    if type(value) is Box:
        return "Box", shape(value.lo), shape(value.hi)
    return type(value).__name__, value


def enclose(span, owner, engine, t):
    """``span._enclose(engine, t)``, the station of ``owner`` first when there is one (``_Span._points`` forms a missing
    enclosure the same way: the station's answer, or the original statements when it answers None)."""
    formed = None if owner is None else al._line_enclose(span, owner, engine, t)
    return span._enclose(engine, t) if formed is None else formed


def run(span, t, owner=None, operations=0, engine=None):
    """The outcome of the enclosure of ``span`` over ``t``: the result's shape and identity relation, or the exception,
    and the engine's operations. ``owner`` is the station the call is offered."""
    engine = Canonical(1) if engine is None else engine
    engine.operations = operations
    try:
        found = enclose(span, owner, engine, t)
        return "ok", shape(found), found[0] is found[1], engine.operations, engine._pi is None
    except Exception as error:               # the exception type, message and charge are part of the contract
        return type(error), str(error), engine.operations


class Activations(list):
    """``True`` per ``_LineStation.enclose`` call that answered, ``False`` per call that returned None; ``refused``
    holds ``(operations before, operations at the exception)`` of every call that raised ``_BudgetExhausted``."""

    def __init__(self):
        super().__init__()
        self.refused = []


def served(monkeypatch):
    """The ``Activations`` of every ``_LineStation.enclose`` call made from here on (the exceptional ones apart)."""
    found, original = Activations(), al._LineStation.enclose

    def counted(self, engine, t):
        before = engine.operations
        try:
            result = original(self, engine, t)
        except al._BudgetExhausted:
            found.refused.append((before, engine.operations))
            raise
        found.append(result is not None)
        return result

    monkeypatch.setattr(al._LineStation, "enclose", counted)
    return found


# A closed loop of four oblique chords of the cylinder, in chart-local (angle, height), and a query that its first
# visit cannot clear (the chart box of the first chord overlaps the query's), so the walk bisects.
QUAD = [(.3, .25), (1.1, .5), (1.2, 1.75), (.4, 1.5)]


def quad_loop(chart):
    points = [(math.cos(a), math.sin(a), z) for a, z in QUAD]
    spans = [make_span(chart, LinePath(world(chart, p), world(chart, q))) for p, q in zip(points, points[1:]+points[:1])]
    if None in spans:
        pytest.skip("a chord is refused by this chart")
    return al.AngularLoop(chart, tuple(spans), al._metric_error(chart.support))


def query(chart):
    return (Fraction((1.0-float(chart.support.start_angle))/float(chart.sweep)),
            Fraction(Fraction(2, 5)/chart.height))


def walk(loop, check=None, projected=False, engine=None, tolerance=Fraction(1, 100)):
    """The outcome of ``loop._classify`` (verdict or the exception, the engine's operations) and the memos of every span
    of the loop (keys in order, values by shape)."""
    engine = Canonical(1) if engine is None else engine
    uv = tuple(engine.box(v) for v in query(loop.chart))
    try:
        found = loop._classify(engine, uv, tolerance, check, projected=projected)
    except Exception as error:
        found = type(error), str(error)
    spans = (*loop.spans, *loop._memo.get("seam", ()))
    return found, engine.operations, [(tuple(span._memo), shape(tuple(span._memo.values()))) for span in spans]


def off(patch):
    """The station switched off (answering None), inside the ``patch`` context: the original statements everywhere."""
    patch.setattr(al._LineStation, "enclose", lambda self, engine, t: None)


@pytest.mark.parametrize("index", range(len(FRAMES)))
def test_station_enclosures_equal_the_original_statements(monkeypatch, index):
    chart = make_chart(index)
    loop = make_loop(chart)
    answered = served(monkeypatch)
    owners = []
    for line in lines(chart):
        span = make_span(chart, line)
        if span is None:
            continue
        owner = al._line_owner(loop, Canonical(1), span)
        owners.append(owner)
        for t in boxes():
            expected = run(span, t)
            assert run(span, t, owner) == expected, (index, line.start, line.end, t)
    plans = [owner.plan for owner in owners if owner is not None]
    assert plans and any(answered), "the station served nothing"
    if index in EXACT_FRAMES:
        assert any(plan[9] is not None for plan in plans) and any(plan[9] is None for plan in plans)   # rulings, chords
    assert len(answered) > 100 and sum(answered) > 100


@pytest.mark.parametrize("operations", [0, ep._MAX_OPERATIONS-3, ep._MAX_OPERATIONS-1, ep._MAX_OPERATIONS])
def test_the_budget_falls_at_the_same_operation(monkeypatch, operations):
    chart = make_chart(0)
    loop = make_loop(chart)
    answered = served(monkeypatch)
    for line in lines(chart)[:40]:
        span = make_span(chart, line)
        if span is None:
            continue
        owner = al._line_owner(loop, Canonical(1), span)
        for t in boxes()[:14]:
            refused = len(answered.refused)
            fast = run(span, t, owner, operations)
            cold = run(span, t, None, operations)
            assert fast == cold
            if len(answered.refused) > refused:
                # The station itself raised ``_BudgetExhausted`` (an exceptional activation, counted apart from the
                # normal returns): at the very operation the original statements raise it at, and with nothing charged
                # before that call (so the engine's operations then are the original's).
                assert fast[0] is al._BudgetExhausted and cold[0] is al._BudgetExhausted
                assert answered.refused[-1] == (operations, cold[-1])
    if operations == ep._MAX_OPERATIONS:
        assert answered.refused, "at the cap every served station refuses on its square root"
    else:
        assert any(answered)


def test_the_station_is_served_only_for_its_own_span_and_chart(monkeypatch):
    chart = make_chart(0)
    loop = make_loop(chart)
    answered = served(monkeypatch)
    t = Box(Fraction(0), Fraction(1))
    span = make_span(chart, LinePath((1., 0., .1), (.5, .5, 1.9)))
    run(span, t)                                              # no owner: the original statements
    assert answered == []
    other_chart = make_chart(1)                               # a span of another chart has no owner of this loop
    other = make_span(other_chart, LinePath((1., 0., .1), (.5, .5, 1.9)))
    if other is not None:
        assert al._line_owner(loop, Canonical(1), other) is None
    owner = al._line_owner(loop, Canonical(1), span)
    assert owner is not None
    twin = make_span(chart, LinePath((1., 0., .1), (.5, .5, 1.9)))      # another span (equal values): not served
    assert al._line_enclose(twin, owner, Canonical(1), t) is None and answered == []
    run(span, t, owner)
    assert answered == [True]


def test_memo_entries_their_order_and_charges_are_the_original(monkeypatch):
    chart = make_chart(0)
    loop = make_loop(chart)
    answered = served(monkeypatch)

    def go(line, t, fast, radial):
        span, engine = make_span(chart, line), Canonical(1)
        owner = al._line_owner(loop, Canonical(1), span) if fast else None
        try:
            if fast:                         # the walker of the walk, as ``_classify`` calls it
                result = shape(al._line_uv_rho(owner, span, 0, engine, t, radial))
            else:
                result = shape(span.uv_rho(engine, t, radial=radial))
        except Exception as error:
            result = (type(error), str(error))
        return result, tuple(span._memo), shape(tuple(span._memo.values())), engine.operations

    for number, line in enumerate(lines(chart)[:30]):
        if make_span(chart, line) is not None:
            for t in boxes()[:20]:
                assert go(line, t, True, bool(number % 2)) == go(line, t, False, bool(number % 2)), (line.start, line.end, t)
    assert any(answered)


def test_a_station_is_immutable_and_belongs_to_its_span():
    chart = make_chart(0)
    loop = make_loop(chart)
    line = LinePath((1., 0., .1), (1., 0., 1.9))
    span = make_span(chart, line)
    owner = al._line_owner(loop, Canonical(1), span)
    for name in ("span", "chart", "plan", "stamp", "other"):
        with pytest.raises(AttributeError):
            setattr(owner, name, None)
    assert owner.span is span and owner.chart is chart
    assert owner.plan is not None and owner.plan[9] is not None            # a true ruling is a ray
    twin = make_span(chart, line)
    assert al._line_enclose(twin, owner, Canonical(1), Box(Fraction(0), Fraction(1))) is None
    assert al._line_enclose(span, object(), Canonical(1), Box(Fraction(0), Fraction(1))) is None


def test_a_replaced_row_is_not_served_and_what_the_station_does_not_know_is_not_served(monkeypatch):
    chart = make_chart(0)
    loop = make_loop(chart)
    answered = served(monkeypatch)
    c, s = math.cos(.7), math.sin(.7)
    line = LinePath((c, s, .1), (c, s+1e-9, 1.9))
    span = make_span(chart, line)
    owner = al._line_owner(loop, Canonical(1), span)
    t = Box(Fraction(1, 4), Fraction(1, 2))
    assert run(span, t, owner) == run(span, t) and answered == [True]
    rows = [(c, s, .2), (np.float64(c), s, np.float64(1.5)), (c, s), (0, 1, 2), (math.nan, 0., 0.), (2.**1021, 0., 0.),
            [c, s, .3], np.array([c, s, .4]), (True, 0., 0.), (math.inf, 0., 0.), (np.float32(c), s, .5), "abc", None]
    for end in rows:
        object.__setattr__(line, "end", end)
        assert run(span, t, owner) == run(span, t), end
        for start in rows[:6]:
            object.__setattr__(line, "start", start)
            assert run(span, t, owner) == run(span, t), (start, end)
    assert answered == [True]                       # every replaced row left the original statements to run
    object.__setattr__(line, "start", (c, s, .1))
    object.__setattr__(line, "end", (c, s+1e-9, 1.9))                      # equal rows, new objects: not the stamped ones
    assert run(span, t, owner) == run(span, t) and answered == [True]
    again = al._line_owner(loop, Canonical(1), span)                       # formed from the rows as they are now
    assert again is not None and again is not owner
    assert run(span, t, again) == run(span, t) and answered == [True, True]
    object.__setattr__(chart, "origin", (*chart.origin,))                  # an equal row that is another object
    assert run(span, t, again) == run(span, t) and answered == [True, True]
    assert run(span, t, al._line_owner(loop, Canonical(1), span)) == run(span, t) and answered == [True, True, True]


def test_a_missing_member_of_the_source_keeps_the_original_failure(monkeypatch):
    chart = make_chart(0)
    loop = make_loop(chart)
    answered = served(monkeypatch)
    line = LinePath((.6, .8, .1), (.8, .6, 1.9))
    span = make_span(chart, line)
    t = Box(Fraction(1, 4), Fraction(1, 2))
    owner = al._line_owner(loop, Canonical(1), span)
    assert owner is not None
    object.__delattr__(line, "end")                                        # a malformed stored input
    assert al._line_stamp(span) is None
    assert run(span, t, owner) == run(span, t)                             # whatever the original does, it does here
    assert answered == []
    assert al._line_owner(loop, Canonical(1), span) is None and answered == []


def test_every_hook_and_replacement_leaves_the_original_statements(monkeypatch):
    chart = make_chart(0)
    loop = make_loop(chart)
    engine = Canonical(1)
    span = make_span(chart, LinePath((1., 0., .1), (.5, .5, 1.9)))
    assert al._line_owner(loop, engine, span) is not None
    assert al._line_owner(loop, type("Engine", (Canonical,), {})(1), span) is None
    assert al._line_owner(type("Loop", (al.AngularLoop,), {})(chart, (), al._metric_error(chart.support)), engine,
                          span) is None
    assert al._line_owner(loop, object(), span) is None
    assert al._line_owner(loop, engine, dataclasses.replace(span, reverse=True)) is None
    names = [(al._published_span, "line_published_range"), (al._published_span, "_native_line_points"),
             (al._published_span, "_float_box"), (al, "_published_point"), (al, "_segment_range"), (al, "_hull"),
             (al, "_line_plan"), (al, "_plain_parts"), (al, "_line_enclose"), (al, "_line_owner"), (al, "_line_stamp"),
             (al, "_line_pick"), (al, "_line_uv_rho"), (al, "_integer_image"),
             (al, "_NATIVE_BOX_PARTS"), (al._Span, "_enclose"), (al._Span, "_segment_rho"), (al._Span, "_published"),
             (al._Span, "published_widths"), (al._Span, "metric_scale"), (al._Span, "uv_rho"), (al._Span, "_uv_rho"),
             (al._Span, "_points"), (al.AngularLoop, "_classify"), (LinePath, "evaluate")]
    for owner, name in names:
        with monkeypatch.context() as patch:
            original = getattr(owner, name)
            patch.setattr(owner, name, lambda *a, _original=original, **k: _original(*a, **k))
            assert al._line_owner(loop, engine, span) is None, name
        assert al._line_owner(loop, engine, span) is not None, name


def test_the_walk_shows_its_engine_native_once_per_engine_object():
    chart = make_chart(0)
    loop = make_loop(chart)
    span = make_span(chart, LinePath((1., 0., .1), (.5, .5, 1.9)))
    owner = al._line_owner(loop, Canonical(1), span)
    ledger, engine = object(), Canonical(1)
    assert al._line_pick(owner, engine, None, ledger)[0] is al._line_uv_rho
    assert al._line_pick(owner, engine, None, ledger) == (al._line_uv_rho, owner, engine)
    hooked = Canonical(1)
    hooked.box = lambda *a, _original=hooked.box: _original(*a)
    walker, picked, shown = al._line_pick(owner, hooked, engine, ledger)         # another object: shown again, refused
    assert walker is al._station_uv_rho and picked is ledger and shown is None
    assert al._line_pick(owner, engine, engine, ledger) == (al._line_uv_rho, owner, engine)


@pytest.mark.parametrize("hook", ["sqrt", "box"])
def test_an_engine_with_a_hook_is_not_served(monkeypatch, hook):
    chart = make_chart(0)
    answered = served(monkeypatch)
    calls = []

    def hooked():
        engine = Canonical(1)
        original = getattr(engine, hook)
        setattr(engine, hook, lambda *a, _original=original: (calls.append(a), _original(*a))[1])
        return engine
    outcome = walk(quad_loop(chart), engine=hooked())
    assert calls and answered == []
    seen = len(calls)
    calls.clear()
    with monkeypatch.context() as patch:
        off(patch)
        assert walk(quad_loop(chart), engine=hooked()) == outcome and len(calls) == seen


@pytest.mark.parametrize("index", range(3))
def test_an_actual_default_walk_carries_the_plan_and_equals_the_original(monkeypatch, index):
    chart = make_chart(index)
    walk(quad_loop(chart))                                  # the process-wide engine caches are warm for both runs
    answered = served(monkeypatch)
    fast = walk(quad_loop(chart))
    if index < 2:
        assert any(answered), "the walk's first visit did not clear, so the plan must have served the stations"
    with monkeypatch.context() as patch:
        off(patch)
        original = walk(quad_loop(chart))
    assert fast == original                                  # verdict or refusal, operations, every span's memo in order


def test_a_polled_a_projected_and_an_ordinary_call_have_no_plan(monkeypatch):
    chart = make_chart(0)
    answered = served(monkeypatch)
    walk(quad_loop(chart), check=lambda: None)              # polled: nothing a caller could run between stations
    walk(quad_loop(chart), projected=True)
    loop, engine = quad_loop(chart), Canonical(1)
    for span in loop.spans:                                 # an ordinary caller of ``uv_rho``
        for t in (Box(Fraction(0), Fraction(1)), Box(Fraction(1, 2), Fraction(1, 2))):
            span.uv_rho(engine, t)
            span.uv_rho(engine, t, radial=False)
            span._points(engine, Box(Fraction(1, 4), Fraction(1, 2)))
    assert answered == []
    walk(quad_loop(chart))
    assert any(answered)                                    # the same loop shape, not polled, does have one


def test_a_nested_walk_never_consults_the_outer_plan(monkeypatch):
    chart = make_chart(0)
    walk(quad_loop(chart))
    answered = served(monkeypatch)
    seen = []
    original = al.AngularLoop._clear

    def clear(self, *args, **kwargs):
        if not seen:                                        # the outer walk's first clearance: nothing served yet
            seen.append(len(answered))
            walk(quad_loop(chart), check=lambda: None)      # a polled and a projected walk of their own call and stack
            walk(quad_loop(chart), projected=True)
            seen.append(len(answered))
        return original(self, *args, **kwargs)
    monkeypatch.setattr(al.AngularLoop, "_clear", clear)
    fast = walk(quad_loop(chart))
    assert seen[0] == seen[1], "a nested ineligible walk was served"
    assert any(answered[seen[1]:]), "the outer walk lost its plan to the nested one"
    seen.clear()
    with monkeypatch.context() as patch:
        off(patch)
        assert walk(quad_loop(chart)) == fast


def test_concurrent_walks_share_nothing():
    chart = make_chart(0)
    walk(quad_loop(chart))
    expected = walk(quad_loop(chart))

    def work(_):
        return [walk(quad_loop(chart)) for _ in range(3)]

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(work, range(8)))
    assert all(found == expected for batch in results for found in batch)


@pytest.mark.parametrize("shape_", [dict(), dict(bottom=2, top=2)])
def test_a_whole_projection_is_the_original_walk_bit_for_bit(monkeypatch, shape_):
    observer = base._observe(monkeypatch)

    def projections():
        found = []
        for point in base._points():
            model, face = base._model(**shape_)
            found.append(base._run(model, face, point, observer))              # a cold walk
            found.append(base._run(model, face, base._points()[1], observer))   # a warm one on the same model
        return found

    fast = projections()
    with monkeypatch.context() as patch:
        off(patch)
        original = projections()
    assert fast == original                           # answers, refusals and the operations at every test
    assert any(outcome[0] == "ok" for outcome, _ in fast)
