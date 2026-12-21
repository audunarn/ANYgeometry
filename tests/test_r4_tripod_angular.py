"""Angular classification of a membership walk: the axial shortcut of ``AngularLoop._clear`` and the projection memo of
``AngularLoop._patch`` (used by ``_on_boundary``) change nothing but the arithmetic they skip.

The oracles are verbatim copies of ``_clear`` and ``_on_boundary`` as they were before (``_old_clear``,
``_old_on_boundary``; the latter forms every projection again). Parity means: the same verdict or exception type, the
same operation count and the same ``pi`` of the engine afterwards (so the same charges, refusals and pi state), and, over
a whole ``classify``, the same trace of every ``_clear`` and ``_on_boundary`` call (arguments, verdict, engine state
before and after) and of every cancellation poll.
"""
from __future__ import annotations

import math
from fractions import Fraction

import pytest

from anygeometry import exact_predicates, r4_angular_loop as walk
from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted
from anygeometry.surfaces import Cone, Cylinder
from test_r4_rectangular_cylinder import _rectangle

F = Fraction
TAU = F(*math.tau.as_integer_ratio())


# ------------------------------------------------------------------------------------------------ the oracles

def _old_clear(self, engine, uv, enclosure, tolerance, radial_error=0, *, radii=None):
    """``AngularLoop._clear`` before the axial shortcut (verbatim)."""
    interval, exact = walk.interval, walk.exact
    tolerance_squared = (tolerance+radial_error)**2
    if not any(a.hi < b.lo or b.hi < a.lo for a, b in zip(uv, enclosure, strict=True)):
        return False
    chart = self.chart
    if abs(chart.sweep) >= exact(math.tau) and not (uv[1].hi < enclosure[1].lo or enclosure[1].hi < uv[1].lo):
        period = walk._period(engine, chart)
        step = walk._midpoint(period)
        ends = sorted(((enclosure[0].lo-uv[0].hi)/step, (enclosure[0].hi-uv[0].lo)/step))
        for copy in range(int(ends[0]//1)-1, int(-(-ends[1]//1))+2):
            shifted = interval._add(uv[0], interval._scale(period, copy))
            if copy and not (shifted.hi < enclosure[0].lo or enclosure[0].hi < shifted.lo):
                return False
    r0, r1 = walk._radii(chart.support)
    first_radius = interval._add(engine.box(r0), interval._scale(uv[1], r1-r0))
    second_radius = interval._add(engine.box(r0), interval._scale(enclosure[1], r1-r0))
    axial = interval._scale(interval._sub(uv[1], enclosure[1]), chart.height)
    if radii is not None:
        if second_radius.lo < 0:
            if first_radius.lo < 0 <= first_radius.hi:
                near, far = 0, max(-first_radius.lo, first_radius.hi)
            else:
                near, far = min(abs(first_radius.lo), abs(first_radius.hi)), max(abs(first_radius.lo),
                                                                                  abs(first_radius.hi))
            radial = max(0, near-radii.hi, radii.lo-far)
            distance = interval._square(axial).lo+radial*radial
            return (1-self.metric_error)*distance > tolerance_squared
        second_radius = radii
    if second_radius.lo < 0:
        return False
    angle = interval._scale(interval._sub(uv[0], enclosure[0]), chart.sweep)
    if first_radius.lo < 0 <= first_radius.hi:
        radial = max(0, second_radius.lo-max(-first_radius.lo, first_radius.hi))
        distance = interval._square(axial).lo+radial*radial
        return (1-self.metric_error)*distance > tolerance_squared
    if first_radius.hi < 0:
        first_radius = Box(-first_radius.hi, -first_radius.lo)
        angle = interval._add(angle, engine.pi())
    radial = interval._sub(first_radius, second_radius)
    pi = engine.pi()
    turns = round(walk._midpoint(angle)/(2*walk._midpoint(pi)))
    if turns:
        angle = interval._sub(angle, interval._scale(Box(2*pi.lo, 2*pi.hi), turns))
    unwrapped = interval._square(angle)
    if unwrapped.lo > 0:
        near = min(abs(angle.lo), abs(angle.hi))
        far = max(abs(angle.lo), abs(angle.hi))
        wrapped = min(near, max(0, 2*pi.lo-far))
        half = wrapped/2
        sine = max(wrapped/pi.hi, half-half**3/6)
        angular = 4*first_radius.lo*second_radius.lo*sine**2
    else:
        angular = 0
    distance = interval._square(axial).lo+interval._square(radial).lo+angular
    return (1-self.metric_error)*distance > tolerance_squared


def _old_on_boundary(self, engine, query, target, uv, tolerance, radial_error=0):
    """``AngularLoop._on_boundary`` before the projection memo (verbatim)."""
    margin = tolerance-radial_error
    if margin < 0:
        return False
    if query == uv and all(value.lo == value.hi for value in query):
        return True
    distance = walk._squared(engine, target, walk._local_patch(engine, self.chart, uv))
    return (1+self.metric_error)*distance.hi <= margin*margin


# ------------------------------------------------------------------------------------------------ fixtures

class _Chart:
    """What ``_clear`` and ``_local_patch`` read of a chart: the support, the sweep and the height."""

    def __init__(self, support, sweep, height):
        self.support, self.sweep, self.height = support, F(sweep), F(height)


class _Cone:
    """A support that is not a ``Cylinder`` (the shortcut never applies): radii by ``radius_start``, ``radius_end``."""

    def __init__(self, start, end):
        self.radius_start, self.radius_end, self.start_angle = start, end, 0.3


def _cylinder(radius=2., sweep=1.):
    return Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, 3., .3, sweep)


def _radius(radius):
    """A ``Cylinder`` with a radius its constructor refuses (zero or negative): same type, other stored radius."""
    base = _cylinder()
    clone = object.__new__(Cylinder)
    clone.__dict__.update(vars(base))
    object.__setattr__(clone, "radius", radius)
    assert type(clone) is Cylinder
    return clone


def _charts():
    return [("partial", _Chart(_cylinder(), 1, 3)), ("full turn", _Chart(_cylinder(2., math.tau), TAU, 3)),
            ("small", _Chart(_cylinder(.5), F(7, 3), F(1, 2))), ("negative height", _Chart(_cylinder(), 1, -2)),
            ("zero radius", _Chart(_radius(0.), 1, 3)), ("negative radius", _Chart(_radius(-1.5), 1, 3)),
            ("cone", _Chart(_Cone(1, 3), 1, 3)), ("cone to apex", _Chart(_Cone(3, 0), 1, 3))]


def _box(low, high):
    return Box(F(low), F(high))


def _loop(chart, error=0):
    return walk.AngularLoop(chart, (), F(error))


def _state(engine):
    return engine.operations, engine._pi


def _run(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception as error:      # the type is compared; the walk's own refusals are _BudgetExhausted
        return type(error)


class _Subs:
    """Counts the exact subtractions of the helper module: the angular formula's first step."""

    def __init__(self, monkeypatch):
        self.count = 0
        original = walk.interval._sub

        def counting(a, b):
            self.count += 1
            return original(a, b)
        monkeypatch.setattr(walk.interval, "_sub", counting)


# ------------------------------------------------------------------------------------------------ _clear

def _cases(chart_rng):
    rng = chart_rng
    radii = [None, None, _box(1, 2), _box(0, 1), _box(F(-1, 10), 1), _box(-3, -1), _box(F(1, 2), F(5, 2))]
    for _ in range(150):
        a = F(rng.randint(0, 1000), 1000)
        v = _box(a, a+F(rng.choice((0, 0, 1, 10, 50)), 1000))
        b = F(rng.randint(-1000, 2000), 1000)
        u = _box(b, b+F(rng.choice((0, 0, 20, 300)), 1000))
        c = a+F(rng.randint(-150, 150), 1000)
        e_v = _box(c, c+F(rng.choice((0, 0, 1, 10, 50)), 1000))
        d = F(rng.randint(-1000, 2000), 1000) if rng.random() < .7 else b
        e_u = _box(d, d+F(rng.choice((0, 0, 20, 300)), 1000))
        yield ((u, v), (e_u, e_v), rng.choice((0, F(1, 1000), F(1, 100), F(1, 10))), rng.choice((0, 0, F(1, 100))),
               rng.choice(radii), rng.choice((0, F(1, 1000), F(1, 4), 1, F(3, 2))))


def test_clear_equals_the_old_formula(monkeypatch):
    """Verdict (or exception type), operations and ``pi`` of the engine, on a fresh engine and on one that has made
    ``pi``, for cylinders (partial, full turn, small, negative height, zero and negative radius) and for supports that
    are no ``Cylinder``; boxes that are separated in height, equal, touching or overlapping, with and without
    ``radii`` (negative, zero, positive), tolerances down to zero and metric errors up to 3/2."""
    import random

    subs = _Subs(monkeypatch)
    shortcut = fallen = trues = falses = 0
    for name, chart in _charts():
        rng = random.Random(f"clear {name}")
        for uv, enclosure, tolerance, error, radii, metric in _cases(rng):
            for made in (False, True):
                loop = _loop(chart, metric)
                old, new = Canonical(1), Canonical(1)
                if made:
                    old.pi(), new.pi()
                kwargs = {"radii": radii}
                expected = _run(_old_clear, loop, old, uv, enclosure, tolerance, error, **kwargs), *_state(old)
                subs.count = 0
                actual = _run(loop._clear, new, uv, enclosure, tolerance, error, **kwargs), *_state(new)
                assert actual == expected, (name, uv, enclosure, tolerance, error, radii, metric, made)
                if name in ("partial", "full turn", "small", "negative height") and not made:
                    trues += actual[0] is True
                    falses += actual[0] is False
                    if actual[2] is not None and actual[0] is True and subs.count == 0:
                        shortcut += 1
                    elif actual[2] is not None and subs.count:
                        fallen += 1
    assert trues > 50 and falses > 50
    assert shortcut > 50        # the shortcut was taken (the formula's first exact subtraction never ran)
    assert fallen > 50          # and declined as often (pi made, then the unchanged formula)


def test_the_shortcut_decides_what_the_formula_decides_with_the_same_charges(monkeypatch):
    """A box 1/2 above the query on a cylinder (3 high): True at once, with ``pi`` made and charged as before and
    no exact subtraction of the formula. Every other case below runs the formula."""
    subs = _Subs(monkeypatch)
    chart = _Chart(_cylinder(), 1, 3)
    loop = _loop(chart, F(1, 1000))
    uv = (_box(F(1, 2), F(1, 2)), _box(F(1, 4), F(1, 4)))
    enclosure = (_box(F(2, 5), F(3, 5)), _box(F(3, 4), F(3, 4)))
    old, new = Canonical(1), Canonical(1)
    assert _old_clear(loop, old, uv, enclosure, F(1, 100), radii=_box(1, 3)) is True
    old_subs, subs.count = subs.count, 0
    assert loop._clear(new, uv, enclosure, F(1, 100), radii=_box(1, 3)) is True
    assert old_subs > 0 and subs.count == 0
    assert _state(new) == _state(old) and new._pi is not None and new.operations > 0
    # Without ``radii`` as well, and on the other side of the query.
    for other in ((_box(F(2, 5), F(3, 5)), _box(-1, F(-1, 2))), (_box(F(1, 2), F(1, 2)), _box(F(1, 2), 1))):
        old, new = Canonical(1), Canonical(1)
        subs.count = 0
        assert loop._clear(new, uv, other, F(1, 100)) is _old_clear(loop, old, uv, other, F(1, 100)) is True
        assert _state(new) == _state(old)


def test_a_tie_and_a_near_tie_run_the_formula(monkeypatch):
    """Exactly at the band (``(1 - e) (gap h)^2 == tolerance^2``) the shortcut declines and the formula decides: false
    when the boxes overlap in angle, true when they are far apart in angle (the angular term decides)."""
    subs = _Subs(monkeypatch)
    loop = _loop(_Chart(_cylinder(), 1, 3))
    # gap 1/10, height 3: (3/10)^2 == (3/10)^2.
    uv = (_box(F(1, 2), F(1, 2)), _box(0, 0))
    for u, expected in ((_box(F(1, 2), F(1, 2)), False), (_box(F(9, 10), F(9, 10)), True)):
        enclosure = (u, _box(F(1, 10), F(1, 10)))
        old, new = Canonical(1), Canonical(1)
        subs.count = 0
        assert _old_clear(loop, old, uv, enclosure, F(3, 10)) is expected
        old_count, subs.count = subs.count, 0
        assert loop._clear(new, uv, enclosure, F(3, 10)) is expected
        assert subs.count == old_count > 0
        assert _state(new) == _state(old)
        # One part in a million more gap: the shortcut decides, true.
        enclosure = (u, _box(F(1, 10)+F(1, 10**6), F(1, 10)+F(1, 10**6)))
        old, new = Canonical(1), Canonical(1)
        subs.count = 0
        assert loop._clear(new, uv, enclosure, F(3, 10)) is _old_clear(loop, old, uv, enclosure, F(3, 10)) is True
        assert _state(new) == _state(old)


def test_the_guards_of_the_formula_are_kept(monkeypatch):
    """Where the old formula answers False before ``pi`` (a ``radii`` box reaching below zero, a negative radius), the
    shortcut makes no ``pi`` and answers False; a zero radius and ``radii.lo == 0`` are cleared, with ``pi``."""
    subs = _Subs(monkeypatch)
    uv = (_box(F(1, 2), F(1, 2)), _box(0, 0))
    enclosure = (_box(F(1, 2), F(1, 2)), _box(1, 1))
    for name, chart, radii, verdict, pi_made in (
            ("radii below zero", _Chart(_cylinder(), 1, 3), _box(F(-1, 1000), 1), False, False),
            ("negative radius", _Chart(_radius(-1.5), 1, 3), None, False, False),
            ("negative radius with radii", _Chart(_radius(-1.5), 1, 3), _box(1, 2), True, False),
            ("radii at zero", _Chart(_cylinder(), 1, 3), _box(0, 1), True, True),
            ("zero radius", _Chart(_radius(0.), 1, 3), None, True, True),
            ("zero radius and radii", _Chart(_radius(0.), 1, 3), _box(0, 0), True, True)):
        loop = _loop(chart)
        old, new = Canonical(1), Canonical(1)
        assert _old_clear(loop, old, uv, enclosure, F(1, 100), radii=radii) is verdict, name
        assert loop._clear(new, uv, enclosure, F(1, 100), radii=radii) is verdict, name
        assert (new._pi is not None) is pi_made and _state(new) == _state(old), name


class _Counting(Canonical):
    """Counts ``pi`` calls (a subclass forms its own series: it never takes the shared pi cache)."""

    def __init__(self, level):
        super().__init__(level)
        self.pi_calls = 0

    def pi(self):
        self.pi_calls += 1
        return super().pi()


def test_pi_is_asked_for_exactly_as_often_as_before():
    chart = _Chart(_cylinder(), 1, 3)
    loop = _loop(chart, F(1, 1000))
    near = (_box(F(2, 5), F(3, 5)), _box(F(1, 100), F(1, 100)))
    far = (_box(F(2, 5), F(3, 5)), _box(F(3, 4), F(3, 4)))
    uv = (_box(F(1, 2), F(1, 2)), _box(0, 0))
    for enclosure, radii, tolerance in ((far, None, F(1, 100)), (far, _box(1, 3), F(1, 100)), (near, None, F(1, 100)),
                                        (near, None, F(1, 20)), (near, _box(1, 3), F(1, 20)),
                                        (far, _box(-1, 1), F(1, 100)),
                                        ((_box(F(2, 5), F(3, 5)), _box(0, 0)), None, F(1, 100))):
        old, new = _Counting(1), _Counting(1)
        assert (_old_clear(loop, old, uv, enclosure, tolerance, radii=radii)
                is loop._clear(new, uv, enclosure, tolerance, radii=radii))
        assert new.pi_calls == old.pi_calls and _state(new) == _state(old)


@pytest.mark.parametrize("room", [0, 1, 2, 7, 50])
def test_a_budget_that_cannot_hold_pi_refuses_at_the_same_operation(monkeypatch, room):
    """``pi`` is the shortcut's only charge: with the budget exhausted inside it the refusal and the count are the old
    ones, with ``pi`` unmade; with ``pi`` made already no charge remains and the verdict is unchanged."""
    chart = _Chart(_cylinder(), 1, 3)
    loop = _loop(chart)
    uv = (_box(F(1, 2), F(1, 2)), _box(0, 0))
    enclosure = (_box(F(1, 2), F(1, 2)), _box(1, 1))
    made = Canonical(1)
    made.pi()                       # before the budget is lowered
    monkeypatch.setattr(exact_predicates, "_MAX_OPERATIONS", 100 + room)
    results = []
    for function in (lambda *a, **k: _old_clear(loop, *a, **k), loop._clear):
        engine = Canonical(1)
        engine.operations = 100
        results.append((_run(function, engine, uv, enclosure, F(1, 100)), *_state(engine)))
    assert results[0] == results[1]
    assert results[0][0] is _BudgetExhausted and results[0][2] is None
    made.operations = 100
    assert loop._clear(made, uv, enclosure, F(1, 100)) is _old_clear(loop, made, uv, enclosure, F(1, 100)) is True
    assert made.operations == 100


# ------------------------------------------------------------------------------------------------ _on_boundary

class _Patches:
    """Counts the projections the module forms."""

    def __init__(self, monkeypatch):
        self.count = 0
        original = walk._local_patch

        def counting(engine, chart, uv):
            self.count += 1
            return original(engine, chart, uv)
        monkeypatch.setattr(walk, "_local_patch", counting)


def _ends():
    boxes = []
    for u in (F(1, 4), F(1, 2), F(3, 4)):
        for v in (F(0), F(1, 2), F(1)):
            boxes.append((_box(u, u), _box(v, v)))
    boxes += [(_box(F(1, 5), F(1, 3)), _box(F(1, 10), F(1, 8))), (_box(F(-1, 3), F(-1, 3)), _box(F(3, 2), F(3, 2))),
              (_box(F(1, 2), F(1, 2)), _box(F(1, 2), F(1, 2)))]
    return boxes


def _sequence(function, loop, calls, renew):
    """Run ``calls`` ``(query, uv, tolerance, error)`` on one engine, a fresh one every ``renew`` calls, and record
    each verdict (or exception type), the operations and whether ``pi`` was made."""
    chart, engine, trace, targets = loop.chart, Canonical(1), [], {}
    for index, (query, uv, tolerance, error) in enumerate(calls):
        if index and index % renew == 0:
            engine = Canonical(1)
        if index == 0:
            engine.pi()
        if query not in targets:
            targets[query] = walk._local_patch(Canonical(1), chart, query)
        target = targets[query]
        before = engine.operations
        trace.append((_run(function, loop, engine, query, target, uv, tolerance, error), before, engine.operations,
                      engine._pi is None))
    return trace


def _boundary_calls(repeat):
    query = (_box(F(1, 2), F(1, 2)), _box(F(1, 2), F(1, 2)))
    other = (_box(F(2, 5), F(2, 5)), _box(F(2, 5), F(2, 5)))
    calls = []
    for _ in range(repeat):
        for uv in _ends():
            calls += [(query, uv, F(1, 2), 0), (query, uv, F(1, 5), F(1, 50)), (other, uv, F(1, 100), 0),
                      (other, uv, F(1, 100), F(1, 50))]      # the last: a negative margin, no projection at all
    return calls


@pytest.mark.parametrize("renew", [10**9, 7, 3])
def test_on_boundary_equals_the_old_one(monkeypatch, renew):
    """A long sequence with repeated boxes (and fresh engines, whose ``pi`` is unmade, every ``renew`` calls): the same
    verdicts, operations and pi state at every call; the projection is formed fewer times."""
    patches = _Patches(monkeypatch)
    chart = _Chart(_cylinder(), 1, 3)
    calls = _boundary_calls(3)
    expected = _sequence(_old_on_boundary, _loop(chart, F(1, 1000)), calls, renew)
    formed_before, patches.count = patches.count, 0
    loop = _loop(chart, F(1, 1000))
    actual = _sequence(walk.AngularLoop._on_boundary, loop, calls, renew)
    assert actual == expected
    assert {item[0] for item in actual} >= {True, False}
    assert patches.count < formed_before        # projections formed (the two targets are formed alike by both)
    assert 0 < len(loop._memo["patch"]) <= len(_ends())


def test_an_engine_without_pi_forms_the_projection_that_makes_it_and_the_next_one_replays():
    chart = _Chart(_cylinder(), 1, 3)
    loop = _loop(chart)
    uv = (_box(F(1, 4), F(1, 4)), _box(F(1, 4), F(1, 3)))
    engine = Canonical(1)
    loop._patch(engine, uv)
    assert engine._pi is not None and "patch" not in loop._memo      # the call that made pi is not kept
    first = Canonical(1)
    first.pi()
    start = first.operations
    one = loop._patch(first, uv)
    assert len(loop._memo["patch"]) == 1
    second = Canonical(1)
    second.pi()
    assert loop._patch(second, uv) == one and second.operations-start == first.operations-start > 0
    # A fresh engine (pi unmade) is a different key: it forms the projection again, making pi, and keeps nothing.
    fresh = Canonical(1)
    assert loop._patch(fresh, uv) == one and fresh._pi is not None and len(loop._memo["patch"]) == 1


def test_projection_replay_preserves_nested_series_accounting(monkeypatch):
    chart = _Chart(_cylinder(), 1, 3)
    loop = _loop(chart)
    uv = (_box(F(1, 4), F(1, 4)), _box(F(1, 4), F(1, 3)))

    def measured():
        engine = Canonical(1)
        engine.pi()
        start = engine.operations
        outer = exact_predicates._begin_record(engine)
        try:
            inner = exact_predicates._begin_record(engine)
            try:
                patch = loop._patch(engine, uv)
            finally:
                exact_predicates._end_record(inner)
        finally:
            exact_predicates._end_record(outer)
        count = engine.operations-start
        assert count > 0 and outer[1:] == inner[1:] == [count, None, None]
        return patch, count

    expected = measured()
    monkeypatch.setattr(walk, "_local_patch", lambda *args: pytest.fail("expected a projection hit"))
    assert measured() == expected


def test_the_memo_holds_exact_values_of_one_level():
    """Equal values of another type, another level and an unequal box are other keys; nothing but Fraction boxes is kept
    (a float box forms every time, as before)."""
    chart = _Chart(_cylinder(), 1, 3)
    loop = _loop(chart)
    engine = Canonical(1)
    engine.pi()
    uv = (_box(F(1, 4), F(1, 4)), _box(F(1, 4), F(1, 4)))
    loop._patch(engine, uv)
    loop._patch(engine, (_box(F(1, 4), F(1, 4)), _box(F(1, 4), F(1, 4)+F(1, 10**9))))
    assert len(loop._memo["patch"]) == 2
    floats = (Box(.25, .25), Box(.25, .25))
    before = len(loop._memo["patch"])
    assert loop._patch(engine, floats) == walk._local_patch(engine, chart, floats)
    assert len(loop._memo["patch"]) == before
    level_two = Canonical(2)
    level_two.pi()
    loop._patch(level_two, uv)
    assert len(loop._memo["patch"]) == before+1


@pytest.mark.parametrize("name, new, old", [("start_angle", .7, .3), ("radius", 3., 2.), ("sweep", F(1, 2), F(1)),
                                            ("height", F(5), F(3))])
def test_a_changed_shape_parameter_is_another_key(name, new, old):
    """The projection's own inputs are part of the key: a start angle, radius, sweep or height changed under the loop
    (the support is frozen, the chart is not compared) never replays the projection formed for the old value; the old
    value, restored, is a hit again."""
    chart = _Chart(_cylinder(), 1, 3)
    loop = _loop(chart)
    engine = Canonical(1)
    engine.pi()
    uv = (_box(F(1, 4), F(1, 4)), _box(F(1, 4), F(1, 3)))

    def put(value):
        object.__setattr__(chart.support if name in ("start_angle", "radius") else chart, name, value)
    before = loop._patch(engine, uv)
    put(new)
    after = loop._patch(engine, uv)
    assert after == walk._local_patch(Canonical(1), chart, uv) != before
    assert len(loop._memo["patch"]) == 2
    put(old)
    assert loop._patch(engine, uv) == before and len(loop._memo["patch"]) == 2


def test_cone_projections_follow_both_radii_and_the_actual_grid(monkeypatch):
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 3., .3, 1.)
    chart = _Chart(cone, 1, 3)
    loop = _loop(chart)
    uv = (_box(F(1, 4), F(1, 4)), _box(F(1, 3), F(1, 3)))

    def project():
        engine = Canonical(1)
        engine.pi()
        result = loop._patch(engine, uv)
        assert result == walk._local_patch(Canonical(1), chart, uv)
        return result

    original = project()
    assert project() == original
    object.__setattr__(cone, "radius_start", 3.)
    wider = project()
    assert wider != original
    object.__setattr__(cone, "radius_end", 2.)
    both = project()
    assert both != wider
    monkeypatch.setattr(exact_predicates, "_BASE_BITS", exact_predicates._BASE_BITS+16)
    assert project() != both
    assert len(loop._memo["patch"]) == 4


def test_a_support_that_is_no_cylinder_or_cone_shares_nothing():
    """The key reads the stored scalars of a native ``Cylinder`` or ``Cone`` only: any other support (equality of
    which is not consulted) forms the projection every time, as before."""
    chart = _Chart(_Cone(1, 3), 1, 3)
    loop = _loop(chart)
    engine = Canonical(1)
    engine.pi()
    uv = (_box(F(1, 4), F(1, 4)), _box(F(1, 4), F(1, 3)))
    assert loop._patch(engine, uv) == loop._patch(engine, uv) == walk._local_patch(Canonical(1), chart, uv)
    assert "patch" not in loop._memo
    assert walk._projection_inputs(_Chart(_cylinder(), 1, 3)) is not None
    assert walk._projection_inputs(chart) is None and walk._projection_inputs(object()) is None


def test_a_budget_reached_inside_a_remembered_projection_refuses_where_the_old_one_does(monkeypatch):
    """A hit replays charges only when none can reach the limit: otherwise the projection is formed (and refused) as before,
    so the operation count at the refusal is the old one, for every limit up to one past the projection."""
    chart = _Chart(_cylinder(), 1, 3)
    query = (_box(F(1, 2), F(1, 2)), _box(F(1, 2), F(1, 2)))
    uv = (_box(F(1, 4), F(1, 4)), _box(F(1, 4), F(1, 3)))
    target = walk._local_patch(Canonical(1), chart, query)
    warm = Canonical(1)
    warm.pi()
    _old_on_boundary(_loop(chart), warm, query, target, uv, F(1, 2))
    mark = warm.operations
    _old_on_boundary(_loop(chart), warm, query, target, uv, F(1, 2))
    cost = warm.operations-mark
    assert cost > 1
    for allowed in sorted({0, 1, cost//2, cost-1, cost, cost+1}):
        results = []
        for function in (_old_on_boundary, walk.AngularLoop._on_boundary):
            loop = _loop(chart)
            engine = Canonical(1)
            engine.pi()
            function(loop, engine, query, target, uv, F(1, 2))
            function(loop, engine, query, target, uv, F(1, 2))        # remembered now (by the new one)
            monkeypatch.setattr(exact_predicates, "_MAX_OPERATIONS", engine.operations+allowed)
            results.append((_run(function, loop, engine, query, target, uv, F(1, 2)), *_state(engine)))
            monkeypatch.undo()
        assert results[0] == results[1], allowed
        assert (results[0][0] is _BudgetExhausted) == (allowed < cost)


def test_the_memo_is_bounded(monkeypatch):
    monkeypatch.setattr(walk, "_PATCH_MEMO", 5)
    chart = _Chart(_cylinder(), 1, 3)
    loop = _loop(chart)
    engine = Canonical(1)
    engine.pi()
    for index in range(40):
        uv = (_box(F(index, 50), F(index, 50)), _box(F(1, 4), F(1, 4)))
        patch = loop._patch(engine, uv)
        assert patch == walk._local_patch(Canonical(1), chart, uv)
        assert len(loop._memo["patch"]) <= 5
    assert len(loop._memo["patch"]) > 0


def test_a_projection_that_refused_is_not_kept(monkeypatch):
    chart = _Chart(_cylinder(), 1, 3)
    loop = _loop(chart)
    uv = (_box(F(1, 4), F(1, 4)), _box(F(1, 4), F(1, 4)))
    engine = Canonical(1)
    engine.pi()
    monkeypatch.setattr(exact_predicates, "_MAX_OPERATIONS", engine.operations+1)
    with pytest.raises(_BudgetExhausted):
        loop._patch(engine, uv)
    assert "patch" not in loop._memo
    monkeypatch.undo()
    assert loop._patch(engine, uv) == walk._local_patch(Canonical(1), chart, uv)


# ------------------------------------------------------------------------------------------------ whole walks

class _Cancelled(Exception):
    pass


def _walks(monkeypatch, clear, boundary, queries, cancel_at):
    """Classify every query on one fresh bound loop with ``clear`` and ``boundary`` in place of the methods, tracing every
    call of both and every poll."""
    events, subs, patches, shortcuts = [], _Subs(monkeypatch), _Patches(monkeypatch), [0]

    def traced_clear(self, engine, uv, enclosure, tolerance, radial_error=0, *, radii=None):
        before, unset, counted = engine.operations, engine._pi is None, subs.count
        try:
            result = clear(self, engine, uv, enclosure, tolerance, radial_error, radii=radii)
        except BaseException as error:
            events.append(("clear raised", type(error), before, unset, engine.operations, engine._pi is None))
            raise
        events.append(("clear", result, before, unset, engine.operations, engine._pi is None, uv, enclosure,
                       tolerance, radial_error, radii))
        shortcuts[0] += bool(result) and subs.count == counted     # a True without the formula's exact subtractions
        return result

    def traced_boundary(self, engine, query, target, uv, tolerance, radial_error=0):
        before, unset = engine.operations, engine._pi is None
        try:
            result = boundary(self, engine, query, target, uv, tolerance, radial_error)
        except BaseException as error:
            events.append(("boundary raised", type(error), before, unset, engine.operations, engine._pi is None))
            raise
        events.append(("boundary", result, before, unset, engine.operations, engine._pi is None, uv, tolerance,
                       radial_error))
        return result

    monkeypatch.setattr(walk.AngularLoop, "_clear", traced_clear)
    monkeypatch.setattr(walk.AngularLoop, "_on_boundary", traced_boundary)
    domain = _rectangle(.3, 1., 2., 3.)
    chart = domain._stored_angular_chart()
    loop = walk.AngularLoop._bind(chart, domain.boundaries[0])
    verdicts = []
    for uv, tolerance, far_runs in queries:
        polls = [0]

        def check():
            polls[0] += 1
            events.append(("poll", polls[0]))
            if polls[0] == cancel_at:
                raise _Cancelled(polls[0])
        try:
            verdicts.append(("ok", loop.classify(uv, tolerance, check=check, far_runs=far_runs)))
        except Exception as error:
            verdicts.append((type(error).__name__, str(error)))
        events.append(("end", verdicts[-1], polls[0]))
    return verdicts, events, shortcuts[0], patches.count, loop


def _queries():
    points = [(.5, .5), (.5, .9), (.25, .1), (.5, 0.), (0., .5), (.5, -.3), (1.3, .5), (.5, 1.4), (.9, .97), (1., 1.)]
    return ([(point, 1e-3, False) for point in points] + [(point, 1e-3, True) for point in points[:6]]
            + [(point, 1e-2, False) for point in points[:4]])


@pytest.mark.parametrize("cancel_at", [None, 25, 13, 4])
def test_a_classification_walk_is_unchanged(monkeypatch, cancel_at):
    """Whole ``classify`` calls on a bound cylinder rectangle (inside, outside, on its sides and corners, far runs on and
    off): verdicts and refusals, every ``_clear`` and ``_on_boundary`` call with its engine state before and after, and
    every poll, equal those of the walk with the old formulas in place. Each query polls its own cancellation, which
    is raised at its ``cancel_at``-th poll: never (``None``; 25, beyond the longest walk), by the longer walks only
    while the shorter decide (13), or by every walk before its first clearance or end projection (4: no shortcut
    is taken, and only each query's target is projected, by the old formulas and the new alike)."""
    queries = _queries()
    current_clear, current_boundary = walk.AngularLoop._clear, walk.AngularLoop._on_boundary
    expected = _walks(monkeypatch, _old_clear, _old_on_boundary, queries, cancel_at)
    monkeypatch.undo()
    actual = _walks(monkeypatch, current_clear, current_boundary, queries, cancel_at)
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    cancelled = sum(verdict[0] == "_Cancelled" for verdict in actual[0])
    answers = {verdict[1] for verdict in actual[0] if verdict[0] == "ok"}
    polls = max(event[1] for event in actual[1] if event[0] == "poll")
    assert expected[2] == 0                                   # the old formulas never take a shortcut
    if cancel_at == 4:
        assert cancelled == len(queries) and not answers
        assert actual[2] == 0 and actual[3] == expected[3] == len(queries)        # only each query's target
    else:
        assert actual[2] > 0 and actual[3] < expected[3]      # shortcuts taken, projections formed fewer times
    if cancel_at == 13:
        assert 0 < cancelled < len(queries) and answers and answers <= {"Interior", "Exterior", "Boundary"}
    if cancel_at in (None, 25):
        assert cancelled == 0 and answers == {"Interior", "Exterior", "Boundary"}
    if cancel_at == 25:
        assert polls < 25


def test_changed_storage_drops_the_projections():
    """The memo lives in the loop's ``_memo``: what drops the loop's enclosures drops it too."""
    domain = _rectangle(.3, 1., 2., 3.)
    loop = walk.AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0])
    loop.classify((.5, .5), 1e-3)
    assert loop._memo.get("patch")
    loop._memo["snapshot"] = domain.boundaries[0], None      # a storage that cannot be compared is dropped
    assert loop._drop_if_changed() is True
    assert "patch" not in loop._memo
