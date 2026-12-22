"""Reuse of the transverse work of the repeated cylindrical angular projection (``r4_angular_loop``).

Two reuses are covered, both on a genuine ``StoredChart`` of a native ``Cylinder``, a stock ``Canonical`` engine and
plain ``Fraction`` boxes, and both must return the enclosures, the operation counts, the refusals and the engine's
``pi`` state of the original statements:

* ``_Span._lift_pair`` (called by ``_Span.uv_rho``): the angle u of a reference span's lift depends on the lifted
  x and y only, so a polynomial span of constant x, y and varying z forms it once;
* ``AngularLoop._cylinder_patch`` (called by ``AngularLoop._patch``): the sine and cosine of the patch angle depend
  on u only, so projections of the same u at other v form them once.

Every other chart (a custom class, a subclass, a class with an attribute hook or a replaced ``sweep``, a cone) and every
replaced helper or reference that is not plain run the original statements: the same attribute reads, no equality of a
caller's object, nothing kept.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from math import tau

from pytest import MonkeyPatch

from anygeometry import r4_angular_loop as module
from anygeometry import r4_cylinder_ordering as interval
from anygeometry.exact_predicates import _MAX_OPERATIONS, Box, Canonical, _BudgetExhausted, exact
from anygeometry.r4_angular_loop import AngularLoop, _local_patch, _Span
from anygeometry.r4_default_ordering import StoredChart
from anygeometry.surfaces import Cone, Cylinder

ZERO = Box(Fraction(0), Fraction(0))
ONE = Box(Fraction(1), Fraction(1))
SEAM = ((ONE, ZERO), ZERO)
U = Box(Fraction(1, 8), Fraction(1, 4))


def _support(start=0.0, sweep=tau):
    return Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 2.0, start, sweep)


def _chart(support=None):
    """A genuine ``StoredChart`` (the class's own constructor, slots and properties)."""
    frame = tuple(tuple(Fraction(int(i == j)) for j in range(3)) for i in range(3))
    return StoredChart(1, _support() if support is None else support, (Fraction(0),) * 3, frame)


def _change(chart, support):
    """Another stored support on the same chart (a frozen slot: the stored sweep and start angle are the support's)."""
    object.__setattr__(chart, "support", support)


class _Spy:
    """A custom chart over a real one: every attribute read is logged."""

    def __init__(self, chart):
        self.__dict__["_chart"] = chart
        self.__dict__["reads"] = []

    def __getattr__(self, name):
        self.reads.append(name)
        return getattr(self._chart, name)


class _Equals:
    """A stand-in for a helper that counts the equality tests it takes part in (and delegates every call)."""

    calls = 0

    def __init__(self, function):
        self.function = function

    def __call__(self, *args):
        return self.function(*args)

    def __eq__(self, other):
        type(self).calls += 1
        return False

    __hash__ = object.__hash__


def _engine(operations=0, *, pi=True):
    engine = Canonical(1)
    if pi:
        engine.pi()
    engine.operations = operations
    return engine


def _span(chart, ray, reference=SEAM):
    """A polynomial span along the ray (rx, ry) at heights 0 to 1, lifted against the seam reference (1, 0)."""
    rx, ry = Fraction(ray[0]), Fraction(ray[1])
    first, last = (rx, ry, Fraction(0)), (rx, ry, Fraction(1))
    return _Span(chart, (first, last), "polynomial", reference=reference)


def _heights(count=6):
    return [Box(Fraction(k, 8), Fraction(k + 1, 8)) for k in range(count)]


def _uvs(u, count=5):
    return [(u, v) for v in _heights(count)]


def _outcome(call, engine):
    try:
        result = call(engine)
    except _BudgetExhausted:
        result = "refused"
    return result, engine.operations, engine._pi


def _original_lift_pair(self, engine, point):
    return self._lifted(engine, point)


def _agree_on_spans(chart, reads):
    """``uv_rho`` of one span over several heights on ``chart`` keeps nothing and reads the chart exactly as the
    statements without ``_lift_pair`` do (``reads``: the chart's log of attribute reads)."""
    engine, cold = _engine(), _engine()
    span, other = _span(chart, (1, 1)), _span(chart, (1, 1))
    reads.clear()
    primed = [span.uv_rho(engine, t) for t in _heights(4)]
    taken = list(reads)
    reads.clear()
    with MonkeyPatch.context() as patch:
        patch.setattr(_Span, "_lift_pair", _original_lift_pair)
        expected = [other.uv_rho(cold, t) for t in _heights(4)]
    assert taken and taken == reads
    assert primed == expected and engine.operations == cold.operations and engine._pi == cold._pi
    assert span._lift_memo[0] is None


def _agree_on_patches(chart, reads):
    """``_patch`` of one u at several v on ``chart`` keeps no sine and cosine and reads the chart exactly as its
    inputs read and ``_local_patch`` do."""
    loop, engine, cold = AngularLoop(chart, (), Fraction(0)), _engine(), _engine()
    uvs = _uvs(U, 4)
    reads.clear()
    primed = [loop._patch(engine, uv) for uv in uvs]
    taken = list(reads)
    reads.clear()
    expected = []
    for uv in uvs:
        module._projection_inputs(chart)
        expected.append(_local_patch(cold, chart, uv))
    assert taken and taken == reads
    assert primed == expected and engine.operations == cold.operations and engine._pi == cold._pi
    assert not loop._trig_memo


# ------------------------------------------------------------------------------------------ _Span._lift_pair


def test_u_of_a_constant_ray_is_formed_once_for_every_height():
    chart = _chart()
    span = _span(chart, (1, 1))
    engine, cold = _engine(), _engine()
    primed = [span.uv_rho(engine, t) for t in _heights()]
    expected = [replace(span).uv_rho(cold, t) for t in _heights()]
    assert primed == expected
    assert engine.operations == cold.operations and engine._pi == cold._pi
    first = primed[0][0][0]
    assert all(result[0][0] is first for result in primed)          # u was kept, not formed again
    assert len({result[0][1] for result in primed}) == len(primed)  # v still follows each z
    assert span._lift_memo[0] is not None


def test_a_span_without_reference_runs_the_original_lift():
    chart = _chart()
    span = _span(chart, (-1, 0), None)
    engine, cold = _engine(), _engine()
    primed = [span.uv_rho(engine, t) for t in _heights(3)]
    assert primed == [replace(span).uv_rho(cold, t) for t in _heights(3)]
    assert engine.operations == cold.operations and span._lift_memo[0] is None


def test_a_lift_without_pi_creates_none():
    chart = _chart()
    span = _span(chart, (1, 0))
    engine, cold = _engine(pi=False), _engine(pi=False)
    primed = [span.uv_rho(engine, t) for t in _heights(3)]
    expected = [replace(span).uv_rho(cold, t) for t in _heights(3)]
    assert primed == expected and engine._pi is None and cold._pi is None
    assert engine.operations == cold.operations
    assert primed[0][0][0] is primed[2][0][0]                       # the unset-pi state is a state of the key


def test_a_lift_that_makes_pi_is_not_kept_and_the_next_one_is():
    chart = _chart()
    span = _span(chart, (0, 1))                                     # pi/2 - atan(0): the lift makes pi
    engine, cold = _engine(pi=False), _engine(pi=False)
    primed, expected = [], []
    for t in _heights(3):
        primed.append(span.uv_rho(engine, t))
        expected.append(replace(span).uv_rho(cold, t))
        if len(primed) == 1:
            assert span._lift_memo[0] is None and engine._pi is not None
    assert primed == expected and engine.operations == cold.operations and engine._pi == cold._pi
    assert span._lift_memo[0] is not None
    assert primed[1][0][0] is primed[2][0][0]


def test_every_charge_threshold_falls_at_the_original_operation():
    chart = _chart()
    point = _span(chart, (1, 1))._points(_engine(), _heights(1)[0])[0]
    probe = _engine()
    _span(chart, (1, 1))._lift_pair(probe, point)
    charged = probe.operations
    assert charged > 0
    primed = _span(chart, (1, 1))
    primed._lift_pair(_engine(), point)
    kept = primed._lift_memo[0]
    assert kept is not None
    for start in range(_MAX_OPERATIONS - charged - 2, _MAX_OPERATIONS - charged + 3):
        cold = _span(chart, (1, 1))
        assert (_outcome(lambda e: primed._lift_pair(e, point), _engine(start))
                == _outcome(lambda e: cold._lift_pair(e, point), _engine(start)))
        assert primed._lift_memo[0] is kept                          # a refusal never stores or drops anything


def test_a_changed_sweep_or_reference_is_another_lift():
    chart = _chart()
    span = _span(chart, (1, 1))
    point = span._points(_engine(), _heights(1)[0])[0]
    before = span._lift_pair(_engine(), point)
    _change(chart, _support(sweep=2 * tau))                          # read live at every call
    after = span._lift_pair(_engine(), point)
    assert after == replace(span)._lift_pair(_engine(), point) and after[0] != before[0]
    kept = span._lift_memo[0]
    _change(chart, _support(sweep=2 * tau))                          # an equal sweep on another support: a hit
    assert span._lift_pair(_engine(), point) == after and span._lift_memo[0] is kept
    other = replace(span, reference=((ZERO, ONE), ZERO))
    assert other._lift_memo[0] is None                               # ``replace`` starts empty
    assert other._lift_pair(_engine(), point) == replace(other)._lift_pair(_engine(), point)


def test_a_changed_stored_sweep_is_another_lift_for_a_fresh_height():
    chart = _chart()
    span = _span(chart, (1, 1))
    first, second = _heights(2)
    before = span.uv_rho(_engine(), first)
    _change(chart, _support(sweep=2 * tau))
    after = span.uv_rho(_engine(), second)                           # a fresh t: the span's own memo has no entry
    assert after == replace(span).uv_rho(_engine(), second) and after[0][0] != before[0][0]
    assert span._lift_memo[0][0][-1] == chart.sweep                  # the kept lift is the new sweep's


def test_a_changed_pi_is_another_lift():
    chart = _chart()
    span = _span(chart, (1, 1))
    point = span._points(_engine(), _heights(1)[0])[0]
    span._lift_pair(_engine(), point)
    wide = _engine()
    wide._pi = Box(wide._pi.lo - Fraction(1, 2 ** 70), wide._pi.hi + Fraction(1, 2 ** 70))
    key = module._lift_key(span, wide, point)
    assert key is not None and span._lift_memo[0][0] != key
    assert span._lift_pair(wide, point) == replace(span)._lift_pair(wide, point)
    assert span._lift_memo[0][0] == key


def test_a_replaced_engine_or_hook_runs_the_original_statements():
    chart = _chart()
    t = _heights(1)[0]

    class Subclass(Canonical):
        pass

    hooked = _engine()
    hooked.atan2 = hooked.atan2                                      # an instance hook: the state is not native
    expected = replace(_span(chart, (1, 1))).uv_rho(_engine(), t)
    for engine in (Subclass(1), hooked):
        engine.pi()
        span = _span(chart, (1, 1))
        assert span.uv_rho(engine, t) == expected
        assert span._lift_memo[0] is None


def test_a_reference_of_int_bounds_is_taken():
    chart = _chart()
    span = _span(chart, (1, 1), ((Box(1, 1), Box(0, 0)), Box(0, 0)))
    engine, cold = _engine(), _engine()
    primed = [span.uv_rho(engine, t) for t in _heights(3)]
    assert primed == [replace(span).uv_rho(cold, t) for t in _heights(3)]
    assert engine.operations == cold.operations and span._lift_memo[0] is not None
    assert primed[1][0][0] is primed[2][0][0]


def test_a_reference_that_is_not_a_plain_tuple_of_native_boxes_is_not_taken():
    chart = _chart()
    t = _heights(1)[0]

    class Loud(Box):
        pass

    for reference in ([(ONE, ZERO), ZERO],                           # a list for the tuple
                      ([ONE, ZERO], ZERO),                           # a list for the ray
                      ((Loud(Fraction(1), Fraction(1)), ZERO), ZERO)):   # a subclass for the box
        span = _span(chart, (1, 1), reference)
        assert span.uv_rho(_engine(), t) == replace(span).uv_rho(_engine(), t)
        assert span._lift_memo[0] is None


# ------------------------------------------------------------------------ non-native charts and replaced hooks


def test_a_custom_chart_is_read_as_before_and_keeps_nothing():
    spy = _Spy(_chart())
    _agree_on_spans(spy, spy.reads)
    _agree_on_patches(spy, spy.reads)


def test_a_subclass_of_the_stored_chart_is_not_taken():
    base = _chart()

    class Sub(StoredChart):
        pass

    chart = Sub(base.face_id, base.support, base.origin, base.frame)
    span, twin = _span(chart, (1, 1)), _span(base, (1, 1))
    engine, other = _engine(), _engine()
    assert [span.uv_rho(engine, t) for t in _heights(3)] == [twin.uv_rho(other, t) for t in _heights(3)]
    assert engine.operations == other.operations
    assert span._lift_memo[0] is None and twin._lift_memo[0] is not None
    loop, sibling = AngularLoop(chart, (), Fraction(0)), AngularLoop(base, (), Fraction(0))
    assert [loop._patch(engine, uv) for uv in _uvs(U, 3)] == [sibling._patch(other, uv) for uv in _uvs(U, 3)]
    assert not loop._trig_memo and sibling._trig_memo


def test_an_attribute_hook_on_the_stored_chart_class_is_read_as_before(monkeypatch):
    chart = _chart()
    reads = []

    def hooked(self, name):
        reads.append(name)
        return object.__getattribute__(self, name)

    monkeypatch.setattr(StoredChart, "__getattribute__", hooked)
    _agree_on_spans(chart, reads)
    _agree_on_patches(chart, reads)


def test_a_replaced_sweep_property_is_read_as_before(monkeypatch):
    chart = _chart()
    reads = []

    def sweep(self):
        reads.append("sweep")
        return exact(self.support.sweep_angle)

    monkeypatch.setattr(StoredChart, "sweep", property(sweep))
    _agree_on_spans(chart, reads)
    _agree_on_patches(chart, reads)


def test_a_replaced_helper_is_never_compared_for_equality():
    chart = _chart()
    t, uv = _heights(1)[0], (U, _heights(1)[0])
    expected = replace(_span(chart, (1, 1))).uv_rho(_engine(), t), _local_patch(_engine(), chart, uv)
    for name in ("_add", "_sub", "_scale", "_product"):
        with MonkeyPatch.context() as patch:
            patch.setattr(interval, name, _Equals(getattr(interval, name)))
            _Equals.calls = 0
            span, loop = _span(chart, (1, 1)), AngularLoop(chart, (), Fraction(0))
            assert span.uv_rho(_engine(), t) == expected[0] and span._lift_memo[0] is None
            if name != "_sub":
                assert loop._patch(_engine(), uv) == expected[1] and not loop._trig_memo
            assert _Equals.calls == 0


def test_a_replaced_trig_or_projection_runs_the_original_statements():
    chart = _chart()
    uv = (U, _heights(1)[0])
    expected = _local_patch(_engine(), chart, uv)
    for name in ("_trig", "section_sincos"):
        with MonkeyPatch.context() as patch:
            patch.setattr(module, name, getattr(module, name))        # the same function, rebound: still native
            loop = AngularLoop(chart, (), Fraction(0))
            assert loop._patch(_engine(), uv) == expected and len(loop._trig_memo) == 1
        with MonkeyPatch.context() as patch:
            native = getattr(module, name)
            patch.setattr(module, name, lambda *args, _native=native: _native(*args))
            loop = AngularLoop(chart, (), Fraction(0))
            assert loop._patch(_engine(), uv) == expected and not loop._trig_memo


def test_a_dropped_loop_empties_both_stores():
    chart = _chart()
    span = _span(chart, (1, 1))
    loop = AngularLoop(chart, (span,), Fraction(0))
    engine = _engine()
    span.uv_rho(engine, _heights(1)[0])
    loop._patch(engine, (Box(Fraction(1, 8), Fraction(1, 4)), _heights(1)[0]))
    assert span._lift_memo[0] is not None and loop._trig_memo
    loop._memo["snapshot"] = (), None                                # a snapshot that cannot match: storage changed
    assert loop._drop_if_changed() is True
    assert span._lift_memo[0] is None and not loop._trig_memo and "patch" not in loop._memo


# ------------------------------------------------------------------------------- AngularLoop._cylinder_patch


def test_the_patch_of_one_u_is_formed_once_for_every_v():
    chart = _chart()
    loop = AngularLoop(chart, (), Fraction(0))
    uvs = _uvs(U)
    engine, cold = _engine(), _engine()
    primed = [loop._patch(engine, uv) for uv in uvs]
    assert primed == [_local_patch(cold, chart, uv) for uv in uvs]
    assert engine.operations == cold.operations and engine._pi == cold._pi
    assert len(loop._trig_memo) == 1 and len(loop._memo["patch"]) == len(uvs)    # the whole-pair memo is as before


def test_replacing_patch_helpers_is_observable_at_the_next_height():
    chart = _chart()
    first, second = _uvs(U, 2)
    for name in ("_radii", "_midpoint"):
        loop = AngularLoop(chart, (), Fraction(0))
        loop._patch(_engine(), first)
        assert loop._trig_memo

        def refuse(*args):
            raise _BudgetExhausted()

        with MonkeyPatch.context() as patch:
            patch.setattr(module, name, refuse)
            expected = _outcome(lambda e: _local_patch(e, chart, second), _engine())
            assert expected[0] == "refused"
            assert _outcome(lambda e: loop._patch(e, second), _engine()) == expected, name


def test_replacing_the_sine_series_disables_reuse_at_other_heights():
    chart = _chart()
    first, second = _uvs(U, 2)
    loop = AngularLoop(chart, (), Fraction(0))
    loop._patch(_engine(), first)
    assert loop._trig_memo
    with MonkeyPatch.context() as patch:
        _counting(module._predicates, "_sincos_series_on_grid", [], patch)
        engine = _engine()
        assert loop._cylinder_patch(engine, second, module._projection_inputs(chart)) is None
        assert engine.operations == 0
        assert loop._patch(engine, second) == _local_patch(_engine(), chart, second)


def test_a_patch_that_makes_pi_is_not_kept_and_a_zero_angle_makes_none():
    chart = _chart()
    loop = AngularLoop(chart, (), Fraction(0))
    uvs = _uvs(U, 3)
    engine, cold = _engine(pi=False), _engine(pi=False)
    primed = []
    for index, uv in enumerate(uvs):
        primed.append(loop._patch(engine, uv))
        if index == 0:
            assert not loop._trig_memo and engine._pi is not None
    assert primed == [_local_patch(cold, chart, uv) for uv in uvs]
    assert engine.operations == cold.operations and len(loop._trig_memo) == 1
    zero = AngularLoop(chart, (), Fraction(0))
    engine, cold = _engine(pi=False), _engine(pi=False)
    uvs = _uvs(Box(Fraction(-1, 8), Fraction(1, 8)), 3)              # the angle's midpoint is 0: no series, no pi
    assert [zero._patch(engine, uv) for uv in uvs] == [_local_patch(cold, chart, uv) for uv in uvs]
    assert engine._pi is None and engine.operations == cold.operations and len(zero._trig_memo) == 1


def test_every_patch_charge_threshold_falls_at_the_original_operation():
    chart = _chart()
    first, second = _heights(2)
    primed = AngularLoop(chart, (), Fraction(0))
    probe = _engine()
    primed._patch(probe, (U, first))
    charged = probe.operations
    assert charged > 0 and len(primed._trig_memo) == 1
    for start in range(_MAX_OPERATIONS - charged - 2, _MAX_OPERATIONS - charged + 3):
        cold = AngularLoop(chart, (), Fraction(0))
        assert (_outcome(lambda e: primed._patch(e, (U, second)), _engine(start))
                == _outcome(lambda e: cold._patch(e, (U, second)), _engine(start)))
        primed._memo.pop("patch", None)                              # the second v is never in the whole-pair memo


def test_a_changed_stored_scalar_is_another_patch():
    chart = _chart()
    loop = AngularLoop(chart, (), Fraction(0))
    uv = (U, _heights(1)[0])
    loop._patch(_engine(), uv)
    _change(chart, _support(sweep=tau / 2))
    assert loop._patch(_engine(), uv) == _local_patch(_engine(), chart, uv)
    _change(chart, _support(start=0.5, sweep=tau / 2))               # another start angle
    assert loop._patch(_engine(), uv) == _local_patch(_engine(), chart, uv)
    other = _heights(2)[1]                                           # a fresh v: the whole-pair memo has no entry
    assert loop._patch(_engine(), (U, other)) == _local_patch(_engine(), chart, (U, other))


def test_a_cone_is_not_taken_and_forms_no_sine_and_cosine():
    chart = _chart(Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 2.0, 2.0))
    loop = AngularLoop(chart, (), Fraction(0))
    uvs = _uvs(U, 3)
    engine, cold = _engine(), _engine()
    assert [loop._patch(engine, uv) for uv in uvs] == [_local_patch(cold, chart, uv) for uv in uvs]
    assert engine.operations == cold.operations and not loop._trig_memo
    inputs = ((0.0, 1.0, 2.0), Fraction, chart.sweep, Fraction, chart.height)
    assert loop._cylinder_patch(engine, uvs[0], inputs) is None     # a cone-shaped input charges nothing
    assert engine.operations == cold.operations


def test_the_boundary_band_measure_is_the_same_with_and_without_reuse():
    chart = _chart()
    primed, cold = AngularLoop(chart, (), Fraction(0)), AngularLoop(chart, (), Fraction(0))
    target = (Box(Fraction(1, 2), Fraction(1, 2)), Box(Fraction(1, 8), Fraction(1, 8)), Box(Fraction(0), Fraction(0)))
    query = (Box(Fraction(0), Fraction(0)), Box(Fraction(0), Fraction(0)))
    engine, other = _engine(), _engine()
    for v in _heights(4):
        assert (primed._on_boundary(engine, query, target, (U, v), Fraction(1, 2))
                == cold._on_boundary(other, query, target, (U, v), Fraction(1, 2)))
        cold._trig_memo.clear()
    assert engine.operations == other.operations and len(primed._trig_memo) == 1


# ---------------------------------------------------- a span that lifts its own point (``_uv_rho`` without the pair slot)


def _oblique(chart, reference=SEAM, x=1):
    """A polynomial span from (x, 0) at height 0 to (x, 1/2) at height 1: its transverse part varies with t (not a ray,
    so ``_points`` returns the span's own point as the point to lift). ``x`` -1 faces the chart centre (angle pi), where
    a span without reference lifts without refusing."""
    first, last = (Fraction(x), Fraction(0), Fraction(0)), (Fraction(x), Fraction(1, 2), Fraction(1))
    return _Span(chart, (first, last), "polynomial", reference=reference)


def _asking_the_pair_slot(span, engine, t):
    """``_Span.uv_rho`` for a fresh ``t`` with the statements of ``_uv_rho`` as they were: the lift always asked of
    ``_lift_pair``."""
    lifted = span._points(engine, t)[0]
    u, v = span._lift_pair(engine, lifted)
    if span.copy:
        u = interval._add(u, interval._scale(module._period(engine, span.chart), span.copy))
    return ((u, v), *span.radial_parts(engine, t, True))


def test_an_oblique_span_lifts_its_own_point_and_leaves_the_pair_slot_alone():
    chart = _chart()
    span, other = _oblique(chart), _oblique(chart)
    points = [_oblique(chart)._points(_engine(), t) for t in _heights()]      # a span of their own: no memo is shared
    assert all(found[0] is found[1] for found in points)             # the span's own point: one object
    engine, cold = _engine(), _engine()
    primed = [span.uv_rho(engine, t) for t in _heights()]
    expected = [_asking_the_pair_slot(other, cold, t) for t in _heights()]
    assert primed == expected and engine.operations == cold.operations and engine._pi == cold._pi
    assert span._lift_memo[0] is None and other._lift_memo[0] is not None


def test_an_oblique_span_leaves_a_held_slot_exactly_as_it_is():
    chart = _chart()
    span = _oblique(chart)
    engine, first = _engine(), _heights(1)[0]
    span._lift_pair(engine, span._points(engine, first)[0])
    kept = span._lift_memo[0]
    assert kept is not None
    cold = _engine()
    for t in _heights(4)[1:]:
        assert span.uv_rho(engine, t) == _asking_the_pair_slot(_oblique(chart), cold, t)
        assert span._lift_memo[0] is kept


def test_every_charge_threshold_of_an_oblique_uv_rho_falls_at_the_original_operation():
    chart = _chart()
    t = _heights(2)[1]
    probe = _engine()
    _oblique(chart).uv_rho(probe, t)
    charged = probe.operations
    assert charged > 0
    for start in range(_MAX_OPERATIONS - charged - 2, _MAX_OPERATIONS - charged + 3):
        assert (_outcome(lambda e: _oblique(chart).uv_rho(e, t), _engine(start))
                == _outcome(lambda e: _asking_the_pair_slot(_oblique(chart), e, t), _engine(start)))


def test_a_ray_span_and_a_span_without_reference_are_unchanged_by_the_oblique_route():
    chart = _chart()
    ray, plain = _span(chart, (1, 1)), _oblique(chart, None, -1)
    assert all(found[0] is not found[1]
               for found in (_span(chart, (1, 1))._points(_engine(), t) for t in _heights(3)))      # a lifted ray
    engine, cold = _engine(), _engine()
    assert ([ray.uv_rho(engine, t) for t in _heights(3)]
            == [_asking_the_pair_slot(_span(chart, (1, 1)), cold, t) for t in _heights(3)])
    assert engine.operations == cold.operations and ray._lift_memo[0] is not None      # a ray keeps its pair
    other, again = _engine(), _engine()
    assert ([plain.uv_rho(other, t) for t in _heights(3)]
            == [_asking_the_pair_slot(_oblique(chart, None, -1), again, t) for t in _heights(3)])
    assert other.operations == again.operations and plain._lift_memo[0] is None


def test_a_replaced_lift_pair_is_still_asked_for_an_oblique_span(monkeypatch):
    chart, native, asked = _chart(), vars(_Span)["_lift_pair"], []
    assert native is module._NATIVE_LIFT_PAIR
    expected = [_asking_the_pair_slot(_oblique(chart), _engine(), t) for t in _heights(3)]

    def counting(self, engine, point):
        asked.append(point)
        return native(self, engine, point)

    monkeypatch.setattr(_Span, "_lift_pair", counting)
    span = _oblique(chart)
    assert [span.uv_rho(_engine(), t) for t in _heights(3)] == expected
    assert len(asked) == 3


def test_a_reversed_span_with_a_reversed_copy_hulls_twice_as_on_main():
    chart = _chart()

    def reversed_pair():                    # each with a reversed copy of its own: no memo is shared
        return replace(_oblique(chart), reverse=True, alias_span=_oblique(chart, None))
    span, other = reversed_pair(), reversed_pair()
    t = _heights(2)[1]
    native, calls = module._hull, []

    def counting(*points):
        calls.append(points)
        return native(*points)
    with MonkeyPatch.context() as patch:
        patch.setattr(module, "_hull", counting)
        lifted, point = reversed_pair()._points(_engine(), t)[:2]
    assert len(calls) == 2                                           # both hulls are formed, even of two own points
    assert lifted is not point and lifted == point                   # two objects, as on main (no shared-object route)
    engine, cold = _engine(), _engine()
    assert span.uv_rho(engine, t) == _asking_the_pair_slot(other, cold, t)
    assert engine.operations == cold.operations and engine._pi == cold._pi
    assert (span._lift_memo[0] is None) == (other._lift_memo[0] is None)

    def refusing(*points):                                           # a refusing hull is reached at its second call
        calls.append(points)
        if len(calls) % 2 == 0:
            raise _BudgetExhausted()
        return native(*points)
    calls.clear()
    with MonkeyPatch.context() as patch:
        patch.setattr(module, "_hull", refusing)
        try:
            reversed_pair()._points(_engine(), t)
        except _BudgetExhausted:
            refused = True
        else:
            refused = False
    assert refused and len(calls) == 2


def _counting(owner, name, calls, patch):
    native = getattr(owner, name)

    def wrapper(*args, **kwargs):
        calls.append(name)
        return native(*args, **kwargs)
    patch.setattr(owner, name, wrapper)


def test_changed_interval_helpers_run_the_original_lift_cold_and_warm():
    chart = _chart()
    t = _heights(2)[1]
    point = _span(chart, (1, 1))._points(_engine(), t)[0]
    expected = _outcome(lambda e: _span(chart, (1, 1))._lift_pair(e, point), _engine())
    for owner, name in ((interval, "_ordered"), (interval, "_box_parts"), (interval, "_product"), (interval, "_add"),
                        (interval, "_sub"), (Fraction, "__mul__"), (Fraction, "__add__")):
        for warm in (False, True):
            span, calls = _span(chart, (1, 1)), []
            if warm:
                assert span._lift_pair(_engine(), point) and span._lift_memo[0] is not None
            with MonkeyPatch.context() as patch:
                _counting(owner, name, calls, patch)
                assert module._lift_key(span, _engine(), point) is None
                assert _outcome(lambda e: span._lift_pair(e, point), _engine()) == expected
                assert calls, name


def test_a_descriptor_on_lift_pair_is_not_read_to_choose_the_route(monkeypatch):
    chart, native, reads = _chart(), vars(_Span)["_lift_pair"], []

    class Descriptor:
        def __get__(self, instance, owner=None):
            reads.append(instance is None)
            return native.__get__(instance, owner)
    expected = [_asking_the_pair_slot(_oblique(chart), _engine(), t) for t in _heights(3)]
    monkeypatch.setattr(_Span, "_lift_pair", Descriptor())
    span = _oblique(chart)
    assert [span.uv_rho(_engine(), t) for t in _heights(3)] == expected
    assert reads == [False] * 3                                      # one read per lift, none of the class itself
    monkeypatch.undo()
    assert module._native_lift_route()
