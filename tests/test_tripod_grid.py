"""Integer reduction and terminal padding of the production ``Canonical.sincos`` (``exact_predicates``).

The reference is the original statements: a subclass of ``Canonical`` is declined by every gate of the module, so it
runs the ``Fraction`` primitives unchanged.  Each case compares the values (or refusal), ``operations`` and the engine's
``_pi`` of that reference with a native engine on a cold and on a warm cache.  That the integer route is really taken
(and left on a decline or a replaced member) is observed from outside with a profile hook, never by replacing a guarded
name of the production module.  The tests of the last section do replace such a name (a helper the integer route
skips, or a hook run while the argument is converted): there the original statements must call it, so a raising
replacement must surface exactly as it does for the reference ``Original``.
"""
import contextlib
import math
import sys
from collections import Counter
from fractions import Fraction as F

import numpy as np
import pytest

from anygeometry import exact_predicates as ep
from anygeometry.exact_predicates import Box, Canonical


class Original(Canonical):
    """Declined by every gate (``type(engine) is not Canonical``): the original statements run."""


# Class-namespace entries Python adds on demand: ``__slotnames__`` (a pickle or copy) and, on CPython 3.14, the pair
# ``__annotations_cache__`` / ``__annotate_func__`` (a read of ``cls.__annotations__``). Keep cold and metadata-bearing
# cases independent of previous tests. The existing function cache gate decides which entries are legitimate.
INCIDENTAL = ("__slotnames__", "__annotations_cache__", "__annotate_func__")
NATIVE_CLASSES = ((ep.Box, "_NATIVE_BOX_NAMESPACE"), (ep.Fraction, "_NATIVE_FRACTION_NAMESPACE"),
                  (ep.Canonical, "_NATIVE_CANONICAL_NAMESPACE"))


@contextlib.contextmanager
def cold_namespaces():
    """Hide the incidental entries the import-time snapshot of a native class lacks (Python rebuilds them on demand).

    Yields ``[(class, name, value)]`` of the hidden ones; on exit, also after a failure, the very same objects are put
    back.  No production name or snapshot is touched."""
    hidden = []
    try:
        for cls, snapshot in NATIVE_CLASSES:
            native = dict(getattr(ep, snapshot))
            for name in INCIDENTAL:
                if name in vars(cls) and name not in native:
                    value = vars(cls)[name]
                    delattr(cls, name)
                    hidden.append((cls, name, value))
        yield hidden
    finally:
        for cls, name, value in reversed(hidden):
            setattr(cls, name, value)


@pytest.fixture
def cold_namespace():
    with cold_namespaces():
        yield


@pytest.fixture(autouse=True)
def native_state(cold_namespace, monkeypatch):      # ``monkeypatch`` is set up after the namespace, so undone before it
    """Cold namespaces and caches for every test; the genuinely native state is checked, not assumed."""
    monkeypatch.setattr(ep, "_FUNCTION_CACHE", {})
    monkeypatch.setattr(ep, "_PI_CACHE", {})
    assert ep._native_values() and ep._plain_grid(Canonical(0)) and ep._function_key(Canonical(0)) is not None


def outcome(engine, x):
    try:
        value = engine.sincos(x)
    except Exception as error:                      # a refusal: its type and message must agree as well
        value = (type(error).__name__, str(error))
    return value, engine.operations, engine._pi


def agree(level, x, pi=None):
    """The reference, a cold native engine and a warm one (the cache holds the cold call's entry) must agree."""
    results = []
    for kind in (Original, Canonical, Canonical):
        engine = kind(level)
        engine._pi = pi
        results.append(outcome(engine, x))
    assert results[1] == results[0] == results[2]
    return results[0][0]


_CODES = {getattr(Canonical, name).__code__: name for name in ("div", "mul", "add", "square")}
_CODES[ep._sincos_on_grid.__code__] = "fast"
_CODES[ep._sincos_series_on_grid.__code__] = "series"


def profiled(call):
    seen = Counter()

    def profile(frame, event, argument):
        if event == "call" and frame.f_code in _CODES:
            seen[_CODES[frame.f_code]] += 1
    previous = sys.getprofile()                             # whoever profiled before this call gets the hook back
    sys.setprofile(profile)
    try:
        call()
    finally:
        sys.setprofile(previous)
    return seen


LEVELS = range(ep.L_MAX + 1)
# Signs, zero, tiny, quadrant boundaries (the floats nearest pi / 4 + k pi / 2), large, beyond 2**32, huge, non-dyadic.
POINTS = [0, 1, -1, 7, 0.0, 0.5, -0.5, 2.0, -2.0, 3.0, 1e-300, -1e-300, 1e-12, 1000.0, -1000.0, 123456.789, 1e9, -1e9,
          2.0 ** 40, 1e12, 1e300, -1e300, math.pi, -math.pi, math.pi / 2, -math.pi / 2, 2 * math.pi,
          math.pi / 4, -math.pi / 4, 3 * math.pi / 4, 5 * math.pi / 4, F(1, 3), F(-22, 7), F(10 ** 6 + 1, 7),
          np.float64(0.3), np.float64(-4.0)]
BOXES = [Box(F(1, 3), F(1, 3) + F(1, 2 ** 40)), Box(F(-1, 10), F(1, 10)), Box(F(-5, 3), F(-4, 3)), Box(F(22, 7), F(22, 7)),
         Box(F(10 ** 7 + 1, 3), F(10 ** 7 + 2, 3)),
         Box(F(0), F(4)),                                           # wide: the quadrant is not unique
         Box(F(7853981633, 10 ** 10), F(7853981634, 10 ** 10)),     # contains pi / 4
         Box(F(2), F(1))]                                           # reversed: the original statements decide
SUCCESS = [0.7, -0.7, 2.5, -2.5, 0, 1e-300, 1000.0, F(1, 3)]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("x", POINTS + BOXES, ids=repr)
def test_values_operations_and_pi_equal_the_original_route(level, x):
    agree(level, x)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("x", SUCCESS, ids=repr)
def test_ordinary_arguments_are_decided(level, x):
    value = agree(level, x)
    assert type(value) is tuple and all(type(box) is Box for box in value)


@pytest.mark.parametrize("level", LEVELS)
def test_production_route_reduces_and_closes_on_integers(level):
    Canonical(level).pi()                                   # warm pi cache: the Machin series is not the subject
    for call in (lambda e: e.sincos(0.7), lambda e: e.sin(-2.5), lambda e: e._sincos_uncached(1.0)):
        engine = Canonical(level)
        assert dict(profiled(lambda: call(engine))) == {"fast": 1, "series": 1}
    engine = Canonical(level)
    engine._pi = Box(F(3), F(7, 2))                         # a custom grid pi takes the same route
    assert dict(profiled(lambda: engine.sincos(1.0))) == {"fast": 1, "series": 1}


@pytest.mark.parametrize("x", (2.0 ** 40, 1e300, Box(F(0), F(4)), Box(F(2), F(1))), ids=repr)
def test_a_decline_runs_the_original_statements(x):
    Canonical(0).pi()
    seen = profiled(lambda: outcome(Canonical(0), x))
    assert seen["fast"] == 1 and seen["div"] >= 2
    agree(0, x)


PIS = (Box(F(3), F(7, 2)), Box(F(22, 7), F(22, 7)), Box(F(0), F(1)), Box(F(-4), F(-3)), Box(F(2), F(1)))


@pytest.mark.parametrize("level", (0, ep.L_MAX))
@pytest.mark.parametrize("pi", PIS, ids=repr)
@pytest.mark.parametrize("x", (0, 1.0, -1.0, 0.9, 2.5, -2.5, F(1, 3)), ids=repr)
def test_custom_pi_equals_the_original_route(level, pi, x):
    agree(level, x, pi)


@pytest.mark.parametrize("level, x", [(0, 0.7), (0, -2.5), (1, 5.0), (2, F(1, 3))], ids=repr)
def test_budget_runs_out_at_the_same_charge(monkeypatch, level, x):
    limit, total = ep._MAX_OPERATIONS, outcome(Original(level), x)[1]
    probe = Original(level)
    probe.pi()
    budgets = {*range(6), *range(max(probe.operations - 2, 0), probe.operations + 8), total // 2, *range(total - 6, total + 2)}
    for budget in sorted(budgets):
        monkeypatch.setattr(ep, "_MAX_OPERATIONS", budget)
        agree(level, x)
    monkeypatch.setattr(ep, "_MAX_OPERATIONS", limit)
    assert type(agree(level, x)) is tuple


@pytest.mark.parametrize("kind", (Original, Canonical))
def test_every_charge_reaches_an_open_record(kind):
    for _ in range(2):                                      # cold, then a replay from the cache
        engine = kind(1)
        outer = ep._begin_record(engine)
        try:
            engine.sincos(0.7)
        finally:
            ep._end_record(outer)
        assert outer[1] == engine.operations


def test_integer_padding_equals_the_fraction_padding():
    for level in LEVELS:
        g = 1 << ep.grid_bits(level)
        for quadrant in range(-1, 4):
            for rl, rh in ((0, 0), (1, 1), (-1, 0), (-(g // 2), g // 3), (4 * g // 5, 4 * g // 5), (-(4 * g // 5), 7)):
                integer, original = Canonical(level), Canonical(level)
                m = max(abs(rl), abs(rh))
                assert (ep._sincos_series_on_grid(integer, quadrant, None, rl, rh)
                        == ep._sincos_series_on_grid(original, quadrant, F(m, g), rl, rh))
                assert integer.operations == original.operations


def _counting(function, log):
    def wrapper(*args, **kwargs):
        log.append(1)
        return function(*args, **kwargs)
    return wrapper


@pytest.mark.parametrize("hook", ("instance div", "extra attribute", "class _round", "class _remainder_padding",
                                  "module exact"))
def test_a_replaced_member_is_called_and_the_result_is_unchanged(monkeypatch, hook):
    reference, log, engine = outcome(Original(1), 0.7), [], Canonical(1)
    if hook == "instance div":
        engine.div = _counting(engine.div, log)
    elif hook == "extra attribute":
        engine.extra = 1
    elif hook == "module exact":
        monkeypatch.setattr(ep, "exact", _counting(ep.exact, log))
    else:
        name = hook.split()[1]
        monkeypatch.setattr(Canonical, name, _counting(getattr(Canonical, name), log))
    results = []
    seen = profiled(lambda: results.append(outcome(engine, 0.7)))
    assert seen["fast"] == 0 and seen["div"] > 0 and (log or hook == "extra attribute")
    assert results == [reference]


def test_a_subclass_override_is_called():
    log = []

    class Custom(Canonical):
        def div(self, a, b):
            log.append(1)
            return super().div(a, b)

    assert outcome(Custom(1), 0.7) == outcome(Original(1), 0.7) and log


def test_a_hooked_input_runs_its_own_code():
    log = []

    class Hooked(F):
        def __truediv__(self, other):
            log.append(1)
            return F.__truediv__(self, other)

    value = Hooked(1, 3)
    assert outcome(Canonical(0), Box(value, value)) == outcome(Original(0), Box(F(1, 3), F(1, 3))) and log


# ------------------------------------------------------------------------------------------ replaced helpers and hooks


class Boom(Exception):
    """Raised by a replacement: only code that really calls the replaced name can raise it."""


def boom(*args, **kwargs):
    raise Boom


def test_the_profile_helper_restores_the_installed_hook():
    def sentinel(frame, event, argument):
        pass

    outer = sys.getprofile()
    sys.setprofile(sentinel)
    try:
        profiled(lambda: None)
        assert sys.getprofile() is sentinel
    finally:
        sys.setprofile(outer)


def hooked_float(install):
    """0.7 as a float subclass whose ``__float__`` (run by ``Canonical.box``) first calls ``install()``."""
    class Hooked(float):
        def __float__(self):
            install()
            return float.__float__(self)
    return Hooked(0.7)


CONVERSION_HOOKS = {
    "instance div": lambda engine, mp: setattr(engine, "div", boom),
    "instance mul": lambda engine, mp: setattr(engine, "mul", boom),
    "class div": lambda engine, mp: mp.setattr(Canonical, "div", boom),
    "module _div_outward": lambda engine, mp: mp.setattr(ep, "_div_outward", boom),
    "module _sincos_series_on_grid": lambda engine, mp: mp.setattr(ep, "_sincos_series_on_grid", boom),
}


@pytest.mark.parametrize("hook", CONVERSION_HOOKS)
def test_a_hook_run_by_the_conversion_of_the_argument_is_honoured(monkeypatch, hook):
    engine = Canonical(1)                                   # native: only its gate could skip the replacement
    engine.pi()                                             # made, so the call below reaches the gate straight away
    x = hooked_float(lambda: CONVERSION_HOOKS[hook](engine, monkeypatch))
    with pytest.raises(Boom):                               # the gate is decided after the conversion, not before
        engine.sincos(x)


def test_a_float_subclass_without_hooks_keeps_the_integer_route():
    class Quiet(float):
        pass

    Canonical(1).pi()
    assert dict(profiled(lambda: outcome(Canonical(1), Quiet(0.7)))) == {"fast": 1, "series": 1}
    assert outcome(Canonical(1), Quiet(0.7)) == outcome(Original(1), 0.7)


HELPERS = ("math.floor", "_div_outward", "_mul_outward", "_outward", "_plain_grid", "_ordered_parts", "_native_values",
           "_box_parts", "_grid_multiples", "_sincos_series_on_grid")


@pytest.mark.parametrize("helper", HELPERS)
def test_a_replaced_helper_is_called_on_the_cache_miss_of_a_made_pi(monkeypatch, helper):
    engine = Canonical(1)                                   # native (``Original`` never reaches most of these helpers)
    engine.pi()
    assert ep._FUNCTION_CACHE == {}                         # empty cache: the miss of ``_reused`` (not a replay)
    if helper == "math.floor":
        monkeypatch.setattr(math, "floor", boom)
    else:
        monkeypatch.setattr(ep, helper, boom)
    with pytest.raises(Boom):
        engine.sincos(F(1012, 5177))


def test_a_replaced_series_loop_gets_the_original_fraction_magnitude(monkeypatch):
    reference, calls, real = outcome(Original(1), F(1012, 5177)), [], ep._sincos_series_on_grid

    def recording(engine, quadrant, magnitude, *scaled):
        calls.append(type(magnitude))
        return real(engine, quadrant, magnitude, *scaled)

    monkeypatch.setattr(ep, "_sincos_series_on_grid", recording)
    assert outcome(Canonical(1), F(1012, 5177)) == reference    # values, term count (operations) and pi are kept
    assert calls == [F]


def test_a_replaced_native_sincos_is_called_with_two_arguments(monkeypatch):
    calls, real = [], ep._NATIVE_SINCOS

    def replacement(engine, x):                             # no third parameter
        calls.append(1)
        return real(engine, x)

    monkeypatch.setattr(ep, "_NATIVE_SINCOS", replacement)
    assert outcome(Canonical(1), 0.7) == outcome(Original(1), 0.7)
    assert len(calls) == 2


# ------------------------------------------------------------------------ incidental namespace entries: decline, restore


@contextlib.contextmanager
def added(cls, name, value):
    """An extra class-namespace entry for the body only (the cold-namespace fixture has hidden any real one)."""
    assert name not in vars(cls)
    setattr(cls, name, value)
    try:
        yield
    finally:
        delattr(cls, name)


def absent_name(snapshot="_NATIVE_CANONICAL_NAMESPACE"):
    """An incidental entry the import-time snapshot lacks (Python may have cached annotations before the import)."""
    return next(name for name in INCIDENTAL if name not in dict(getattr(ep, snapshot)))


# Only the (class, entry) pairs the import-time snapshot lacks can be added: the others are already part of it.
ABSENT = [(cls, name) for cls, snapshot in NATIVE_CLASSES for name in INCIDENTAL if name not in dict(getattr(ep, snapshot))]


@pytest.mark.parametrize("cls, name", ABSENT, ids=lambda value: getattr(value, "__name__", value))
def test_an_incidental_namespace_entry_declines_the_integer_route(cls, name):
    reference = outcome(Original(0), 0.7)
    Canonical(0).pi()
    results = []
    # An empty annotation cache can be a normal Python value. A foreign entry must always disable the shortcut.
    with added(cls, name, {"unexpected": object()}):
        assert ep._function_key(Canonical(0)) is None
        seen = profiled(lambda: results.append(outcome(Canonical(0), 0.7)))
    assert seen["fast"] == 0 and seen["series"] == 0 and seen["div"] > 0
    assert results == [reference]                           # the original statements, same values, charges and pi
    assert dict(profiled(lambda: Canonical(0).sincos(1.0))) == {"fast": 1, "series": 1}     # entry gone: integer route


@pytest.mark.parametrize("cls", [cls for cls, name in ABSENT if name == "__annotations_cache__"])
def test_empty_annotation_cache_keeps_the_existing_engine_decision(cls):
    reference = outcome(Original(0), 0.7)
    results = []
    with added(cls, "__annotations_cache__", {}):
        # Ask the existing arithmetic gate independently of sincos, then observe the route on a cache miss.
        eligible = ep._function_key(Canonical(0)) is not None
        seen = profiled(lambda: results.append(outcome(Canonical(0), 0.7)))
        assert seen["fast"] == seen["series"] == int(eligible)
        assert results == [reference]
        assert outcome(Canonical(0), 0.7) == reference


def test_cold_namespaces_put_the_same_objects_back_even_after_a_failure():
    name = absent_name()                                    # one known added ``Canonical`` entry, not all combinations
    value = (lambda format: {}) if name == "__annotate_func__" else {"unexpected": object()}
    before = dict(vars(Canonical))
    with added(Canonical, name, value):
        assert ep._function_key(Canonical(0)) is None
        with pytest.raises(Boom), cold_namespaces() as hidden:
            assert len(hidden) == 1 and hidden[0][:2] == (Canonical, name) and hidden[0][2] is value
            assert name not in vars(Canonical)
            assert ep._native_values() and ep._function_key(Canonical(0)) is not None
            raise Boom
        assert vars(Canonical)[name] is value               # the very same object, put back on the exceptional exit
        assert ep._function_key(Canonical(0)) is None
    assert vars(Canonical).keys() == before.keys() and all(vars(Canonical)[key] is old for key, old in before.items())


def test_cold_namespaces_keep_an_entry_of_the_import_time_snapshot(monkeypatch):
    name, marker = absent_name(), []
    monkeypatch.setattr(ep, "_NATIVE_CANONICAL_NAMESPACE", (*ep._NATIVE_CANONICAL_NAMESPACE, (name, marker)))
    with added(Canonical, name, marker), cold_namespaces() as hidden:
        assert hidden == [] and vars(Canonical)[name] is marker
