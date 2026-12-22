"""The near-zero atan shortcut of ``_Span._lifted`` (``r4_angular_loop._lifted_atan2``) against untouched
``Canonical.atan2``: equal returned bits, operation counts, ``pi`` state, exceptions and enclosing function records.

A tiny terminal is integer arithmetic with its 11 charges replayed through ``engine._charge``; a terminal that is not tiny
(inside [0, 1]) is ``_atan_terminal_on_grid(finish=True)``, whose closing add and mul are two real ``engine._charge()``
calls on exact integers (the stop test fixes the padding); everything else runs the original ``atan``. The shortcut stores
nothing in ``exact_predicates._FUNCTION_CACHE``, so no test asserts what that cache holds after a shortcut case (only that
results, counts and refusals agree whether it is cold or warm); the cases that must keep the original route assert that
the original ran (it fills the cache) and that no shortcut helper was reached."""
import math
import sys
from contextlib import contextmanager
from fractions import Fraction
from math import tau
from types import SimpleNamespace

import pytest

from anygeometry import exact_predicates as ep
from anygeometry import r4_angular_loop as loop
from anygeometry.exact_predicates import L_MAX, Box, Canonical, _BudgetExhausted, _NotEvaluable
from anygeometry.r4_default_ordering import StoredChart
from anygeometry.surfaces import Cylinder

ONE = Box(Fraction(1), Fraction(1))
ZERO = Box(Fraction(0), Fraction(0))
SEAM = ((ONE, ZERO), ZERO)


def bits(box):
    return (type(box), type(box.lo), box.lo.numerator, box.lo.denominator,
            type(box.hi), box.hi.numerator, box.hi.denominator)


def state(engine):
    pi = engine._pi
    return engine.operations, None if pi is None else bits(pi)


# ``_BudgetExhausted`` is not asserted to be an ``Exception``: it is caught by name next to ``Exception`` (as the module
# does), and the exact type, not only the base, is compared, so a subclass (``_NotEvaluable``) is told apart.
CAUGHT = (Exception, _BudgetExhausted)


def attempt(call):
    try:
        found = call()
    except CAUGHT as exc:
        return "raised", type(exc)
    return "value", bits(found)


def scaled(engine, lo, hi):
    g = engine.grid
    return Box(Fraction(lo, g), Fraction(hi, g))


@pytest.fixture
def fresh_cache(monkeypatch):
    cache = {}
    monkeypatch.setattr(ep, "_FUNCTION_CACHE", cache)
    return cache


@pytest.fixture
def engine():
    found = Canonical(1)
    assert found.bits >= 102 and found.grid == 1 << found.bits       # the supported level-1 grid, no skip
    return found


def spy_on(monkeypatch, name):
    """Replace the module-level ``loop.<name>`` by a recorder that delegates; the list of its results."""
    native, seen = getattr(loop, name), []

    def recorder(*args):
        found = native(*args)
        seen.append(found)
        return found

    monkeypatch.setattr(loop, name, recorder)
    return seen


def tiny_cases(g):
    s, cap = g >> 60, g >> 38
    return [(s, s), (s, 3 * s), (0, 0), (0, s), (-s, 0), (-s, s), (-3 * s, -s), (-s, -s), (3, 5), (-5, 3),
            (cap - 1, cap - 1), (cap, cap), (-cap, cap), (-cap, -cap), (-cap, -(cap - 1)), (-(cap - 1), 0)]


def non_tiny_cases(g):
    """(lo, hi, terminals the original ``_atan_terminal_on_grid`` runs for): inside [0, 1], not tiny."""
    s, cap = g >> 60, g >> 38
    return [(cap + 1, cap + 1, 1), (-cap - 1, -cap - 1, 1), (s, cap + 1, 1), (g >> 2, g >> 2, 1), (g, g, 1),
            (0, g, 1), (g >> 10, g >> 3, 1), (-s, cap + 1, 1), (-cap - 1, s, 1), (-(g >> 2), 0, 1),
            (-(g >> 1), g >> 1, 2), (-(g >> 3), g >> 20, 2), (-g, g, 2), (-(g >> 5), -(g >> 7), 1)]


def original_route_cases(g):
    """(lo, hi, halves taken by the shortcut): an argument above 1 stays on the original ``atan``."""
    s = g >> 60
    return [(g + 1, g + 2, 0), (-g - 5, -g - 1, 0), (0, g + 1, 0), (-g - 1, g + 1, 0), (-g - 1, s, 1), (-s, g + 1, 1)]


@pytest.mark.parametrize("index", range(16))
def test_tiny_cases_equal_original(engine, fresh_cache, index):
    lo, hi = tiny_cases(engine.grid)[index]
    across, twin = scaled(engine, lo, hi), Canonical(1)
    want = attempt(lambda: Canonical.atan2(twin, across, ONE))
    assert want[0] == "value"
    got = attempt(lambda: loop._lifted_atan2(engine, across, ONE))
    assert got == want and state(engine) == state(twin) and engine.operations in (12, 23)


@pytest.mark.parametrize("index", range(14))
def test_non_tiny_and_mixed_cases_run_the_original_terminal(engine, fresh_cache, monkeypatch, index):
    lo, hi, terminals = non_tiny_cases(engine.grid)[index]
    across, twin = scaled(engine, lo, hi), Canonical(1)
    want = attempt(lambda: Canonical.atan2(twin, across, ONE))
    assert want[0] == "value"
    units = spy_on(monkeypatch, "_atan_unit")
    got = attempt(lambda: loop._lifted_atan2(engine, across, ONE))
    assert got == want and state(engine) == state(twin)
    assert sum(found is None for found in units) == terminals          # the dispatch: these ran ``_atan_terminal_on_grid``


@pytest.mark.parametrize("index", range(6))
def test_inputs_above_one_keep_the_original_route(engine, fresh_cache, monkeypatch, index):
    lo, hi, halves = original_route_cases(engine.grid)[index]
    across, twin = scaled(engine, lo, hi), Canonical(1)
    want = attempt(lambda: Canonical.atan2(twin, across, ONE))
    fresh_cache.clear()
    units = spy_on(monkeypatch, "_atan_unit")
    got = attempt(lambda: loop._lifted_atan2(engine, across, ONE))
    assert got == want and state(engine) == state(twin)
    assert len(units) == halves                                       # nothing else was taken by the shortcut
    assert fresh_cache                                                # the original (or half of it) ran


@pytest.mark.parametrize("lo, hi", [(5, 5), (-5, 5), (-(1 << 30), 1 << 30), (0, 0)])
def test_cache_state_changes_no_result(engine, fresh_cache, lo, hi):
    """Cold or warm cache, and before or after the original ran: the same bits, counts and ``pi``."""
    g = engine.grid
    for lo, hi in ((lo, hi), (g >> 2, g >> 2), (-(g >> 1), g >> 1)):
        across, cold = scaled(engine, lo, hi), Canonical(1)
        fresh_cache.clear()
        first = attempt(lambda: loop._lifted_atan2(cold, across, ONE))
        warm, twin = Canonical(1), Canonical(1)
        again = attempt(lambda: Canonical.atan2(warm, across, ONE))        # fills the cache after the shortcut
        reused = attempt(lambda: loop._lifted_atan2(twin, across, ONE))    # hits what the original stored
        assert first == again == reused and state(cold) == state(warm) == state(twin)


def test_unit_matches_the_terminal_branch_and_its_charges(engine):
    g, width = engine.grid, engine.bits
    for lo, hi in ((0, 0), (0, 7), (5, 5), (g >> 60, 3 * (g >> 60)), (g >> 38, g >> 38), (g >> 39, g >> 38)):
        twin = Canonical(1)
        want = ep._atan_terminal_on_grid(twin, lo, hi)
        unit = loop._atan_unit(g, width, lo, hi)
        assert unit == (want.lo * g, want.hi * g) and twin.operations == 11 and twin._pi is None
    assert loop._atan_unit(g, width, 0, (g >> 38) + 1) is None
    assert loop._atan_unit(g, width, g >> 2, g >> 2) is None


def test_non_unit_along_and_positive_box(engine, fresh_cache):
    g = engine.grid
    across, along = scaled(engine, -(g >> 62), g >> 61), Box(Fraction(3, 2), Fraction(7, 4))
    twin = Canonical(1)
    want = attempt(lambda: Canonical.atan2(twin, across, along))
    assert attempt(lambda: loop._lifted_atan2(engine, across, along)) == want
    assert state(engine) == state(twin)


@pytest.mark.parametrize("across, along", [
    (Box(Fraction(1, 4), Fraction(1, 2)), Box(Fraction(-1), Fraction(-1, 2))),        # y > 0: pi
    (Box(Fraction(-1, 2), Fraction(-1, 4)), Box(Fraction(-1), Fraction(-1, 2))),      # y < 0: pi
    (Box(Fraction(1, 4), Fraction(1, 2)), Box(Fraction(0), Fraction(1, 2))),          # along.lo == 0
    (Box(Fraction(-1, 8), Fraction(1, 8)), Box(Fraction(-1), Fraction(-1, 2))),       # the branch cut
    (Box(Fraction(0), Fraction(1, 8)), Box(Fraction(-1), Fraction(-1, 2))),           # the cut, closed upper side
    (Box(Fraction(-1, 8), Fraction(1, 8)), Box(Fraction(-1, 4), Fraction(1, 4))),      # the origin
    (Box(Fraction(-1, 8), Fraction(1, 8)), Box(Fraction(0), Fraction(1, 4)))])
def test_nonpositive_along_is_the_original(engine, across, along):
    twin = Canonical(1)
    want = attempt(lambda: Canonical.atan2(twin, across, along))
    assert attempt(lambda: loop._lifted_atan2(engine, across, along)) == want and state(engine) == state(twin)


BUDGET_CASES = {
    "tiny": lambda g: (5, 5), "tiny_split": lambda g: (-5, 5), "tiny_negative": lambda g: (-5, -3),
    "zero": lambda g: (0, 0), "mid": lambda g: (g >> 2, g >> 2), "mid_split": lambda g: (-(g >> 1), g >> 1),
    "mid_negative": lambda g: (-(g >> 3), -(g >> 4)), "one": lambda g: (g, g), "mixed": lambda g: (-5, g >> 2),
    "mixed_other": lambda g: (-(g >> 2), 5), "above_one": lambda g: (-5, g + 1)}


@pytest.mark.parametrize("room", [400, 100, 60, 40, 30, 23, 22, 21, 20, 13, 12, 11, 10, 6, 2, 1])
@pytest.mark.parametrize("name", sorted(BUDGET_CASES))
def test_budget_edges(engine, monkeypatch, room, name):
    """A budget that runs out falls at the original's operation, with the original's exception and state."""
    monkeypatch.setattr(ep, "_MAX_OPERATIONS", 1000)
    twin = Canonical(1)
    engine.operations = twin.operations = 1000 - room
    lo, hi = BUDGET_CASES[name](engine.grid)
    across = scaled(engine, lo, hi)
    want = attempt(lambda: Canonical.atan2(twin, across, ONE))
    got = attempt(lambda: loop._lifted_atan2(engine, across, ONE))
    assert got == want and state(engine) == state(twin)
    if got[0] == "raised":
        assert issubclass(got[1], _BudgetExhausted)


@pytest.mark.parametrize("lo, hi", [(-1, 1), (3, 5), (None, None)])
def test_open_function_record_counts_every_charge(engine, fresh_cache, lo, hi):
    g = engine.grid
    lo, hi = (-(g >> 61), g >> 61) if lo == -1 else (g >> 2, g >> 2) if lo is None else (lo, hi)
    across, twin = scaled(engine, lo, hi), Canonical(1)
    counts = []
    for subject, call in ((twin, Canonical.atan2), (engine, loop._lifted_atan2)):
        record = ep._begin_record(subject)
        try:
            call(subject, across, ONE)
        finally:
            ep._end_record(record)
        counts.append(record[1])
    assert counts[0] == counts[1] == engine.operations and state(engine) == state(twin)


def shape(value):
    return bits(value) if type(value) is Box else (type(value), value)


def hook_div(engine, trace):
    """Install an instance ``div`` that records ``(first, second, result)`` of every call and delegates."""
    held = engine.div

    def traced(a, b):
        found = held(a, b)
        trace.append((shape(a), shape(b), bits(found)))
        return found

    engine.div = traced


def test_engine_hooks_keep_the_original_route(engine):
    g = engine.grid
    across = scaled(engine, -(g >> 61), g >> 61)
    calls = []

    class Hooked(Canonical):
        def atan2(self, y, x):
            calls.append("atan2")
            return Canonical.atan2(self, y, x)

    hooked = Hooked(1)
    assert bits(loop._lifted_atan2(hooked, across, ONE)) == bits(Canonical.atan2(Canonical(1), across, ONE))
    assert calls == ["atan2"]

    # An instance ``div`` hook: the untouched original runs its slower arithmetic, which calls ``div`` several times
    # (not once). The exact trace (arguments and result of every call), their count and the result are those of a twin
    # hooked in the same way whose unmodified ``Canonical.atan2`` runs.
    instance, trace = Canonical(1), []
    hook_div(instance, trace)
    twin, twin_trace = Canonical(1), []
    hook_div(twin, twin_trace)
    want = bits(Canonical.atan2(twin, across, ONE))
    assert bits(loop._lifted_atan2(instance, across, ONE)) == want == bits(Canonical.atan2(Canonical(1), across, ONE))
    assert trace == twin_trace and len(trace) == len(twin_trace) == 5 and state(instance) == state(twin)
    assert calls == ["atan2"]

    for name in ("atan", "atan2"):
        patched = Canonical(1)
        setattr(patched, name, lambda *a, _n=name: calls.append(_n) or getattr(Canonical, _n)(patched, *a))
        loop._lifted_atan2(patched, across, ONE)
        assert calls[-1] == name

    charged, counted = Canonical(1), []
    held = charged._charge
    charged._charge = lambda: (counted.append(1), held())[1]
    twin = Canonical(1)
    assert bits(loop._lifted_atan2(charged, across, ONE)) == bits(Canonical.atan2(twin, across, ONE))
    assert counted and charged.operations == twin.operations


def test_box_subclass_and_non_boxes_keep_the_original_route(engine, fresh_cache):
    g = engine.grid

    class Wide(Box):
        pass

    lo, hi = Fraction(-1, g >> 60), Fraction(1, g >> 60)
    for across in (Wide(lo, hi), Box(lo, hi)):
        twin = Canonical(1)
        want = attempt(lambda: Canonical.atan2(twin, across, ONE))
        fresh_cache.clear()
        other = Canonical(1)
        assert attempt(lambda: loop._lifted_atan2(other, across, ONE)) == want and state(other) == state(twin)
    off_grid = Box(Fraction(-1, 3 * 10 ** 30), Fraction(1, 3 * 10 ** 30))
    twin, other = Canonical(1), Canonical(1)
    assert (attempt(lambda: loop._lifted_atan2(other, off_grid, ONE))
            == attempt(lambda: Canonical.atan2(twin, off_grid, ONE)))
    assert state(other) == state(twin)


@pytest.mark.parametrize("name", ["_atan_terminal_on_grid", "_atan_series_on_grid", "_grid_multiples", "_grid_mul",
                                  "_reused", "_function_key", "_box_parts"])
@pytest.mark.parametrize("split", [(-1, 1), (3, 3)])
def test_replaced_helpers_are_not_skipped(engine, fresh_cache, monkeypatch, name, split):
    g = engine.grid
    lo, hi = (-(g >> 61), g >> 61) if split[0] == -1 else (g >> 2, g >> 2)
    across, twin = scaled(engine, lo, hi), Canonical(1)
    want = attempt(lambda: Canonical.atan2(twin, across, ONE))
    fresh_cache.clear()                                       # a series hit would not call the helpers
    native, seen = getattr(ep, name), []

    def spy(*args, **kwargs):
        seen.append(name)
        return native(*args, **kwargs)

    monkeypatch.setattr(ep, name, spy)
    assert attempt(lambda: loop._lifted_atan2(engine, across, ONE)) == want and state(engine) == state(twin)
    assert seen                                               # the original chain ran through the replacement


def test_replaced_isqrt_charge_replay_and_terminal_keep_the_original_route(engine, fresh_cache, monkeypatch):
    g = engine.grid
    across, twin = scaled(engine, -(g >> 3), g >> 3), Canonical(1)
    want = attempt(lambda: Canonical.atan2(twin, across, ONE))
    fresh_cache.clear()                                       # a cache hit would not reach ``math.isqrt``
    seen = []
    native = math.isqrt

    def counting(value):
        seen.append(value)
        return native(value)

    with monkeypatch.context() as patch:
        patch.setattr(math, "isqrt", counting)
        assert attempt(lambda: loop._lifted_atan2(engine, across, ONE)) == want
    assert seen and state(engine) == state(twin)

    for name in ("_replay_charges", "_TERMINAL_ON_GRID"):
        other, calls, held = Canonical(1), [], getattr(loop, name)
        monkeypatch.setattr(loop, name, lambda *args, _held=held: calls.append(args) or _held(*args))
        assert attempt(lambda: loop._lifted_atan2(other, across, ONE)) == want and state(other) == state(twin)
        assert not calls                                      # a replaced helper is neither called nor skipped
        monkeypatch.setattr(loop, name, held)


def test_replaced_stores_and_hooks_on_the_cache(engine, monkeypatch):
    g = engine.grid
    across, twin = scaled(engine, -(g >> 61), g >> 61), Canonical(1)
    want = attempt(lambda: Canonical.atan2(twin, across, ONE))

    class Spy(dict):
        reads = 0

        def get(self, *args):
            Spy.reads += 1
            return super().get(*args)

    monkeypatch.setattr(ep, "_FUNCTION_CACHE", Spy())
    assert attempt(lambda: loop._lifted_atan2(engine, across, ONE)) == want
    assert Spy.reads > 0


@contextmanager
def charges_seen(into):
    """Append ``(code of the caller, engine)`` of every ``Canonical._charge`` call made inside the block, observed by
    ``sys.setprofile`` (the profile hook of the interpreter, not the source text)."""
    target = Canonical._charge.__code__
    previous = sys.getprofile()

    def profile(frame, event, arg):
        if event == "call" and frame.f_code is target:
            into.append((frame.f_back.f_code, frame.f_locals["self"]))

    sys.setprofile(profile)
    try:
        yield
    finally:
        sys.setprofile(previous)


@contextmanager
def entered(into):
    """Append the code object of every Python function called inside the block, observed by ``sys.setprofile`` (a hook
    already installed keeps being called, and is restored afterwards). Nothing of the production module is replaced, so
    the code under observation takes exactly the routes it takes unobserved."""
    previous = sys.getprofile()

    def profile(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        if event == "call":
            into.append(frame.f_code)

    sys.setprofile(profile)
    try:
        yield
    finally:
        sys.setprofile(previous)


@pytest.mark.parametrize("lo, hi, terminals", [(5, 5, 1), (0, 0, 1), (-5, -3, 1), (-5, 5, 2)])
def test_every_charge_is_observed_on_the_engine_and_no_second_charger_remains(engine, fresh_cache, monkeypatch,
                                                                             lo, hi, terminals):
    """Native plain engines: each of the shortcut's operations is one observed ``Canonical._charge`` call on the
    engine itself (the 11 of a tiny terminal from ``_replay_charges``, the quotient's from ``Canonical.div``), so
    nothing writes the counter another way; the dispatch reached ``_atan_unit`` once per terminal; and after the
    original has filled the cache a warm repeat still runs the shortcut's assembly (it does not read the cache)."""
    across = scaled(engine, lo, hi)
    replay, div = loop._replay_charges.__code__, Canonical.div.__code__
    units = spy_on(monkeypatch, "_atan_unit")

    def observed(subject, call):
        seen = []
        with charges_seen(seen):
            found = attempt(lambda: call(subject, across, ONE))
        assert all(owner is subject for _, owner in seen)
        return found, seen

    got, seen = observed(engine, loop._lifted_atan2)                  # cold: the shortcut
    assert got[0] == "value" and engine.operations == 1 + 11 * terminals
    assert len(seen) == engine.operations                             # no operation was counted without ``_charge``
    codes = [code for code, _ in seen]
    assert codes.count(div) == 1 and codes.count(replay) == 11 * terminals
    assert len(units) == terminals and all(unit is not None for unit in units)      # the dispatch

    twin = Canonical(1)
    want, original = observed(twin, Canonical.atan2)                  # the original: no replay, the same count
    assert got == want and state(engine) == state(twin) and len(original) == twin.operations
    assert not any(code is replay for code, _ in original)
    assert fresh_cache                                                # warm now: the original stored its result

    warm = Canonical(1)
    again, repeat = observed(warm, loop._lifted_atan2)
    assert again == want and state(warm) == state(twin)
    assert [code for code, _ in repeat] == codes                      # the same charges, again through the replay
    assert len(units) == 2 * terminals                                # not bypassed by the warm cache


class Refusal(Exception):
    """An exception of no module's: an exact type that a replaced helper may raise."""


@pytest.mark.parametrize("refusal", [None, _NotEvaluable, _BudgetExhausted, Refusal])
@pytest.mark.parametrize("lo, hi, products", [(5, 5, 1), (0, 0, 1), (-5, 5, 1), (-5, 6, 2)])
def test_replaced_mul_outward_is_called_by_the_original_and_observed(engine, fresh_cache, monkeypatch, refusal, lo, hi,
                                                                     products):
    """``Canonical.mul`` of the terminal's last step calls ``exact_predicates._mul_outward``; a tiny terminal that the
    shortcut computed on integers would skip that call, so a replacement (observing or refusing) must send the lift
    to the original: same calls, same refusal type, same operations and ``pi`` as the twin under the same replacement."""
    across = scaled(engine, lo, hi)
    native = ep._mul_outward
    units = spy_on(monkeypatch, "_atan_unit")

    def replace_with(seen):
        def replacement(*args, **kwargs):
            seen.append(args)
            if refusal is not None:
                raise refusal()
            return native(*args, **kwargs)

        monkeypatch.setattr(ep, "_mul_outward", replacement)

    twin, twin_seen, seen = Canonical(1), [], []
    replace_with(twin_seen)
    want = attempt(lambda: Canonical.atan2(twin, across, ONE))
    fresh_cache.clear()                                       # a hit would not call the replacement
    replace_with(seen)
    got = attempt(lambda: loop._lifted_atan2(engine, across, ONE))
    assert got == want and state(engine) == state(twin)
    assert seen and seen == twin_seen                         # the replacement ran, with the original's arguments
    assert not units                                          # and the integer shortcut was not taken
    if refusal is None:
        # atan(-a) already populated the positive terminal for atan(a). An asymmetric split needs two products.
        assert got[0] == "value" and len(seen) == products
        assert engine.operations == 1 + 11 * (2 if lo < 0 <= hi else 1)
    else:
        assert got == ("raised", refusal) and len(seen) == 1
        assert engine.operations == 12                        # the quotient, then 10 charges and the refused mul


HELPERS = ["_count_charge", "_pi_cache_key", "_memo_engine", "_NATIVE_ATAN", "_mul_outward", "_outward",
           "_div_outward", "_square_outward", "_plain_int", "_plain_fraction", "_plain_argument", "_int_parts",
           "_frozen", "_thawed", "_pi_marks", "_copied"]
REACHED_COLD = {"_count_charge", "_pi_cache_key", "_memo_engine", "_NATIVE_ATAN", "_mul_outward", "_div_outward",
                "_plain_int", "_plain_fraction", "_plain_argument", "_int_parts", "_frozen"}


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("lo, hi", [(5, 5), (-5, 5)])
@pytest.mark.parametrize("name", HELPERS)
def test_replaced_helpers_of_the_chain_are_neither_probed_nor_skipped(engine, fresh_cache, monkeypatch, name, lo, hi,
                                                                      warm):
    """Every ``exact_predicates`` helper the original chain calls: under an observing replacement the lift runs the
    original, so the replacement is called exactly as often as for the untouched ``Canonical.atan2`` of a twin (the
    gate reads the helper identities before it calls any of them, so it adds no call of its own)."""
    across = scaled(engine, lo, hi)
    if warm:
        Canonical.atan2(Canonical(1), across, ONE)            # the original fills the cache before the replacement
    native = getattr(ep, name)

    def counted():
        seen = []

        def observer(*args, **kwargs):
            seen.append(name)
            return native(*args, **kwargs)

        monkeypatch.setattr(ep, name, observer)
        return seen

    twin, twin_seen = Canonical(1), counted()
    want = attempt(lambda: Canonical.atan2(twin, across, ONE))
    if not warm:
        fresh_cache.clear()
    seen = counted()
    got = attempt(lambda: loop._lifted_atan2(engine, across, ONE))
    assert got == want and state(engine) == state(twin)
    assert len(seen) == len(twin_seen)
    if warm and name == "_thawed":
        assert seen                                           # a hit thaws the stored result: the original ran
    elif not warm and name in REACHED_COLD:
        assert seen


def reference_lifted(self, engine, point):
    """The statements of ``_Span._lifted`` before the shortcut, on the engine's own ``atan2``."""
    interval = loop.interval
    x, y, z = point
    (mx, my), phase = self.reference
    along = interval._add(interval._product(x, mx), interval._product(y, my))
    across = interval._sub(interval._product(mx, y), interval._product(my, x))
    if along.lo <= 0 and across.lo <= 0 <= across.hi:
        raise _BudgetExhausted()
    phase = interval._add(phase, Canonical.atan2(engine, across, along))
    chart = self.chart
    return (interval._add(engine.box(Fraction(1, 2)), interval._scale(phase, 1 / chart.sweep)),
            interval._scale(z, 1 / chart.height))


def produced(call):
    try:
        return "value", tuple(bits(box) for box in call())
    except CAUGHT as exc:
        return "raised", type(exc)


@pytest.mark.parametrize("ray, point", [
    # a lift on the reference ray itself: across is a box straddling zero around 2**-70 of along
    ((Fraction(1), Fraction(0)), (Box(Fraction(3, 2), Fraction(3, 2)), Box(-Fraction(1, 2 ** 70), Fraction(1, 2 ** 70)),
                                  Box(Fraction(1, 3), Fraction(1, 2)))),
    ((Fraction(0), Fraction(1)), (Box(-Fraction(1, 2 ** 71), Fraction(1, 2 ** 80)), Box(Fraction(2), Fraction(5, 2)),
                                  Box(Fraction(0), Fraction(1, 4)))),
    ((Fraction(3, 5), Fraction(4, 5)), (Box(Fraction(3, 5), Fraction(3, 5)), Box(Fraction(4, 5), Fraction(4, 5)),
                                        Box(Fraction(1, 5), Fraction(1, 5)))),
    ((Fraction(1), Fraction(0)), (Box(Fraction(3, 2), Fraction(3, 2)), Box(-Fraction(1, 16), Fraction(1, 8)),
                                  Box(Fraction(0), Fraction(1, 4)))),          # a non-tiny split across zero
    ((Fraction(1), Fraction(0)), (Box(Fraction(-2), Fraction(-3, 2)), Box(Fraction(1, 8), Fraction(1, 4)),
                                  Box(Fraction(0), Fraction(1, 4)))),          # along < 0, y > 0: pi
    ((Fraction(1), Fraction(0)), (Box(Fraction(-2), Fraction(-3, 2)), Box(-Fraction(1, 8), Fraction(1, 4)),
                                  Box(Fraction(0), Fraction(1, 4)))),          # the cut: refused
    ((Fraction(1), Fraction(0)), (Box(Fraction(0), Fraction(1, 2)), Box(-Fraction(1, 8), Fraction(1, 4)),
                                  Box(Fraction(0), Fraction(1, 4))))])         # along.lo == 0 and across straddles
def test_production_lifted_equals_the_statements_it_replaced(fresh_cache, ray, point):
    lifted = vars(loop._Span)["_lifted"]
    assert lifted is loop._NATIVE_SPAN_LIFTED
    mx, my = (Box(value, value) for value in ray)
    span = SimpleNamespace(reference=((mx, my), Box(Fraction(1, 7), Fraction(1, 6))),
                           chart=SimpleNamespace(sweep=Fraction(7, 2), height=Fraction(3)))
    twin, engine = Canonical(1), Canonical(1)
    want = produced(lambda: reference_lifted(span, twin, point))
    got = produced(lambda: lifted(span, engine, point))
    assert got == want and state(engine) == state(twin)
    if point[1].lo == -Fraction(1, 2 ** 70) or point[0].lo == -Fraction(1, 2 ** 71):
        assert got[0] == "value" and engine.operations > 0                           # the shortcut ran


def test_production_lifted_without_reference_is_untouched(engine, monkeypatch):
    called = []
    span = SimpleNamespace(reference=None, chart=object())
    monkeypatch.setattr(loop, "_lift", lambda *args: called.append(args) or "lifted")
    assert vars(loop._Span)["_lifted"](span, engine, (1, 2, 3)) == "lifted"
    assert len(called) == 1 and engine.operations == 0


def real_chart():
    """A genuine ``StoredChart`` of a native full-turn ``Cylinder`` (the class's own constructor and properties)."""
    frame = tuple(tuple(Fraction(int(i == j)) for j in range(3)) for i in range(3))
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 2.0, 0.0, tau)
    return StoredChart(1, support, (Fraction(0),) * 3, frame)


def real_span(chart):
    """A polynomial ``_Span`` along the reference ray (1, 0) at heights 0 to 1, with the seam reference."""
    first, last = (Fraction(1), Fraction(0), Fraction(0)), (Fraction(1), Fraction(0), Fraction(1))
    return loop._Span(chart, (first, last), "polynomial", reference=SEAM)


def pi_engine():
    found = Canonical(1)
    found.pi()
    return found


def after(span, engine, point):
    """``span._lift_pair`` and the engine's ``(operations, pi bits)`` right after it."""
    return produced(lambda: span._lift_pair(engine, point)), state(engine)


@pytest.mark.parametrize("y", [
    (-Fraction(1, 2 ** 70), Fraction(1, 2 ** 70)),             # tiny, both ends below 2**-39: the integer arithmetic
    (Fraction(1, 2 ** 71), Fraction(1, 2 ** 65)),              # tiny, one sign
    (-Fraction(1, 2 ** 60), -Fraction(1, 2 ** 62)),            # tiny, negative
    (-Fraction(1, 16), Fraction(1, 8)),                        # not tiny, split across zero: two original terminals
    (Fraction(1, 16), Fraction(1, 8)),                         # not tiny, one sign
    (-Fraction(1, 8), -Fraction(1, 16)),                       # not tiny, negative
    (-Fraction(1, 2 ** 20), Fraction(1, 2 ** 50))])            # mixed: a not tiny and a tiny half
def test_real_span_lift_pair_dispatches_and_state_equals_the_original(monkeypatch, fresh_cache, y):
    """A genuine ``_Span`` of a genuine ``StoredChart`` through ``_Span._lift_pair``: the first lift reaches
    ``_lifted_atan2`` and ``_near_zero_atan`` exactly once, the repeat is replayed (nothing reaches them again), and every
    returned box, operation count and ``pi`` is that of the same span with the engine's own ``Canonical.atan2``.

    The dispatch is observed from outside (a restored profile hook): replacing a helper would itself send the repeat to
    the original statements (``_lift_chain_native``), so no helper is replaced on the span that is measured."""
    point = (Box(Fraction(3, 2), Fraction(3, 2)), Box(*y), Box(Fraction(1, 4), Fraction(1, 2)))
    chart = real_chart()
    twin_engine = pi_engine()
    warmed = twin_engine.operations                       # the charges of the pi warm-up, before any lift
    with monkeypatch.context() as patch:
        patch.setattr(loop, "_lifted_atan2", lambda e, across, along: Canonical.atan2(e, across, along))
        twin_span = real_span(chart)
        want = [after(twin_span, twin_engine, point) for _ in range(2)]
    # The original lift, twice: each adds the same charges on top of what the engine held before it.
    lift = want[0][1][0] - warmed
    assert want[0][0][0] == "value" and lift > 0 and want[1][1][0] - want[0][1][0] == lift
    assert twin_span._lift_memo[0] is None                # a replaced ``_lifted_atan2`` keeps no lift
    fresh_cache.clear()
    atan2, near, unit = (getattr(loop, name).__code__ for name in ("_lifted_atan2", "_near_zero_atan", "_atan_unit"))
    engine, span = pi_engine(), real_span(chart)
    assert engine.operations == warmed
    seen = []
    with entered(seen):
        first = after(span, engine, point)
    assert seen.count(atan2) == 1 and seen.count(near) == 1 and unit in seen      # dispatched through the shortcut
    assert first == want[0] and span._lift_memo[0] is not None
    seen.clear()
    with entered(seen):
        second = after(span, engine, point)
    assert not {atan2, near, unit} & set(seen)                                    # the repeat is the replay
    assert second == want[1] and state(engine) == state(twin_engine)


LIFT_POINT = (Box(Fraction(3, 2), Fraction(3, 2)), Box(-Fraction(1, 2 ** 70), Fraction(1, 2 ** 70)),
              Box(Fraction(1, 4), Fraction(1, 2)))


def lift_twice(span, engine):
    return [after(span, engine, LIFT_POINT) for _ in range(2)]


@pytest.mark.parametrize("name", ["_lifted_atan2", "_near_zero_atan", "_terminal_atan", "_atan_unit",
                                  "_native_atan_chain"])
def test_a_replaced_lift_helper_is_called_by_a_cold_and_by_a_warm_lift(monkeypatch, fresh_cache, name):
    """A lift kept by the native chain is not used while one of the helpers it skips is replaced: cold (nothing kept,
    the replacement before the first lift) and warm (a lift kept natively, the replacement after it) the original
    statements run and call the replacement as often as they do for one lift, with the answer, operations and ``pi`` of
    the native pair."""
    chart, native, seen = real_chart(), getattr(loop, name), []

    def observer(*args):
        seen.append(name)
        return native(*args)

    reference = lift_twice(real_span(chart), pi_engine())
    assert reference[0][0][0] == "value"
    monkeypatch.setattr(loop, name, observer)
    cold_span = real_span(chart)
    assert lift_twice(cold_span, pi_engine()) == reference and cold_span._lift_memo[0] is None
    per_lift = len(seen) // 2
    assert per_lift > 0 and len(seen) == 2 * per_lift                       # both lifts called it, the same times
    monkeypatch.setattr(loop, name, native)
    warm_engine, warm_span = pi_engine(), real_span(chart)
    first = after(warm_span, warm_engine, LIFT_POINT)
    kept = warm_span._lift_memo[0]
    assert kept is not None and first == reference[0]
    seen.clear()
    monkeypatch.setattr(loop, name, observer)
    second = after(warm_span, warm_engine, LIFT_POINT)
    assert len(seen) == per_lift and second == reference[1]                 # not replayed: the helper was reached
    assert warm_span._lift_memo[0] is kept                                  # and the kept lift is as it was


@pytest.mark.parametrize("refusal", [_BudgetExhausted, Refusal])
@pytest.mark.parametrize("name", ["_mul_outward", "_div_outward"])
def test_a_refusing_chain_helper_is_not_hidden_by_a_kept_lift(monkeypatch, fresh_cache, name, refusal):
    chart = real_chart()
    kept_span, kept_engine = real_span(chart), pi_engine()
    first = after(kept_span, kept_engine, LIFT_POINT)
    kept = kept_span._lift_memo[0]
    assert first[0][0] == "value" and kept is not None
    warmed = pi_engine().operations

    def refuse(*args, **kwargs):
        raise refusal()

    monkeypatch.setattr(ep, name, refuse)
    fresh_cache.clear()
    cold_span, cold_engine = real_span(chart), pi_engine()
    cold = after(cold_span, cold_engine, LIFT_POINT)
    fresh_cache.clear()
    warm = after(kept_span, kept_engine, LIFT_POINT)
    assert cold[0] == ("raised", refusal) and warm[0] == cold[0]
    assert cold[1][1] == warm[1][1] and warm[1][0] - first[1][0] == cold[1][0] - warmed   # the same charges, then it
    assert cold_span._lift_memo[0] is None and kept_span._lift_memo[0] is kept           # refused: nothing stored


def test_a_replaced_charge_replay_or_box_parts_is_not_skipped_by_a_kept_lift(monkeypatch, fresh_cache):
    chart = real_chart()
    reference = lift_twice(real_span(chart), pi_engine())
    for name in ("_replay_charges", "_NATIVE_BOX_PARTS"):
        native, calls = getattr(loop, name), []
        span, engine = real_span(chart), pi_engine()
        assert after(span, engine, LIFT_POINT) == reference[0] and span._lift_memo[0] is not None
        monkeypatch.setattr(loop, name, lambda *args, _native=native, _calls=calls: _calls.append(args) or _native(*args))
        seen = []
        with entered(seen):
            second = after(span, engine, LIFT_POINT)
        assert second == reference[1]
        if name == "_replay_charges":
            assert not calls and Canonical.atan2.__code__ in seen    # neither called nor skipped: the original atan2
        else:
            assert calls                                             # the box parts of the lift were asked
        monkeypatch.setattr(loop, name, native)


def test_a_replaced_plain_reference_is_asked_again_on_a_warm_lookup(monkeypatch, fresh_cache):
    chart, native, calls = real_chart(), loop._plain_reference, []
    reference = lift_twice(real_span(chart), pi_engine())
    span, engine = real_span(chart), pi_engine()
    assert after(span, engine, LIFT_POINT) == reference[0]
    kept = span._lift_memo[0]
    monkeypatch.setattr(loop, "_plain_reference", lambda value: calls.append(value) or native(value))
    assert after(span, engine, LIFT_POINT) == reference[1]
    assert len(calls) == 1 and calls[0] is span.reference and span._lift_memo[0] is kept   # asked, and it still hits


# ------------------------------------------------------------ the integer finish of a non-tiny terminal
#
# ``_atan_terminal_on_grid(finish=True)``: the series' closing add (the padding moves each end by ``int(m != 0)`` grid
# units) and the final mul by 2 are charged by ``engine._charge()`` and computed on the integers. Everything below
# compares with the untouched statements (``Canonical.atan2`` or the terminal's default route) on twin engines.

FINISH_CASES = {
    "zero": lambda g: (0, 0), "one_unit": lambda g: (1, 1), "small": lambda g: ((g >> 38) + 1, (g >> 38) + 1),
    "positive": lambda g: (g >> 2, g >> 2), "interval": lambda g: (g >> 10, g >> 3), "zero_lower": lambda g: (0, g >> 3),
    "largest": lambda g: (g, g), "full": lambda g: (0, g), "below_largest": lambda g: (g - 1, g)}


@pytest.mark.parametrize("level", range(L_MAX + 1))
@pytest.mark.parametrize("name", sorted(FINISH_CASES))
def test_finish_terminal_equals_the_default_terminal_at_every_level(level, name):
    engine, twin = Canonical(level), Canonical(level)
    lo, hi = FINISH_CASES[name](engine.grid)
    want = ep._atan_terminal_on_grid(twin, lo, hi)
    got = ep._atan_terminal_on_grid(engine, lo, hi, finish=True)
    assert bits(got) == bits(want) and state(engine) == state(twin) and engine.operations > 0


@pytest.mark.parametrize("name", ["zero", "positive", "zero_lower", "largest"])
def test_finish_charges_through_the_engine_and_skips_add_mul_and_padding(name):
    """Every operation is one real ``Canonical._charge`` call, in the same number as the default route; the default
    route calls ``add``, ``mul`` and ``_remainder_padding`` (the huge ``Fraction`` tail), the finish route none of them."""
    seen, engines = {}, {False: Canonical(1), True: Canonical(1)}
    lo, hi = FINISH_CASES[name](engines[True].grid)
    for finish, subject in engines.items():
        seen[finish] = []
        with entered(seen[finish]):
            ep._atan_terminal_on_grid(subject, lo, hi, finish=finish)
    charge = Canonical._charge.__code__
    assert seen[True].count(charge) == engines[True].operations == engines[False].operations == seen[False].count(charge)
    skipped = {Canonical.add.__code__, Canonical.mul.__code__, Canonical._remainder_padding.__code__}
    assert skipped <= set(seen[False]) and not skipped & set(seen[True])


@pytest.mark.parametrize("pi", [False, True])
@pytest.mark.parametrize("level", range(L_MAX + 1))
@pytest.mark.parametrize("name", sorted(FINISH_CASES))
def test_signed_lifts_equal_the_original_at_every_level(fresh_cache, name, level, pi):
    """Positive, negative and zero-straddling arguments of each case (one terminal or two), with ``pi`` formed or not."""
    lo, hi = FINISH_CASES[name](Canonical(level).grid)
    for low, high in sorted({(lo, hi), (-hi, -lo), (-hi, hi), (-hi, lo)}):
        engine, twin = Canonical(level), Canonical(level)
        if pi:
            engine.pi(), twin.pi()
        across = scaled(engine, low, high)
        fresh_cache.clear()
        want = attempt(lambda: Canonical.atan2(twin, across, ONE))
        got = attempt(lambda: loop._lifted_atan2(engine, across, ONE))
        assert want[0] == "value" and got == want and state(engine) == state(twin)


@pytest.mark.parametrize("name", ["positive", "split", "largest", "negative_mixed"])
def test_every_budget_edge_of_the_finished_terminals(engine, fresh_cache, monkeypatch, name):
    """A budget that ends at each operation in turn (the closing add and mul, and the edge between two terminals
    included) stops where the original stops, with its exception and state; some rooms refuse and some succeed."""
    g = engine.grid
    lo, hi = {"positive": (g >> 2, g >> 2), "split": (-(g >> 3), g >> 2), "largest": (g, g),
              "negative_mixed": (-(g >> 1), g >> 10)}[name]
    across, probe = scaled(engine, lo, hi), Canonical(1)
    Canonical.atan2(probe, across, ONE)
    monkeypatch.setattr(ep, "_MAX_OPERATIONS", 1000)
    outcomes = set()
    for room in range(1, probe.operations + 2):
        subject, twin = Canonical(1), Canonical(1)
        subject.operations = twin.operations = 1000 - room
        fresh_cache.clear()
        want = attempt(lambda: Canonical.atan2(twin, across, ONE))
        got = attempt(lambda: loop._lifted_atan2(subject, across, ONE))
        assert got == want and state(subject) == state(twin)
        outcomes.add(got[0])
    assert outcomes == {"raised", "value"}


def test_altered_engines_and_old_callers_keep_the_original_statements(fresh_cache):
    g = Canonical(1).grid
    across = scaled(Canonical(1), -(g >> 3), g >> 2)

    class Padded(Canonical):
        def _remainder_padding(self, bound):
            return Box(-bound - 1, bound + 1)

    twin = Padded(1)
    want = attempt(lambda: Canonical.atan2(twin, across, ONE))
    assert want[0] == "value" and want != attempt(lambda: Canonical.atan2(Canonical(1), across, ONE))
    padded = Padded(1)
    assert attempt(lambda: loop._lifted_atan2(padded, across, ONE)) == want and state(padded) == state(twin)

    for method in ("add", "mul"):                                # an instance hook sees every call of the original
        hooked, other, traces = Canonical(1), Canonical(1), ([], [])
        for subject, trace in zip((hooked, other), traces):
            subject.__dict__[method] = lambda a, b, _held=getattr(subject, method), _trace=trace: (
                _trace.append((shape(a), shape(b))) or _held(a, b))
        fresh_cache.clear()
        want = attempt(lambda: Canonical.atan2(other, across, ONE))
        fresh_cache.clear()
        assert attempt(lambda: loop._lifted_atan2(hooked, across, ONE)) == want
        assert traces[0] == traces[1] and traces[0] and state(hooked) == state(other)

    calls = []

    class Tracing(Canonical):                                    # a direct caller of the default route is unchanged
        def add(self, a, b):
            calls.append("add")
            return super().add(a, b)

        def mul(self, a, b):
            calls.append("mul")
            return super().mul(a, b)

    old, new = Tracing(1), Tracing(1)
    lo = g >> 2
    first = ep._atan_terminal_on_grid(old, lo, lo)
    assert calls == ["add", "mul"]
    calls.clear()
    assert bits(ep._atan_terminal_on_grid(new, lo, lo, finish=True)) == bits(first)
    assert calls == ["add", "mul"]
    assert state(old) == state(new)


def test_default_terminal_calls_the_series_with_the_original_arguments(monkeypatch):
    native, calls = ep._atan_series_on_grid, []
    old, new = Canonical(1), Canonical(1)
    lo = old.grid >> 2
    expected = ep._atan_terminal_on_grid(old, lo, lo)

    def series(engine, magnitude, xl, xh, sl, sh):
        calls.append(engine)
        assert magnitude == Fraction(xh, engine.grid)
        return native(engine, magnitude, xl, xh, sl, sh)

    monkeypatch.setattr(ep, "_atan_series_on_grid", series)
    assert bits(ep._atan_terminal_on_grid(new, lo, lo)) == bits(expected)
    assert calls == [new] and state(new) == state(old)


@pytest.mark.parametrize("y", [(Fraction(1, 16), Fraction(1, 8)), (-Fraction(1, 8), -Fraction(1, 16)),
                               (-Fraction(1, 16), Fraction(1, 8)), (Fraction(0), Fraction(1, 8)),
                               (Fraction(1, 4), Fraction(1, 4))])
def test_lifted_runs_every_repeated_non_tiny_terminal_on_the_finish_route(fresh_cache, y):
    """``_Span._lifted`` itself, three times on the same engine: each lift equals the statements it replaced (boxes,
    operations, ``pi``), reaches the shortcut and the series, and calls neither ``add``, ``mul`` nor the padding."""
    lifted, chart = vars(loop._Span)["_lifted"], real_chart()
    point = (Box(Fraction(3, 2), Fraction(3, 2)), Box(*y), Box(Fraction(1, 4), Fraction(1, 2)))
    span, engine, twin = real_span(chart), pi_engine(), pi_engine()
    skipped = {Canonical.add.__code__, Canonical.mul.__code__, Canonical._remainder_padding.__code__}
    for _ in range(3):
        fresh_cache.clear()
        want = produced(lambda: reference_lifted(span, twin, point))
        seen = []
        with entered(seen):
            got = produced(lambda: lifted(span, engine, point))
        assert want[0] == "value" and got == want and state(engine) == state(twin)
        assert loop._lifted_atan2.__code__ in seen and ep._atan_series_on_grid.__code__ in seen
        assert not skipped & set(seen)
