"""Differential regressions for the integer fast path of ``Canonical.mul / div / square`` (``add`` is original).

The oracle is independent of the engine: it restates the original ``Fraction`` formulas (build the unrounded
interval from exact ``Fraction`` products / quotients / sums with ``min`` / ``max``, then round it with the
statements of the original ``Canonical._round``). Every comparison is on the normalized endpoints *and* their
classes, and on exceptions (type and message). ``Hooked`` replaces ``_round`` by a pass-through, which sends
every primitive through the retained original statements, so whole functions (pi, atan, sincos, ...) are
compared with the same charges, nested records and refusals.

The pristine-guard tests (``fresh``) run on a private copy of the production file, because the host classes may
legitimately carry derived ``copyreg`` metadata (``__slotnames__``) once a planner capture has run in the process,
and the guards then decline every fast path by design. All differential parity tests use the host import.
"""
import copyreg
from fractions import Fraction
import importlib.util
import itertools
import math
import random
import sys

import pytest
import anygeometry.exact_predicates as ep

OPS = ("add", "mul", "div", "square")
FAST = OPS[1:]                      # the primitives with an integer fast path
KEEP = object()


# ----------------------------------------------------------------------------------------------- the oracle


def legacy_interval(op, a, b, m=ep):
    """The unrounded interval of the original code (with its refusal and its raw errors); ``m`` is the module."""
    if op == "add":
        return a.lo + b.lo, a.hi + b.hi
    if op == "mul":
        products = (a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
        return min(products), max(products)
    if op == "div":
        if b.lo <= 0 <= b.hi:
            raise m._BudgetExhausted()
        quotients = (a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi)
        return min(quotients), max(quotients)
    values = (a.lo * a.lo, a.hi * a.hi)
    return (Fraction(0) if a.lo <= 0 <= a.hi else min(values)), max(values)


def legacy_round(g, lo, hi, m=ep):
    return m.Box(Fraction((lo.numerator * g) // lo.denominator, g),
                 Fraction(-((-hi.numerator * g) // hi.denominator), g))


def legacy(op, a, b, g, m=ep):
    lo, hi = legacy_interval(op, a, b, m)
    return legacy_round(g, lo, hi, m)


def run(op, engine, a, b):
    return engine.square(a) if op == "square" else getattr(engine, op)(a, b)


def snap(value, m=ep):
    if type(value) is m.Box:                        # exactly the class of module ``m``: no other Box is accepted
        return "Box", snap(value.lo, m), snap(value.hi, m)
    if type(value) is Fraction:
        return ("Fraction", value.numerator, value.denominator,
                type(value.numerator), type(value.denominator))
    if type(value) is tuple:
        return "tuple", tuple(snap(item, m) for item in value)
    return type(value), repr(value)


def outcome(call, m=ep):
    try:
        return "value", snap(call(), m)
    except Exception as error:                      # noqa: BLE001 - the exception itself is the compared outcome
        return "error", type(error), str(error)


def make_engine(level=0, grid=KEEP, cls=ep.Canonical):
    engine = cls(level)
    if grid is not KEEP:
        engine.grid = grid
    return engine


def make_hooked(m):
    """A subclass of ``m.Canonical`` with a replaced ``_round`` (a pass-through): the original statements run."""
    class Hooked(m.Canonical):
        def _round(self, lo, hi):
            return m.Canonical._round(self, lo, hi)

    return Hooked


Hooked = make_hooked(ep)


def _clear():
    with ep._PI_CACHE_LOCK:
        ep._PI_CACHE.clear()
        ep._MEMO_PI_CACHE.clear()
        ep._FUNCTION_CACHE.clear()


@pytest.fixture(autouse=True)
def clear_constants():
    _clear()
    yield
    _clear()


_FRESH_COUNT = itertools.count()


@pytest.fixture
def fresh():
    """A private copy of ``exact_predicates.py`` loaded by path: own ``Box`` / ``Canonical``, caches and snapshots.

    Its classes are pristine whatever metadata the host classes gained, so the guards that compare class
    namespaces with their import-time snapshots can be observed in their native state. Host modules, classes,
    caches and metadata are neither touched nor reloaded; the copy leaves ``sys.modules`` when the test ends.
    """
    name = f"anygeometry._tripod_canonical_arithmetic_fresh_{next(_FRESH_COUNT)}"
    spec = importlib.util.spec_from_file_location(name, ep.__file__)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module                      # dataclasses resolve their module through sys.modules
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(name, None)


# ----------------------------------------------------------------------------------------------- operands


VALUES = [Fraction(-3), Fraction(-1), Fraction(-1, 2), Fraction(0), Fraction(1, 3), Fraction(1), Fraction(5, 2)]
BOXES = [ep.Box(lo, hi) for lo, hi in itertools.combinations_with_replacement(VALUES, 2)]
GRIDS = [KEEP, 1, 3, 4, 7, 1 << 10]


def rand_fraction(rng):
    kind = rng.randrange(7)
    if kind == 0:
        return Fraction(0)
    if kind == 1:
        return Fraction(rng.randint(-9, 9))
    if kind == 2:
        return Fraction(rng.randint(-2 ** 60, 2 ** 60), 1 << rng.randint(0, 70))        # double-like
    if kind == 3:
        return Fraction(rng.randint(-10 ** 6, 10 ** 6), rng.randint(1, 10 ** 6))
    if kind == 4:
        return Fraction(rng.randint(-2 ** 300, 2 ** 300), rng.randint(1, 2 ** 200))     # large parts
    if kind == 5:
        return Fraction(rng.randint(-2 ** 40, 2 ** 40), 1 << rng.randint(80, 140))      # near the grid
    return Fraction(rng.randint(-2 ** 12, 2 ** 12), 1 << rng.randint(0, 12))


def rand_box(rng):
    x = rand_fraction(rng)
    y = rand_fraction(rng) if rng.random() < 0.75 else x
    return ep.Box(min(x, y), max(x, y))


# ----------------------------------------------------------------------------------------------- parity


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("op", OPS)
def test_every_sign_case_matches_the_legacy_formulas(op, grid):
    engine = make_engine(0, grid)
    for a, b in itertools.product(BOXES, BOXES):
        before = engine.operations
        assert outcome(lambda: run(op, engine, a, b)) == outcome(lambda: legacy(op, a, b, engine.grid)), (op, a, b)
        assert engine.operations == before + 1


@pytest.mark.parametrize("level", [0, 2])
@pytest.mark.parametrize("op", OPS)
def test_random_operands_match_the_legacy_formulas(op, level):
    rng = random.Random(20261221 + 7 * level + len(op))
    engine = make_engine(level)
    pool = [rand_box(rng) for _ in range(12)]
    for _ in range(2500):
        a, b = rng.choice(pool), rng.choice(pool)
        actual = outcome(lambda: run(op, engine, a, b))
        assert actual == outcome(lambda: legacy(op, a, b, engine.grid)), (op, a, b)
        if actual[0] == "value" and rng.random() < 0.5:                  # grid-multiple operands too
            result = run(op, engine, a, b)
            if max(result.lo.denominator.bit_length(), result.hi.denominator.bit_length(),
                   result.lo.numerator.bit_length(), result.hi.numerator.bit_length()) < 500:   # bounded sizes
                pool[rng.randrange(len(pool))] = result
        elif rng.random() < 0.2:
            pool[rng.randrange(len(pool))] = rand_box(rng)


@pytest.mark.parametrize("op", OPS)
def test_results_are_native_normalized_distinct_objects(op):
    engine = make_engine(1)
    a = ep.Box(Fraction(1, 3), Fraction(1, 3))
    b = ep.Box(Fraction(2, 7), Fraction(5, 3))
    result = run(op, engine, a, a if op == "square" else b)
    assert type(result) is ep.Box and type(result.lo) is Fraction and type(result.hi) is Fraction
    assert result.lo is not result.hi
    assert type(result.lo.numerator) is int and type(result.lo.denominator) is int
    point = run(op, engine, ep.Box(Fraction(1, 3), Fraction(1, 3)), ep.Box(Fraction(2, 3), Fraction(2, 3)))
    assert point.lo is not point.hi and point.lo <= point.hi


ODD = [ep.Box(Fraction(2), Fraction(-1)), ep.Box(Fraction(1, 2), Fraction(-3, 2)), ep.Box(Fraction(1), Fraction(-1)),
       ep.Box(Fraction(-1), Fraction(0)), ep.Box(Fraction(0), Fraction(1)), ep.Box(Fraction(0), Fraction(0)),
       ep.Box(1, 2), ep.Box(-3, 5), ep.Box(0, 0), ep.Box(1.5, 2.5), ep.Box(Fraction(1, 3), 2),
       ep.Box(Fraction(3, 4), 0.5), ep.Box(Fraction(1), Fraction(0)), ep.Box.__new__(ep.Box)]


@pytest.mark.parametrize("op", OPS)
def test_reversed_non_fraction_and_unset_boxes_run_the_original_statements(op):
    engine = make_engine(0)
    operands = ODD + BOXES[::5]
    for a, b in itertools.product(operands, operands):
        before = engine.operations
        assert outcome(lambda: run(op, engine, a, b)) == outcome(lambda: legacy(op, a, b, engine.grid)), (op, a, b)
        assert engine.operations == before + 1


class WeirdInt(int):
    pass


def weird_fraction(numerator, denominator):
    value = Fraction(numerator, denominator)
    try:
        value._numerator, value._denominator = WeirdInt(value.numerator), WeirdInt(value.denominator)
    except AttributeError:
        pytest.skip("Fraction keeps its parts elsewhere in this interpreter")
    return value


@pytest.mark.parametrize("op", OPS)
def test_non_plain_int_parts_run_the_original_statements(op):
    engine = make_engine(0)
    plain = [ep.Box(Fraction(-1, 3), Fraction(2, 5)), ep.Box(Fraction(1, 7), Fraction(3, 2))]
    odd = [ep.Box(weird_fraction(-1, 3), Fraction(2, 5)), ep.Box(Fraction(1, 7), weird_fraction(3, 2)),
           ep.Box(weird_fraction(1, 4), weird_fraction(1, 4))]
    for a, b in itertools.product(plain + odd, plain + odd):
        assert outcome(lambda: run(op, engine, a, b)) == outcome(lambda: legacy(op, a, b, engine.grid)), (op, a, b)


@pytest.mark.parametrize("grid", [0, -8, -1, 2.0, True, None, 1 << 200, Fraction(4), "8"])
@pytest.mark.parametrize("op", OPS)
def test_modified_or_invalid_grids_run_the_original_statements(op, grid):
    engine = make_engine(0, grid)
    for a, b in itertools.product(BOXES[::4], BOXES[::4]):
        assert outcome(lambda: run(op, engine, a, b)) == outcome(lambda: legacy(op, a, b, grid)), (op, a, b)


def test_division_by_an_interval_containing_zero_is_refused_after_its_charge():
    engine = make_engine(0)
    for b in (ep.Box(Fraction(-1), Fraction(1)), ep.Box(Fraction(0), Fraction(1)), ep.Box(Fraction(-1), Fraction(0)),
              ep.Box(Fraction(0), Fraction(0))):
        before = engine.operations
        with pytest.raises(ep._BudgetExhausted):
            engine.div(ep.Box(Fraction(1), Fraction(2)), b)
        assert engine.operations == before + 1


# ----------------------------------------------------------------------------------------------- hooks


class GridReads(ep.Canonical):
    def __init__(self, level):
        self.reads = 0
        super().__init__(level)

    @property
    def grid(self):
        self.reads += 1
        return self._grid

    @grid.setter
    def grid(self, value):
        self._grid = value


@pytest.mark.parametrize("grid", [KEEP, 0, 3])
@pytest.mark.parametrize("op", OPS)
def test_the_grid_is_read_once_per_rounded_operation(op, grid):
    engine = make_engine(0, grid, GridReads)
    a = ep.Box(Fraction(1, 3), Fraction(2, 3))
    engine.reads = 0
    outcome(lambda: run(op, engine, a, a))
    assert engine.reads == 1
    engine.reads = 0
    outcome(lambda: run(op, engine, ep.Box(Fraction(2), Fraction(-1)), a))        # reversed: original statements
    assert engine.reads == 1


@pytest.mark.parametrize("install", ["subclass", "instance"])
@pytest.mark.parametrize("op", OPS)
def test_round_hooks_still_receive_the_exact_unrounded_interval(op, install):
    seen = []

    def hook(lo, hi):
        seen.append((lo, hi))
        return ("hooked", lo, hi)

    if install == "subclass":
        class Sub(ep.Canonical):
            def _round(self, lo, hi):
                return hook(lo, hi)
        engine = Sub(0)
    else:
        engine = ep.Canonical(0)
        engine._round = hook
    for a, b in itertools.product(BOXES[::3], BOXES[::3]):
        del seen[:]
        try:
            expected = legacy_interval(op, a, b)
        except ep._BudgetExhausted:
            with pytest.raises(ep._BudgetExhausted):
                run(op, engine, a, b)
            assert seen == []
            continue
        result = run(op, engine, a, b)
        assert result == ("hooked",) + expected and len(seen) == 1
        assert [snap(x) for x in seen[0]] == [snap(x) for x in expected]


def test_class_level_replacement_of_round_is_honoured(monkeypatch):
    monkeypatch.setattr(ep.Canonical, "_round", lambda self, lo, hi: ("replaced", lo, hi))
    engine = ep.Canonical(0)
    a = ep.Box(Fraction(1, 3), Fraction(2, 3))
    assert engine.add(a, a) == ("replaced", Fraction(2, 3), Fraction(4, 3))
    assert engine.square(a) == ("replaced", Fraction(1, 9), Fraction(4, 9))


class Tracing(ep.Canonical):
    def __init__(self, level):
        self.events = []
        super().__init__(level)

    def _charge(self):
        self.events.append("charge")
        super()._charge()

    def box(self, value, hi=None):
        self.events.append("box")
        return super().box(value, hi)


@pytest.mark.parametrize("op", OPS)
def test_charge_then_conversion_order_and_exhaustion(op):
    engine = Tracing(0)
    a = ep.Box(Fraction(1, 3), Fraction(2, 3))
    run(op, engine, a, a)
    assert engine.events == ["charge"] + ["box"] * (1 if op == "square" else 2)
    engine = Tracing(0)
    engine.operations = ep._MAX_OPERATIONS
    with pytest.raises(ep._BudgetExhausted):
        run(op, engine, a, a)
    assert engine.events == ["charge"] and engine.operations == ep._MAX_OPERATIONS + 1


@pytest.mark.parametrize("op", OPS)
def test_conversion_hooks_run_before_the_fast_path(op):
    class Converting(ep.Canonical):
        def box(self, value, hi=None):                 # an int n means the interval [n + 1, n + 2]
            if type(value) is int:
                return ep.Box(Fraction(value + 1), Fraction(value + 2))
            return super().box(value, hi)

    engine = Converting(0)
    a, b = ep.Box(Fraction(4), Fraction(5)), ep.Box(Fraction(6), Fraction(7))
    assert outcome(lambda: run(op, engine, 3, 5)) == outcome(lambda: legacy(op, a, b, engine.grid))


def test_the_fast_path_is_taken_only_when_native(fresh, monkeypatch):
    m, calls = fresh, []
    original = m._outward
    monkeypatch.setattr(m, "_outward", lambda *args: calls.append(args) or original(*args))
    a, b = m.Box(Fraction(1, 3), Fraction(2, 3)), m.Box(Fraction(1, 5), Fraction(3, 5))
    assert not hasattr(m, "_add_outward") and m._native_values()
    for op in OPS:
        del calls[:]
        expected = outcome(lambda: run(op, make_hooked(m)(0), a, b), m)
        assert calls == []
        assert outcome(lambda: run(op, m.Canonical(0), a, b), m) == expected
        assert len(calls) == (op in FAST)                   # add never rounds through the integer helpers
        del calls[:]
        assert outcome(lambda: run(op, make_engine(0, 0, m.Canonical), a, b), m)[0] == "error" and calls == []
        assert outcome(lambda: run(op, make_engine(0, m.Canonical(0).grid, m.Canonical), m.Box(1.5, 2.5), b),
                       m)[0] == "error"
        assert calls == []


@pytest.mark.parametrize("name", ["__add__", "__mul__", "__truediv__", "__lt__", "__gt__", "__le__"])
@pytest.mark.parametrize("op", OPS)
def test_patched_fraction_operations_are_still_observed(op, name, monkeypatch):
    original = getattr(Fraction, name)
    calls = []

    def observed(self, other):
        calls.append(name)
        return original(self, other)

    monkeypatch.setattr(Fraction, name, observed)
    a, b = ep.Box(Fraction(-1, 3), Fraction(2, 5)), ep.Box(Fraction(1, 7), Fraction(3, 2))
    engine = ep.Canonical(0)
    actual = outcome(lambda: run(op, engine, a, b))
    seen = len(calls)
    del calls[:]
    assert actual == outcome(lambda: legacy(op, a, b, engine.grid))
    assert seen == len(calls)
    if name == {"add": "__add__", "mul": "__mul__", "div": "__truediv__", "square": "__mul__"}[op]:
        assert seen > 0


def record_member(monkeypatch, name, calls):
    """Replace ``Fraction.<name>`` by a call-recording wrapper of its own kind (method, classmethod, staticmethod)."""
    raw = vars(Fraction)[name]
    inner = raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else raw

    def wrapper(*args):
        calls.append(name)
        return inner(*args)

    monkeypatch.setattr(Fraction, name, wrapper if inner is raw else type(raw)(wrapper))


OBSERVERS = {"__ge__": ("div", "square"), "_richcmp": FAST, "_from_coprime_ints": FAST}   # ops that reach the member


@pytest.mark.parametrize("name", OBSERVERS)
@pytest.mark.parametrize("op", FAST)
def test_reflected_comparison_and_internal_fraction_members_are_still_observed(op, name, fresh, monkeypatch):
    if name not in vars(Fraction):
        pytest.skip(f"this Python's Fraction has no {name}")
    m = fresh
    assert m._native_values()
    calls = []
    record_member(monkeypatch, name, calls)
    assert not m._native_values()
    a, b = m.Box(Fraction(-1, 3), Fraction(2, 5)), m.Box(Fraction(-3, 2), Fraction(-1, 7))   # 0 <= x is reached
    engine = m.Canonical(0)
    actual = outcome(lambda: run(op, engine, a, b), m)
    seen = len(calls)
    del calls[:]
    assert actual == outcome(lambda: legacy(op, a, b, engine.grid, m), m)
    assert seen == len(calls)
    assert (seen > 0) == (op in OBSERVERS[name])


@pytest.mark.parametrize("owner", [Fraction, ep.Box])
def test_a_name_added_to_a_class_namespace_declines_the_fast_path(owner, monkeypatch):
    calls = []
    original = ep._outward
    monkeypatch.setattr(ep, "_outward", lambda *args: calls.append(args) or original(*args))
    monkeypatch.setattr(owner, "__getattribute__", object.__getattribute__, raising=False)
    assert not ep._native_values()
    a, b = ep.Box(Fraction(1, 3), Fraction(2, 3)), ep.Box(Fraction(1, 5), Fraction(3, 5))
    for op in OPS:
        engine = ep.Canonical(0)
        assert outcome(lambda: run(op, engine, a, b)) == outcome(lambda: legacy(op, a, b, engine.grid))
    assert calls == []


def flaky_grid():
    """A ``grid`` that reads ``None`` the first time and 8192 afterwards (reads are counted in the instance dict)."""
    def read(self):
        reads = vars(self)["reads"] = vars(self).get("reads", 0) + 1
        return None if reads == 1 else 8192

    return property(read, lambda self, value: None)


@pytest.mark.parametrize("install", ["subclass", "class"])
@pytest.mark.parametrize("op", OPS)
def test_a_dynamic_grid_is_read_once_and_fails_like_the_original(op, install, monkeypatch):
    if install == "subclass":
        engine = type("Flaky", (ep.Canonical,), {"grid": flaky_grid()})(0)
    else:
        monkeypatch.setattr(ep.Canonical, "grid", flaky_grid(), raising=False)
        engine = ep.Canonical(0)
    vars(engine)["reads"] = 0
    a, b = ep.Box(Fraction(1, 3), Fraction(2, 3)), ep.Box(Fraction(1, 5), Fraction(3, 5))
    first = outcome(lambda: run(op, engine, a, b))
    assert first[0] == "error" and first == outcome(lambda: legacy(op, a, b, None))   # the first read is None
    assert vars(engine)["reads"] == 1
    assert outcome(lambda: run(op, engine, a, b)) == outcome(lambda: legacy(op, a, b, 8192))
    assert vars(engine)["reads"] == 2


def test_an_instance_round_hook_or_non_plain_state_is_not_native(fresh):
    m = fresh
    engine = m.Canonical(0)
    assert m._plain_grid(engine) == engine.grid
    engine._round = m.Canonical(0)._round
    assert m._plain_grid(engine) is None
    engine = m.Canonical(0)
    engine.__dict__ = type("State", (dict,), {})(vars(engine))        # a caller-made instance dict
    assert m._plain_grid(engine) is None
    assert m._plain_grid(make_hooked(m)(0)) is None and m._plain_grid(m.Canonical) is None


def _pair(m):
    return m.Box(Fraction(-1, 3), Fraction(2, 5)), m.Box(Fraction(1, 7), Fraction(3, 2))


def _scenario(m):
    """Outcomes and charges of the three fast primitives, an on-grid series and pi, each on a new engine of ``m``."""
    a, b = _pair(m)
    calls = [lambda e, op=op: run(op, e, a, b) for op in FAST]
    calls += [lambda e: e._atan_series(m.Box(Fraction(1, 4), Fraction(1, 4))), lambda e: e.pi()]
    seen = []
    for call in calls:
        engine = m.Canonical(0)
        seen.append((outcome(lambda: call(engine), m), engine.operations))
    return seen


@pytest.mark.parametrize("wrong", [False, True])
@pytest.mark.parametrize("names", [("Box",), ("Canonical",), ("Box", "Canonical")])
def test_only_the_slot_names_python_writes_keep_the_fast_paths_with_the_same_results_and_charges(names, wrong, fresh,
                                                                                                 monkeypatch):
    m, calls = fresh, []
    original = m._outward
    monkeypatch.setattr(m, "_outward", lambda *args: calls.append(args) or original(*args))
    assert m._native_values() and m._plain_grid(m.Canonical(0)) and m._pi_cache_key(m.Canonical(0)) is not None
    expected = _scenario(m)
    assert calls                                                      # the pristine fast paths ran
    del calls[:]
    assert _scenario(m) == expected                                   # again, with the constants already shared
    fast = len(calls)
    assert fast
    for name in names:                                                # what a planner capture adds to the host classes
        assert copyreg._slotnames(getattr(m, name)) == (["lo", "hi"] if name == "Box" else [])
        assert "__slotnames__" in vars(getattr(m, name))
    if not wrong:
        assert m._native_values() and m._plain_grid(m.Canonical(0)) and m._pi_cache_key(m.Canonical(0)) is not None
        del calls[:]
        assert _scenario(m) == expected and len(calls) == fast        # the fast paths still run, same charges
        cold, warm = m.Canonical(0), m.Canonical(0)
        assert cold.pi() is warm.pi() and cold.operations == warm.operations == expected[-1][1]
        return
    for name in names:                                                # any value but the one Python writes
        getattr(m, name).__slotnames__ = ["other"]
    assert (m._native_values(), m._plain_grid(m.Canonical(0)) is not None) == ("Box" not in names,
                                                                              "Canonical" not in names)
    assert m._pi_cache_key(m.Canonical(0)) is None
    del calls[:]
    assert _scenario(m) == expected                                   # same values, errors and charges, original route
    assert calls == []
    a, b = _pair(m)
    for op, (result, _charges) in zip(FAST, expected):                # and the retained original formulas
        assert result == outcome(lambda: legacy(op, a, b, m.Canonical(0).grid, m), m)
    cold, warm = m.Canonical(0), m.Canonical(0)
    assert cold.pi() == warm.pi() and cold._pi is not warm._pi        # no shared pi object
    assert cold.operations == warm.operations == expected[-1][1]


# ----------------------------------------------------------------------------------------------- whole functions


FUNCTIONS = [("pi", ()), ("atan", (Fraction(1, 3),)), ("atan", (Fraction(-7, 2),)), ("atan", (Fraction(5),)),
             ("atan", (0.3,)), ("atan", (ep.Box(Fraction(1, 3), Fraction(1, 2)),)),
             ("atan", (ep.Box(Fraction(-2), Fraction(3)),)), ("sincos", (Fraction(1, 3),)), ("sincos", (2.5,)),
             ("sincos", (Fraction(-9, 4),)), ("sin", (Fraction(7, 5),)), ("cos", (Fraction(7, 5),)),
             ("atan2", (Fraction(3, 2), Fraction(-1, 2))), ("atan2", (Fraction(-3, 2), Fraction(1, 2))),
             ("atan2", (Fraction(1, 2), Fraction(3, 2))), ("sqrt", (Fraction(2),)), ("sqrt", (ep.Box(-1, 2),)),
             ("norm", ([Fraction(1, 3), 2.5, Fraction(-7, 5)],)), ("norm", ([ep.Box(Fraction(1, 3), Fraction(1, 2)), 2],)),
             ("dot", ([Fraction(1, 3), 2.5], [ep.Box(Fraction(-1, 2), Fraction(3, 5)), 0.125])),
             ("sub", (Fraction(1, 3), ep.Box(Fraction(-1, 7), Fraction(1, 5)))),
             ("div", (Fraction(1, 3), Fraction(5, 7)))]


def state(engine):
    return engine.operations, snap(engine._pi) if engine._pi is not None else None


@pytest.mark.parametrize("level", [0, 2, ep.L_MAX])
@pytest.mark.parametrize("name, arguments", FUNCTIONS)
def test_functions_match_the_original_statements_cold_and_warm(level, name, arguments):
    oracle = Hooked(level)
    expected = outcome(lambda: getattr(oracle, name)(*arguments))
    for _ in range(3):                                             # cold series, then warm reuse of it
        engine = ep.Canonical(level)
        assert outcome(lambda: getattr(engine, name)(*arguments)) == expected
        assert state(engine) == state(oracle)
    assert ep._FUNCTION_RECORDS == {}


@pytest.mark.parametrize("name, arguments", [("atan", (Fraction(3),)), ("sincos", (Fraction(5, 2),)),
                                             ("atan2", (Fraction(1), Fraction(-2))), ("pi", ())])
def test_budget_exhaustion_stops_at_the_same_operation(name, arguments):
    probe = Hooked(0)
    getattr(probe, name)(*arguments)
    total = probe.operations
    points = sorted({0, 1, 2, 3, total // 3, total // 2, total - 2, total - 1, total, total + 1} - {-1, -2})
    for warm in (False, True):
        for remaining in points:
            _clear()
            if warm:
                getattr(ep.Canonical(0), name)(*arguments)
            actual, oracle = ep.Canonical(0), Hooked(0)
            for engine in (actual, oracle):
                engine.operations = ep._MAX_OPERATIONS - remaining
            assert (outcome(lambda: getattr(actual, name)(*arguments))
                    == outcome(lambda: getattr(oracle, name)(*arguments))), (warm, remaining)
            assert state(actual) == state(oracle), (warm, remaining)


def test_changed_instance_precision_and_memo_engines_match():
    for decorate in ("precision", "memo"):
        actual, oracle = ep.Canonical(1), Hooked(1)
        for engine in (actual, oracle):
            if decorate == "precision":
                engine.bits += 3
                engine.grid *= 8
            else:
                engine._num_memo, engine._num_alive = {}, []
        for name, arguments in (("atan", (Fraction(3),)), ("sincos", (Fraction(1, 3),)), ("pi", ())):
            assert (outcome(lambda: getattr(actual, name)(*arguments))
                    == outcome(lambda: getattr(oracle, name)(*arguments))), (decorate, name)
            assert state(actual) == state(oracle), (decorate, name)


def test_native_round_is_unchanged():
    engine = ep.Canonical(0)
    rng = random.Random(7)
    for _ in range(300):
        x, y = rand_fraction(rng), rand_fraction(rng)
        lo, hi = min(x, y), max(x, y)
        assert snap(engine._round(lo, hi)) == snap(legacy_round(engine.grid, lo, hi))


# ----------------------------------------------------------------------------------------------- series loops
# ``Canonical._atan_series`` / ``_sincos_uncached`` run their loops on integers for a native engine and grid
# multiples; ``Hooked`` (a subclass) always runs the retained original loops, so it is the oracle.


def parity(level, call, operations=0, label=None):
    """Run ``call(engine)`` on a cold and a warm native engine and on the oracle: all three must agree."""
    _clear()
    seen = []
    for cls in (ep.Canonical, ep.Canonical, Hooked):
        engine = cls(level)
        engine.operations = operations
        seen.append((outcome(lambda: call(engine)), state(engine)))
    assert seen[0] == seen[1] == seen[2], label
    return seen[2]


def atan_call(x):
    return lambda engine: engine._atan_series(x)


def sincos_call(x):
    return lambda engine: engine._sincos_uncached(x)


def atan_arguments(level):
    g = 1 << ep.grid_bits(level)
    h = g // 2
    on_grid = [(0, 0), (1, 1), (-1, 1), (h, h), (-h, -h), (-h, h), (3, h), (-h, -7), (g // 3, g // 3 + 12345),
               (-g // 4, 0), (h + 1, h + 1), (-h - 1, 0)]                      # the last two: refused, uncharged
    boxes = [ep.Box(Fraction(a, g), Fraction(b, g)) for a, b in on_grid]
    return boxes + [ep.Box(Fraction(3, 8), Fraction(3, 8)),                    # grid multiples, small denominators
                    ep.Box(Fraction(1, 5), Fraction(1, 5)), ep.Box(Fraction(-1, 3), Fraction(1, 4)),   # off the grid
                    ep.Box(Fraction(1, 2 * g), Fraction(1, g)), ep.Box(Fraction(1, 4), Fraction(-1, 4))]  # finer; reversed


SINCOS_ARGUMENTS = [Fraction(0), Fraction(1, 3), Fraction(2), Fraction(7, 2), Fraction(5), Fraction(-2),
                    ep.Box(Fraction(-1, 3), Fraction(1, 3)), ep.Box(Fraction(5), Fraction(5) + Fraction(1, 1 << 70)),
                    ep.Box(Fraction(7, 10), Fraction(9, 10))]                  # the last: quadrant not unique


@pytest.mark.parametrize("level", range(ep.L_MAX + 1))
def test_series_match_the_fallback_at_every_level(level):
    kinds = set()
    for x in atan_arguments(level):
        kinds.add(parity(level, atan_call(x), label=x)[0][0])
    for x in SINCOS_ARGUMENTS:
        kinds.add(parity(level, sincos_call(x), label=x)[0][0])
    assert kinds == {"value", "error"}


def largest_root(bound, k, top):
    """The largest integer m <= top with m ** k <= bound."""
    lo, hi = 0, top
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if mid ** k <= bound else (lo, mid - 1)
    return lo


@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("name, ks", [("atan", (3, 5, 11, 25)), ("sincos", (5, 6, 9, 14))])
def test_the_stop_condition_is_decided_exactly_at_its_boundary(name, ks, level):
    bits = ep.grid_bits(level)
    g = 1 << bits
    for k in ks:        # |x| = m / g stops after k terms  <=>  m ** k <= (k for atan, k! for sincos) * 2 ** (bits (k - 1) - 4)
        bound = (k if name == "atan" else math.factorial(k)) << (bits * (k - 1) - 4)
        m = largest_root(bound, k, g // 2)
        assert 0 < m < g // 2
        for sign_mixed in (False, True):                # a point m/g, and the interval [-m/g, m/(2g)] of the same magnitude
            counts = []
            for edge in (m - 1, m, m + 1):
                x = (ep.Box(Fraction(-edge, g), Fraction(edge // 2, g)) if sign_mixed
                     else ep.Box(Fraction(edge, g), Fraction(edge, g)))
                outcome_, (operations, _pi) = parity(level, atan_call(x) if name == "atan" else sincos_call(x),
                                                     label=(k, edge, x))
                assert outcome_[0] == "value"
                counts.append(operations)
            assert counts[0] == counts[1] and counts[2] == counts[1] + 3, (name, k, counts)  # one more term, three charges


@pytest.mark.parametrize("level", [0, 3])
def test_random_series_arguments_match_the_fallback(level):
    rng = random.Random(20261221 + level)
    g = 1 << ep.grid_bits(level)
    for _ in range(16):
        top = (g // 2) >> rng.randint(0, 60)
        a, b = sorted((rng.randint(-top, top), rng.randint(-top, top)))
        x = ep.Box(Fraction(a, g), Fraction(b, g))
        parity(level, atan_call(x), label=x)
        angle = Fraction(rng.randint(-3000, 3000), rng.choice([1, 7, 64, 1000]))
        x = ep.Box(angle, angle + Fraction(rng.randint(0, 1), 1 << rng.randint(10, 100)))
        parity(level, sincos_call(x), label=x)


@pytest.mark.parametrize("call", [atan_call(ep.Box(Fraction(-3, 8), Fraction(1, 4))), sincos_call(Fraction(5, 2))])
def test_exhaustion_stops_at_the_same_operation_for_every_cutoff(call):
    probe = Hooked(0)
    call(probe)
    for remaining in range(probe.operations + 2):       # cold pi is made, partly made or replayed, then refused
        parity(0, call, ep._MAX_OPERATIONS - remaining, label=remaining)


def test_the_integer_loops_leave_the_rounded_primitives_alone(fresh, monkeypatch):
    m, calls = fresh, []
    for name in ("_div_outward", "_mul_outward"):
        original = getattr(m, name)
        monkeypatch.setattr(m, name, lambda *args, original=original, name=name: calls.append(name) or original(*args))
    m.Canonical(0)._atan_series(m.Box(Fraction(1, 4), Fraction(1, 4)))
    assert calls == []
    m.Canonical(0)._atan_series(m.Box(Fraction(1, 5), Fraction(1, 5)))               # off the grid: original loop
    assert len(calls) > 20
    m.Canonical(0).pi()                                                              # shared pi: charges only below
    del calls[:]
    m.Canonical(0)._sincos_uncached(Fraction(1, 3))
    assert calls == ["_div_outward", "_div_outward", "_mul_outward"]                  # half, quotient, quadrant


SERIES_CALLS = [atan_call(ep.Box(Fraction(1, 4), Fraction(1, 4))), sincos_call(Fraction(1, 4))]


@pytest.mark.parametrize("call", SERIES_CALLS)
@pytest.mark.parametrize("install", ["subclass", "instance", "class"])
@pytest.mark.parametrize("name", ["div", "add", "mul"])
def test_replaced_arithmetic_is_called_by_every_series_step(name, install, call, monkeypatch):
    oracle = Hooked(0)
    expected = outcome(lambda: call(oracle)), state(oracle)
    calls = []
    real = getattr(ep.Canonical, name)

    def hook(self, a, b):
        calls.append(name)
        return real(self, a, b)

    if install == "subclass":
        engine = type("Sub", (ep.Canonical,), {name: hook})(0)
    elif install == "instance":
        engine = ep.Canonical(0)
        setattr(engine, name, lambda a, b: hook(engine, a, b))
    else:
        monkeypatch.setattr(ep.Canonical, name, hook)
        engine = ep.Canonical(0)
    assert (outcome(lambda: call(engine)), state(engine)) == expected
    assert len(calls) > 10


@pytest.mark.parametrize("call", SERIES_CALLS)
@pytest.mark.parametrize("name", ["__pow__", "__le__", "__truediv__"])
def test_patched_fraction_operations_are_seen_by_the_series(name, call, monkeypatch):
    original, calls, counts = getattr(Fraction, name), [], []
    monkeypatch.setattr(Fraction, name, lambda self, other: calls.append(name) or original(self, other))
    for cls in (ep.Canonical, Hooked):
        del calls[:]
        engine = cls(0)
        assert outcome(lambda: call(engine))[0] == "value"
        counts.append(len(calls))
    assert counts[0] == counts[1] > 0


# ----------------------------------------------------------------------------------------------- namespace identity


class Lookalike:
    """Equal to everything and says so: the namespace checks compare by identity and must never ask."""

    def __init__(self, original, fired):
        self.original, self.fired = original, fired

    def __eq__(self, other):
        self.fired.append("eq")
        return True

    def __ne__(self, other):
        self.fired.append("ne")
        return False

    __hash__ = None

    def __repr__(self):
        return repr(self.original)


@pytest.mark.parametrize("which", ["Box", "Fraction", "Canonical"])
def test_pi_key_checks_every_native_namespace_member_by_identity(fresh, which):
    m, fired = fresh, []
    cls = getattr(m, which)
    engine = m.Canonical(0)
    bits = m.grid_bits(0)
    native = bits, 1 << bits
    snapshot = tuple(vars(cls).items())
    known = {name for name, _ in snapshot}
    plain = sorted(name for name, value in snapshot if type(value) is type(snap) and not name.startswith("__"))
    candidates = {"Box": ("width", "__contains__"), "Fraction": ("limit_denominator", "as_integer_ratio"),
                  "Canonical": (plain[:1] + plain[-1:])}[which] if which != "Canonical" or plain else ()
    names = [name for name in candidates if name in known]
    assert names
    none_names = [name for name, value in snapshot if value is None]

    def original_check():                       # the statements this check replaced
        namespace = vars(cls)
        return len(namespace) == len(snapshot) and not any(namespace.get(n) is not v for n, v in snapshot)

    def expect(label, key):
        assert m._pi_cache_key(engine) == key, label
        assert (key is not None) == original_check(), label
        assert fired == [], label

    expect("pristine", native)
    try:
        for name in names:
            raw = vars(cls)[name]
            for replacement in (Lookalike(raw, fired), None):       # same length, equal-looking or absent value
                setattr(cls, name, replacement)
                expect(f"{name} replaced by {replacement!r}", None)
                setattr(cls, name, raw)
                expect(f"{name} restored", native)
            delattr(cls, name)
            setattr(cls, "_renamed_member", raw)                    # same length, another name
            expect(f"{name} renamed", None)
            delattr(cls, "_renamed_member")
            expect(f"{name} missing", None)
            setattr(cls, name, raw)
            expect(f"{name} restored after removal", native)        # dictionary order is not part of the check
            setattr(cls, "_extra_member", raw)
            expect(f"extra member beside {name}", None)
            delattr(cls, "_extra_member")
            expect(f"{name} extra member removed", native)
        for name in none_names[:1]:                 # an import-time None member: a missing name looks up as None
            delattr(cls, name)
            setattr(cls, "_renamed_member", 1)
            expect(f"None member {name} renamed", native)
            delattr(cls, "_renamed_member")
            setattr(cls, name, None)
            expect(f"None member {name} restored", native)
    finally:
        for name in [name for name in vars(cls) if name not in known]:
            delattr(cls, name)
        for name, value in snapshot:
            if name not in vars(cls) or vars(cls)[name] is not value:
                setattr(cls, name, value)


# ----------------------------------------------------------------------------------------------- atan terminal branch
# ``Canonical._atan_uncached`` for 0 <= x.lo <= x.hi <= 1 runs mul(2, _atan_series(div(x, add(1, sqrt(add(1,
# square(x))))))). For a native engine and grid-multiple boxes the chain runs on integers (``_atan_terminal_on_grid``);
# ``Hooked`` (a subclass) always runs the retained original statements, so it is the oracle: values, exceptions,
# charges, the engine's ``_pi`` and the counts of nested series records must agree at every budget cut.


def terminal_call(x):
    return lambda engine: engine._atan_uncached(x)


def terminal_arguments(level):
    g = 1 << ep.grid_bits(level)
    on_grid = [(0, 0), (1, 1), (1, 2), (0, 1), (g - 1, g - 1), (g, g), (g - 1, g), (0, g), (g // 2, g // 2),
               (g // 2, g), (3 * g // 4, 3 * g // 4), (0, 3 * g // 4), (3 * g // 4, g),   # 1 + (3/4)^2 = (5/4)^2: exact root
               (g // 3, g // 3 + 12345), (g // 7, 2 * g // 7), (1 << 10, 1 << 40)]
    boxes = [ep.Box(Fraction(a, g), Fraction(b, g)) for a, b in on_grid]
    return boxes + [0, 1, 0.5, 0.3, 1.0, Fraction(3, 4), ep.Box(Fraction(1, 4), Fraction(3, 4)),   # plain inputs on the grid
                    Fraction(1, 3), Fraction(1, 5), ep.Box(Fraction(1, 5), Fraction(1, 3)),         # off the grid
                    ep.Box(Fraction(0), Fraction(1, 3)), ep.Box(Fraction(1, 3), Fraction(1)), 1e-30, 5e-324,
                    ep.Box(Fraction(1, 2 * g), Fraction(1, g))]                                     # finer than the grid


@pytest.mark.parametrize("level", [0, 1, 3])
def test_terminal_branch_matches_the_original_body(level):
    for x in terminal_arguments(level):
        assert parity(level, terminal_call(x), label=x)[0][0] == "value", x
    assert ep._FUNCTION_RECORDS == {}


def test_terminal_branch_charges_are_counted_exactly():
    zero = ep.Box(Fraction(0), Fraction(0))        # square, add, sqrt, add, div, square, one series term (3), add, mul
    for engine in (ep.Canonical(0), Hooked(0)):
        engine._atan_uncached(zero)
        assert engine.operations == 6 + 3 + 1 + 1


def recorded_call(x):
    """Run inside two nested series records of the engine; their counts are returned with the result."""
    def call(engine):
        outer, inner = ep._begin_record(engine), None
        try:
            inner = ep._begin_record(engine)
            return engine._atan_uncached(x), outer[1], inner[1]
        finally:
            for record in (inner, outer):
                if record is not None:
                    ep._end_record(record)
    return call


@pytest.mark.parametrize("level", [0, 2])
def test_nested_records_count_the_same_charges(level):
    g = 1 << ep.grid_bits(level)
    for x in (ep.Box(Fraction(0), Fraction(0)), ep.Box(Fraction(1), Fraction(1)), ep.Box(Fraction(0), Fraction(1)),
              ep.Box(Fraction(g // 3, g), Fraction(g // 3 + 12345, g)), ep.Box(Fraction(1, 1 << 70), Fraction(1, 1 << 70))):
        (kind, snapshot), (operations, _pi) = parity(level, recorded_call(x), label=x)
        assert kind == "value" and snapshot[1][1:] == ((int, repr(operations)),) * 2, x
    assert ep._FUNCTION_RECORDS == {}


def test_public_atan_and_atan2_with_signed_and_straddling_arguments_match():
    h, q = Fraction(1, 2), Fraction(1, 4)
    calls = [lambda e: e.atan(ep.Box(-h, q)), lambda e: e.atan(ep.Box(-1, 1)), lambda e: e.atan(ep.Box(-1, 0)),
             lambda e: e.atan(-q), lambda e: e.atan(ep.Box(0, 1)), lambda e: e.atan(1), lambda e: e.atan(0),
             lambda e: e.atan2(Fraction(1, 3), h), lambda e: e.atan2(ep.Box(-q, h), Fraction(3, 2)),
             lambda e: e.atan2(ep.Box(q, h), ep.Box(h, 1)), lambda e: e.atan2(Fraction(-1, 3), Fraction(2, 3)),
             lambda e: e.atan2(ep.Box(-q, q), 1), lambda e: e.atan2(h, ep.Box(q, 3 * q))]
    kinds = set()
    for index, call in enumerate(calls):
        kinds.add(parity(0, call, label=index)[0][0])
    assert kinds == {"value"}


def test_exhaustion_stops_at_the_same_operation_for_every_cutoff_of_the_terminal_branch():
    g = 1 << ep.grid_bits(0)
    for x in (ep.Box(Fraction(0), Fraction(0)), ep.Box(Fraction(1, 1 << 70), Fraction(1, 1 << 70)),     # zero, tiny
              ep.Box(Fraction(g // 3, g), Fraction(g // 3 + 12345, g))):                                  # ordinary
        probe = Hooked(0)
        terminal_call(x)(probe)
        for remaining in range(probe.operations + 2):
            parity(0, terminal_call(x), ep._MAX_OPERATIONS - remaining, label=(x, remaining))
    for x in (ep.Box(Fraction(1), Fraction(1)), ep.Box(Fraction(0), Fraction(1))):                      # unit, wide
        probe = Hooked(0)
        terminal_call(x)(probe)
        total = probe.operations
        for remaining in sorted(set(range(14)) | set(range(max(total - 14, 0), total + 2))):            # both ends of the run
            parity(0, terminal_call(x), ep._MAX_OPERATIONS - remaining, label=(x, remaining))


@pytest.mark.parametrize("level", [0, 3])
def test_random_grid_arguments_match_the_original_body(level):
    rng = random.Random(20261221 + 13 * level)
    g = 1 << ep.grid_bits(level)
    for _ in range(14):
        a, b = sorted((rng.randint(0, g) >> rng.randint(0, 70), rng.randint(0, g) >> rng.randint(0, 70)))
        x = ep.Box(Fraction(a, g), Fraction(b, g))
        parity(level, terminal_call(x), label=x)


def test_the_integer_branch_is_taken_only_for_native_engines_and_grid_boxes(fresh, monkeypatch):
    m, calls = fresh, []
    for name in ("_atan_terminal_on_grid", "_square_outward", "_div_outward", "_mul_outward"):
        original = getattr(m, name)
        monkeypatch.setattr(m, name, lambda *args, original=original, name=name: calls.append(name) or original(*args))
    grid_box = m.Box(Fraction(1, 4), Fraction(1, 2))
    expected = outcome(lambda: make_hooked(m)(0)._atan_uncached(grid_box), m)
    assert calls == [] and expected[0] == "value"                       # the original statements: no integer helper
    assert outcome(lambda: m.Canonical(0)._atan_uncached(grid_box), m) == expected
    assert calls == ["_atan_terminal_on_grid", "_mul_outward"]          # one integer chain, then the original final mul
    del calls[:]
    off_grid = m.Box(Fraction(1, 5), Fraction(1, 3))
    assert (outcome(lambda: m.Canonical(0)._atan_uncached(off_grid), m)
            == outcome(lambda: make_hooked(m)(0)._atan_uncached(off_grid), m))
    assert "_atan_terminal_on_grid" not in calls and "_square_outward" in calls and "_div_outward" in calls
    del calls[:]
    for engine in (make_engine(0, 0, m.Canonical), make_engine(0, 1 << 3, m.Canonical)):        # invalid / foreign grids
        assert outcome(lambda: engine._atan_uncached(grid_box), m)[0] in ("value", "error")
    assert "_atan_terminal_on_grid" not in calls


@pytest.mark.parametrize("install", ["subclass", "instance", "class"])
@pytest.mark.parametrize("name", ["square", "add", "sqrt", "div", "mul"])
def test_replaced_primitives_are_called_by_every_original_step_of_the_branch(name, install, monkeypatch):
    x = ep.Box(Fraction(1, 4), Fraction(1, 2))
    oracle = Hooked(0)
    expected = outcome(lambda: oracle._atan_uncached(x)), state(oracle)
    calls = []
    real = getattr(ep.Canonical, name)

    def hook(self, *args):
        calls.append(name)
        return real(self, *args)

    if install == "subclass":
        engine = type("Sub", (ep.Canonical,), {name: hook})(0)
    elif install == "instance":
        engine = ep.Canonical(0)
        setattr(engine, name, lambda *args: hook(engine, *args))
    else:
        monkeypatch.setattr(ep.Canonical, name, hook)
        engine = ep.Canonical(0)
    assert (outcome(lambda: engine._atan_uncached(x)), state(engine)) == expected
    if name in ("square", "sqrt"):
        assert len(calls) == (2 if name == "square" else 1)          # the chain's square, then the series' own
    else:
        assert len(calls) > 3


def test_a_primitive_replacement_that_changes_the_result_is_honoured():
    def widen(self, a):
        box = ep.Canonical.sqrt(self, a)
        return ep.Box(box.lo - Fraction(1, 1 << 20), box.hi + Fraction(1, 1 << 20))      # a grid multiple, visible in the result

    x = ep.Box(Fraction(1, 4), Fraction(1, 2))
    plain = outcome(lambda: ep.Canonical(0)._atan_uncached(x))
    results = []
    for engine in (type("Wide", (ep.Canonical,), {"sqrt": widen})(0), type("WideHooked", (Hooked,), {"sqrt": widen})(0)):
        results.append((outcome(lambda: engine._atan_uncached(x)), state(engine)))
    instance = ep.Canonical(0)
    instance.sqrt = lambda a: widen(instance, a)
    results.append((outcome(lambda: instance._atan_uncached(x)), state(instance)))
    assert results[0] == results[1] == results[2] and results[0][0] != plain


def test_every_charge_goes_through_the_replaced_charge_in_the_original_order():
    class Recording(ep.Canonical):
        def __init__(self, level):
            self.calls = []
            super().__init__(level)

        def square(self, a):
            self.calls.append("square")
            return super().square(a)

        def add(self, a, b):
            self.calls.append("add")
            return super().add(a, b)

        def sqrt(self, a):
            self.calls.append("sqrt")
            return super().sqrt(a)

        def div(self, a, b):
            self.calls.append("div")
            return super().div(a, b)

        def mul(self, a, b):
            self.calls.append("mul")
            return super().mul(a, b)

    x = ep.Box(Fraction(1, 4), Fraction(1, 2))
    engine, native = Recording(0), ep.Canonical(0)
    engine._atan_uncached(x)
    native._atan_uncached(x)
    assert engine.calls[:6] == ["square", "add", "sqrt", "add", "div", "square"] and engine.calls[-2:] == ["add", "mul"]
    assert engine.operations == native.operations == len(engine.calls)


@pytest.mark.parametrize("name", ["__add__", "__mul__", "__truediv__", "__le__", "__lt__", "__pow__"])
def test_patched_fraction_operations_are_seen_by_the_terminal_branch(name, monkeypatch):
    original, calls, counts = getattr(Fraction, name), [], []
    monkeypatch.setattr(Fraction, name, lambda self, other: calls.append(name) or original(self, other))
    x = ep.Box(Fraction(1, 4), Fraction(1, 2))
    for cls in (ep.Canonical, Hooked):
        del calls[:]
        engine = cls(0)
        assert outcome(lambda: engine._atan_uncached(x))[0] == "value"
        counts.append((len(calls), engine.operations))
    assert counts[0] == counts[1] and counts[0][0] > 0


@pytest.mark.parametrize("allowed", range(6))
def test_terminal_branch_charges_each_integer_step_before_computing_it(allowed, monkeypatch):
    # ``allowed`` charges succeed and the next one exhausts the budget: math.isqrt (the third step) may only
    # run once the sqrt charge has succeeded, as in the original ``sqrt`` primitive.
    isqrt_calls, real = [], math.isqrt
    monkeypatch.setattr(ep.math, "isqrt", lambda value: isqrt_calls.append(value) or real(value))
    engine = ep.Canonical(0)
    engine.operations = ep._MAX_OPERATIONS - allowed
    half = engine.grid // 2
    with pytest.raises(ep._BudgetExhausted):
        ep._atan_terminal_on_grid(engine, half, half)
    assert engine.operations == ep._MAX_OPERATIONS + 1
    assert len(isqrt_calls) == (2 if allowed >= 3 else 0)


def test_terminal_branch_interleaves_charges_and_isqrt_in_the_original_order(monkeypatch):
    engine = Tracing(0)
    real = math.isqrt
    monkeypatch.setattr(ep.math, "isqrt", lambda value: engine.events.append("isqrt") or real(value))
    engine.operations = ep._MAX_OPERATIONS - 6          # the six chain charges succeed, the series' first one fails
    half = engine.grid // 2
    with pytest.raises(ep._BudgetExhausted):
        ep._atan_terminal_on_grid(engine, half, half)
    assert engine.events == ["charge"] * 3 + ["isqrt"] * 2 + ["charge"] * 4


def test_terminal_branch_refuses_before_any_charge_outside_the_unit_interval():
    engine = ep.Canonical(0)
    g = engine.grid
    for xl, xh in ((-1, 1), (1, 0), (0, g + 1)):
        assert ep._atan_terminal_on_grid(engine, xl, xh) is None
    assert engine.operations == 0


def test_changed_engine_state_matches_the_original_body():
    x = ep.Box(Fraction(1, 4), Fraction(3, 4))
    for decorate in ("precision", "memo", "foreign", "operations"):
        actual, oracle = ep.Canonical(1), Hooked(1)
        for engine in (actual, oracle):
            if decorate == "precision":
                engine.bits += 3
                engine.grid *= 8
            elif decorate == "memo":
                engine._num_memo, engine._num_alive = {}, []         # admitted: the integer branch runs
            elif decorate == "foreign":
                engine.extra = 1                                     # a name no admitted engine carries: original route
            else:
                engine.operations = 7
        assert (outcome(lambda: actual._atan_uncached(x)), state(actual)) == (outcome(lambda: oracle._atan_uncached(x)),
                                                                              state(oracle)), decorate


def test_odd_arguments_run_the_original_body():
    odd = [ep.Box(weird_fraction(1, 4), weird_fraction(1, 2)), ep.Box(weird_fraction(0, 1), Fraction(1, 2)),
           ep.Box(Fraction(1, 4), 0.5), ep.Box(0, 1), "1/2", True, None, ep.Box(Fraction(1), Fraction(0))]
    for argument in odd:
        actual, oracle = ep.Canonical(0), Hooked(0)
        assert (outcome(lambda: actual._atan_uncached(argument)), state(actual)) == (
            outcome(lambda: oracle._atan_uncached(argument)), state(oracle)), argument
