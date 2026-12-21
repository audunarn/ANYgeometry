"""Differential tests of the integer-grid kernel of ``_Branch.abc_boxes`` against the original formula.

``reference_abc`` restates the original statements of ``abc_boxes`` (public ``engine.box/add/mul`` calls only).
Every case compares, between the production method and the reference on equal fresh engines: the result with the
classes, normalized integer parts and the endpoint alias of every Box, or the type and message of the exception;
the operation count of the engine; and the charges seen by nested series records (``_begin_record``), which
count one per ``_charge`` in order. Inputs the kernel must not admit (off-grid or reversed boxes, subclasses,
numpy-valued Fractions, floats, custom collections, engine subclasses, instance and class hooks) must give the
reference result, the reference charges and the reference call sequence. The positive tests assert that the
kernel is the route taken (``_grid_form``), so a silent fallback cannot pass them.
"""
import random
from fractions import Fraction as F

import numpy as np
import pytest

import anygeometry.exact_predicates as predicates
import anygeometry.r4_legacy_member_support as support
from anygeometry.errors import GeometryError
from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted


@pytest.fixture(autouse=True)
def native_classes(monkeypatch):
    """An earlier test may legitimately have added ``__slotnames__`` (copy / pickle of a Box or an engine) to
    a native class namespace, which makes the gates decline the fast routes for the rest of the session: hide
    exactly that cache entry for this test (Python rebuilds it on demand) so the positive tests see the native
    classes. The removal is scoped by ``monkeypatch``: the entry is put back at teardown, so no class
    dictionary of a warmed session is changed by this module."""
    for cls, original in ((Box, predicates._NATIVE_BOX_NAMESPACE), (F, predicates._NATIVE_FRACTION_NAMESPACE),
                          (Canonical, predicates._NATIVE_CANONICAL_NAMESPACE)):
        if "__slotnames__" in vars(cls) and "__slotnames__" not in {name for name, _ in original}:
            monkeypatch.delattr(cls, "__slotnames__")
    assert predicates._native_values()


def reference_abc(engine, form, p, d):
    m, l, c = form

    def bilinear(u, v):
        total = engine.box(F(0))
        for i in range(3):
            for j in range(3):
                if m[i][j]:
                    total = engine.add(total, engine.mul(m[i][j], engine.mul(u[i], v[j])))
        return total

    def linear(u):
        total = engine.box(F(0))
        for i in range(3):
            if l[i]:
                total = engine.add(total, engine.mul(l[i], u[i]))
        return total
    return (bilinear(d, d), engine.mul(2, engine.add(bilinear(p, d), linear(d))),
            engine.add(engine.add(bilinear(p, p), engine.mul(2, linear(p))), c))


def production(engine, form, p, d):
    return support._Branch.abc_boxes(None, engine, form, p, d)


def snap(value):
    if type(value) is Box:
        return "Box", snap(value.lo), snap(value.hi), value.lo is value.hi
    if type(value) is F:
        return "F", value.numerator, value.denominator, type(value.numerator), type(value.denominator)
    if type(value) is tuple:
        return "tuple", tuple(snap(item) for item in value)
    return type(value), value


def observed(kernel, engine, form, p, d, start=0, depth=2):
    """Outcome, engine operations and the charge counts of ``depth`` nested series records of one call."""
    try:
        engine.operations = start
    except AttributeError:                      # not an engine at all (a refusal test); nothing to preset
        pass
    stack = [predicates._begin_record(engine) for _ in range(depth)]
    try:
        try:
            outcome = "ok", snap(kernel(engine, form, p, d))
        except Exception as error:
            outcome = "raised", type(error), str(error)
    finally:
        for record in reversed(stack):              # innermost first, each with its own record, as the callers do
            predicates._end_record(record)
    assert not predicates._FUNCTION_RECORDS
    return outcome, getattr(engine, "operations", None), [record[1] for record in stack]


def compare(form, p, d, level=0, start=0, fast=None):
    """Production against reference on equal engines; returns the common observation."""
    engines = Canonical(level), Canonical(level)
    got = observed(production, engines[0], form, p, d, start)
    want = observed(reference_abc, engines[1], form, p, d, start)
    assert got == want
    assert predicates._FUNCTION_RECORDS == {}
    taken = support._grid_form(Canonical(level), form, p, d) is not None
    if fast is not None:
        assert taken is fast
    return got


def on_grid(rng, spread=2**10):
    e = rng.randint(0, 80)
    lo = F(rng.randint(-spread, spread), 2**e)
    kind = rng.randrange(4)
    if kind == 0:
        return Box(lo, lo)
    if kind == 1:
        return Box(lo, F(lo.numerator, lo.denominator))
    return Box(lo, lo + F(rng.randint(0, spread), 2**rng.randint(0, 80)))


def coefficient(rng):
    kind = rng.randrange(6)
    if kind == 0:
        return F(0)
    if kind == 1:
        return 0
    if kind == 2:
        return rng.randint(-5, 5)
    return F(rng.randint(-40, 40), rng.randint(1, 13))


def random_case(rng):
    m = [[coefficient(rng) for _ in range(3)] for _ in range(3)]
    if rng.random() < 0.3:
        m = tuple(tuple(row) for row in m)
    l = [coefficient(rng) for _ in range(3)]
    c = coefficient(rng)
    if c == 0 and rng.random() < 0.5:
        c = F(-3, 7)
    p = [on_grid(rng) for _ in range(3)]
    d = [on_grid(rng) for _ in range(3)]
    return (m, tuple(l), c) if rng.random() < 0.5 else [m, l, c], (p if rng.random() < 0.8 else tuple(p)), d


P = [Box(F(-3, 2), F(5, 4)), Box(F(7, 8), F(7, 8)), Box(F(-1, 16), F(9, 32))]
D = [Box(F(1, 4), F(3, 8)), Box(F(-5, 2), F(-9, 4)), Box(F(-1, 2**70), F(1, 2**75))]
FORM = ([[F(-7, 3), 0, F(5, 2)], [F(1, 3), F(-1), 2], [0, F(0), F(-9, 7)]], (F(-1, 3), 0, F(2, 5)), F(-5, 11))


# ------------------------------------------------------------------------------------------ positive: the kernel

def test_matches_original_on_random_grid_inputs():
    rng = random.Random(20261221)
    for _ in range(150):
        form, p, d = random_case(rng)
        got = compare(form, p, d, level=rng.choice((0, 0, 1, 2)), fast=True)
        assert got[0][0] == "ok"


def test_mixed_signs_rational_coefficients_and_charge_count():
    got = compare(FORM, P, D, fast=True)
    assert got[0][0] == "ok" and got[1] == got[2][0] == got[2][1] > 50
    boxes = got[0][1][1]
    assert all(entry[0] == "Box" for entry in boxes)


def test_every_sign_pattern_of_one_coefficient():
    # one nonzero coefficient at a time, positive and negative, over boxes of each sign and straddling zero
    boxes = [Box(F(1, 4), F(3, 4)), Box(F(-3, 4), F(-1, 4)), Box(F(-1, 4), F(1, 2)), Box(F(0), F(0)),
             Box(F(-1, 2**80), F(1, 2**80))]
    for sign in (1, -1):
        for coefficient_value in (F(sign, 3), sign * 2, F(5 * sign, 7)):
            for k in range(9):
                m = [[0] * 3 for _ in range(3)]
                m[k // 3][k % 3] = coefficient_value
                for p in (boxes[:3], boxes[2:5], boxes[1:4]):
                    for d in (boxes[:3], boxes[2:5]):
                        compare((m, (coefficient_value, 0, 0), F(sign, 5)), p, d, fast=True)


def test_all_zero_form_returns_the_point_boxes_of_the_original():
    for m, l, c in (([[0] * 3] * 3, (0, 0, 0), 0), ([[F(0)] * 3] * 3, [F(0)] * 3, F(0)),
                    ([[F(0)] * 3] * 3, (0, F(0), 0), F(3, 8))):
        got = compare((m, l, c), P, D, fast=True)
        assert got[0][0] == "ok"
    # the untouched initial sum is the one Box whose endpoints are the same object
    assert compare(([[0] * 3] * 3, (0, 0, 0), 0), P, D)[0][1][1][0][3] is True


def test_partial_grid_levels_and_off_grid_or_reversed_boxes():
    fine = [Box(F(1, 2**100), F(3, 2**100)), Box(F(-1, 2), F(1, 2)), Box(F(2), F(2))]
    compare(FORM, fine, D, level=0, fast=False)                 # 2**-100 is off the level-0 grid (2**-80)
    compare(FORM, fine, D, level=1, fast=True)                  # and on the level-1 grid (2**-112)
    compare(FORM, fine, D, level=2, fast=True)
    third = [P[0], Box(F(1, 3), F(1, 3)), P[2]]
    compare(FORM, third, D, fast=False)                         # one off-grid box of the six
    compare(FORM, P, [D[0], D[1], Box(F(1, 7), F(2, 7))], fast=False)
    reversed_box = [P[0], Box(F(1, 2), F(-1, 2)), P[2]]
    compare(FORM, reversed_box, D, fast=False)
    compare(FORM, P, [Box(F(1, 4), F(0)), D[1], D[2]], fast=False)
    compare(FORM, [Box(F(0), F(0))] * 3, [Box(F(0), F(0))] * 3, fast=True)


def test_integer_and_off_grid_form_parts_stay_on_the_kernel():
    # the form may be anything exactly rational (int or Fraction); only p and d must sit on the grid
    big = F(10**40 + 1, 3 * 10**20)
    compare(([[big, -big, 1], [2, F(1, 10**30), F(-1, 10**30)], [7, 0, big]], (big, 1, -2), -big), P, D, fast=True)
    compare(([[1, 2, 3], [4, 5, 6], [7, 8, 9]], (1, 2, 3), 4), P, D, fast=True)
    compare(([[1, 2, 3], [4, 5, 6], [7, 8, 9]], (1, 2, 3), 4), tuple(P), tuple(D), fast=True)


def test_real_method_runs_the_kernel_only_on_a_grid_form_hit(monkeypatch):
    calls = []
    original = support._abc_on_grid

    def spy(engine, *grid):
        calls.append(engine)
        return original(engine, *grid)
    monkeypatch.setattr(support, "_abc_on_grid", spy)
    fine = [Box(F(1, 2**100), F(3, 2**100)), P[1], P[2]]         # off the level-0 grid: refused before the kernel
    for p, hit in ((P, True), (fine, False)):
        calls.clear()
        engine = Canonical(0)
        assert (support._grid_form(engine, FORM, p, D) is not None) is hit
        got = observed(production, engine, FORM, p, D)
        want = observed(reference_abc, Canonical(0), FORM, p, D)
        assert got == want
        assert calls == ([engine] if hit else [])


# ------------------------------------------------------------------------------------ budget cuts and records

def test_every_budget_cut_matches_the_original_operation_by_operation():
    total = compare(FORM, P, D, fast=True)[1]
    assert total > 50
    for k in range(total + 1):
        got = compare(FORM, P, D, start=predicates._MAX_OPERATIONS - k)
        assert got[0][0] == ("raised" if k < total else "ok")
        if k < total:
            assert got[0][1] is _BudgetExhausted and got[1] == predicates._MAX_OPERATIONS + 1


def test_budget_cuts_with_skipped_coefficients_and_zero_sums():
    sparse = ([[0, F(1, 3), 0], [0, 0, 0], [0, 0, -2]], (0, 0, F(3, 2)), F(1, 9))
    total = compare(sparse, P, D, fast=True)[1]
    for k in range(total + 1):
        compare(sparse, P, D, start=predicates._MAX_OPERATIONS - k)
    empty = ([[0] * 3] * 3, (0, 0, 0), 0)
    total = compare(empty, P, D, fast=True)[1]
    assert total == 5                                            # add, mul(2); mul(2), add, add of c
    for k in range(total + 1):
        compare(empty, P, D, start=predicates._MAX_OPERATIONS - k)


def test_nested_records_count_every_charge_in_order():
    engine = Canonical(0)
    got = observed(production, engine, FORM, P, D, depth=3)
    want = observed(reference_abc, Canonical(0), FORM, P, D, depth=3)
    assert got == want and got[2] == [engine.operations] * 3
    # a cut inside a nested record: every open record has seen the k charges that succeeded; the refused
    # charge raises before it is counted
    for k in (0, 1, 5, 17, 40):
        start = predicates._MAX_OPERATIONS - k
        got = observed(production, Canonical(0), FORM, P, D, start=start, depth=3)
        assert got == observed(reference_abc, Canonical(0), FORM, P, D, start=start, depth=3)
        assert got[2] == [k] * 3 and got[0][0] == "raised"


# ----------------------------------------------------------------------------------- refusals and malformed input

def test_refusals_keep_charges_and_exceptions():
    bad_values = (True, "x", float("nan"), float("inf"), None)
    for bad in bad_values:
        for place in range(4):
            m = [[F(1, 3), F(2), 0], [0, 1, F(-1, 2)], [2, 0, 1]]
            l, c = [F(1, 2), 0, 1], F(1, 3)
            if place == 0:
                m[1][2] = bad
            elif place == 1:
                l[2] = bad
            elif place == 2:
                c = bad
            else:
                m[0][0] = bad
            got = compare((m, l, c), P, D, fast=False)
            if bad is not None or place == 2:              # a falsy coefficient is skipped; a bad c is converted
                assert got[0][0] == "raised" and got[0][1] is GeometryError
            else:
                assert got[0][0] == "ok"


def test_floats_and_numpy_scalars_use_the_original_conversions():
    for value in (0.5, -0.25, 3.0, np.float64(0.75), np.int64(2), np.float32(-1.5)):
        m = [[value, 0, F(1, 3)], [0, 1, 0], [0, 0, F(-2, 3)]]
        compare((m, (value, 0, 1), F(1, 2)), P, D, fast=False)
        compare((m, (1, 0, 1), value), P, D, fast=False)
    compare(([[0.0] * 3] * 3, (0.0, 0.0, 0.0), 0.0), P, D, fast=False)


def test_numpy_valued_fraction_components_are_declined():
    odd = F(np.int64(3), np.int64(2))
    if type(odd.numerator) is int:
        pytest.skip("this Python normalizes numpy integers to int")
    m = [[odd, 0, F(1, 3)], [0, F(1, 2), 0], [0, 0, 1]]
    compare((m, (1, 0, 1), F(1, 2)), P, D, fast=False)
    compare((m, (odd, 0, 1), F(1, 2)), P, D, fast=False)
    compare(([[1, 0, 0]] * 3, (1, 0, 1), odd), P, D, fast=False)
    numpy_box = [Box(F(np.int64(1), np.int64(2)), F(np.int64(3), np.int64(2))), P[1], P[2]]
    compare(FORM, numpy_box, D, fast=False)
    compare(FORM, P, numpy_box, fast=False)


def test_malformed_inputs_run_the_original_statements():
    # wrong sizes, wrong types and missing parts: same exception, same charges before it
    cases = [(FORM, P[:2], D), (FORM, P, D[:2]), (FORM, P + [P[0]], D), (FORM, None, D), (FORM, P, None),
             (FORM[:2], P, D), (FORM + (1,), P, D), (None, P, D),
             (([[1, 2, 3], [4, 5, 6]], FORM[1], FORM[2]), P, D),
             (([[1, 2, 3], [4, 5, 6], [7, 8]], FORM[1], FORM[2]), P, D),
             (([[1, 2, 3], [4, 5, 6], [7, 8, 9]], (1, 2), 3), P, D),
             (([[1, 2, 3], [4, 5, 6], [7, 8, 9]], (1, 2, 3), None), P, D),
             (([[1, 2, 3], [4, 5, 6], [7, 8, 9]], (1, 2, 3), 4), [P[0], 1, P[2]], D),
             (([[1, 2, 3], [4, 5, 6], [7, 8, 9]], (1, 2, 3), 4), [P[0], 0.5, P[2]], D),
             (([[1, 2, 3], [4, 5, 6], [7, 8, 9]], (1, 2, 3), 4), [P[0], "p", P[2]], D)]
    for form, p, d in cases:
        compare(form, p, d, fast=False)


def test_unsupported_scalar_and_box_subclasses_are_declined():
    class Frac(F):
        pass

    class Int(int):
        pass

    class Sub(Box):
        pass
    sub = Sub(F(1, 4), F(1, 2))
    compare(([[Frac(1, 3), 0, 0], [0, 1, 0], [0, 0, 1]], (1, 0, 0), 1), P, D, fast=False)
    compare(([[Int(2), 0, 0], [0, 1, 0], [0, 0, 1]], (1, 0, 0), 1), P, D, fast=False)
    compare(([[1, 0, 0], [0, 1, 0], [0, 0, 1]], (Frac(1, 2), 0, 0), 1), P, D, fast=False)
    compare(([[1, 0, 0], [0, 1, 0], [0, 0, 1]], (1, 0, 0), Frac(1, 5)), P, D, fast=False)
    compare(([[1, 0, 0], [0, 1, 0], [0, 0, 1]], (1, 0, 0), Int(3)), P, D, fast=False)
    compare(FORM, [sub, P[1], P[2]], D, fast=False)
    compare(FORM, P, [D[0], sub, D[2]], fast=False)
    compare(FORM, [Box(Frac(1, 4), Frac(1, 2)), P[1], P[2]], D, fast=False)


def test_custom_collections_are_indexed_exactly_as_the_original_does():
    def logged(items, log, tag):
        class Seq:
            def __len__(self):
                log.append((tag, "len"))
                return len(items)

            def __getitem__(self, index):
                log.append((tag, index))
                return items[index]

            def __iter__(self):
                log.append((tag, "iter"))
                return iter(items)
        return Seq()

    def run(kernel):
        log = []
        form = (logged([logged(row, log, f"m{i}") for i, row in enumerate(FORM[0])], log, "m"),
                logged(list(FORM[1]), log, "l"), FORM[2])
        engine = Canonical(0)
        result = observed(kernel, engine, form, logged(P, log, "p"), logged(D, log, "d"))
        return result, log
    got, want = run(production), run(reference_abc)
    assert got == want
    assert got[1]
    log = []
    assert support._grid_form(Canonical(0), (logged(list(FORM[0]), log, "m"), FORM[1], FORM[2]), P, D) is None
    assert support._grid_form(Canonical(0), FORM, logged(P, log, "p"), D) is None
    assert log == []                                            # the gate runs none of their code


# ------------------------------------------------------------------------------------------ engines and hooks

def test_engine_subclass_overrides_are_called_as_in_the_original():
    class Logged(Canonical):
        def __init__(self, level, log):
            super().__init__(level)
            self.log = log

        def mul(self, a, b):
            self.log.append(("mul", repr(a), repr(b)))
            return super().mul(a, b)

        def add(self, a, b):
            self.log.append(("add", repr(a), repr(b)))
            return super().add(a, b)

        def box(self, value, hi=None):
            self.log.append(("box", repr(value)))
            return super().box(value, hi)

    def run(kernel, start=0):
        log = []
        engine = Logged(0, log)
        assert support._grid_form(engine, FORM, P, D) is None
        return observed(kernel, engine, FORM, P, D, start), log
    got, want = run(production), run(reference_abc)
    assert got == want and len(got[1]) > 100
    cut = predicates._MAX_OPERATIONS - 9
    assert run(production, cut) == run(reference_abc, cut)


def test_instance_hooks_decline_and_are_called_as_in_the_original():
    def with_hook(name):
        log = []
        engine = Canonical(0)
        original = getattr(engine, name)

        def hook(*args):
            log.append((name, repr(args)))
            return original(*args)
        setattr(engine, name, hook)
        return engine, log
    for name in ("_charge", "mul", "add", "box", "_round"):
        fast_engine, fast_log = with_hook(name)
        assert support._grid_form(fast_engine, FORM, P, D) is None
        slow_engine, slow_log = with_hook(name)
        got = observed(production, fast_engine, FORM, P, D)
        want = observed(reference_abc, slow_engine, FORM, P, D)
        assert got == want and fast_log == slow_log and fast_log


def test_class_level_replacement_is_declined(monkeypatch):
    log = []
    original = Canonical.add

    def add(self, a, b):
        log.append("add")
        return original(self, a, b)
    monkeypatch.setattr(Canonical, "add", add)
    assert support._grid_form(Canonical(0), FORM, P, D) is None
    got = observed(production, Canonical(0), FORM, P, D)
    mid = list(log)
    want = observed(reference_abc, Canonical(0), FORM, P, D)
    assert got == want and mid and log == mid * 2


def test_engine_with_foreign_state_or_type_is_declined():
    engine = Canonical(0)
    engine.extra = 1                                             # not the engine state of the exact reuse gates
    assert support._grid_form(engine, FORM, P, D) is None
    compare_engine = Canonical(0)
    compare_engine.extra = 1
    assert (observed(production, engine, FORM, P, D)
            == observed(reference_abc, compare_engine, FORM, P, D))
    for engine in (None, object(), 5):
        assert support._grid_form(engine, FORM, P, D) is None
        assert observed(production, engine, FORM, P, D) == observed(reference_abc, engine, FORM, P, D)
