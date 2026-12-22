"""Differential tests of the integer chart projection in ``_Span._published`` (``r4_angular_loop._published_point``).

The oracle is the unmodified ``r4_trim_membership._local_point`` followed by ``_hull``. Results are compared with their
classes and normalized integer parts, and with the type and message of any exception. A call of the original
``_linear`` is detected with a profile hook (not a patched name, which the fast path would itself decline), so the
tests also show which route ran: plain native charts and boxes take the integer route (no ``_linear`` call), every
other representation and every replaced name takes the original route (three ``_linear`` calls, as the oracle).
"""
import copyreg
import random
import sys
from fractions import Fraction as F
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

import anygeometry.exact_predicates as predicates
import anygeometry.r4_angular_loop as loop
import anygeometry.r4_published_span as published
import anygeometry.r4_trim_membership as trim
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_predicates import Box
from anygeometry.r4_default_ordering import StoredChart

LINEAR_CODE = trim._linear.__code__


@pytest.fixture(autouse=True)
def native_classes(monkeypatch):
    """An earlier test, or a planner capture, may legitimately have added ``__slotnames__`` (copy / pickle of a Box
    or a Fraction) to a native class namespace, which makes the gates decline the integer route for the rest of the
    session: hide exactly that cache entry for this test (Python rebuilds it on demand) so the positive tests see the
    native classes and exercise the kernel. The removal is scoped by ``monkeypatch``: the entry is put back at
    teardown, so no class dictionary of a warmed session is changed by this module. The production gate is untouched."""
    for cls, original in ((Box, predicates._NATIVE_BOX_NAMESPACE), (F, predicates._NATIVE_FRACTION_NAMESPACE)):
        if "__slotnames__" in vars(cls) and "__slotnames__" not in {name for name, _ in original}:
            monkeypatch.delattr(cls, "__slotnames__")
    assert predicates._native_values()
    assert loop._native_subtraction()
POINT = (Box(F(-1), F(1)), Box(F(-1, 3), F(5, 7)), Box(F(0), F(0)))
PARAMETER = Box(F(0), F(1))


def snap(value):
    if type(value) is tuple:
        return ("tuple", *map(snap, value))
    if isinstance(value, Box):
        return type(value), snap(value.lo), snap(value.hi)
    if isinstance(value, F):
        return type(value), value.numerator, value.denominator, type(value.numerator), type(value.denominator)
    return type(value), value


def outcome(function, *args):
    try:
        return "ok", snap(function(*args))
    except Exception as error:
        return "raised", type(error), str(error)


def profiled(function, *args):
    """``(outcome, number of calls of the original _linear)`` of ``function(*args)``."""
    seen = []

    def hook(frame, event, arg):
        if event == "call" and frame.f_code is LINEAR_CODE:
            seen.append(None)

    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        result = outcome(function, *args)
    finally:
        sys.setprofile(previous)
    return result, len(seen)


def legacy(chart, world):
    return loop._hull(POINT, trim._local_point(chart, world))


ORIGINS = ((F(0),) * 3,
           (F(1, 3), F(-5, 7), F(2)),
           (F(0.1), F(-2.75), F(1e-3)),
           (F(-10**20, 3), F(0), F(10**20, 9)))
IDENTITY = ((F(1), F(0), F(0)), (F(0), F(1), F(0)), (F(0), F(0), F(1)))
ROTATION = ((F(3, 5), F(4, 5), F(0)), (F(-4, 5), F(3, 5), F(0)), (F(0), F(0), F(1)))     # off axis, not dyadic
SHEAR = ((F(2, 3), F(-1, 5), F(0)), (F(1, 7), F(3, 11), F(-2, 9)), (F(-5, 13), F(0), F(1)))   # not orthogonal
BINARY = ((F(0.6), F(-0.8), F(0)), (F(0.8), F(0.6), F(1e-5)), (F(-3e-9), F(0), F(1)))
HUGE = ((F(10**30, 7), F(-1, 10**30), F(3)), (F(0), F(-1, 3), F(5, 10**20)), (F(-7), F(11, 2), F(-1, 10**9)))
ZERO_ROW = ((F(0), F(0), F(0)), SHEAR[1], SHEAR[2])
FRAMES = (IDENTITY, ROTATION, SHEAR, BINARY, HUGE, ZERO_ROW)
INTERVALS = (Box(F(1, 3), F(1, 3)), Box(F(0), F(0)), Box(F(-2, 3), F(5, 7)), Box(F(-9, 2), F(-1, 6)),
             Box(F(1, 11), F(10**15, 3)), Box(F(0), F(1, 5)), Box(F(-1, 5), F(0)))
WORLD = (Box(F(-1, 3), F(2, 5)), Box(F(1, 7), F(1, 7)), Box(F(-5), F(-2, 9)))


def stored(origin=ORIGINS[1], frame=SHEAR):
    return StoredChart(7, None, origin, frame)


@pytest.fixture
def entry(monkeypatch):
    """Run the real ``_Span._published`` of a span whose published world range is the given one."""
    holder = []
    monkeypatch.setattr(published, "line_published_range", lambda curve, t: holder[0])

    def run(chart, world, point=POINT):
        holder[:] = [world]
        span = loop._Span(chart, (), "polynomial", source=LinePath.__new__(LinePath))
        return span._published(None, PARAMETER, point)

    return run


def test_plain_charts_match_the_original_through_the_span_entry_without_the_original_linear(entry):
    cases = [(stored(origin, frame), world) for origin in ORIGINS for frame in FRAMES
             for world in product(INTERVALS, repeat=3)]
    expected = [snap(legacy(chart, world)) for chart, world in cases]
    got = []
    result, original_calls = profiled(lambda: got.extend([entry(chart, world) for chart, world in cases]))
    assert result[0] == "ok" and original_calls == 0
    assert list(map(snap, got)) == expected


def test_random_plain_charts_match_the_original(entry):
    rng = random.Random(20261221)

    def fraction():
        return F(rng.randint(-10**6, 10**6), rng.randint(1, 10**3)) if rng.random() < .8 else F(0)

    def interval():
        low, high = sorted((fraction(), fraction()))
        return Box(low, low) if rng.random() < .15 else Box(low, high)

    cases = [(stored(tuple(fraction() for _ in range(3)), tuple(tuple(fraction() for _ in range(3)) for _ in range(3))),
              tuple(interval() for _ in range(3))) for _ in range(400)]
    expected = [snap(legacy(chart, world)) for chart, world in cases]
    got = []
    result, original_calls = profiled(lambda: got.extend([entry(chart, world) for chart, world in cases]))
    assert result[0] == "ok" and original_calls == 0
    assert list(map(snap, got)) == expected


def test_result_is_the_original_normalized_boxes_of_native_parts():
    for world in ((Box(F(0), F(0)),) * 3, WORLD, (INTERVALS[2],) * 3):
        got = loop._published_point(stored(), world)
        assert type(got) is tuple and len(got) == 3
        for box in got:
            assert type(box) is Box and type(box.lo) is F and type(box.hi) is F
            for part in (box.lo.numerator, box.lo.denominator, box.hi.numerator, box.hi.denominator):
                assert type(part) is int
        assert snap(got) == snap(trim._local_point(stored(), world))


def test_published_entry_without_a_source_or_range_keeps_the_exact_point(entry):
    assert entry(stored(), None) == POINT
    span = loop._Span(stored(), (), "polynomial")
    assert span._published(None, PARAMETER, POINT) is POINT


NUMPY_PARTS = F(1, 3)
NUMPY_PARTS._numerator, NUMPY_PARTS._denominator = np.int64(1), np.int64(3)


class SubChart(StoredChart):
    pass


class SubFraction(F):
    pass


class SubBox(Box):
    pass


ATYPICAL = {
    "subclass chart": (SubChart(7, None, ORIGINS[1], SHEAR), WORLD),
    "namespace chart": (SimpleNamespace(origin=ORIGINS[1], frame=SHEAR), WORLD),
    "no chart": (None, WORLD),
    "int origin": (stored(origin=(0, 1, 2)), WORLD),
    "float origin": (stored(origin=(0.5, -0.25, 2.0)), WORLD),
    "int frame": (stored(frame=((1, 0, 0), (0, 1, 0), (0, 0, 1))), WORLD),
    "float frame": (stored(frame=((.5, 0., 0.), (0., 1., 0.), (0., .25, 1.))), WORLD),
    "fraction subclass in origin": (stored(origin=(SubFraction(1, 3), F(0), F(1))), WORLD),
    "numpy parts in origin": (stored(origin=(NUMPY_PARTS, F(0), F(1))), WORLD),
    "numpy parts in frame": (stored(frame=((NUMPY_PARTS, F(0), F(0)), SHEAR[1], SHEAR[2])), WORLD),
    "list origin": (stored(origin=list(ORIGINS[1])), WORLD),
    "list frame": (stored(frame=list(SHEAR)), WORLD),
    "list frame row": (stored(frame=(list(SHEAR[0]), SHEAR[1], SHEAR[2])), WORLD),
    "short frame row": (stored(frame=(SHEAR[0][:2], SHEAR[1], SHEAR[2])), WORLD),
    "long origin": (stored(origin=ORIGINS[1] + (F(1),)), WORLD),
    "world list": (stored(), list(WORLD)),
    "world short": (stored(), WORLD[:2]),
    "box subclass": (stored(), (SubBox(F(0), F(1)), WORLD[1], WORLD[2])),
    "reversed box": (stored(), (Box(F(2), F(-1)), WORLD[1], WORLD[2])),
    "float box": (stored(), (Box(0.5, 1.5), WORLD[1], WORLD[2])),
    "int box": (stored(), (Box(0, 1), WORLD[1], WORLD[2])),
    "fraction subclass bound": (stored(), (Box(SubFraction(1, 3), F(1)), WORLD[1], WORLD[2])),
    "numpy parts bound": (stored(), (Box(NUMPY_PARTS, F(1)), WORLD[1], WORLD[2])),
    "not a box": (stored(), (WORLD[0], WORLD[1], (F(0), F(1)))),
}


@pytest.mark.parametrize("name", sorted(ATYPICAL))
def test_atypical_representations_take_the_original_route(name):
    chart, world = ATYPICAL[name]
    expected = profiled(trim._local_point, chart, world)
    # Equal outcome and equal number of original ``_linear`` calls: the integer route would make none where the
    # original makes some, and would return a result where the original raises.
    assert profiled(loop._published_point, chart, world) == expected


def test_hulled_entry_of_atypical_cases_matches_the_original(entry):
    for name, (chart, world) in sorted(ATYPICAL.items()):
        assert outcome(entry, chart, world) == outcome(legacy, chart, world), name


def test_a_live_chart_and_box_are_read_at_every_call():
    chart, world = stored(), (Box(F(-1, 3), F(2, 5)), Box(F(1, 7), F(1, 7)), Box(F(-5), F(-2, 9)))
    seen = [snap(loop._published_point(chart, world))]
    object.__setattr__(chart, "origin", ORIGINS[2])
    seen.append(snap(loop._published_point(chart, world)))
    object.__setattr__(chart, "frame", ROTATION)
    seen.append(snap(loop._published_point(chart, world)))
    object.__setattr__(world[0], "hi", F(9, 4))
    object.__setattr__(world[1], "lo", F(-1, 7))
    seen.append(snap(loop._published_point(chart, world)))
    assert len(set(seen)) == 4
    assert seen[-1] == snap(trim._local_point(chart, world))
    object.__setattr__(chart, "frame", [list(row) for row in ROTATION])        # no longer plain: original route
    assert profiled(loop._published_point, chart, world) == profiled(trim._local_point, chart, world)
    object.__setattr__(chart, "frame", ROTATION)
    object.__setattr__(world[2], "lo", 1.5)                                    # an unplain bound: original route
    assert profiled(loop._published_point, chart, world) == profiled(trim._local_point, chart, world)


def test_a_replaced_linear_is_honored(monkeypatch):
    calls = []
    original = trim._linear

    def spy(values, factors):
        calls.append(None)
        return original(values, factors)

    monkeypatch.setattr(trim, "_linear", spy)
    got = loop._published_point(stored(), WORLD)
    assert len(calls) == 3 and snap(got) == snap(trim._local_point(stored(), WORLD))


def test_a_replaced_local_point_is_honored(monkeypatch):
    calls = []
    original = loop._local_point

    def spy(chart, world):
        calls.append(world)
        return original(chart, world)

    monkeypatch.setattr(loop, "_local_point", spy)
    assert snap(loop._published_point(stored(), WORLD)) == snap(trim._local_point(stored(), WORLD))
    assert calls == [WORLD]


def test_replaced_value_classes_and_names_take_the_original_route(monkeypatch):
    chart, expected = stored(), snap(trim._local_point(stored(), WORLD))
    hits = []
    multiply = F.__mul__

    def counting(a, b):
        hits.append(None)
        return multiply(a, b)

    with monkeypatch.context() as patch:
        patch.setattr(F, "__mul__", counting)
        got = profiled(loop._published_point, chart, WORLD)
        assert got == (("ok", expected), 3) and hits
    with monkeypatch.context() as patch:
        patch.setattr(loop._predicates, "_native_values", lambda: False)
        assert profiled(loop._published_point, chart, WORLD) == (("ok", expected), 3)

    class OtherBox(Box):
        pass

    with monkeypatch.context() as patch:
        patch.setattr(trim, "Box", OtherBox)
        got = loop._published_point(chart, WORLD)
        assert all(type(box) is OtherBox for box in got) and snap(got) == snap(trim._local_point(chart, WORLD))
    with monkeypatch.context() as patch:
        patch.setattr(loop, "Fraction", SubFraction)
        assert profiled(loop._published_point, chart, WORLD) == (("ok", expected), 3)
    assert profiled(loop._published_point, chart, WORLD) == (("ok", expected), 0)       # restored: integer route


def test_a_chart_class_with_a_hook_runs_no_hook_before_the_original_route(monkeypatch):
    chart, world = stored(), WORLD
    expected = snap(trim._local_point(chart, world))
    reads = []

    def origin(self):
        reads.append("origin")
        return ORIGINS[1]

    with monkeypatch.context() as patch:
        patch.setattr(StoredChart, "origin", property(origin))
        assert profiled(loop._published_point, chart, world) == (("ok", expected), 3)
        assert reads == ["origin"]                    # the original read, once; the fast route read nothing

    names = []

    def hooked(self, name):
        names.append(name)
        return object.__getattribute__(self, name)

    with monkeypatch.context() as patch:
        patch.setattr(StoredChart, "__getattribute__", hooked)
        assert profiled(loop._published_point, chart, world) == (("ok", expected), 3)
        assert names == ["origin", "frame"]


# ------------------------------------------------------------------ Fraction.__sub__ (not in ``_native_values``)

def test_a_replaced_subtraction_takes_the_original_route_and_is_observed(monkeypatch):
    chart, expected = stored(), snap(trim._local_point(stored(), WORLD))
    original = vars(F)["__sub__"]
    assert loop._native_subtraction() and loop._NATIVE_FRACTION_SUB is original
    assert profiled(loop._published_point, chart, WORLD) == (("ok", expected), 0)      # the kernel, before
    hits = []

    def counting(a, b):
        hits.append(None)
        return original(a, b)

    with monkeypatch.context() as patch:
        patch.setattr(F, "__sub__", counting)
        assert not loop._native_subtraction()                                       # the new local gate sees it
        oracle = profiled(trim._local_point, chart, WORLD)
        oracle_hits = len(hits)
        assert oracle == (("ok", expected), 3) and oracle_hits > 0                  # the original does subtract
        del hits[:]
        assert profiled(loop._published_point, chart, WORLD) == oracle
        assert len(hits) == oracle_hits                                               # every subtraction was observed
    assert loop._native_subtraction()
    assert profiled(loop._published_point, chart, WORLD) == (("ok", expected), 0)     # restored: the kernel again


def test_a_changed_subtraction_gives_the_original_changed_result(monkeypatch, entry):
    chart, expected = stored(), snap(trim._local_point(stored(), WORLD))
    original = vars(F)["__sub__"]
    monkeypatch.setattr(F, "__sub__", lambda a, b: original(a, b) + 1)
    changed = profiled(trim._local_point, chart, WORLD)
    assert changed[0][0] == "ok" and changed[0][1] != expected                         # the change is visible
    assert profiled(loop._published_point, chart, WORLD) == changed                   # and not skipped
    assert outcome(entry, chart, WORLD) == outcome(legacy, chart, WORLD)             # through the span entry too


def test_a_refusing_subtraction_refuses_as_the_original(monkeypatch, entry):
    chart = stored()

    def refuse(a, b):
        raise ArithmeticError("subtraction refused")

    monkeypatch.setattr(F, "__sub__", refuse)
    expected = profiled(trim._local_point, chart, WORLD)
    assert expected[0] == ("raised", ArithmeticError, "subtraction refused")
    assert profiled(loop._published_point, chart, WORLD) == expected
    assert outcome(entry, chart, WORLD) == outcome(legacy, chart, WORLD) == expected[0]


def test_a_warmed_host_with_slotnames_keeps_the_kernel_and_a_wrong_value_declines_the_gate(monkeypatch):
    chart, expected = stored(), snap(trim._local_point(stored(), WORLD))
    assert "__slotnames__" not in vars(F)                                              # hidden by ``native_classes``
    with monkeypatch.context() as patch:
        assert copyreg._slotnames(F) == ["_numerator", "_denominator"]                 # what a copy or a planner adds
        patch.setattr(F, "__slotnames__", vars(F)["__slotnames__"])
        assert predicates._native_values()
        assert profiled(loop._published_point, chart, WORLD) == (("ok", expected), 0)  # the kernel
        patch.setattr(F, "__slotnames__", [])                                          # not the value Python writes
        assert not predicates._native_values()                                         # the production gate declines
        assert profiled(loop._published_point, chart, WORLD) == (("ok", expected), 3)
    del F.__slotnames__
    assert "__slotnames__" not in vars(F) and predicates._native_values()
    assert profiled(loop._published_point, chart, WORLD) == (("ok", expected), 0)      # the kernel, not the fallback


# ------------------------------------------------------------------ _Span._segment_rho (integer range before the sqrt)
#
# The oracle ``reference`` is the original statements of ``_segment_rho`` (Fraction arithmetic, ``min`` / ``max``), run
# on the same operands. The production call is the real ``_Span._segment_rho``; its engine is a probe that records the
# one ``sqrt`` argument (so the Box, its bound types and parts, and whether both bounds are one object are compared),
# or a real ``Canonical`` engine. A call of ``Fraction`` binary operators is detected with a profile hook: the integer
# route makes none, the original statements make several.

FRACTION_OPERATOR_CODES = tuple(getattr(vars(F)[name], "__code__", None) for name in ("__sub__", "__rmul__"))
SQRT_RESULT = Box(F(1, 3), F(3))


class Probe:
    """An engine whose ``sqrt`` records its argument and returns ``SQRT_RESULT`` (or raises ``error``)."""

    def __init__(self, error=None):
        self.seen, self.error = [], error

    def sqrt(self, box):
        self.seen.append(box)
        if self.error is not None:
            raise self.error
        return SQRT_RESULT


def reference(engine, t, first, last, box=Box):
    a, d = first[:2], (last[0]-first[0], last[1]-first[1])
    ad, dd = a[0]*d[0]+a[1]*d[1], d[0]*d[0]+d[1]*d[1]
    candidates = [t.lo, t.hi]
    if dd and t.lo < -ad/dd < t.hi:
        candidates.append(-ad/dd)
    values = [a[0]*a[0]+a[1]*a[1]+2*s*ad+s*s*dd for s in candidates]
    return engine.sqrt(box(min(values), max(values)))


def segment_span(first, last, **fields):
    return loop._Span(None, (first, last), "polynomial", **fields)


def sqrt_outcome(function, t, first, last, error=None):
    """``(status, [(snapshot, bounds are one object)])`` of ``function(probe, t, first, last)``."""
    probe = Probe(error)
    try:
        function(probe, t, first, last)
        status = ("ok",)
    except Exception as raised:
        status = ("raised", type(raised), str(raised))
    return status, [(snap(box), box.lo is box.hi) for box in probe.seen]


def operator_calls(function, *args, **kwargs):
    seen = []

    def hook(frame, event, arg):
        if event == "call" and frame.f_code in FRACTION_OPERATOR_CODES:
            seen.append(None)

    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        result = function(*args, **kwargs)
    finally:
        sys.setprofile(previous)
    return result, len(seen)


def production(first, last, t, **kwargs):
    return operator_calls(sqrt_outcome, segment_span(first, last)._segment_rho, t, first, last, **kwargs)


def original(first, last, t, box=Box, **kwargs):
    return operator_calls(sqrt_outcome, lambda *args: reference(*args, box=box), t, first, last, **kwargs)


SEGMENT_POINTS = tuple((x, y, F(1, 7)) for x, y in (
    (F(0), F(0)), (F(1), F(0)), (F(-1), F(0)), (F(1), F(1)), (F(1), F(2)), (F(1, 3), F(-5, 7)), (F(-3, 2), F(2, 9)),
    (F(10**12, 7), F(1, 3)), (F(2), F(-3)), (F(1, 10**9), F(-1, 10**11))))
SEGMENT_PARAMETERS = (Box(F(0), F(1)), Box(F(0), F(0)), Box(F(1, 3), F(1, 3)), Box(F(1), F(1)), Box(F(-1), F(-1)),
                      Box(F(-2), F(-1)), Box(F(-1), F(1)), Box(F(1, 5), F(7, 3)), Box(F(-9, 2), F(-1, 6)),
                      Box(F(0), F(1, 5)), Box(F(-1, 5), F(0)), Box(F(-1, 2), F(1, 2)), Box(F(1, 2), F(1, 2)))
SPLIT = ((F(-1), F(0), F(0)), (F(1), F(0), F(0)), Box(F(0), F(1)))         # vertex inside, equal ends


def test_segment_range_matches_the_original_formula_without_fraction_operators():
    cases = [(first, last, t) for first in SEGMENT_POINTS for last in SEGMENT_POINTS for t in SEGMENT_PARAMETERS]
    rng = random.Random(20261221)

    def fraction():
        return F(rng.randint(-10**6, 10**6), rng.randint(1, 10**3)) if rng.random() < .8 else F(0)

    for _ in range(400):
        low, high = sorted((F(rng.randint(-50, 50), rng.randint(1, 20)), F(rng.randint(-50, 50), rng.randint(1, 20))))
        cases.append(((fraction(), fraction(), fraction()), (fraction(), fraction(), fraction()),
                      Box(low, low) if rng.random() < .15 else Box(low, high)))
    for first, last, t in cases:
        got, calls = production(first, last, t)
        want, original_calls = original(first, last, t)
        assert got == want and calls == 0 and len(got[1]) == 1, (first, last, t)
        assert want[0] == ("ok",) and original_calls > 0         # the original does run Fraction operators


def test_segment_range_hand_values_and_ties():
    def seen(first, last, t):
        probe = Probe()
        segment_span(first, last)._segment_rho(probe, t, first, last)
        assert len(probe.seen) == 1
        return probe.seen[0]

    box = seen(*SPLIT)                                  # (2s-1)^2: ends 1 and 1, interior vertex 0 at s = 1/2
    assert (box.lo, box.hi) == (0, 1) and box.lo is not box.hi
    box = seen((F(1, 3), F(-2, 5), F(0)), (F(1, 3), F(-2, 5), F(9)), Box(F(-3), F(7, 2)))      # zero direction
    assert box.lo is box.hi and box.lo == F(61, 225)
    box = seen((F(0),) * 3, (F(0),) * 3, Box(F(0), F(1)))
    assert box.lo is box.hi and box.lo == 0
    box = seen((F(1), F(0), F(0)), (F(1), F(1), F(0)), Box(F(0), F(1)))     # 1 + s^2: vertex at t.lo (not interior)
    assert (box.lo, box.hi) == (1, 2)
    box = seen((F(1), F(1), F(0)), (F(1), F(2), F(0)), Box(F(-2), F(-1)))   # 1 + (1+s)^2: vertex at t.hi
    assert (box.lo, box.hi) == (1, 2)
    box = seen((F(1), F(1), F(0)), (F(1), F(2), F(0)), Box(F(-1), F(-1)))   # a point box: one value, one object
    assert box.lo is box.hi and box.lo == 1
    box = seen((F(-1), F(-1), F(0)), (F(1), F(1), F(0)), Box(F(-1, 3), F(1, 2)))   # 2(2s-1)^2: vertex at t.hi, value 0
    assert (box.lo, box.hi) == (0, F(50, 9))
    assert all(type(bound) is F and type(bound.numerator) is int and type(bound.denominator) is int
               for bound in (box.lo, box.hi)) and type(box) is Box


def test_segment_rho_passes_the_engine_result_through_and_keeps_one_sqrt_call():
    first, last, t = SPLIT
    probe = Probe()
    assert segment_span(first, last)._segment_rho(probe, t, first, last) is SQRT_RESULT and len(probe.seen) == 1
    refusing = ArithmeticError("sqrt refused")
    got, calls = production(first, last, t, error=refusing)
    assert got == original(first, last, t, error=refusing)[0] and got[0][:2] == ("raised", ArithmeticError)
    assert calls == 0 and len(got[1]) == 1


def test_segment_rho_with_real_engines_and_published_widening():
    cases = [(first, last, t) for first in SEGMENT_POINTS[:5] for last in SEGMENT_POINTS[3:8]
             for t in SEGMENT_PARAMETERS[:7]]
    for first, last, t in cases:
        engine, other = predicates.Canonical(0), predicates.Canonical(0)
        got, want = segment_span(first, last)._segment_rho(engine, t, first, last), reference(other, t, first, last)
        assert snap(got) == snap(want) and engine.operations == other.operations
    widths = (F(1, 1000), F(3, 1000), F(0))
    source = LinePath.__new__(LinePath)

    def widened(engine, t, first, last):
        """The original statements: the radii, then the published widening of a binary64 parameter box. A parameter
        box with a binary64 number outside [0, 1] refuses in ``float_parameters`` after the square root."""
        rho = reference(engine, t, first, last)
        if published.float_parameters(t) is None:
            return rho
        width = sum(widths[:2])
        return Box(max(0, rho.lo-width), rho.hi+width)

    kinds = {"refused": 0, "widened": 0, "nonrepresentable": 0}
    for first, last, t in cases[:60] + [(SEGMENT_POINTS[1], SEGMENT_POINTS[3], t) for t in SEGMENT_PARAMETERS]:
        engine, other = predicates.Canonical(0), predicates.Canonical(0)
        span = segment_span(first, last, source=source, widths=widths)
        got = outcome(span._segment_rho, engine, t, first, last)
        want = outcome(widened, other, t, first, last)
        assert got == want and engine.operations == other.operations, (first, last, t)
        try:
            ends = published.float_parameters(t)
        except predicates._BudgetExhausted:
            assert got[0] == "raised" and got[1] is predicates._BudgetExhausted
            kinds["refused"] += 1
        else:
            assert got[0] == "ok"
            kinds["nonrepresentable" if ends is None else "widened"] += 1
    assert all(kinds.values()), kinds                         # refusals, widened and unwidened results all occur


def test_enclose_of_a_two_point_polynomial_span_reads_the_same_radii():
    first, last, t = (F(1), F(0), F(0)), (F(0), F(1), F(1)), Box(F(0), F(1, 3))       # not collinear with the axis
    engine, other = predicates.Canonical(0), predicates.Canonical(0)
    got = segment_span(first, last)._enclose(engine, t)
    assert snap(got[3]) == snap(reference(other, t, first, last)) and got[0] is got[1] and got[2] == 0


NUMPY_FIRST = F(1, 3)
NUMPY_FIRST._numerator, NUMPY_FIRST._denominator = np.int64(1), np.int64(3)
NEGATIVE_DENOMINATOR = F(1, 3)
NEGATIVE_DENOMINATOR._numerator, NEGATIVE_DENOMINATOR._denominator = -1, -3


class SubTuple(tuple):
    pass


def _ends(**changes):
    first, last, t = SPLIT
    return {"first": first, "last": last, "t": t, **changes}


SEGMENT_ATYPICAL = {
    "int coordinates": _ends(first=(0, 1, 0), last=(2, 3, 0)),
    "float coordinates": _ends(first=(.5, .25, 0.), last=(-.5, 2., 0.)),
    "int first x": _ends(first=(1, F(0), F(0))),
    "fraction subclass": _ends(first=(SubFraction(-1, 3), F(0), F(0))),
    "numpy parts first": _ends(first=(NUMPY_FIRST, F(0), F(0))),
    "numpy parts last": _ends(last=(F(1), NUMPY_FIRST, F(0))),
    "negative denominator": _ends(first=(NEGATIVE_DENOMINATOR, F(0), F(0))),
    "list first": _ends(first=[F(-1), F(0), F(0)]),
    "list last": _ends(last=[F(1), F(0), F(0)]),
    "tuple subclass": _ends(first=SubTuple(SPLIT[0])),
    "short first": _ends(first=(F(1),)),
    "empty last": _ends(last=()),
    "no first": _ends(first=None),
    "namespace last": _ends(last=SimpleNamespace(x=1)),
    "reversed t": _ends(t=Box(F(1), F(0))),
    "reversed t around the vertex": _ends(t=Box(F(3, 4), F(1, 4))),
    "float t": _ends(t=Box(0.0, 1.0)),
    "int t": _ends(t=Box(0, 1)),
    "mixed t": _ends(t=Box(F(0), 1.0)),
    "t subclass": _ends(t=SubBox(F(0), F(1))),
    "t fraction subclass": _ends(t=Box(SubFraction(0), F(1))),
    "t numpy parts": _ends(t=Box(NUMPY_FIRST, F(1))),
    "t negative denominator": _ends(t=Box(NEGATIVE_DENOMINATOR, F(1))),
    "t tuple": _ends(t=(F(0), F(1))),
    "t none": _ends(t=None),
}


@pytest.mark.parametrize("name", sorted(SEGMENT_ATYPICAL))
def test_segment_range_atypical_operands_take_the_original_statements(name):
    case = SEGMENT_ATYPICAL[name]
    assert production(case["first"], case["last"], case["t"]) == original(case["first"], case["last"], case["t"])


@pytest.mark.parametrize("name", ("__add__", "__sub__", "__mul__", "__rmul__", "__truediv__", "__neg__", "__bool__",
                                  "__lt__", "__gt__"))
def test_a_replaced_operator_is_observed_as_by_the_original(monkeypatch, name):
    first, last, t = SPLIT
    raw, hits = vars(F)[name], []

    def counting(*args):
        hits.append(None)
        return raw(*args)

    with monkeypatch.context() as patch:
        patch.setattr(F, name, counting)
        want = original(first, last, t)
        expected_hits = len(hits)
        del hits[:]
        assert expected_hits > 0 and want[0][0] == ("ok",)
        assert production(first, last, t) == want and len(hits) == expected_hits
    assert production(first, last, t)[1] == 0                                   # restored: the integer route again


@pytest.mark.parametrize("name", ("__sub__", "__neg__"))
def test_a_changed_or_refusing_operator_gives_the_original_changed_result_or_refusal(monkeypatch, name):
    first, last, t = SPLIT
    raw, unchanged = vars(F)[name], original(first, last, t)[0]
    with monkeypatch.context() as patch:
        patch.setattr(F, name, lambda *args: raw(*args) + 1)
        want = original(first, last, t)
        assert want[0] != unchanged                                              # the change is visible
        assert production(first, last, t) == want
    with monkeypatch.context() as patch:
        def refuse(*args):
            raise ArithmeticError("operator refused")

        patch.setattr(F, name, refuse)
        want = original(first, last, t)
        assert want[0][0][:2] == ("raised", ArithmeticError) and want[0][1] == []     # raised before the sqrt
        assert production(first, last, t) == want


def test_replaced_gate_names_take_the_original_statements(monkeypatch):
    first, last, t = SPLIT
    for owner, name, value in ((predicates, "_native_values", lambda: False), (loop, "Box", SubBox),
                                (loop, "Fraction", SubFraction), (loop, "_native_subtraction", lambda: False),
                                (loop, "_native_segment_operators", lambda: False)):
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, value)
            want = original(first, last, t, box=SubBox if name == "Box" else Box)
            assert want[1] > 0 and production(first, last, t) == want, name
    assert production(first, last, t)[1] == 0


def test_live_parameter_box_is_read_at_every_call():
    first, last, t = (F(1, 3), F(-5, 7), F(0)), (F(2), F(1, 9), F(0)), Box(F(0), F(1))
    seen, fast = [], []
    # ordered plain boxes, then a reversed one and a binary64 bound: those take the original statements. The vertex
    # lies in [0, 1], [0, 2] and [-3, 2], so the third state differs from the second only through its far end: the
    # maximum moves from t = 2 to t = -3
    for change in (("hi", F(2)), ("lo", F(-3)), ("hi", F(-1, 4)), ("lo", F(1, 2)), ("lo", 0.25), None):
        got, calls = production(first, last, t)
        assert got == original(first, last, t)[0]
        seen.append(got)
        fast.append(calls == 0)
        if change is not None:                                          # the last state is read, not changed
            object.__setattr__(t, *change)
    assert fast == [True, True, True, True, False, False]
    assert len({repr(item) for item in seen}) == len(seen)
