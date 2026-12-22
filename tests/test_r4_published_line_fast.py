"""``line_published_range`` against its literal pre-change sequence (the native-tuple fast path)."""
import math
import random
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np

from anygeometry import r4_published_span as span
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_predicates import Box, _BudgetExhausted

N = np.float64
BIG = 2.0**1020


def reference(curve, parameter):
    """The body of ``line_published_range`` before the fast path, on the module's own helpers."""
    ends = span._float_box(parameter)
    if ends is None:
        return None
    span.stored_geometry(curve)
    start, end = (tuple(span._binary64(v) for v in p) for p in (curve.start, curve.end))
    values = []
    for t in ends:
        point = tuple(s+t*(e-s) for s, e in zip(start, end))
        if not all(math.isfinite(v) for v in point):
            raise _BudgetExhausted()
        values.append(point)
    return span._ends(values)


def old_down(value):
    f = float(value)
    if Fraction(f) > value:
        f = math.nextafter(f, -math.inf)
    return f


def old_up(value):
    f = float(value)
    if Fraction(f) < value:
        f = math.nextafter(f, math.inf)
    return f


def outcome(function, curve, parameter):
    try:
        return "ok", function(curve, parameter)
    except Exception as error:      # the exception type is part of the contract
        return type(error), None


class Sub(LinePath):
    pass


class Lying:
    start = (0.0, 0.0, 0.0)
    end = (1.0, 1.0, 1.0)


class Hostile(type):
    """A metaclass whose instances (classes) are unhashable and refuse every comparison."""
    __hash__ = None

    def __eq__(cls, other):
        raise AssertionError("a hostile __eq__ ran")

    __ne__ = __eq__


class HostileCurve(metaclass=Hostile):
    start = (0.0, 0.0, 0.0)
    end = (1.0, 1.0, 1.0)


class HostileNumber(metaclass=Hostile):
    pass


def boxes():
    third = Fraction(1, 3)
    return [Box(Fraction(0), Fraction(1)), Box(third, 2*third), Box(Fraction(1, 4), Fraction(1, 4)),
            Box(Fraction(1, 2), Fraction(1, 2)), Box(Fraction(0), Fraction(0)), Box(Fraction(1), Fraction(1)),
            Box(Fraction(1, 7), Fraction(1, 3)), Box(Fraction(5, 2**60), Fraction(3, 2**54)),
            Box(Fraction(1, 3), Fraction(1, 3)),                        # holds no binary64
            Box(Fraction(1, 3), Fraction(2, 5)), Box(Fraction(-1, 2), Fraction(1, 2)),   # outside [0, 1]
            Box(Fraction(0), Fraction(3, 2)), Box(0.25, 0.75), Box(0, 1)]


def curves():
    rng = random.Random(20261222)
    tiny, sub = 2.0**-1070, 5e-324
    rows = [(0.0, 0.0, 0.0), (-0.0, 0.0, -0.0), (1.5, -2.25, 3.0), (sub, -sub, tiny), (BIG, -BIG, 0.0),
            (-BIG, BIG, BIG), (math.nextafter(BIG, math.inf), 0.0, 0.0), (math.inf, 0.0, 0.0),
            (0.0, -math.inf, 0.0), (math.nan, 0.0, 0.0), (1e300, 1e300, -1e300), (0.1, 0.2, 0.3)]
    rows += [tuple(rng.uniform(-1, 1)*10.0**rng.randint(-30, 30) for _ in range(3)) for _ in range(40)]
    out = []
    for a, b in zip(rows, rows[1:]+rows[:1]):
        out += [LinePath(a, b), LinePath(tuple(map(N, a)), tuple(map(N, b))), LinePath(a, tuple(map(N, b)))]
    out += [LinePath((0, 1, 2), (3.5, 4, 5)), LinePath((0, 1, 2**52), (2**52+1, 0, 0)),
            LinePath((True, 0.0, 0.0), (1.0, 1.0, 1.0)), LinePath((np.int64(3), 1.0, 2.0), (1.0, 1.0, 1.0)),
            LinePath([0.0, 1.0, 2.0], [3.0, 4.0, 5.0]), LinePath(np.array([0., 1., 2.]), np.array([3., 4., 5.])),
            LinePath(np.array([0, 1, 2]), (1.0, 2.0, 3.0)), LinePath(np.zeros((3, 1)), (1.0, 2.0, 3.0)),
            LinePath((0.0, 1.0), (1.0, 2.0, 3.0)), LinePath((0.0,)*4, (1.0,)*4), LinePath((0.0,)*3, (1.0,)*4),
            LinePath((np.float32(1), 0.0, 0.0), (1.0, 1.0, 1.0)), LinePath("abc", (1.0, 2.0, 3.0)),
            LinePath((None, 0.0, 0.0), (1.0, 1.0, 1.0)), LinePath(((0.0,), 0.0, 0.0), (1.0, 1.0, 1.0)),
            Sub((0.0, 0.0, 0.0), (1.0, 2.0, 3.0)), Lying(), None]
    return out


def test_public_entry_matches_the_pre_change_sequence():
    for curve in curves():
        for parameter in boxes():
            assert outcome(span.line_published_range, curve, parameter) == outcome(reference, curve, parameter), (
                curve, parameter)


def test_signalling_nan_takes_the_original_refusal_even_with_numpy_errors_enabled():
    parameter = Box(Fraction(0), Fraction(1))
    with np.errstate(invalid="raise"):
        for bits in (0x7FF0000000000001, 0xFFF0000000000001):
            value = np.uint64(bits).view(np.float64)
            curve = LinePath((value, 1.0, 2.0), (3.0, 4.0, 5.0))
            assert span._native_line_points(curve, (0.0, 1.0)) is None
            expected = outcome(reference, curve, parameter)
            assert expected == (_BudgetExhausted, None)
            assert outcome(span.line_published_range, curve, parameter) == expected


def test_ordinary_native_tuples_take_the_fast_path_and_bind_floats():
    curve = LinePath((0.1, -0.0, N(2.0)), (N(0.7), 0.0, -3.0))
    points = span._native_line_points(curve, (0.25, 0.5))
    assert points is not None and len(points) == 2 and all(type(v) is float for p in points for v in p)
    assert len(span._native_line_points(curve, (0.25, 0.25))) == 2      # both ends, equal or not, as the original
    for rejected in (LinePath([0.0] * 3, (0.0,) * 3), LinePath((0, 0, 0), (0.0,) * 3), Sub((0.0,) * 3, (1.0,) * 3),
                     LinePath((math.nan, 0.0, 0.0), (0.0,) * 3), LinePath((2.0**1021, 0.0, 0.0), (0.0,) * 3)):
        assert span._native_line_points(rejected, (0.0, 1.0)) is None
    assert span._native_line_points(curve, [0.25, 0.5]) is None
    assert span._native_line_points(curve, (N(0.25), 0.5)) is None


def test_replaced_helpers_are_still_called_as_before(monkeypatch):
    for name in ("_binary64", "stored_geometry"):
        original = getattr(span, name)
        for curve in (LinePath((0.0, 1.0, 2.0), (3.0, 4.0, 5.0)), LinePath([0.0] * 3, (1.0,) * 3)):
            calls = {"reference": [], "public": []}
            for key, function in (("reference", reference), ("public", span.line_published_range)):
                def spy(*args, _key=key, _original=original):
                    calls[_key].append(args)
                    return _original(*args)
                monkeypatch.setattr(span, name, spy)
                result = function(curve, Box(Fraction(1, 3), Fraction(2, 3)))
                monkeypatch.setattr(span, name, original)
                calls[key].append(result)
            assert calls["public"] == calls["reference"] and len(calls["public"]) > 1

    def refuse(_value):
        raise _BudgetExhausted()
    curve, parameter = LinePath((0.0, 1.0, 2.0), (3.0, 4.0, 5.0)), Box(Fraction(1, 3), Fraction(2, 3))
    for name in ("_binary64", "stored_geometry"):
        monkeypatch.setattr(span, name, refuse)
        assert outcome(span.line_published_range, curve, parameter) == (_BudgetExhausted, None)
        monkeypatch.undo()
    monkeypatch.setattr(span, "_ends", lambda values: ("ends", len(values)))
    assert span.line_published_range(curve, parameter) == ("ends", 2)


def test_up_and_down_equal_the_original_statements():
    """``_up`` / ``_down`` are the general original code (no shortcut); an independent check of the rounding."""
    rng = random.Random(7)
    values = [Fraction(0), Fraction(1), Fraction(-1, 2), Fraction(1, 3), Fraction(-1, 3), Fraction(3, 2**1074),
              Fraction(1, 2**1075), Fraction(2**53+1, 2**53), Fraction(2**53+1), Fraction(1, 2**1074), -Fraction(1, 2**1074)]
    values += [Fraction(rng.uniform(-1, 1)) for _ in range(40)]
    values += [Fraction(rng.randint(-2**60, 2**60), 2**rng.randint(0, 80)) for _ in range(40)]
    for value in values + [0, 1, -3, 2**70, 0.5, 0.1, np.float64(0.1), Fraction(10**300)]:
        for new, old in ((span._up, old_up), (span._down, old_down)):
            assert (new(value), math.copysign(1, new(value))) == (old(value), math.copysign(1, old(value)))
    for value in (Fraction(10**400), -Fraction(10**400)):
        for new, old in ((span._up, old_up), (span._down, old_down)):
            assert outcome(lambda v, _: new(v), value, None) == outcome(lambda v, _: old(v), value, None)


def test_replaced_accessors_are_never_probed_before_the_original_is_chosen(monkeypatch):
    parameter = Box(Fraction(1, 3), Fraction(2, 3))
    other = vars(LinePath)["end"]

    class Alien:
        __slots__ = ("start",)

    def run(curve, key, seen):
        for function in (reference, span.line_published_range):
            seen.clear()
            result = outcome(function, curve, parameter)
            yield function, result, list(seen)

    def check(curve, seen):
        seen.clear()
        assert span._native_line_points(curve, (0.25, 0.5)) is None
        assert seen == []                                    # the fast path's choice read nothing
        (_, expected, expected_seen), (_, got, got_seen) = run(curve, None, seen)
        assert got == expected and got_seen == expected_seen and expected_seen

    seen = []
    curve = LinePath((0.0, 1.0, 2.0), (3.0, 4.0, 5.0))
    for name in ("start", "end"):
        monkeypatch.setattr(LinePath, name, property(lambda self, _n=name: seen.append(_n) or (7.0, 8.0, 9.0)))
        check(curve, seen)
        monkeypatch.undo()
    for name, descriptor in (("start", other), ("end", vars(Alien)["start"])):    # swapped / foreign slot descriptors
        monkeypatch.setattr(LinePath, name, descriptor)
        assert span._native_line_points(curve, (0.25, 0.5)) is None
        assert outcome(span.line_published_range, curve, parameter) == outcome(reference, curve, parameter)
        monkeypatch.undo()

    def hook(self, name):
        seen.append(name)
        return object.__getattribute__(self, name)
    for name in ("__getattribute__", "__getattr__"):
        seen.clear()
        monkeypatch.setattr(LinePath, name, hook, raising=False)
        assert span._native_line_points(curve, (0.25, 0.5)) is None
        assert seen == []
        monkeypatch.undo()
    monkeypatch.setattr(LinePath, "__getattribute__", hook, raising=False)
    (_, expected, expected_seen), (_, got, got_seen) = run(curve, None, seen)
    assert got == expected and got_seen == expected_seen and expected_seen


def test_observable_refusals_and_end_calls_are_those_of_the_original(monkeypatch):
    parameter = Box(Fraction(1, 3), Fraction(2, 3))
    curve = LinePath((0.0, 1.0, N(2.0)), (3.0, 4.0, 5.0))
    calls = {}
    for key, function in (("reference", reference), ("public", span.line_published_range)):
        calls[key] = []
        monkeypatch.setattr(span.math, "isfinite", lambda v, _k=key: calls[_k].append(v) or False)
        calls[key].append(outcome(function, curve, parameter))
        monkeypatch.undo()
    assert calls["public"] == calls["reference"] and calls["public"][-1] == (_BudgetExhausted, None)
    assert len(calls["public"]) >= 2                        # the observed ``math.isfinite`` calls, then the refusal
    monkeypatch.setattr(span, "_ends", lambda values: [repr(values)])
    for lo, hi in ((Fraction(1, 4),) * 2, (Fraction(0),) * 2, (Fraction(1),) * 2, (Fraction(0), Fraction(1))):
        for rows in (((0.0, -0.0, 1.0), (-0.0, 0.0, 1.0)), ((-0.0,) * 3, (0.0,) * 3), ((1.0,) * 3, (1.0,) * 3)):
            for curve in (LinePath(*rows), LinePath(*(tuple(map(N, r)) for r in rows))):
                got = span.line_published_range(curve, Box(lo, hi))
                assert got == reference(curve, Box(lo, hi)) and got[0].count("(") == 2     # two points, as passed


def test_unrelated_classes_and_hostile_types_route_without_hash_or_comparison():
    parameter = Box(Fraction(1, 3), Fraction(2, 3))
    assert span._native_line_points(HostileCurve(), (0.25, 0.5)) is None
    assert outcome(span.line_published_range, HostileCurve(), parameter) == (_BudgetExhausted, None)
    assert outcome(span.line_published_range, HostileCurve(), parameter) == outcome(reference, HostileCurve(), parameter)
    for rows in ((HostileNumber(), 0.0, 0.0), (0.0, 0.0, HostileNumber())):
        curve = LinePath(rows, (1.0, 1.0, 1.0))
        assert span._native_line_points(curve, (0.25, 0.5)) is None     # decided by identity: nothing hashed or compared
        assert outcome(span.line_published_range, curve, parameter) == outcome(reference, curve, parameter)
        assert outcome(span.line_published_range, curve, parameter)[0] != "ok"      # the original route refuses or raises


def test_two_workers_share_no_state():
    curve = LinePath((0.0, 1.0, N(2.0)), (3.0, -4.0, 5.0))
    parameters = [Box(Fraction(i, 17), Fraction(i+1, 17)) for i in range(17)]
    expected = [reference(curve, p) for p in parameters]

    def work():
        for _ in range(50):
            assert [span.line_published_range(curve, p) for p in parameters] == expected
        return True
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(work) for _ in range(2)]
        assert [future.result(timeout=120) for future in futures] == [True, True]      # a worker's error is raised here
