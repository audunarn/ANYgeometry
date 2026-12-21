"""Differential tests of the sign-directed ``_product`` of ``r4_cylinder_ordering`` against the legacy corners.

The oracle restates the original statements (four corner products, ``min`` / ``max``, one ``Box``). Results are
compared with their classes and normalized integer parts, with the alias of the two endpoints, and with the
type and message of any exception. Operands the fast path must not admit (reversed boxes, subclasses, ints,
floats, overloaded numbers, numpy-int ``Fraction`` parts) must give the legacy result and the legacy call sequence.
"""
from fractions import Fraction as F
from itertools import combinations_with_replacement, product

import numpy as np

import anygeometry.r4_cylinder_ordering as co
from anygeometry.exact_predicates import Box, _BudgetExhausted


def legacy_product(a, b):
    corners = a.lo*b.lo, a.lo*b.hi, a.hi*b.lo, a.hi*b.hi
    return Box(min(corners), max(corners))


def legacy_divide(a, b):
    if not (b.lo > 0 or b.hi < 0):
        raise _BudgetExhausted()
    return legacy_product(a, Box(1/b.hi, 1/b.lo))


def snap(value):
    if type(value) is Box:
        return "Box", snap(value.lo), snap(value.hi), value.lo is value.hi
    if type(value) is F:
        return "F", value.numerator, value.denominator, type(value.numerator), type(value.denominator)
    return type(value), value


def outcome(function, *args):
    try:
        return "ok", snap(function(*args))
    except Exception as error:
        return "raised", type(error), str(error)


VALUES = sorted({F(-10**30, 7), F(-3), F(-1, 2), F(-1, 10**30), F(0), F(1, 10**30), F(2, 3), F(5), F(10**30, 9)})
BOXES = [Box(F(lo), F(hi)) for lo, hi in combinations_with_replacement(VALUES, 2)]


def test_ordered_classifies_signs_and_declines_the_rest():
    sign = lambda lo, hi: co._ordered(Box(F(lo), F(hi)))[2]
    assert (sign(0, 0), sign(0, 3), sign(1, 3), sign(-3, 0), sign(-3, -1), sign(-1, 1)) == (1, 1, 1, -1, -1, 0)
    assert co._ordered(Box(F(2), F(-1))) is None


def test_product_matches_legacy_for_every_sign_class():
    for a, b in product(BOXES, repeat=2):
        assert outcome(co._product, a, b) == outcome(legacy_product, a, b), (a, b)


def test_product_aliases_endpoints_only_when_all_corners_are_equal():
    zero, span, point = Box(F(0), F(0)), Box(F(-2), F(5)), Box(F(3), F(3))
    for a, b in ((zero, span), (span, zero), (point, point), (zero, zero), (point, zero)):
        result = co._product(a, b)
        assert result.lo is result.hi and snap(result) == snap(legacy_product(a, b))
    for a, b in ((Box(F(1), F(2)), point), (span, point), (point, span)):
        result = co._product(a, b)
        assert result.lo is not result.hi and snap(result) == snap(legacy_product(a, b))


def test_divide_through_product_matches_legacy():
    for a in BOXES[::3]:
        for b in BOXES + [Box(F(3), F(1)), Box(F(-1), F(-3))]:
            assert outcome(co._divide, a, b) == outcome(legacy_divide, a, b), (a, b)


class Sub(Box):
    pass


class Num:
    log = []

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return type(other) is Num and self.value == other.value

    def __mul__(self, other):
        Num.log.append(("mul", self.value, other.value))
        return Num(self.value*other.value)

    def __lt__(self, other):
        Num.log.append(("lt", self.value, other.value))
        return self.value < other.value

    def __gt__(self, other):
        Num.log.append(("gt", self.value, other.value))
        return self.value > other.value


def numpy_fraction(n, d):
    return F(np.int64(n), np.int64(d))


def traced(function, a, b):
    Num.log = []
    return outcome(function, a, b), Num.log


UNUSUAL = [
    Box(F(2), F(-1)),                                   # reversed endpoints
    Box(F(5), F(-5)),
    Sub(F(-1), F(2)),                                   # subclass
    Box(-1, 2), Box(1, 1),                              # ints
    Box(-1.5, 2.25), Box(F(-1), 2.0),                   # floats, mixed
    Box(numpy_fraction(-1, 2), numpy_fraction(3, 4)),   # numpy-int parts (plain ints if the Python normalizes them)
    Box(F(-2), numpy_fraction(3, 4)),
    Box(Num(-2), Num(3)),                               # overloaded numbers
    Box(F(1), "x"), None, object(),
]


def test_unusual_operands_keep_the_original_route_and_exceptions():
    ordinary = [Box(F(-1), F(2)), Box(F(0), F(0)), Box(F(1, 3), F(1, 2))]
    numbers = Box(Num(-2), Num(3))                      # a full overloaded product: every mul and comparison is logged
    for a, b in [*product(UNUSUAL, ordinary), *product(ordinary, UNUSUAL), (UNUSUAL[0], UNUSUAL[0]), (numbers, numbers)]:
        assert traced(co._product, a, b) == traced(legacy_product, a, b), (a, b)
    for a, b in product(UNUSUAL, repeat=2):
        assert traced(co._divide, a, b) == traced(legacy_divide, a, b), (a, b)


def test_numpy_int_parts_are_declined_when_they_survive_construction():
    box = Box(numpy_fraction(1, 2), numpy_fraction(3, 4))
    if type(box.lo.numerator) is not int:
        assert co._ordered(box) is None
