"""Angular-loop spans enclose every scalar published point (owner decision 19, 2026-12-09).

Regression tests from Codex round 6 (HIGH 1 and HIGH 2): a span over a parameter box must
cover the scalar evaluator's binary64 output at every parameter inside the box, not only at
its ends, and the angular lift must not discard the radial part of that output.
"""

from math import cos, pi

import pytest

from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath
from anygeometry.quadric_algebra import QuadricSupport, RuledSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_angular_loop import AngularLoop
from anygeometry.r4_default_ordering import StoredChart
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from anygeometry.surfaces import Cylinder

_H = 2.0**52


def _loop(chart, curve, arc, *, first=None, last=None):
    """``curve``, a side down to ``arc``, ``arc`` reversed, a side back up."""
    first = tuple(curve.evaluate(0.0)) if first is None else first
    last = tuple(curve.evaluate(1.0)) if last is None else last
    paths = (curve, LinePath(last, tuple(arc.evaluate(0.0))), arc, LinePath(tuple(arc.evaluate(1.0)), first))
    return AngularLoop.bind(chart, tuple(ArrangementPath(path) for path in paths))


def test_pruning_covers_a_published_point_inside_the_span():
    # HIGH 1: the published heights at t = 0, .5, 1 are 0, 1, 0 (ulp(2^52) = 1), while the
    # exact curve stays below .13; a range sampled at the box ends prunes the midpoint.
    first = RuledSupport((0, 0, _H), (0, 0, 1), (1, 0, 0), 1)
    plane = QuadricSupport("plane", origin=(cos(.5), 0, _H), axis=(-5, 0, 1))
    move = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, -_H), (0, 0, 0, 1))
    curve = QuadricIntersectionCurve(first, plane, -.5, 1, 1, "linear").transformed(move)
    assert [float(curve.evaluate(t)[2]) for t in (0.0, .5, 1.0)] == [0.0, 1.0, 0.0]
    chart = StoredChart.bind(1, Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 1))
    loop = _loop(chart, curve, EllipticArc((0, 0, -1), (1, 0, 0), (0, 1, 0), .5, -1))
    # The query is the published midpoint (1, 0, 1): never Exterior.
    try:
        verdict = loop.classify((.5, .75), 1e-12)
    except TrimMembershipRefusal:
        return
    assert verdict == "Boundary"


def _radial_curve(start, sweep):
    radius = .75
    first = RuledSupport((_H, 0, 0), (0, 0, 1), (1, 0, 0), radius)
    plane = QuadricSupport("plane", origin=(0, 0, 0), axis=(0, 0, 1))
    move = ((1, 0, 0, -_H), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    return QuadricIntersectionCurve(first, plane, start, sweep, 1, "linear").transformed(move)


def test_the_lift_keeps_the_radial_part_of_a_published_span():
    # HIGH 2: the published midpoint is x = 1, a quarter from the exact (.75, 0, 0); both
    # lift to (.5, .5), so the query there is not on the published boundary.
    curve = _radial_curve(-pi/2, pi)
    assert float(curve.evaluate(.5)[0]) == 1.0
    chart = StoredChart.bind(1, Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), .75, 4, -2, 4))
    arc = EllipticArc((0, 0, -1), (.75, 0, 0), (0, .75, 0), pi/2, -pi)
    loop = _loop(chart, curve, arc, first=(0, -.75, 0), last=(0, .75, 0))
    with pytest.raises(TrimMembershipRefusal):
        loop.classify((.5, .5), 1e-12)


def test_closure_sees_the_radial_gap_of_a_published_end():
    # HIGH 2 variant: the nominal side ends at (.75, 0, 0) and the published curve starts at
    # (1, 0, 0), a .25 gap that the lift hides.
    curve = _radial_curve(0.0, pi/2)
    assert tuple(float(v) for v in curve.evaluate(0.0)) == (1.0, 0.0, 0.0)
    chart = StoredChart.bind(1, Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), .75, 4, -2, 4))
    arc = EllipticArc((0, 0, -1), (.75, 0, 0), (0, .75, 0), pi/2, -pi/2)
    loop = _loop(chart, curve, arc, first=(.75, 0, 0), last=(0, .75, 0))
    with pytest.raises(TrimMembershipRefusal):
        loop.classify((.6875, .375), 1e-12)


# --- the stated platform model (``anygeometry.r4_published_span``) ---------------------------

def _libm_arguments():
    import random

    rng = random.Random(20261209)
    values = [0.0, -0.0, 5e-324, -5e-324, 2.0**-1022, 2.0**-1074*3, 1e-300, 2.0**-26, 1e-8, .5, 1.0,
              2.0, 3.0, pi, pi/2, 2*pi, 1e5, 1e10, 1e15, 2.0**52, 1e22, 1e100, 1e300, 1.7976931348623157e308]
    for k in range(1, 400):                          # near multiples of pi/2, where reduction is hardest
        x = k*pi/2
        values += [x, math.nextafter(x, 0), math.nextafter(x, math.inf)]
    for scale in (1e-20, 1e-5, 1.0, 10.0, 1e3, 1e6, 1e12, 1e18):
        values += [rng.uniform(-scale, scale) for _ in range(300)]
    values += [rng.uniform(-1, 1)*2.0**rng.randint(-1074, 1023) for _ in range(1000)]
    return values


import math  # noqa: E402


def test_platform_sin_and_cos_are_within_the_stated_ulp_bound():
    """Owner decision 19: the evaluator's sin/cos are trusted within ``LIBM_ULPS`` ulp,
    |fl(f(x)) - f(x)| <= K (2**-52 |f(x)| + 2**-1074), checked here against mpmath."""
    from fractions import Fraction

    mpmath = pytest.importorskip("mpmath")
    from anygeometry.r4_published_span import LIBM_ULPS

    worst = 0.0
    for x in _libm_arguments():
        # mpmath takes x exactly; a working precision beyond the exponent range keeps the
        # reduction of the largest arguments exact.
        with mpmath.workprec(2200 if abs(x) > 1e17 else 200):
            exact_x = mpmath.mpf(x)
            # Kept at the working precision (Codex round 7): no rounding back to 53 bits.
            references = [(-1)**sign*Fraction(man)*Fraction(2)**exp for sign, man, exp, _ in
                          (mpmath.sin(exact_x)._mpf_, mpmath.cos(exact_x)._mpf_)]
        for value, y in zip((math.sin(x), math.cos(x)), references):
            bound = LIBM_ULPS*(abs(y)/2**52+Fraction(1, 2**1074))
            error = abs(Fraction(value)-y)
            assert error <= bound, (x, value, float(error/bound))
            # The stated K ulp of the exact value as well, not only the envelope (Codex r8 LOW).
            if y:
                exponent = abs(y).numerator.bit_length()-abs(y).denominator.bit_length()
                if Fraction(2)**exponent > abs(y):
                    exponent -= 1                       # now 2**exponent <= |y| < 2**(exponent+1)
                ulp = Fraction(2)**max(exponent-52, -1074)
                assert error <= LIBM_ULPS*ulp, (x, value, float(error/ulp))
            worst = max(worst, float(error/(abs(y)/2**52+Fraction(1, 2**1074))))
    assert worst <= LIBM_ULPS


def test_platform_sqrt_is_correctly_rounded_and_arithmetic_rounds_once():
    import random
    from fractions import Fraction

    import numpy as np

    rng = random.Random(9)
    for _ in range(3000):
        x = abs(rng.uniform(-1, 1))*2.0**rng.randint(-1074, 1023)
        s = math.sqrt(x)
        if x == 0:
            assert s == 0
            continue
        # Correctly rounded: x lies between the squares of the midpoints to both neighbours.
        below, above = math.nextafter(s, 0.0), math.nextafter(s, math.inf)
        assert ((Fraction(s)+Fraction(below))/2)**2 <= Fraction(x) <= ((Fraction(s)+Fraction(above))/2)**2
    for x in (math.nextafter(1.0, 0.0), math.nextafter(4.0, 0.0), 2.0, math.nextafter(1.0, 2.0), 5e-324):
        s = math.sqrt(x)
        below, above = math.nextafter(s, 0.0), math.nextafter(s, math.inf)
        assert ((Fraction(s)+Fraction(below))/2)**2 <= Fraction(x) <= ((Fraction(s)+Fraction(above))/2)**2
    for _ in range(3000):
        a, b, c = (rng.uniform(-1, 1)*2.0**rng.randint(-60, 60) for _ in range(3))
        product = float(Fraction(a)*Fraction(b))        # one rounding (round to nearest)
        assert a*b == product
        assert a*b+c == float(Fraction(product)+Fraction(c))       # no fused multiply-add
        assert float(np.float64(a)*np.float64(b)+np.float64(c)) == a*b+c
        if b:
            assert a/b == float(Fraction(a)/Fraction(b))
            assert float(np.float64(a)/np.float64(b)) == a/b
    for _ in range(3000):                               # gradual underflow, Python and NumPy
        a = rng.uniform(-1, 1)*2.0**rng.randint(-600, -400)
        b = rng.uniform(-1, 1)*2.0**rng.randint(-700, -500)
        exact_product = float(Fraction(a)*Fraction(b))
        assert a*b == exact_product == float(np.float64(a)*np.float64(b))
        assert a*.5**60 == float(Fraction(a)*Fraction(.5**60))
    # A product whose fused and unfused sums differ.
    a = 1.0+2.0**-30
    assert a*a-(1.0+2.0**-29) == 0.0


# --- the bound encloses the published output ------------------------------------------------

def _sample_curves():
    from anygeometry.quadric_algebra import QuadricSupport, RuledSupport

    unit = RuledSupport((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0)
    plane = QuadricSupport("plane", origin=(0, 0, .25), axis=(.3, .1, 1))
    other = QuadricSupport("cylinder", origin=(0, 0, 0), axis=(1, 0, 0), radius=.8)
    move = ((0.0, -1.0, 0.0, 3.5), (1.0, 0.0, 0.0, -.25), (0.0, 0.0, 1.0, 1e3), (0, 0, 0, 1))
    curves = [QuadricIntersectionCurve(unit, plane, .3, 2.5, 1, "linear"),
              QuadricIntersectionCurve(unit, plane, .3, 2.5, 1, "linear").transformed(move),
              QuadricIntersectionCurve(unit, other, -.9, 1.8, 1, "linear"),
              QuadricIntersectionCurve(unit, other, -.9, 1.8, -1, "linear")]
    # The z-cylinder cut by a radius-.6 x-cylinder folds at asin(.6) (as in test_r4_fold_station).
    fold = math.asin(.6)
    second = Cylinder(origin=(-2, 0, 0), axis=(1, 0, 0), radius=.6, height=4.0, radial_direction=(0, 1, 0))
    for mode, start, sweep in (("right_square", 0.0, fold), ("left_square", fold, -fold), ("both_sine", -fold, 2*fold),
                               ("right_square", .3, fold-.3)):
        for branch in (1, -1):
            curves.append(QuadricIntersectionCurve(unit, second, start, sweep, branch, mode))
    return curves


def test_published_range_encloses_every_sampled_scalar_output():
    import random
    from fractions import Fraction

    from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted
    from anygeometry.r4_published_span import published_range

    rng = random.Random(3)
    checked = 0
    for curve in _sample_curves():
        for lo, hi in ((0.0, 1.0), (0.0, 2.0**-30), (.25, .75), (.4999, .5001), (1-2.0**-40, 1.0), (.5, .5)):
            try:
                boxes = published_range(Canonical(1), curve, Box(Fraction(lo), Fraction(hi)))
            except _BudgetExhausted:
                continue
            samples = [lo, hi, (lo+hi)/2] + [rng.uniform(lo, hi) for _ in range(200)]
            for t in samples:
                try:
                    point = curve.evaluate(t)
                except Exception:
                    continue
                for value, box in zip(point, boxes, strict=True):
                    assert box.lo <= Fraction(float(value)) <= box.hi, (curve, t)
                checked += 1
    assert checked > 5000


def test_published_range_is_empty_without_a_binary64_parameter():
    from fractions import Fraction

    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.r4_published_span import published_range

    curve = _sample_curves()[0]
    third = Fraction(1, 3)
    assert published_range(Canonical(1), curve, Box(third, third)) is None


# --- Codex round 6 MEDIUM and LOW -----------------------------------------------------------

def test_scalar_identity_needs_a_binary64_station_finite_points_and_types_failures():
    from fractions import Fraction

    from anygeometry.exact_predicates import _BudgetExhausted
    from anygeometry.quadric_algebra import QuadricSupport, RuledSupport
    from anygeometry.r4_quadric_station import require_scalar_identity

    unit = RuledSupport((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0)
    plane = QuadricSupport("plane", origin=(0, 0, 0), axis=(0, 0, 1))
    curve = QuadricIntersectionCurve(unit, plane, .1, .25, 1, "linear")
    require_scalar_identity(curve, .5, curve.evaluate(.5))
    require_scalar_identity(curve, Fraction(1, 2), curve.evaluate(.5))
    with pytest.raises(_BudgetExhausted):
        require_scalar_identity(curve, Fraction(1, 3), curve.evaluate(1/3))      # not binary64
    with pytest.raises(_BudgetExhausted):
        require_scalar_identity(curve, 1.5, curve.evaluate(1.0))                 # outside [0, 1]
    with pytest.raises(_BudgetExhausted):
        require_scalar_identity(curve, float("nan"), curve.evaluate(1.0))
    huge = 2.0**512
    blown = QuadricIntersectionCurve(unit, QuadricSupport("general", matrix=(0, 0, 0, 0, 0, 0, 0, 0, huge),
                                                          linear=(0, 0, 0), constant=-huge), 0, .25, -1, "linear")
    with pytest.raises(_BudgetExhausted):
        require_scalar_identity(blown, .5, blown.evaluate(.5))                  # non-finite output


def test_linear_range_accepts_raw_float_box_ends():
    from fractions import Fraction

    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.r4_quadric_station import linear_branch_enclosure

    curve = _sample_curves()[0]
    raw = linear_branch_enclosure(Canonical(4), curve, Box(.1, .1))
    exact_box = linear_branch_enclosure(Canonical(4), curve, Box(Fraction(.1), Fraction(.1)))
    assert raw == exact_box


def test_an_exact_only_station_does_not_certify_a_published_boundary():
    # Codex round 7 HIGH: the walk's station t = 3/4 + 2**-54 is not binary64; the exact curve
    # passes within the band there, but no scalar output does (neighbours publish z = 0, 2d).
    w, d = 2.0**-20, 2.0**-54
    first = RuledSupport((0, 0, 0), (0, 0, 1), (1, 0, 0), 1)
    plane = QuadricSupport("plane", origin=(0, 0, 0), axis=(0, -1, w))
    curve = QuadricIntersectionCurve(first, plane, -.75*w, w, 1, "linear")
    p0, p1 = (tuple(float(v) for v in curve.evaluate(t)) for t in (0.0, 1.0))
    chart = StoredChart.bind(1, Cylinder((0, 0, d), (0, 0, 1), (1, 0, 0), 1, 4, -2, 4))
    paths = (curve, LinePath(p1, (0, 1, p1[2])), LinePath((0, 1, p1[2]), (0, 1, p0[2])), LinePath((0, 1, p0[2]), p0))
    loop = AngularLoop.bind(chart, tuple(ArrangementPath(path) for path in paths))
    try:
        verdict = loop.classify((.5, 0.), d/2)
    except TrimMembershipRefusal:
        return
    assert verdict != "Boundary"


def test_scalar_identity_never_rounds_the_supplied_witness():
    from fractions import Fraction

    from anygeometry.exact_predicates import _BudgetExhausted
    from anygeometry.r4_quadric_station import require_scalar_identity

    first = RuledSupport((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0)
    plane = QuadricSupport("plane", origin=(0, 0, 0), axis=(0, 0, 1))
    curve = QuadricIntersectionCurve(first, plane, 0.0, .25, 1, "linear")
    with pytest.raises(_BudgetExhausted):
        require_scalar_identity(curve, 0.0, [Fraction(1)+Fraction(1, 2**54), 0, 0])


def test_a_zero_argument_box_covers_both_signed_zeros(monkeypatch):
    # Codex round 7 MEDIUM: a libm within the stated bound may map -0.0 and +0.0 differently.
    import anygeometry.r4_published_span as span
    from anygeometry.exact_predicates import Canonical

    real = math.sin

    class Libm:
        def __getattr__(self, name):
            return getattr(math, name)

        @staticmethod
        def sin(x):
            return -2.0**-1074 if x == 0 and math.copysign(1, x) < 0 else real(x)

    monkeypatch.setattr(span, "math", Libm())
    sine, _cosine = span._libm(Canonical(1), (0.0, 0.0, 2000))
    assert sine[0] <= -2.0**-1074 and sine[1] >= 0.0


def test_scalar_identity_rejects_a_mixed_witness_and_keeps_a_negative_zero():
    from anygeometry.exact_predicates import _BudgetExhausted
    from anygeometry.r4_quadric_station import require_scalar_identity

    # Codex round 8 MEDIUM: np.asarray would round H+1 (an int) to H before the dtype check.
    big = 2.0**54
    first = RuledSupport((0, 0, big), (0, 0, 1), (1, 0, 0), 1.0)
    plane = QuadricSupport("plane", origin=(0, 0, big), axis=(0, 0, 1))
    curve = QuadricIntersectionCurve(first, plane, 0.0, .25, 1, "linear")
    point = curve.evaluate(0.0)
    require_scalar_identity(curve, 0.0, [float(v) for v in point])
    with pytest.raises(_BudgetExhausted):
        require_scalar_identity(curve, 0.0, [float(point[0]), 0, int(point[2])+1])
    calls = []
    original = QuadricIntersectionCurve.evaluate

    def spy(self, t):
        calls.append(math.copysign(1.0, t))
        return original(self, t)

    QuadricIntersectionCurve.evaluate = spy
    try:
        require_scalar_identity(curve, -0.0, curve.evaluate(-0.0))
    finally:
        QuadricIntersectionCurve.evaluate = original
    assert calls[-1] == -1.0
