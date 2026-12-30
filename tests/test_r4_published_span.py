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


def _within_true_ulps(value, y, ulps):
    """``|value - y| <= ulps * ulp(y)``, with the smaller binade's ulp when ``y`` is a power of
    two (the true value may lie just below one the reference rounded onto; Codex r9 LOW)."""
    from fractions import Fraction

    error = abs(Fraction(value)-y)
    if not y:
        return error <= ulps*Fraction(1, 2**1074)
    exponent = abs(y).numerator.bit_length()-abs(y).denominator.bit_length()
    if Fraction(2)**exponent >= abs(y):
        exponent -= 1                                   # now 2**exponent < |y| <= 2**(exponent+1)
    return error <= ulps*Fraction(2)**max(exponent-52, -1074)


def test_the_true_ulp_check_rejects_three_ulps_below_one():
    from fractions import Fraction

    assert not _within_true_ulps(float.fromhex("0x1.ffffffffffffdp-1"), Fraction(1), 2)
    assert not _within_true_ulps(float.fromhex("0x1.c1528065b7d53p-1"), Fraction(cos(.5)), 2)
    assert _within_true_ulps(1.0, Fraction(1), 2)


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
            assert _within_true_ulps(value, y, LIBM_ULPS), (x, value)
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


# --- decision 26: every span kind (Codex round 8, HIGH 1 and HIGH 2) -------------------------

def _level_arc(height, start, sweep):
    first = RuledSupport((0, 0, 0), (0, 0, 1), (1, 0, 0), 1)
    plane = QuadricSupport("plane", origin=(0, 0, height), axis=(0, 0, 1))
    return QuadricIntersectionCurve(first, plane, start, sweep, 1, "linear")


def _point(curve, t):
    return tuple(float(v) for v in curve.evaluate(t))


def _closed(chart, paths):
    return AngularLoop.bind(chart, tuple(ArrangementPath(path) for path in paths))


def _not(loop, uv, band, verdict):
    try:
        assert loop.classify(uv, band) != verdict
    except TrimMembershipRefusal:
        pass


def test_an_exact_only_line_station_does_not_certify_a_published_boundary():
    # Codex r8 HIGH 1: the line station t = 3/4 + d is not binary64; its neighbours publish
    # z = 0 and 2d, so no scalar point of the loop is within d/2 of the query at z = d.
    w, d = 2.0**-20, 2.0**-54
    top, bottom = _level_arc(.25, 0.0, w), _level_arc(-.75, w, -w)
    paths = (LinePath((1.0, 0.0, -.75), (1.0, 0.0, .25)), top,
             LinePath(_point(top, 1.0), _point(bottom, 0.0)), bottom)
    chart = StoredChart.bind(1, Cylinder((0, 0, d), (0, 0, 1), (1, 0, 0), 1, 1, -2, 4))
    _not(_closed(chart, paths), (.5, 0.), d/2, "Boundary")


@pytest.mark.parametrize("sweep", [1.0, 2*pi])
def test_a_line_end_that_publishes_elsewhere_does_not_close(sweep):
    # Codex r8 HIGH 1: LinePath (.., 2**54) -> (.., 1) publishes z = 1 - 2**54 + 2**54 = 0 at
    # t = 1, a unit gap to the arc at z = 1 that the exact line hides.
    big = 2.0**54
    top, bottom = _level_arc(big, 0.0, .5), _level_arc(1.0, .5, -.5)
    a, b = _point(top, 1.0), _point(bottom, 0.0)
    assert float(LinePath(a, b).evaluate(1.0)[2]) == 0.0
    paths = (top, LinePath(a, b), bottom, LinePath(_point(bottom, 1.0), _point(top, 0.0)))
    start = .25-sweep/2
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2*big, start, sweep))
    with pytest.raises(TrimMembershipRefusal):
        _closed(chart, paths).classify(((.25-start)/sweep, .25), 1e-9)


def test_an_off_support_chord_is_not_on_the_patch_boundary():
    # Codex r8 HIGH 2: the chord at z = 1 runs at radius cos(.5) under angle 0, .1224 from the
    # patch point (1, 0, 1); its lift alone would put it there.
    arc = _level_arc(0.0, -.5, 1.0)
    p, q = _point(arc, 0.0), _point(arc, 1.0)
    up, down = (q[0], q[1], 1.0), (p[0], p[1], 1.0)
    paths = (arc, LinePath(q, up), LinePath(up, down), LinePath(down, p))
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -1, 2))
    _not(_closed(chart, paths), (.5, 1.), 1e-9, "Boundary")


def test_a_line_off_the_support_does_not_close_the_loop():
    # Codex r8 HIGH 2: a radius-2 side between radius-1 ends leaves unit gaps at both joins.
    bottom, top = _level_arc(0.0, 0.0, .5), _level_arc(1.0, .5, -.5)
    p, q = _point(bottom, 1.0), _point(top, 0.0)
    side = LinePath((2*p[0], 2*p[1], 0.0), (2*q[0], 2*q[1], 1.0))
    paths = (bottom, side, top, LinePath(_point(top, 1.0), _point(bottom, 0.0)))
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.75, 2))
    with pytest.raises(TrimMembershipRefusal):
        _closed(chart, paths).classify((.5, .5), 1e-9)


def test_full_turn_clearance_keeps_other_query_copies_out_of_a_span_box():
    # Codex r9 HIGH: off-support arcs (a radius-1.25 cylinder about (.5, 0, 0)) are far from the
    # query in 3D, but a span box's uv enclosure holds another chart copy of the query; the
    # polygon chord then passes on the wrong side of that copy. The query is inside.
    from math import acos, tau

    first = RuledSupport((.5, 0, 0), (0, 0, 1), (1, 0, 0), 1.25)
    a = acos(-.65)
    slope = QuadricSupport("plane", origin=(0, 0, 1), axis=(1, 0, 1))
    level = QuadricSupport("plane", origin=(0, 0, 1.3125), axis=(0, 0, 1))
    lower = QuadricIntersectionCurve(first, slope, a, tau-2*a, 1, "linear")
    upper = QuadricIntersectionCurve(first, level, tau-a, -(tau-2*a), 1, "linear")
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2, -pi, tau))
    _not(_closed(chart, (lower, upper)), ((pi-3.12)/tau, .87445), 1e-6, "Exterior")


@pytest.mark.parametrize("witness", ["binary32", "memoryview", "none"])
def test_scalar_identity_refuses_every_witness_it_would_convert(witness):
    # Codex r9 MEDIUM: array('f') and its memoryview iterate as Python floats, so the element
    # check passed and np.asarray widened binary32; None raised a raw TypeError.
    from array import array

    from anygeometry.exact_predicates import _BudgetExhausted
    from anygeometry.r4_quadric_station import require_scalar_identity

    first = RuledSupport((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0)
    plane = QuadricSupport("plane", origin=(0, 0, 0), axis=(0, 0, 1))
    curve = QuadricIntersectionCurve(first, plane, 0.0, .25, 1, "linear")
    assert tuple(curve.evaluate(0.0)) == (1.0, 0.0, 0.0)
    point = {"binary32": array("f", [1, 0, 0]), "memoryview": memoryview(array("f", [1, 0, 0])),
             "none": None}[witness]
    with pytest.raises(_BudgetExhausted):
        require_scalar_identity(curve, 0.0, point)


def test_an_elliptic_span_encloses_its_published_heights():
    # Decision 26: z = H + sin(angle) publishes H for sin < 1/2 (ulp(H) = 1), so the published
    # arc runs at height H while the exact arc is .2588 above it at angle pi/12. The query
    # there is on the published boundary; the exact curve alone puts it outside.
    big = 2.0**52
    arc = EllipticArc((0, 0, big), (1, 0, 0), (0, 1, 1), 0.0, pi)
    angle = pi/12
    assert float(arc.evaluate(angle/pi)[2]) == big
    top = EllipticArc((0, 0, big+2), (1, 0, 0), (0, 1, 0), pi, -pi)
    paths = (arc, LinePath(_point(arc, 1.0), _point(top, 0.0)), top, LinePath(_point(top, 1.0), _point(arc, 0.0)))
    chart = StoredChart.bind(1, Cylinder((0, 0, big-1), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 4))
    _not(_closed(chart, paths), ((angle+.5)/4, .25), 1e-12, "Exterior")


def _span_curves():
    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.line_ranges import LineRange

    big = 2.0**52
    return [LinePath((1.0, 0.0, big), (1.0, 0.0, 1.0)), LinePath((.1, -.3, 2.0**54), (.7, .2, 1.0)),
            LinePath((3.0, 1e-310, -2.5), (-1.0, 5e-324, 1e3)),
            LineRange((.1, .2, .3), (1.7, -2.9, 1e16), (Fraction(1, 3), Fraction(5, 7))),
            BezierPath(((0.0, 0.0, big), (1.0, 3.0, 1.0), (.3, -1.0, 7.0))),
            BezierPath(((.1, .2, .3), (2.0**53, 1.0, -1.0))),
            EllipticArc((0, 0, big), (1, 0, 0), (0, 1, 1), 0.0, pi),
            EllipticArc((1e3, -2.0, .5), (3.0, .1, 0), (0, 2.5, .7), -1e5, 2.0),
            EllipticArc((0, 0, 0), (1e-150, 0, 0), (0, 1, 0), 1e10, -6.0)]


from fractions import Fraction  # noqa: E402


def test_every_span_bound_encloses_sampled_scalar_outputs():
    import random

    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.line_ranges import LineRange
    from anygeometry import r4_published_span as published

    bound = {LinePath: lambda c, b: published.line_published_range(c, b),
             LineRange: lambda c, b: published.line_range_published_range(c, b),
             BezierPath: lambda c, b: published.bezier_published_range(c, b),
             EllipticArc: lambda c, b: published.ellipse_published_range(Canonical(1), c, b)}
    rng = random.Random(26)
    checked = 0
    for curve in _span_curves():
        for lo, hi in ((0.0, 1.0), (0.0, 2.0**-30), (.25, .75), (.4999, .5001), (1-2.0**-40, 1.0), (.5, .5)):
            boxes = bound[type(curve)](curve, Box(Fraction(lo), Fraction(hi)))
            for t in [lo, hi, (lo+hi)/2]+[rng.uniform(lo, hi) for _ in range(200)]:
                point = curve.evaluate(t)
                for value, box in zip(point, boxes, strict=True):
                    assert box.lo <= Fraction(float(value)) <= box.hi, (curve, t)
                checked += 1
    assert checked > 5000


def test_line_deviation_bounds_every_sampled_published_point():
    import random

    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.r4_published_span import line_deviation

    rng = random.Random(27)
    for curve in _span_curves():
        if type(curve) is EllipticArc or (type(curve) is BezierPath and len(curve.controls) != 2):
            continue
        if type(curve) is LinePath:
            ends = [tuple(map(Fraction, p)) for p in (curve.start, curve.end)]
            exact = lambda t, ends=ends: tuple(a+Fraction(t)*(b-a) for a, b in zip(*ends))  # noqa: E731
        elif type(curve) is BezierPath:
            ends = [tuple(map(Fraction, p)) for p in curve.controls]
            exact = lambda t, ends=ends: tuple(a+Fraction(t)*(b-a) for a, b in zip(*ends))  # noqa: E731
        else:
            exact = curve.exact_point
        bound = line_deviation(curve)
        for t in [0.0, 1.0, .5]+[rng.random() for _ in range(500)]:
            for value, x, b in zip(curve.evaluate(t), exact(t), bound, strict=True):
                assert abs(Fraction(float(value))-x) <= b, (curve, t)


def test_platform_numpy_sin_and_cos_are_within_the_stated_ulp_bound():
    """Decision 26: numpy's float64 sin/cos (0-d and SIMD-length arrays) within ``NUMPY_ULPS`` ulp."""
    import numpy as np

    mpmath = pytest.importorskip("mpmath")
    from anygeometry.r4_published_span import NUMPY_ULPS

    values = _libm_arguments()
    for f, g in ((np.sin, mpmath.sin), (np.cos, mpmath.cos)):
        batch = f(np.asarray(values, dtype=np.float64))
        for x, many in zip(values, batch):
            one = f(np.asarray(x, dtype=np.float64))
            with mpmath.workprec(2200 if abs(x) > 1e17 else 200):
                sign, man, exp, _ = g(mpmath.mpf(x))._mpf_
            y = (-1)**sign*Fraction(man)*Fraction(2)**exp
            for value in (float(one), float(many)):
                assert abs(Fraction(value)-y) <= NUMPY_ULPS*(abs(y)/2**52+Fraction(1, 2**1074)), (x, value)
                assert _within_true_ulps(value, y, NUMPY_ULPS), (x, value)


def test_a_query_station_covers_its_published_point():
    # Decision 26 (query side): LinePath (1, 0, 2**54) -> (1, 0, 1) publishes (1, 0, 0) at t = 1,
    # on the loop's lower edge, while the exact station (1, 0, 1) is inside. Both must agree.
    from anygeometry.material_arrangement import MaterialDomain

    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -1, 2)
    low, high = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), -.5, 1), EllipticArc((0, 0, 2), (1, 0, 0), (0, 1, 0), .5, -1)
    loop = (low, LinePath(_point(low, 1.0), _point(high, 0.0)), high, LinePath(_point(high, 1.0), _point(low, 0.0)))
    domain = MaterialDomain(1, support, (tuple(ArrangementPath(c) for c in loop),))
    query = LinePath((1.0, 0.0, 2.0**54), (1.0, 0.0, 1.0))
    assert float(query.evaluate(1.0)[2]) == 0.0
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(query, 1.0, 1e-9)
    assert domain.contains(LinePath((1.0, 0.0, 3.0), (1.0, 0.0, 1.0)), 1.0, 1e-9)


@pytest.mark.parametrize("kind", ["cylinder", "bezier_quadric"])
def test_loop_spans_without_a_published_bound_refuse(kind):
    # Decision 26 open item: CylinderIntersectionCurve spans have no published-output bound in a
    # loop yet; a loop holding one refuses instead of using the exact curve (BezierQuadricCurve:
    # decision 61, bound).
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.exact_curves import CylinderIntersectionCurve

    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -2, 4)
    if kind == "cylinder":
        curve = CylinderIntersectionCurve(support, Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), 1.5, 4, 0, 1), -.5, 1, 1)
    else:
        from anygeometry.branch_algebra import BezierRuledSupport

        directrix = BezierRuledSupport(((0., 0., 0.), (.5, 0., 0.), (1., 0., 0.)), (0., 0., 1.))
        # z^2 = 1 - x^2 on the directrix x = t: z = sqrt(1 - t^2), a regular branch over [.2, .6].
        unit = QuadricSupport("general", matrix=(1., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(0., 0., 0.), constant=-1.)
        curve = BezierQuadricCurve(directrix, unit, .2, .4, 1)
    chart = StoredChart.bind(1, support)
    a, b = _point(curve, 0.0), _point(curve, 1.0)
    paths = (curve, LinePath(b, a))
    if kind == "cylinder":
        # docs/PARTIAL_LOOP_CERTIFICATION.md: on a partial chart the span binds and encloses its published output
        # (cylinder_published_range); only a full-turn chart (no seam lift of the published points) refuses.
        loop = _closed(chart, paths)
        assert loop.spans[0].source is curve
        # the span encloses every point the evaluator publishes (hull of exact and published output)
        from fractions import Fraction
        from anygeometry.exact_predicates import Canonical
        from anygeometry.r4_angular_loop import _lift
        from anygeometry.r4_trim_membership import _local_point

        engine = Canonical(1)
        for k in range(21):                    # singleton and narrow boxes: only the published bound can contain these
            for width in (0, 2**-12):
                lo = k/20
                hi = min(1.0, lo+width)
                (u, v), _, rho, _ = loop.spans[0].uv_rho(engine, engine.box(Fraction(lo), Fraction(hi)))
                for t in {lo, hi}:
                    local = _local_point(chart, tuple(engine.box(Fraction(float(c))) for c in curve.evaluate(t)))
                    pu, pv = _lift(engine, chart, local)
                    assert u.lo <= pu.lo and pu.hi <= u.hi and v.lo <= pv.lo and pv.hi <= v.hi, (k, width)
                    x, y, _ = local
                    radius = engine.sqrt(engine.add(engine.square(x), engine.square(y)))
                    assert rho.lo <= radius.lo and radius.hi <= rho.hi, (k, width)
        stale = CylinderIntersectionCurve(support, Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), 1.5, 4, 0, 1), -.5, 1, 1)
        object.__setattr__(stale, "start_angle", Fraction(-1, 2))          # not binary64 storage
        with pytest.raises(TrimMembershipRefusal, match="not stored as binary64"):
            _closed(chart, (stale, LinePath(_point(curve, 1.0), _point(curve, 0.0))))
        full = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, 0, 2*math.pi)
        full_curve = CylinderIntersectionCurve(full, Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), 1.5, 4, 0, 1), -.5, 1, 1)
        with pytest.raises(TrimMembershipRefusal, match="no published-output bound"):
            _closed(StoredChart.bind(1, full), (full_curve, LinePath(_point(full_curve, 1.0), _point(full_curve, 0.0))))
    else:
        # Owner decision 61: BezierQuadricCurve spans enclose their proved published output and bind.
        try:
            _closed(chart, paths)
        except TrimMembershipRefusal as refusal:
            assert "no published-output bound" not in str(refusal)


# --- Codex round 10 (review of b5874c7) ------------------------------------------------------

def test_a_station_band_does_not_fix_the_side_of_an_off_support_chord():
    # Codex r10 HIGH 1: the top chord at z = p/2 runs inside the cylinder, so both lifts of the
    # query station are far from it in space, yet the exact station (1, 0, p) lifts above it
    # (outside) and the published one (1, 0, 0) below it (inside).
    from anygeometry.material_arrangement import MaterialDomain

    p = 2.0**-20
    support = Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4, -1, 2)
    bottom = EllipticArc((0, 0, -1), (1, 0, 0), (0, 1, 0), -.5, 1)
    a, b = _point(bottom, 0.0), _point(bottom, 1.0)
    up, down = (b[0], b[1], p/2), (a[0], a[1], p/2)
    loop = (bottom, LinePath(b, up), LinePath(up, down), LinePath(down, a))
    domain = MaterialDomain(1, support, (tuple(ArrangementPath(c) for c in loop),))
    query = LinePath((1.0, 0.0, 2.0**54), (1.0, 0.0, p))
    assert float(query.evaluate(1.0)[2]) == 0.0
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(query, 1.0, 2*p)


def _vertical_loop(edge):
    """``edge`` runs down the line at angle 0 from z = 1 to z = 0, closed at angle .5."""
    bottom, top = _level_arc(0.0, 0.0, .5), _level_arc(1.0, .5, -.5)
    return (edge, bottom, LinePath(_point(bottom, 1.0), _point(top, 0.0)), top)


def test_a_loop_span_needs_binary64_storage():
    # Codex r10 HIGH 2: integer Bezier controls make the evaluator's work array truncate
    # (z(.5) publishes 0, not .5), which the float model does not describe.
    from anygeometry.arrangement_geometry import BezierPath

    curve = BezierPath(((1, 0, 1), (1, 0, 0)))
    assert float(curve.evaluate(.5)[2]) == 0.0
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.5, 1.5))
    with pytest.raises(TrimMembershipRefusal, match="stored as binary64"):
        _closed(chart, _vertical_loop(curve)).classify((1/3, .5), 1e-9)


def test_a_rebind_sees_storage_changed_in_place():
    # Codex r10 HIGH 4: list endpoints shifted up by 2 after a bind leave the loop open (a
    # fresh bind refuses); the cached bind would still call the old interior inside.
    edge = LinePath([1.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 1.5))
    loop = tuple(ArrangementPath(c) for c in _vertical_loop(edge))
    assert AngularLoop.bind(chart, loop).classify((.5, .125), 1e-9) == "Interior"
    edge.start[2] += 2.0
    edge.end[2] += 2.0
    with pytest.raises(TrimMembershipRefusal):
        AngularLoop.bind(chart, loop).classify((.5, .125), 1e-9)


def test_integer_line_ends_the_evaluator_converts_exactly_still_bind():
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.5, 1.5))
    assert _closed(chart, _vertical_loop(LinePath((1, 0, 1), (1, 0, 0)))).classify((1/3, .5), 1e-9) == "Boundary"


def test_a_rebind_sees_a_replaced_path_of_the_same_loop_object():
    # Codex r10 HIGH 4: the bind cache keys on the loop object; a list loop whose path is
    # replaced must not reuse the old bind.
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.5, 1.5))
    loop = [ArrangementPath(c) for c in _vertical_loop(LinePath((1.0, 0.0, 1.0), (1.0, 0.0, 0.0)))]
    first = AngularLoop.bind(chart, loop)
    loop[0] = ArrangementPath(LinePath((1.0, 0.0, 1.0), (1.0, 0.0, 0.0)))
    assert AngularLoop.bind(chart, loop) is not first


def test_an_axis_ray_box_keeps_the_published_displacement_for_clearance():
    # Codex r10 HIGH 3: the span from (1, 3, 0) to (1.25, 3.75, 10) lies on the ray through
    # (1, 3); its published point at t = .4 is within 1e-16 of the query, the query's radial
    # projection onto a full-turn cylinder through it (the walk's first boxes hold the axis).
    from anygeometry.arrangement_geometry import BezierPath
    import numpy as np

    span = BezierPath(((1.0, 3.0, 0.0), (1.25, 3.75, 10.0)))
    point = span.evaluate(.4)
    radius = 3.478505426185217
    angle = float(np.arctan2(point[1], point[0]))
    paths = (span, LinePath((1.25, 3.75, 10.0), (0.0, 3.75, 10.0)), LinePath((0.0, 3.75, 10.0), (0.0, 3.0, 0.0)),
             LinePath((0.0, 3.0, 0.0), (1.0, 3.0, 0.0)))
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), radius, 10, -pi, 2*pi))
    _not(_closed(chart, paths), ((angle+pi)/(2*pi), float(point[2])/10), 1e-16, "Exterior")


def test_published_bounds_refuse_storage_that_can_overflow():
    # Codex r10 MEDIUM: both ends are finite but z(.5) publishes inf.
    from anygeometry.exact_predicates import _BudgetExhausted
    from anygeometry.r4_published_span import ellipse_deviation

    big = 2.0**1023
    arc = EllipticArc((0, 0, big), (1, 0, big), (0, 1, 0), -.25, .5)
    assert math.isinf(float(arc.evaluate(.5)[2]))
    with pytest.raises(_BudgetExhausted):
        ellipse_deviation(arc)


def test_singleton_points_do_not_alias_signed_zero_starts(monkeypatch):
    # Codex r10 MEDIUM: arcs starting at 0.0 and -0.0 are equal as values; a sine allowed by
    # the platform model may publish them differently, so each needs its own singleton box.
    import math as _math
    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.r4_published_span import ellipse_published_range

    original = EllipticArc.evaluate

    def evaluate(self, parameters):
        point = original(self, parameters)
        if _math.copysign(1, self.start_angle) < 0:
            point = point.copy(); point[..., 1] = -2.0**-1074
        return point

    monkeypatch.setattr(EllipticArc, "evaluate", evaluate)
    plus, minus = (EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), s, -1.0) for s in (0.0, -0.0))
    assert plus == minus
    zero = Box(Fraction(0), Fraction(0))
    ellipse_published_range(Canonical(1), plus, zero)
    box = ellipse_published_range(Canonical(1), minus, zero)
    assert box[1].lo <= Fraction(-2.0**-1074)


# --- Codex round 11 (review of 1783b48) ------------------------------------------------------

def test_a_retained_classifier_refuses_once_its_storage_changed():
    # Codex r11 HIGH 1: the classifier object itself, not only a rebind, must not answer from
    # the storage it saw at bind.
    edge = LinePath([1.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 1.5))
    classifier = _closed(chart, _vertical_loop(edge))
    assert classifier.classify((.5, .125), 1e-9) == "Interior"
    edge.start[2] += 2.0
    edge.end[2] += 2.0
    with pytest.raises(TrimMembershipRefusal, match="changed after the bind"):
        classifier.classify((.5, .125), 1e-9)


def test_bezier_controls_in_a_custom_container_refuse():
    # Codex r11 HIGH 2: a list subclass hands numpy other controls (__array__) than iteration.
    import numpy as np
    from anygeometry.arrangement_geometry import BezierPath

    class Controls(list):
        def __array__(self, dtype=None, copy=None):
            return np.asarray([[1.0, 0.0, 3.0], [1.0, 0.0, 2.0]], dtype=dtype)

    curve = BezierPath(Controls([(1.0, 0.0, 1.0), (1.0, 0.0, 0.0)]))
    assert float(curve.evaluate(.5)[2]) == 2.5
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 1.5))
    with pytest.raises(TrimMembershipRefusal, match="stored as binary64"):
        _closed(chart, _vertical_loop(curve)).classify((1/3, .125), 1e-9)


def test_a_station_at_zero_covers_the_negative_zero_publication(monkeypatch):
    # Codex r11 HIGH 3: the exact parameter 0 has lost the caller's sign; an evaluator may
    # publish -0.0 elsewhere (here inside, under the chord) while +0.0 and the exact station
    # are outside.
    import math as _math
    from anygeometry.material_arrangement import MaterialDomain

    p = 2.0**-20
    support = Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4, -1, 2)
    bottom = EllipticArc((0, 0, -1), (1, 0, 0), (0, 1, 0), -.5, 1)
    a, b = _point(bottom, 0.0), _point(bottom, 1.0)
    up, down = (b[0], b[1], p/2), (a[0], a[1], p/2)
    loop = (bottom, LinePath(b, up), LinePath(up, down), LinePath(down, a))
    domain = MaterialDomain(1, support, (tuple(ArrangementPath(c) for c in loop),))
    query = LinePath((1.0, 0.0, p), (1.0, 0.0, 1.0))
    original = LinePath.evaluate

    def evaluate(self, parameters):
        if self is query and type(parameters) is float and parameters == 0 and _math.copysign(1, parameters) < 0:
            return original(self, parameters)-(0.0, 0.0, p)
        return original(self, parameters)

    monkeypatch.setattr(LinePath, "evaluate", evaluate)
    assert float(query.evaluate(-0.0)[2]) == 0.0 and float(query.evaluate(0.0)[2]) == p
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(query, 0.0, 2*p)


def test_a_span_remembers_its_own_enclosures_only():
    # Speed cut after r11: a span remembers its enclosures by level and parameter box. A
    # ``replace`` copy (the exact station's ``source=None``) starts afresh, and a remembered
    # enclosure equals a fresh one.
    from dataclasses import replace
    from fractions import Fraction

    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.r4_angular_loop import _Span

    support = Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4, -1, 2)
    chart = StoredChart.bind(1, support)
    arc = EllipticArc((0, 0, -1), (1, 0, 0), (0, 1, 0), -.5, 1)
    span = _Span.bind(chart, arc)
    t = Box(Fraction(0), Fraction(1, 2))
    first = span.uv_rho(Canonical(1), t)
    assert span.uv_rho(Canonical(1), t) == first == _Span.bind(chart, arc).uv_rho(Canonical(1), t)
    bare = replace(span, source=None)
    assert bare._memo == {} and bare._memo is not span._memo
    assert bare.uv_rho(Canonical(1), t) == replace(_Span.bind(chart, arc), source=None).uv_rho(Canonical(1), t)
    assert bare.uv_rho(Canonical(1), t)[0] != first[0]     # the published widening is the span's own


def test_a_retained_classifier_refuses_storage_changed_during_its_walk():
    # Codex r12 HIGH 1: storage changed from the walk's own ``check`` callback.
    edge = LinePath([1.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 1.5))
    classifier = _closed(chart, _vertical_loop(edge))

    def check():
        if edge.end[2] < 2:
            edge.start[2] += 2.0
            edge.end[2] += 2.0

    with pytest.raises(TrimMembershipRefusal, match="changed"):
        classifier.classify((.5, .125), 1e-9, check=check)


def test_a_retained_classifier_refuses_once_its_paths_were_replaced():
    # Codex r12 HIGH 1: a list-backed loop whose paths are replaced after the bind.
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 1.5))
    loop = [ArrangementPath(path) for path in _vertical_loop(LinePath((1.0, 0.0, 1.0), (1.0, 0.0, 0.0)))]
    classifier = AngularLoop.bind(chart, loop)
    assert classifier.classify((.5, .125), 1e-9) == "Interior"
    bottom, top = _level_arc(2.0, 0.0, .5), _level_arc(3.0, .5, -.5)
    loop[:] = [ArrangementPath(path) for path in (LinePath((1.0, 0.0, 3.0), (1.0, 0.0, 2.0)), bottom,
                                                   LinePath(_point(bottom, 1.0), _point(top, 0.0)), top)]
    with pytest.raises(TrimMembershipRefusal, match="changed"):
        classifier.classify((.5, .125), 1e-9)


def test_a_replaced_angular_loop_starts_without_derived_caches():
    # Codex r12 HIGH 2: ``replace`` must not carry the seam, ends or snapshot of other spans.
    from dataclasses import replace

    edge = LinePath((1.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 1.5))
    bound = _closed(chart, _vertical_loop(edge))
    assert bound.classify((.5, .125), 1e-9) == "Interior" and bound._memo
    copy = replace(bound)
    assert copy._memo == {} and copy._memo is not bound._memo


def test_span_memo_keeps_float_and_rational_boxes_apart():
    # Codex r12 LOW: Box(.1, .1) and Box(Fraction(.1), Fraction(.1)) hash alike but enclose apart.
    from fractions import Fraction

    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.r4_angular_loop import _Span

    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 1.5))
    curve = BezierPath(((1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (1.0, 0.0, 1.0)))
    rational = Box(Fraction(.1), Fraction(.1))
    fresh = _Span.bind(chart, curve)._points(Canonical(1), rational)
    span = _Span.bind(chart, curve)
    span._points(Canonical(1), Box(.1, .1))
    assert span._points(Canonical(1), rational) == fresh


# --- CylinderIntersectionCurve published range (owner decisions 13, 19, 26, 46) -------------

def _cylinder_curves():
    """Charts of every mode and branch, transformed ones, node-treated linear charts and node pairs'
    fold charts (the internal tangent pair of test_hub_tangency)."""
    import math

    from anygeometry.analytic_supports import cylinder_cylinder_support
    from anygeometry.exact_curves import CylinderIntersectionCurve, _node_treatment

    fold = math.asin(.6)
    first = Cylinder(origin=(0, 0, -2), axis=(0, 0, 1), radius=1.0, height=4.0, radial_direction=(1, 0, 0))
    second = Cylinder(origin=(-2, 0, 0), axis=(1, 0, 0), radius=.6, height=4.0, radial_direction=(0, 1, 0))
    move = ((0.0, -1.0, 0.0, 3.5), (1.0, 0.0, 0.0, -.25), (0.0, 0.0, 1.0, 1e3), (0, 0, 0, 1))
    skew = ((.8, -.6, .1, 1e-3), (.6, .8, -.2, 7.0), (.05, .1, 1.0, -2.5), (0, 0, 0, 1))
    curves = []
    for mode, start, sweep in (("right_square", 0.0, fold), ("left_square", fold, -fold), ("both_sine", -fold, 2*fold),
                               ("right_square", .3, fold-.3), ("linear", -.5, 1.0)):
        for branch in (1, -1):
            curve = CylinderIntersectionCurve(first, second, start, sweep, branch, parameterization=mode)
            curves += [curve, curve.transformed(move), curve.transformed(skew)]
    tilted = Cylinder(origin=(-3, .2, .1), axis=(.95, .3, .1), radius=.45, height=6.0, radial_direction=(0, 0, 1))
    pipe = Cylinder(origin=(5., -1., 2.), axis=(0, .6, .8), radius=1.3, height=9.0, radial_direction=(1, 0, 0))
    wide = Cylinder(origin=(.5, -9., .3), axis=(.2, 1, -.1), radius=2.5, height=20.0, radial_direction=(0, 0, 1))
    for other in (tilted, wide):
        curves += [c for c in cylinder_cylinder_support(pipe if other is wide else first, other, tolerance=1e-9).curves
                   if isinstance(c, CylinderIntersectionCurve)]
    # A certified node pair (two unit pipes, x and y axes): linear charts carry node treatment.
    unit_x = Cylinder((-4., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 8., 0., 2*math.pi)
    unit_y = Cylinder((0., -4., 0.), (0., 1., 0.), (0., 0., 1.), 1., 8.)
    for start, sweep in ((0., .5), (.1, 1.), (2.9, .2415926535897931), (0., math.pi)):
        for branch in (1, -1):
            curve = CylinderIntersectionCurve(unit_x, unit_y, start, sweep, branch)
            assert _node_treatment(curve)
            curves.append(curve)
    turn = 0.35180855140225564
    axis = (math.cos(turn), math.sin(turn), 0.)
    for radial_z, start, end in ((-1., 0., 2*math.pi), (1., 0., 2*math.pi), (-1., 6.5*math.pi, 7.8*math.pi)):
        big = Cylinder((-30., 0., 0.), (1., 0., 0.), (0., 0., radial_z), 13., 60., start, end-start)
        small = Cylinder((-30.*axis[0], -30.*axis[1], 6.), axis, (0., 0., 1.), 7., 60.)
        try:
            support = cylinder_cylinder_support(big, small, tolerance=1e-9)
        except ValueError:
            continue           # beyond four turns this pair's simple folds refuse typed (test_hub_tangency)
        curves += [c for c in support.curves if isinstance(c, CylinderIntersectionCurve)]
    # Fold charts of the same pair (radial_z = -1): simple folds of sign -1 at 1.4938 and 4.7894; the
    # charts anchored a sqrt(eps) beside the node (3.14159267) are admitted with node treatment too.
    big = Cylinder((-30., 0., 0.), (1., 0., 0.), (0., 0., -1.), 13., 60., 0., 2*math.pi)
    small = Cylinder((-30.*axis[0], -30.*axis[1], 6.), axis, (0., 0., 1.), 7., 60.)
    for mode, start, sweep in (("left_square", 1.493797186138073, .3), ("right_square", 1.793797186138073, -.3),
                               ("left_square", 4.7893881210415135, -.3), ("right_square", 4.489388121041514, .3),
                               ("both_sine", 1.493797186138073, .6), ("left_square", 3.1415926746632175, .3),
                               ("right_square", 2.841592632516369, .3)):
        for branch in (1, -1):
            curve = CylinderIntersectionCurve(big, small, start, sweep, branch, mode)
            assert _node_treatment(curve)
            curves.append(curve)
    return curves


_CYLINDER_BOXES = ((0.0, 1.0), (0.0, 2.0**-30), (2.0**-1000, 2.0**-900), (.25, .75), (.4999, .5001), (.5, .5),
                   (.1, .1000001), (1-2.0**-40, 1.0), (.3, .3+2.0**-45), (0.0, 0.0), (1.0, 1.0))


def test_cylinder_published_range_encloses_scalar_and_batch_outputs():
    import math
    import random

    import numpy as np

    from anygeometry.exact_curves import _node_treatment
    from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted
    from anygeometry.r4_published_span import cylinder_published_range

    rng = random.Random(7)
    curves = _cylinder_curves()
    modes = {c.parameterization for c in curves}
    assert modes == {"linear", "left_square", "right_square", "both_sine"}
    assert any(_node_treatment(c) and c.parameterization != "linear" for c in curves)
    checked = certified = refused = 0
    for curve in curves:
        for lo, hi in _CYLINDER_BOXES:
            try:
                boxes = cylinder_published_range(Canonical(1), curve, Box(Fraction(lo), Fraction(hi)))
            except _BudgetExhausted:
                refused += 1
                continue
            certified += 1
            samples = [lo, hi, (lo+hi)/2, math.nextafter(lo, 1.0), math.nextafter(hi, 0.0)]
            samples += [rng.uniform(lo, hi) for _ in range(60)]
            samples = [t for t in samples if lo <= t <= hi]
            points = []
            for t in samples:
                try:
                    points.append(curve.evaluate(t))
                except ValueError:
                    continue
            # The contract is the scalar output (decision 18); interior boxes mirror order-free bounds,
            # so they also hold the batch (SIMD) output there. Singletons and t = 0, 1 are scalar only.
            interior = [t for t in samples if 0 < t < 1] if lo < hi else []
            try:
                points += list(curve.evaluate(np.asarray(interior))) if interior else []
            except ValueError:
                pass
            for point in points:
                for value, box in zip(point, boxes, strict=True):
                    assert box.lo <= Fraction(float(value)) <= box.hi, (curve, lo, hi, point, boxes)
                checked += 1
    assert certified >= .9*(certified+refused), (certified, refused)
    assert checked > 20000


def test_cylinder_published_range_is_tight_on_narrow_boxes():
    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.r4_published_span import cylinder_published_range

    for curve in _cylinder_curves():
        for t in (.1, .37, .5, .81):
            try:
                curve.evaluate(t), curve.evaluate(t+2.0**-40)
            except ValueError:
                continue        # no published output (a both_sine half not ending at a fold): loose is fine
            lo, hi = t, t+2.0**-40
            boxes = cylinder_published_range(Canonical(1), curve, Box(Fraction(lo), Fraction(hi)))
            scale = 1+max(abs(float(v)) for v in curve.evaluate(t))
            assert max(float(b.hi-b.lo) for b in boxes) <= 1e-6*scale, (curve, t, boxes)


def test_cylinder_published_range_is_empty_without_a_binary64_parameter_and_refuses_other_types():
    from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted
    from anygeometry.r4_published_span import cylinder_published_range

    curve = _cylinder_curves()[0]
    third = Fraction(1, 3)
    assert cylinder_published_range(Canonical(1), curve, Box(third, third)) is None
    with pytest.raises(_BudgetExhausted):
        cylinder_published_range(Canonical(1), LinePath((0, 0, 0), (1, 0, 0)), Box(Fraction(0), Fraction(1)))


def test_platform_dot_and_square_are_within_the_stated_model():
    """Items 5 and 6: float64 ``@``/``np.sum`` within the any-order bound; ``x**2`` within ``LIBM_ULPS``."""
    import random

    import numpy as np

    from anygeometry.r4_published_span import LIBM_ULPS

    rng = random.Random(11)
    u = Fraction(1, 2**53)
    for _ in range(20000):
        x = np.asarray([rng.uniform(-1, 1)*2.0**rng.randint(-60, 60) for _ in range(3)])
        y = np.asarray([rng.uniform(-1, 1)*2.0**rng.randint(-60, 60) for _ in range(3)])
        exact = sum(Fraction(float(a))*Fraction(float(b)) for a, b in zip(x, y))
        bound = 3*u/(1-3*u)*sum(abs(Fraction(float(a))*Fraction(float(b))) for a, b in zip(x, y))+3*Fraction(1, 2**1074)
        assert abs(Fraction(float(x @ y))-exact) <= bound
        assert abs(Fraction(float(np.sum(x*x)))-sum(Fraction(float(a*a)) for a in x)) <= bound+sum(
            abs(Fraction(float(a*a))) for a in x)*3*u
        v = float(x[0])
        for square in (v**2, np.float64(v)**2):
            assert abs(Fraction(float(square))-Fraction(v)**2) <= LIBM_ULPS*(abs(Fraction(v)**2)/2**52+Fraction(1, 2**1074))


def _big_pair(K=2.0**520, height=8.0):
    from anygeometry.exact_curves import CylinderIntersectionCurve

    first = Cylinder((K, K, K), (1., 0., 0.), (0., 0., 1.), 1., height)
    second = Cylinder((K, K, K), (0., 1., 0.), (0., 0., 1.), 2., 8.)
    return lambda transform: CylinderIntersectionCurve(first, second, .1, .1, 1, "linear", transform)


@pytest.mark.parametrize("row", [(2.0**505, -2.0**505, 0., 0.), (2.0**503, 2.0**503, -2.0**503, 0.)])
def test_cylinder_range_refuses_when_a_dot_product_overflows(row):
    # Codex cyl r1 HIGH 1: scalar evaluate() publishes an infinity; the range must not be finite.
    from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted
    from anygeometry.r4_published_span import cylinder_published_range

    curve = _big_pair()((row, (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.)))
    with pytest.raises(_BudgetExhausted):
        cylinder_published_range(Canonical(1), curve, Box(Fraction(.49), Fraction(.51)))


def test_cylinder_range_refuses_storage_outside_the_supported_range():
    # Codex cyl r1 MEDIUM 4: every stored field is gated, singletons included.
    from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted
    from anygeometry.r4_published_span import cylinder_published_range

    identity = ((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    shifted = ((1., 0., 0., 2.0**1021), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    tall = _big_pair(K=0., height=2.0**1021)(identity)
    for curve, box in ((_big_pair(K=0.)(shifted), (.5, .5)), (tall, (.5, .5)), (tall, (.4, .6))):
        with pytest.raises(_BudgetExhausted):
            cylinder_published_range(Canonical(1), curve, Box(Fraction(box[0]), Fraction(box[1])))


def test_node_reduction_follows_both_turns_at_a_tie():
    # Codex cyl r1 MEDIUM 3: psi/(2 pi) == .5 exactly; a ties-away round picks turn 1.
    from anygeometry.r4_published_span import _box, _float_reduction

    boxes = _float_reduction(_box(math.pi, math.pi))
    assert min(b[0] for b in boxes) <= math.pi-2*math.pi and max(b[1] for b in boxes) >= math.pi


def test_platform_numpy_sqrt_is_correctly_rounded():
    import random

    import numpy as np

    rng = random.Random(5)
    for x in [math.nextafter(1.0, 0.0), math.nextafter(4.0, 0.0), 2.0**-1074]+[
            rng.uniform(0, 4)*2.0**rng.randint(-1070, 1000) for _ in range(20000)]:
        for y in (float(np.sqrt(np.float64(x))), float(np.sqrt(np.asarray(x))), float(np.sqrt(np.asarray([x]*9))[4])):
            f = Fraction(y)
            below = (f+Fraction(math.nextafter(y, 0.0)))/2
            above = (f+Fraction(math.nextafter(y, math.inf)))/2
            assert below**2 <= x <= above**2, x


def test_cylinder_range_refuses_object_storage_and_a_mode_subclass():
    # Codex cyl r2: an object-dtype support row; a str subclass comparing differently than in the evaluator.
    import numpy as np

    from anygeometry.exact_curves import CylinderIntersectionCurve
    from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted
    from anygeometry.r4_published_span import cylinder_published_range

    class Mode(str):
        # The mirror asks ``!= "right_square"``; the evaluator asks ``==``.
        def __ne__(self, other):
            return False if other == "right_square" else str.__ne__(self, other)

    def build(mode):  # fresh supports per curve: a mutation of one must not reach the other
        first = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
        second = Cylinder((-2., 0., 0.), (1., 0., 0.), (0., 1., 0.), .6, 4.)
        fold = math.asin(.6)
        return CylinderIntersectionCurve(first, second, fold, -fold, 1, parameterization=mode)

    box = Box(Fraction(.49), Fraction(.51))
    with pytest.raises(_BudgetExhausted):
        cylinder_published_range(Canonical(1), build(Mode("left_square")), box)
    curve = build("left_square")
    object.__setattr__(curve.first, "origin", np.asarray(curve.first.origin, dtype=object))
    with pytest.raises(_BudgetExhausted):
        cylinder_published_range(Canonical(1), curve, box)


@pytest.mark.parametrize("row", [1.0, [[1.0, 0.0, 0.0]]], ids=["0d", "2d"])
def test_array_rows_of_the_wrong_shape_are_refused(row):
    # A 0-d array raised TypeError from len() instead of the documented refusal.
    import numpy as np

    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.exact_curves import CylinderIntersectionCurve
    from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted
    from anygeometry.r4_published_span import cylinder_published_range, stored_geometry

    first = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    second = Cylinder((-2., 0., 0.), (1., 0., 0.), (0., 1., 0.), .6, 4.)
    fold = math.asin(.6)
    curve = CylinderIntersectionCurve(first, second, fold, -fold, 1, parameterization="left_square")
    object.__setattr__(curve.first, "origin", np.asarray(row))
    with pytest.raises(_BudgetExhausted):
        cylinder_published_range(Canonical(1), curve, Box(Fraction(.49), Fraction(.51)))
    line = LinePath((0., 0., 0.), (1., 0., 0.))
    object.__setattr__(line, "start", np.asarray(row))
    with pytest.raises(_BudgetExhausted):
        stored_geometry(line)


def test_a_restored_storage_is_walked_afresh_after_a_change_refusal():
    # Codex merge review r1 (MEDIUM): a walk whose check moved an edge refused, but the spans kept the
    # enclosures formed from the moved edge; once the edge was restored, the same (cached) bind refused
    # at its closure check where a fresh bind answers Interior.
    edge = LinePath([1.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 1.5))
    loop = tuple(ArrangementPath(path) for path in _vertical_loop(edge))
    classifier = AngularLoop.bind(chart, loop)
    moved = [False]

    def check():
        if not moved[0]:
            moved[0] = True
            edge.start[2] += 2.0
            edge.end[2] += 2.0

    with pytest.raises(TrimMembershipRefusal, match="changed"):
        classifier.classify((.5, .125), 1e-9, check=check)
    edge.start[2] -= 2.0
    edge.end[2] -= 2.0
    fresh = AngularLoop._bind(chart, loop).classify((.5, .125), 1e-9)
    assert fresh == "Interior"
    assert AngularLoop.bind(chart, loop).classify((.5, .125), 1e-9) == fresh


def test_an_interrupted_walk_keeps_its_exception_and_does_not_poison_the_bind():
    # Codex merge review r2 (P2, raise path): a check that moved an edge and then raised left the cached
    # bind holding enclosures of the moved edge; after the edge was restored the cached bind refused its
    # closure where a fresh bind answers Interior. The caller's own exception must come through unchanged.
    # (A check that changes and restores the storage within one walk is outside the supported range:
    # ``AngularLoop.classify``.)
    edge = LinePath([1.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 1.5))
    loop = tuple(ArrangementPath(path) for path in _vertical_loop(edge))
    classifier = AngularLoop.bind(chart, loop)
    calls = [0]

    class Cancelled(Exception):
        pass

    def check():
        calls[0] += 1
        if calls[0] == 1:
            edge.start[2] += 2.0
            edge.end[2] += 2.0
        elif calls[0] == 3:
            raise Cancelled()

    with pytest.raises(Cancelled):
        classifier.classify((.5, .125), 1e-9, check=check)
    edge.start[2] -= 2.0
    edge.end[2] -= 2.0
    fresh = AngularLoop._bind(chart, loop).classify((.5, .125), 1e-9)
    assert fresh == "Interior"
    assert AngularLoop.bind(chart, loop).classify((.5, .125), 1e-9) == fresh


# --- BezierQuadricCurve (owner decisions 19, 26, 61) -------------------------------------------

def test_platform_integer_pow_is_within_the_stated_ulp_bound():
    """Item 8: ``x ** m`` (a float and an int; CPython calls C ``pow``) is within ``LIBM_ULPS``
    ulp of the exact power, checked against the exact rational power for m in 1..16, densely on
    the Bernstein scale bases [.5, 1] and across binades."""
    import random
    from fractions import Fraction

    from anygeometry.r4_published_span import _POW_DEGREE, LIBM_ULPS

    rng = random.Random(20261210)
    bases = [.5, math.nextafter(.5, 1.0), math.nextafter(1.0, 0.0), 1.0, .75, 2.0**-60, 2.0**60]
    bases += [rng.uniform(.5, 1.0) for _ in range(3000)]
    bases += [math.nextafter(1.0, 0.0)**rng.randint(1, 2**20) for _ in range(200)]
    bases += [rng.uniform(1, 2)*2.0**rng.randint(-60, 59) for _ in range(1000)]
    worst = 0.0
    for m in range(1, _POW_DEGREE+1):
        for x in bases:
            value = x**m
            y = Fraction(x)**m
            error = abs(Fraction(value)-y)
            assert error <= LIBM_ULPS*(abs(y)/2**52+Fraction(1, 2**1074)), (x, m)
            assert _within_true_ulps(value, y, LIBM_ULPS), (x, m)
            worst = max(worst, float(error/(abs(y)/2**52)))
    assert worst <= LIBM_ULPS


def _bq_curves():
    from anygeometry.branch_supports import bezier_quadric_support
    from anygeometry.extrusions import BezierDirectrix
    from anygeometry.surfaces import Cone, ExtrudedSurface

    cubic = ((0., 0., 0.), (1., 2., 0.), (2., -1., 0.), (3., 1., 0.))
    quartic = ((0., 0., 0.), (1., 2., 0.), (2., -1., 0.), (3., 2., 0.), (4., 0., 0.))

    def wall(controls=cubic, vector=(.25, 0., 1.5)):
        return ExtrudedSurface(BezierDirectrix(controls), vector)

    cases = [  # the constructions of tests/test_branch_curves.py: every parameterization
        (wall(), Cylinder((-2., .4, .6), (1., 0., 0.), (0., 1., 0.), .7, 8.)),
        (wall(), Cylinder((-2., .5, .7), (1., 0., 0.), (0., 1., 0.), .3, 8.)),
        (wall(), Cone((-2., .5, .8), (1., 0., 0.), (0., 1., 0.), .1, 1., 8.)),
        (wall(quartic), Cylinder((-2., .5, .7), (math.cos(.17), 0., math.sin(.17)), (0., 1., 0.), .4, 8.)),
        (wall(), Cylinder((-2., 0., 0.), (1., 0., 0.), (0., 1., 0.), .3, 8.)),
        (wall(cubic, (1., 0., .01)), Cylinder((-2., .5, .01), (1., 0., 0.), (0., 1., 0.), .3, 8.)),
        (wall(cubic, (1., 0., .125)), Cone((-2., .5, .4), (1., 0., 0.), (0., 1., 0.), .25, 1.125, 7.)),
    ]
    curves = [curve for first, second in cases for curve in bezier_quadric_support(first, second).curves]
    move = ((0.0, -1.0, 0.0, 3.5), (1.0, 0.0, 0.0, -.25), (0.0, 0.0, 1.0, 1e3), (0, 0, 0, 1))
    curves += [curves[i].transformed(move) for i in (0, 3, len(curves)-1)]
    return curves


def test_bezier_quadric_range_encloses_every_sampled_scalar_output():
    import random
    from fractions import Fraction

    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.r4_published_span import bezier_quadric_published_range

    rng = random.Random(61)
    curves = _bq_curves()
    assert {curve.parameterization for curve in curves} == {"linear", "left_square", "right_square", "both_sine"}
    assert any(curve.plan().linear for curve in curves) and any(not curve._identity for curve in curves)
    checked = 0
    for curve in curves:
        specs = [(0.0, 1.0), (0.0, 2.0**-30), (.25, .75), (.4999, .5001), (.5, math.nextafter(.5, 1.0)),
                 (math.nextafter(.5, 0.0), .5), (1-2.0**-40, 1.0), (0.0, 5e-324), (0.0, 1e-300),
                 (.5, .5), (0.0, 0.0), (1.0, 1.0), (1-1e-9, 1.0), (0.0, 1e-9)]
        for _ in range(12):
            centre, half = rng.random(), 2.0**-rng.randint(1, 48)
            specs.append((max(0.0, centre-half), min(1.0, centre+half)))
        for lo, hi in specs:
            boxes = bezier_quadric_published_range(Canonical(1), curve, Box(Fraction(lo), Fraction(hi)))
            samples = [lo, hi, (lo+hi)/2, math.nextafter(lo, 2.0), math.nextafter(hi, -1.0)]
            samples += [rng.uniform(lo, hi) for _ in range(60)] + ([-0.0] if lo == 0 else [])
            for t in samples:
                if not lo <= t <= hi:
                    continue
                point = curve.evaluate(t)
                for value, box in zip(point, boxes, strict=True):
                    assert box.lo <= Fraction(float(value)) <= box.hi, (curve, lo, hi, t)
                checked += 1
    assert checked > 15000


def test_bezier_quadric_range_shrinks_with_the_parameter_box():
    from fractions import Fraction

    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.r4_published_span import bezier_quadric_published_range

    for curve in _bq_curves():
        for centre in (.3141, .5, 2.0**-20):
            boxes = bezier_quadric_published_range(Canonical(1), curve,
                                                   Box(Fraction(centre), Fraction(centre+2.0**-30)))
            scale = max(1.0, *(abs(float(v)) for v in curve.evaluate(centre)))
            assert max(float(box.hi-box.lo) for box in boxes) < 1e-6*scale, (curve, centre)
            tiny = bezier_quadric_published_range(Canonical(1), curve,
                                                  Box(Fraction(centre), Fraction(centre+2.0**-50)))
            assert max(float(box.hi-box.lo) for box in tiny) < 1e-9*scale, (curve, centre)


def test_bezier_quadric_range_refuses_overflow_and_other_kinds_and_is_empty_without_floats():
    from fractions import Fraction

    from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted
    from anygeometry.r4_published_span import bezier_quadric_published_range

    curve = _bq_curves()[0]
    huge = curve.transformed(((1e308, 1e308, 1e308, 1.79e308), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
    assert not all(math.isfinite(v) for v in huge.evaluate(.5))      # the evaluator publishes inf
    for lo, hi in ((.25, .75), (.5, .5)):
        with pytest.raises(_BudgetExhausted):
            bezier_quadric_published_range(Canonical(1), huge, Box(Fraction(lo), Fraction(hi)))
    with pytest.raises(_BudgetExhausted):
        bezier_quadric_published_range(Canonical(1), _sample_curves()[0], Box(Fraction(0), Fraction(1)))
    tenth = Fraction(1, 10)
    assert bezier_quadric_published_range(Canonical(1), curve, Box(tenth, tenth)) is None


@pytest.mark.parametrize("interrupt", ["refusal", "cancellation"])
def test_an_interrupted_closure_check_does_not_poison_the_bind(interrupt):
    # Codex gap1 review r2 (M6): ``require_closed`` kept enclosures formed while its check had moved an edge
    # when the check refused or raised; after the edge was restored the cached bind reused them. It now has
    # the storage discipline of ``classify``: a refusal reports the change, a cancellation keeps its identity.
    edge = LinePath([1.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 4, -.5, 1.5))
    loop = tuple(ArrangementPath(path) for path in _vertical_loop(edge))
    classifier = AngularLoop.bind(chart, loop)
    calls = [0]

    class Cancelled(Exception):
        pass

    def check():
        calls[0] += 1
        if calls[0] == 1:
            edge.start[2] += 2.0
            edge.end[2] += 2.0
        elif calls[0] == 3 and interrupt == "cancellation":
            raise Cancelled()

    with pytest.raises(Cancelled if interrupt == "cancellation" else TrimMembershipRefusal):
        classifier.require_closed(1e-9, check=check)
    edge.start[2] -= 2.0
    edge.end[2] -= 2.0
    assert not AngularLoop.bind(chart, loop)._drop_if_changed()
    assert all(key == "snapshot" or type(key) is not tuple or key[0] != "closed" for key in classifier._memo)
    assert AngularLoop.bind(chart, loop).classify((.5, .125), 1e-9) == "Interior"


@pytest.mark.parametrize("seed", range(6))
def test_published_range_follows_the_direct_root_at_a_fold_on_the_base_curve(seed):
    """Where q is a rounding residue the evaluator of a fold chart takes (-b + branch r)/(2a), and so must its bound."""
    import numpy as np
    from fractions import Fraction
    from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted
    from anygeometry.quadric_supports import charts_support
    from anygeometry.r4_published_span import published_range
    from anygeometry.r4_quadric_station import fold_branch_enclosure

    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    x, y, z = (q * np.sign(np.linalg.det(q))).T
    main, branch = Cylinder((0., 0., 0.), tuple(z), tuple(x), 10., 20.), Cylinder(tuple(-20.*x), tuple(x), tuple(y), 2.5, 40.)
    engine, bounded, enclosed = Canonical(2), set(), set()
    for curve in charts_support(main, branch).curves:
        for lo, hi in ((0., 0.), (1., 1.), (0., 2.**-60), (1-2.**-50, 1.), (2.**-40, 2.**-39), (.25, .2500001)):
            box = Box(Fraction(lo), Fraction(hi))
            points = [curve.evaluate(float(t)) for t in np.linspace(lo, hi, 9)]
            for form in (published_range, fold_branch_enclosure):
                try:
                    found = form(engine, curve, box)
                except _BudgetExhausted:
                    continue                                                # refused, never wrong
                bounded.add(form)
                assert all(side.lo <= Fraction(float(v)) <= side.hi for p in points for v, side in zip(p, found))
                if lo == hi:
                    enclosed.add(form)
                    assert max(float(side.hi-side.lo) for side in found) < 1e-6
    assert published_range in enclosed and bounded == {published_range, fold_branch_enclosure}


def test_published_range_keeps_its_answer_where_the_leading_coefficient_vanishes():
    """A cone and a second surface with A = 0 at the end: the evaluator takes c/q there, and so does the bound."""
    from fractions import Fraction
    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_published_span import published_range
    from anygeometry.surfaces import Cone

    b = 2.**-30
    support = QuadricSupport("general", matrix=(1., 0., 0., 0., 0., 0., 0., 0., -1.), linear=(0., 0., b/2), constant=-b*b)
    curve = QuadricIntersectionCurve(Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0., 1., 1.), support, math.pi/6, -math.pi/6, 1,
                                     "left_square")
    assert tuple(curve.evaluate(1.)) == (b, 0., b)
    box = published_range(Canonical(2), curve, Box(Fraction(1), Fraction(1)))
    assert box is not None and all(part.lo <= Fraction(float(v)) <= part.hi for part, v in zip(box, curve.evaluate(1.)))
