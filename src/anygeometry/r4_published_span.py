"""Rigorous range of the scalar evaluator's binary64 output over a parameter box.

Owner decision 19 (2026-12-09): an angular-loop span must enclose every point
``QuadricIntersectionCurve.evaluate(t)`` publishes for a binary64 ``t`` in its parameter box,
not only the points at the box ends. Sampling cannot give that; this module bounds it from a
stated platform model.

Platform model (a stated assumption, checked by ``tests/test_r4_published_span.py``):

1. Python ``float`` arithmetic (and numpy ``float64`` scalar arithmetic) is IEEE 754 binary64
   with round-to-nearest. Each ``+ - * /`` written in ``QuadricIntersectionCurve._evaluate_scalar``
   and ``FloatSystem.abc_scalar`` / ``discriminant_scalar`` / ``difference_scalar`` is rounded
   once: CPython executes them one operation at a time (no fused multiply-add, no extended
   precision).
2. ``math.sqrt`` is correctly rounded (IEEE 754 requires it).
3. ``math.sin`` and ``math.cos`` are within ``LIBM_ULPS`` units in the last place of the exact
   value for every finite binary64 argument, with ``ulp(y) <= 2**-52*|y| + 2**-1074``.

Item 1 makes plain float arithmetic on interval endpoints rigorous here, not merely
approximate: round-to-nearest is monotone and each operation is monotone in each argument on
sign-fixed boxes, so the binary64 result of one operation over operand boxes lies between the
binary64 results of the same operation at the box corners. The boxes below are therefore
enclosures of the *floats* the evaluator can produce (not of the exact curve). Discrete
branches of the evaluator are followed on every side the boxes allow; a branch whose value
cannot be bounded (a division by a box containing zero, an overflow) refuses.
"""

import math
from fractions import Fraction

from .exact_predicates import Box, _BudgetExhausted, exact

LIBM_ULPS = 2
"""Stated accuracy of ``math.sin`` / ``math.cos`` in ulp (owner decision 19, platform-tested)."""

_TINY = 2.0**-1074
_ULP = Fraction(1, 2**52)
_LIBM_FLOOR = LIBM_ULPS*Fraction(_TINY)
# Fold charts: below this parameter the radical is f*sqrt(...) with f < 2**-400, so a coarse
# bound on the anchored difference quotient costs nothing; above it no half-angle underflows.
_SMALL_FOLD = 2.0**-400
_ZERO = 2000            # quantum of a box holding only zero


# A box is (lo, hi, e): every float it stands for lies in [lo, hi] and is an integer multiple
# of 2**e. The quantum survives rounding: the exact sum or product of multiples of 2**e1, 2**e2
# is a multiple of 2**min(e1, e2) or 2**(e1+e2), and rounding a multiple of 2**e to nearest
# gives a multiple of 2**e (it is representable below 2**(e+53); above, floats are spaced by
# at least 2**e). Every float is a multiple of 2**-1074, and a float of magnitude at least 2**k
# is a multiple of 2**(k-52). So a box value that is not zero is at least 2**e in magnitude.

def _box(lo, hi, e=-1074):
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise _BudgetExhausted()
    if lo > 0 or hi < 0:
        least = lo if lo > 0 else -hi
        e = max(e, math.frexp(least)[1]-53)
    elif lo == hi == 0:
        e = _ZERO
    return lo, hi, max(e, -1074)


def _const(value):
    v = float(value)
    if v != value:
        raise _BudgetExhausted()            # not a binary64 coefficient: the model does not apply
    if v == 0:
        return v, v, _ZERO
    f = Fraction(v)
    n = abs(f.numerator)
    return _box(v, v, (n & -n).bit_length()-f.denominator.bit_length())


def _add(x, y):
    return _box(x[0]+y[0], x[1]+y[1], min(x[2], y[2]))


def _sub(x, y):
    return _box(x[0]-y[1], x[1]-y[0], min(x[2], y[2]))


def _neg(x):
    return -x[1], -x[0], x[2]


def _mul(x, y):
    products = (x[0]*y[0], x[0]*y[1], x[1]*y[0], x[1]*y[1])
    return _box(min(products), max(products), min(x[2]+y[2], _ZERO))


def _square(x):
    """``x*x`` of one float (not two independent ones)."""
    lo, hi = x[0]*x[0], x[1]*x[1]
    e = min(2*x[2], _ZERO)
    if x[0] <= 0 <= x[1]:
        return _box(0.0, max(lo, hi), e)
    return _box(min(lo, hi), max(lo, hi), e)


def _div(x, y):
    if y[0] <= 0 <= y[1]:
        raise _BudgetExhausted()
    quotients = (x[0]/y[0], x[0]/y[1], x[1]/y[0], x[1]/y[1])
    return _box(min(quotients), max(quotients))


def _hull(*boxes):
    return _box(min(b[0] for b in boxes), max(b[1] for b in boxes), min(b[2] for b in boxes))


def _least(x):
    """The least positive value a nonzero member of ``x`` can have."""
    return math.ldexp(1.0, max(x[2], -1074))


def _parts(x):
    """``x`` as its negative, zero and positive parts (each a box, empty ones left out).

    A nonzero member is at least ``_least(x)`` in magnitude, so the signed parts exclude zero.
    """
    parts = []
    if x[0] < 0:
        parts.append(_box(x[0], min(x[1], -_least(x)), x[2]))
    if x[0] <= 0 <= x[1]:
        parts.append((0.0, 0.0, _ZERO))
    if x[1] > 0:
        parts.append(_box(max(x[0], _least(x)), x[1], x[2]))
    return parts


def _sqrt_parts(x):
    """``math.sqrt(max(x, 0.0))`` over ``x``: correctly rounded, so monotone at the ends."""
    return [_box(math.sqrt(part[0]), math.sqrt(part[1])) for part in _parts(
        (max(x[0], 0.0), max(x[1], 0.0), x[2]))]


def _down(value):
    """The largest float at most ``value`` (a Fraction)."""
    f = float(value)
    if Fraction(f) > value:
        f = math.nextafter(f, -math.inf)
    return f


def _up(value):
    f = float(value)
    if Fraction(f) < value:
        f = math.nextafter(f, math.inf)
    return f


def _nearest(value):
    """Round-to-nearest of an exact bound: monotone, so it bounds the rounded quotient."""
    try:
        return float(value)
    except OverflowError:
        raise _BudgetExhausted() from None


def _libm(engine, x):
    """Boxes of ``(math.sin(x), math.cos(x))`` for every float ``x`` in the box ``x``."""
    from .r4_oblique_cone_section import section_sincos

    if x[0] == x[1]:
        # One argument: the platform's own values are the published ones. A zero box may hold
        # both signed zeros, which a libm need not map alike.
        arguments = (0.0, -0.0) if x[0] == 0 else (x[0],)
        return (_hull(*(_const(math.sin(a)) for a in arguments)),
                _hull(*(_const(math.cos(a)) for a in arguments)))
    lo, hi = Fraction(x[0]), Fraction(x[1])
    middle, radius = (lo+hi)/2, (hi-lo)/2
    out = []
    for value in section_sincos(engine, engine.box(middle)):
        low, high = max(-1, value.lo-radius), min(1, value.hi+radius)
        error = LIBM_ULPS*_ULP*max(abs(low), abs(high))+_LIBM_FLOOR
        out.append(_box(_down(low-error), _up(high+error)))
    return tuple(out)


def _sinc(engine, half):
    """Box of ``1.0 if h == 0.0 else math.sin(h)/h`` over the floats ``h`` in ``half``."""
    from .r4_fold_station import sinc_box

    if half[0] == half[1]:
        h = half[0]
        return _const(1.0 if h == 0.0 else math.sin(h)/h)
    zero = half[0] <= 0 <= half[1]
    # The smallest nonzero |h| the box admits.
    least = Fraction(_least(half)) if zero else min(abs(Fraction(half[0])), abs(Fraction(half[1])))
    exact_sinc = sinc_box(engine, Box(Fraction(half[0]), Fraction(half[1])))
    # |fl(sin h) - sin h| <= K (2**-52 |sin h| + 2**-1074), so the exact quotient fl(sin h)/h
    # is within K (2**-52 + 2**-1074/|h|) of sin(h)/h (|sin h| <= |h|); one rounding follows.
    error = LIBM_ULPS*(_ULP+Fraction(_TINY)/least)
    box = _box(_nearest(exact_sinc.lo-error), _nearest(exact_sinc.hi+error))
    return _hull(box, _const(1.0)) if zero else box


def _abc(engine, fs, trig):
    c1, s1 = trig[1], trig[0]
    c2 = _sub(_square(c1), _square(s1))
    s2 = _mul(_mul(_const(2.0), s1), c1)
    values = []
    for poly in fs.abc[0]:
        k = [_const(v) for v in poly]
        value = _add(k[0], _mul(k[1], c1))
        value = _add(value, _mul(k[2], s1))
        value = _add(value, _mul(k[3], c2))
        values.append(_add(value, _mul(k[4], s2)))
    return values


def _discriminant(engine, fs, theta):
    d = [_const(v) for v in fs.disc[0]]
    value = d[0]
    for k in range(1, 5):
        sine, cosine = _libm(engine, _mul(_const(k), theta))
        value = _add(value, _add(_mul(d[2*k-1], cosine), _mul(d[2*k], sine)))
    return value


def _difference(engine, fs, anchor, delta):
    d = [_const(v) for v in fs.disc[0]]
    total = _const(0.0)
    for k in range(1, 5):
        half = _mul(_const(.5*k), delta)
        mid = _add(_mul(_const(k), anchor), half)
        sine, cosine = _libm(engine, mid)
        term = _add(_mul(_neg(d[2*k-1]), sine), _mul(d[2*k], cosine))
        total = _add(total, _mul(_mul(_const(k), _sinc(engine, half)), term))
    return total


def _pieces(curve, lo, hi):
    """Parameter sub-boxes on which every discrete chart choice is fixed."""
    mode = curve.parameterization
    if mode == "linear":
        return [(lo, hi)]
    pieces = []
    if mode == "right_square":
        if hi == 1.0:
            pieces.append((1.0, 1.0))
            hi = math.nextafter(1.0, 0.0)
        pieces.append((lo, hi))
    else:
        left_hi = hi if mode == "left_square" else min(hi, .5)
        if lo == 0.0:
            pieces.append((0.0, 0.0))
        start = max(lo, _TINY)
        pieces += [(start, min(left_hi, _SMALL_FOLD)), (max(start, _SMALL_FOLD), left_hi)]
        if mode == "both_sine":
            pieces.append((max(lo, math.nextafter(.5, 1.0)), hi))
    return [(a, b) for a, b in pieces if a <= b]


def _chart(engine, curve, tau):
    """``theta`` and, on a fold chart, ``(f, side, anchor, delta)`` over the float box ``tau``."""
    start, sweep = _const(curve.start_angle), _const(curve.sweep_angle)
    mode = curve.parameterization
    if mode == "linear":
        return _add(start, _mul(sweep, tau)), None
    end = _add(start, sweep)
    if mode == "left_square":
        f, side, anchor = tau, 1.0, start
    elif mode == "right_square":
        f, side, anchor = _sub(_const(1.0), tau), -1.0, end
    elif tau[1] <= .5:
        f, side, anchor = _libm(engine, _mul(_const(.5*math.pi), tau))[0], 1.0, start
    else:
        f, side, anchor = _libm(engine, _mul(_const(.5*math.pi), tau))[1], -1.0, end
    delta = _mul(_mul(_mul(_const(side), sweep), f), f)
    return _add(anchor, delta), (f, side, anchor, delta)


def _root(engine, curve, fs, theta, fold, trig):
    a, b, c = _abc(engine, fs, trig)
    if curve.plan().linear:
        return _div(_neg(c), b)
    if fold is not None:
        f, side, anchor, delta = fold
        sigma = _mul(_const(side), _const(curve.sweep_angle))
        radicals = [_mul(f, part) for part in _sqrt_parts(_mul(sigma, _difference(engine, fs, anchor, delta)))]
    else:
        radicals = _sqrt_parts(_discriminant(engine, fs, theta))
    # A product or a halving may underflow to zero: every radical splits again.
    radicals = [part for radical in radicals for part in _parts(radical)]
    roots = []
    # sign_b = 1.0 if b >= 0 else -1.0; q = -.5*(b + sign_b*radical). Each case is followed on
    # its own part: b == 0, b > 0 and b < 0; the radical zero or not; q zero (small = 0.0) or not.
    for b_part in _parts(b):
        sign = 1.0 if b_part[1] >= 0 else -1.0
        for radical in radicals:
            for q in _parts(_mul(_const(-.5), _add(b_part, _mul(_const(sign), radical)))):
                if (sign > 0) == (curve.branch > 0):
                    roots.append(_const(0.0) if q[0] == q[1] == 0 else _div(c, q))
                else:
                    roots.append(_div(q, a))
    return _hull(*roots)


def _point(engine, curve, tau):
    fs = curve.plan().floats()
    theta, fold = _chart(engine, curve, tau)
    trig = _libm(engine, theta)
    s = _root(engine, curve, fs, theta, fold, trig)
    st, ct = trig
    (p0, p1, p2), (d0, d1, d2) = fs.p_rows, fs.d_rows
    o = fs.origin
    point = []
    for i in range(3):
        value = _add(_add(_const(o[i]), _const(p0[i])), _mul(ct, _const(p1[i])))
        value = _add(value, _mul(st, _const(p2[i])))
        ruling = _add(_add(_const(d0[i]), _mul(ct, _const(d1[i]))), _mul(st, _const(d2[i])))
        point.append(_add(value, _mul(s, ruling)))
    if not curve._identity:
        m = curve.transform
        point = [_add(_add(_add(_mul(_const(m[i][0]), point[0]), _mul(_const(m[i][1]), point[1])),
                           _mul(_const(m[i][2]), point[2])), _const(m[i][3])) for i in range(3)]
    return point


def published_range(engine, curve, parameter):
    """Boxes (Fractions) of ``curve.evaluate(t)`` over every binary64 ``t`` in ``parameter``.

    ``parameter`` is a Box inside [0, 1]. Returns ``None`` when it holds no binary64 number (no
    published output there). Raises ``_BudgetExhausted`` where the bound cannot be formed.
    """
    lo, hi = _up(exact(parameter.lo)), _down(exact(parameter.hi))
    if lo > hi:
        return None
    if not 0.0 <= lo <= hi <= 1.0:
        raise _BudgetExhausted()
    try:
        boxes = [_point(engine, curve, _box(*piece)) for piece in _pieces(curve, lo, hi)]
    except (ArithmeticError, ValueError):
        raise _BudgetExhausted() from None
    return tuple(Box(Fraction(min(b[i][0] for b in boxes)), Fraction(max(b[i][1] for b in boxes)))
                 for i in range(3))
