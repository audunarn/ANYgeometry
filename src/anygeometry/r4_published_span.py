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
4. ``numpy.sin`` and ``numpy.cos`` on float64 (0-d and longer arrays, whichever SIMD or libm
   loop numpy dispatches) are within ``NUMPY_ULPS`` ulp in the same sense; numpy's elementwise
   ``+ - *`` on float64 arrays round once per operation, like Python floats (owner decision 26).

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

NUMPY_ULPS = 4
"""Stated accuracy of ``numpy.sin`` / ``numpy.cos`` on float64 in ulp (owner decision 26, platform-tested)."""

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


def _trig_bound(engine, x, ulps):
    """Boxes of every sine and cosine within ``ulps`` ulp of the exact ones over the float box ``x``."""
    from .r4_oblique_cone_section import section_sincos

    lo, hi = Fraction(x[0]), Fraction(x[1])
    middle, radius = (lo+hi)/2, (hi-lo)/2
    out = []
    for value in section_sincos(engine, engine.box(middle)):
        low, high = max(-1, value.lo-radius), min(1, value.hi+radius)
        error = ulps*_ULP*max(abs(low), abs(high))+ulps*Fraction(_TINY)
        out.append(_box(_down(low-error), _up(high+error)))
    return tuple(out)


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


# --- other span kinds (owner decision 26) -----------------------------------------------------

def _float_box(parameter):
    """The binary64 parameters in ``parameter`` as ``(lo, hi)`` floats, ``None`` when there are none."""
    lo, hi = _up(exact(parameter.lo)), _down(exact(parameter.hi))
    if lo > hi:
        return None
    if not 0.0 <= lo <= hi <= 1.0:
        raise _BudgetExhausted()
    return lo, hi


#: Stored magnitudes the bounds admit: every evaluator intermediate stays below 2**1022 (Codex r10).
_MAGNITUDE = 2.0**1020


def _binary64(value):
    """A stored coordinate the evaluator uses as the float it is, or an int it converts exactly."""
    import numpy as np

    if type(value) in (float, np.float64):
        value = float(value)
    elif type(value) in (int, np.int64) and abs(int(value)) <= 2**52:
        value = float(value)
    else:
        raise _BudgetExhausted()
    if not abs(value) <= _MAGNITUDE:
        raise _BudgetExhausted()
    return value


def stored_geometry(curve):
    """A bitwise snapshot of a loop curve's stored coordinates, or ``_BudgetExhausted``.

    The bounds model the evaluator on binary64 storage (Codex r10): rows of three floats, or of
    ints of at most ``2**52`` that numpy converts exactly; a ``BezierPath`` needs a float64
    control array (integer controls make its de Casteljau work array truncate); every magnitude
    at most ``_MAGNITUDE``, so no intermediate overflows. ``EllipticArc`` and ``LineRange``
    normalise their storage to float tuples. Rows may be mutable (lists, arrays): equal
    snapshots mean bitwise equal storage, so callers that cache a bind compare snapshots, and
    ``0.0`` and ``-0.0`` stay apart.
    """
    import struct

    import numpy as np

    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import EllipticArc
    from .line_ranges import LineRange

    kind = type(curve)
    if kind is LinePath:
        rows = (curve.start, curve.end)
    elif kind is BezierPath:
        rows = curve.controls
        # Exact container types: a subclass may present other values to numpy (``__array__``)
        # than to iteration (Codex r11 HIGH 2).
        if type(rows) not in (tuple, list, np.ndarray):
            raise _BudgetExhausted()
        try:
            array = np.asarray(rows)
        except (TypeError, ValueError):
            raise _BudgetExhausted() from None
        if array.dtype != np.float64 or array.ndim != 2 or not len(array):
            raise _BudgetExhausted()
    elif kind is EllipticArc:
        rows = (curve.center, curve.u_vector, curve.v_vector, (curve.start_angle, curve.sweep_angle, 0.0))
    elif kind is LineRange:
        rows = (curve.a, curve.b)
    else:
        raise _BudgetExhausted()
    values, kinds = [], []
    for row in rows:
        if type(row) not in (tuple, list, np.ndarray) or len(row) != 3:
            raise _BudgetExhausted()
        for value in row:
            values.append(_binary64(value))
            kinds.append(type(value).__name__)
    key = (kind.__name__, tuple(kinds), struct.pack(f"<{len(values)}d", *values))
    if kind is LineRange:
        key += (curve.domain,)
    return key


def _singleton(curve, t):
    """The scalar published point at one binary64 parameter, evaluated as published (both
    signed zeros at zero, which a libm need not map alike); memoized per bitwise storage and
    ``t`` (value equality would alias ``0.0`` and ``-0.0``; Codex r10)."""
    import struct

    key = stored_geometry(curve), struct.pack("<d", t)
    entry = _SINGLETONS.get(key)
    if entry is None:
        entry = _singleton_points(curve, t)
        if len(_SINGLETONS) >= 8192:
            _SINGLETONS.clear()
        _SINGLETONS[key] = entry
    return entry


_SINGLETONS = {}


def _singleton_points(curve, t):
    import numpy as np

    values = []
    for a in ((0.0, -0.0) if t == 0 else (t,)):
        try:
            with np.errstate(all="ignore"):
                point = tuple(float(v) for v in curve.evaluate(a))
        except (ArithmeticError, ValueError, TypeError):
            raise _BudgetExhausted() from None
        if len(point) != 3 or not all(math.isfinite(v) for v in point):
            raise _BudgetExhausted()
        values.append(point)
    return _ends(values)


def _ends(values):
    return tuple(Box(Fraction(min(v)), Fraction(max(v))) for v in zip(*values, strict=True))


def line_published_range(curve, parameter):
    """Boxes of ``LinePath.evaluate(t)`` over every binary64 ``t`` in ``parameter`` (or ``None``).

    Both the scalar fast path and the vectorized route compute ``s + t*(e - s)`` per coordinate,
    rounded once per operation: ``d = fl(e - s)`` is fixed and ``fl(s + fl(t*d))`` is monotone
    in ``t``, so the output over the box lies between the outputs at its float ends.
    """
    ends = _float_box(parameter)
    if ends is None:
        return None
    stored_geometry(curve)
    start, end = (tuple(_binary64(v) for v in p) for p in (curve.start, curve.end))
    values = []
    for t in ends:
        point = tuple(s+t*(e-s) for s, e in zip(start, end))
        if not all(math.isfinite(v) for v in point):
            raise _BudgetExhausted()
        values.append(point)
    return _ends(values)


def line_range_published_range(curve, parameter):
    """Boxes of ``LineRange.evaluate(t)``: the correctly rounded exact point, monotone in ``t``."""
    ends = _float_box(parameter)
    if ends is None:
        return None
    stored_geometry(curve)
    values = []
    for t in ends:
        try:
            point = tuple(float(v) for v in curve.exact_point(t))
        except OverflowError:
            raise _BudgetExhausted() from None
        values.append(point)
    return _ends(values)


def bezier_published_range(curve, parameter):
    """Boxes of ``BezierPath.evaluate(t)``: an interval mirror of its numpy de Casteljau steps.

    Each level computes ``(1 - t)*w[i] + t*w[i + 1]`` elementwise, every operation rounded once;
    the float-box operations above enclose those floats for every binary64 ``t`` in the box.
    """
    ends = _float_box(parameter)
    if ends is None:
        return None
    stored_geometry(curve)
    t = _box(*ends)
    rest = _sub(_const(1.0), t)
    work = [[_const(_binary64(v)) for v in row] for row in curve.controls]
    while len(work) > 1:
        work = [[_add(_mul(rest, x), _mul(t, y)) for x, y in zip(a, b)] for a, b in zip(work, work[1:])]
    return tuple(Box(Fraction(v[0]), Fraction(v[1])) for v in work[0])


def line_deviation(curve):
    """Per world coordinate, a bound over every binary64 ``t`` in [0, 1] on the difference
    between a two-point line evaluator's published point and the exact point at ``t``.

    ``LinePath``: ``fl(s + fl(t*fl(e - s)))`` is within ``u|s| + 4u|e - s|`` of ``s + t(e - s)``
    (``u = 2**-53``), and is ``s`` itself where ``e == s``; ``LineRange``: the rounded exact
    point is within ``u|x|``, ``|x|`` at most the larger end, and exact where the ends agree;
    ``BezierPath`` of two controls: ``fl(fl(fl(1 - t)a) + fl(tb))`` is within ``4u(|a| + |b|)``.
    Every inexact coordinate adds ``2**-1072`` for subnormal results.
    """
    from .arrangement_geometry import BezierPath, LinePath
    from .line_ranges import LineRange

    u, floor = Fraction(1, 2**53), Fraction(1, 2**1072)
    stored_geometry(curve)
    if type(curve) is LinePath:
        pairs = [(Fraction(_binary64(s)), Fraction(_binary64(e))) for s, e in zip(curve.start, curve.end)]
        terms = [0 if s == e else u*abs(s)+4*u*abs(e-s)+floor for s, e in pairs]
    elif type(curve) is LineRange:
        terms = [0 if a == b else u*max(abs(Fraction(a)), abs(Fraction(b)))+floor for a, b in zip(curve.a, curve.b)]
    elif type(curve) is BezierPath and len(curve.controls) == 2:
        terms = [4*u*(abs(Fraction(_binary64(a)))+abs(Fraction(_binary64(b))))+floor
                 for a, b in zip(*curve.controls)]
    else:
        raise _BudgetExhausted()
    if len(terms) != 3:
        raise _BudgetExhausted()
    return tuple(terms)


def ellipse_published_range(engine, curve, parameter):
    """Boxes of ``EllipticArc.evaluate(t)`` over every binary64 ``t`` in ``parameter`` (or ``None``).

    The evaluator computes ``angle = start + sweep*t`` (floats), then numpy's ``cos``/``sin``
    (item 4 of the platform model) and ``(center + cos*u) + sin*v`` elementwise in float64.
    """
    ends = _float_box(parameter)
    if ends is None:
        return None
    stored_geometry(curve)
    if ends[0] == ends[1]:
        return _singleton(curve, ends[0])
    t = _box(*ends)
    angle = _add(_const(curve.start_angle), _mul(_const(curve.sweep_angle), t))
    sine, cosine = _trig_bound(engine, angle, NUMPY_ULPS)
    point = []
    for c, a, b in zip(curve.center, curve.u_vector, curve.v_vector, strict=True):
        point.append(_add(_add(_const(c), _mul(cosine, _const(a))), _mul(sine, _const(b))))
    return tuple(Box(Fraction(v[0]), Fraction(v[1])) for v in point)


def float_parameters(parameter):
    """``_float_box`` for callers outside this module: binary64 ends of ``parameter`` or ``None``."""
    return _float_box(parameter)


def ellipse_deviation(curve):
    """Per world coordinate, a bound over every binary64 ``t`` in [0, 1] on the difference
    between ``EllipticArc.evaluate(t)`` and the exact point at ``t``.

    The angle ``fl(start + fl(sweep*t))`` is within ``da = u(|start| + 3|sweep|) + 2**-1073`` of
    ``start + sweep*t`` (``u = 2**-53``); numpy's cosine and sine are then within
    ``et = da + K (2**-52 + 2**-1074)`` of the exact ones (Lipschitz 1, item 4, ``|y| <= 1``);
    ``fl(fl(c + fl(cos*a)) + fl(sin*b))`` adds at most ``4u(|c| + 2|a| + 2|b|)(1 + et)`` and
    ``2**-1072`` for subnormal results.
    """
    u = Fraction(1, 2**53)
    stored_geometry(curve)
    start, sweep = (Fraction(_const(value)[0]) for value in (curve.start_angle, curve.sweep_angle))
    da = u*(abs(start)+3*abs(sweep))+Fraction(1, 2**1073)
    et = da+NUMPY_ULPS*(Fraction(1, 2**52)+Fraction(_TINY))
    terms = []
    for c, a, b in zip(curve.center, curve.u_vector, curve.v_vector, strict=True):
        c, a, b = (abs(Fraction(_const(value)[0])) for value in (c, a, b))
        terms.append(et*(a+b)+4*u*(c+2*a+2*b)*(1+et)+Fraction(1, 2**1072))
    return tuple(terms)


def cylinder_published_range(engine, curve, parameter):
    """Boxes of ``CylinderIntersectionCurve.evaluate(t)`` over every binary64 ``t`` in the exact
    box ``parameter`` (in [0, 1]); ``None`` when ``parameter`` holds no binary64 ``t``.

    Contract (owner decisions 13, 19, 26): the three world-coordinate boxes enclose the
    evaluator's published output for all four modes and the node charts, under the platform
    model above. Raises ``_BudgetExhausted`` where that cannot be certified. STUB: not yet
    implemented; it always raises (callers must treat that as a refusal).
    """
    raise _BudgetExhausted()
