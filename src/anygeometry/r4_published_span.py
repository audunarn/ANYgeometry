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
from dataclasses import replace
from fractions import Fraction
from types import MemberDescriptorType

# The Qt import hook also runs on a repeated import in every scalar coordinate check.
import numpy as np

from .exact_predicates import Box, _BudgetExhausted, exact
from .quadric_curves import fold_residue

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


def _direct_leading(a, q, reach):
    """The parts of ``a`` for which the evaluator can take the direct form: ``|q| <= fl(|a| reach)`` (``fold_residue``)."""
    least = max(q[0], -q[1])/reach*(1-2.0**-40) if reach > 0 else math.inf
    if least <= 0:                               # underflow: the sign parts of ``a`` still leave zero out
        return [part for part in _parts(a) if part[0] or part[1]]
    return [_box(low, high, a[2]) for low, high in ((max(a[0], least), a[1]), (a[0], min(a[1], -least))) if low <= high]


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
    # On a fold chart the evaluator takes ``-.5*(b - sign_b*radical)/a`` instead of ``c/q`` where ``|q|`` is at most this.
    # ``residue`` grows with ``|a|``: the evaluator's lies between those of the ends of its box.
    residue = None
    if fold is not None:
        residue = (fold_residue(fs, 0.0 if a[0] <= 0 <= a[1] else min(abs(a[0]), abs(a[1]))),
                   fold_residue(fs, max(abs(a[0]), abs(a[1]))))
    roots = []
    # sign_b = 1.0 if b >= 0 else -1.0; q = -.5*(b + sign_b*radical). Each case is followed on
    # its own part: b == 0, b > 0 and b < 0; the radical zero or not; q zero (small = 0.0) or not.
    for b_part in _parts(b):
        sign = 1.0 if b_part[1] >= 0 else -1.0
        for radical in radicals:
            for q in _parts(_mul(_const(-.5), _add(b_part, _mul(_const(sign), radical)))):
                if (sign > 0) == (curve.branch > 0):
                    if q[0] == q[1] == 0:
                        roots.append(_const(0.0))
                        continue
                    if residue is not None and max(q[0], -q[1]) <= residue[1]:
                        top = _mul(_const(-.5), _sub(b_part, _mul(_const(sign), radical)))
                        roots += [_div(top, part) for part in _direct_leading(a, q, fs.reach)]
                        if max(-q[0], q[1]) <= residue[0]:
                            continue
                    roots.append(_div(c, q))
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

    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import CylinderIntersectionCurve, EllipticArc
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
        if curve.reversal_of is not None:
            # Design section 13: the arc it reads backwards is part of its storage (provenance; the evaluator
            # reads the stored angles).
            return (*stored_geometry(replace(curve, reversal_of=None)), "reversal_of", stored_geometry(curve.reversal_of))
        rows = (curve.center, curve.u_vector, curve.v_vector, (curve.start_angle, curve.sweep_angle, 0.0))
    elif kind is LineRange:
        rows = (curve.a, curve.b)
    elif kind is CylinderIntersectionCurve:
        if curve.reversal_of is not None:
            return (*_cylinder_snapshot(replace(curve, reversal_of=None)), "reversal_of",
                    stored_geometry(curve.reversal_of))
        return _cylinder_snapshot(curve)
    else:
        raise _BudgetExhausted()
    values, kinds = [], []
    for row in rows:
        # An array's shape before ``len``: a 0-d array has no length.
        if type(row) not in (tuple, list, np.ndarray) or (
                row.shape != (3,) if type(row) is np.ndarray else len(row) != 3):
            raise _BudgetExhausted()
        for value in row:
            values.append(_binary64(value))
            kinds.append(type(value).__name__)
    key = (kind.__name__, tuple(kinds), struct.pack(f"<{len(values)}d", *values))
    if kind is LineRange:
        key += (curve.domain,)
    return key


def _cylinder_snapshot(curve):
    """Bitwise snapshot of every stored field a ``CylinderIntersectionCurve`` evaluates from (after the supported
    range check of ``_cylinder_storage``): equal snapshots mean equal published output."""
    import struct

    _cylinder_storage(curve)
    values, kinds = [], []
    fields = [curve.start_angle, curve.sweep_angle, *(v for row in curve.transform for v in row)]
    for support in (curve.first, curve.second):
        for name in ("origin", "axis", "radial_direction"):
            fields += list(getattr(support, name))
        fields += [support.radius, support.height, support.start_angle, support.sweep_angle]
    for value in fields:
        values.append(_binary64(value))
        kinds.append(type(value).__name__)
    # The evaluator's branch constants and node caches are keyed by the carriers' identity: a bind is reused only for
    # the very carriers it was formed from.
    return ("CylinderIntersectionCurve", curve.branch, curve.parameterization, tuple(kinds),
            struct.pack(f"<{len(values)}d", *values), id(curve.first), id(curve.second))


def _singleton(curve, t):
    """The scalar published point at one binary64 parameter, evaluated as published (both
    signed zeros at zero, which a libm need not map alike). Not memoized in module state (the
    planning ledger cannot capture such a store); a loop span keeps its own enclosures."""
    return _singleton_points(curve, t)


def _singleton_points(curve, t):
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


def _line_rows(curve):
    """``(start, end)`` of an exact ``LinePath``, read from its own two slots, else ``None``.

    Nothing of the caller runs before that is decided: ``type(curve)`` is the class itself, the
    class is a plain ``type`` with only ``object`` behind it and no attribute hook, and both
    names in its namespace are its own unchanged slot descriptors (``MemberDescriptorType``
    with the same ``__name__`` and ``__objclass__``). The slots are then read through those
    descriptors, so a replaced property or ``__getattribute__`` is never probed."""
    try:
        from .arrangement_geometry import LinePath          # at call time: no import cycle at load
    except ImportError:
        return None
    if type(curve) is not LinePath or type(LinePath) is not type or LinePath.__mro__[1:] != (object,):
        return None
    members = vars(LinePath)
    if "__getattribute__" in members or "__getattr__" in members:
        return None
    slots = []
    for name in ("start", "end"):
        slot = members.get(name)
        if type(slot) is not MemberDescriptorType or slot.__name__ != name or slot.__objclass__ is not LinePath:
            return None
        slots.append(slot)
    try:
        return slots[0].__get__(curve, LinePath), slots[1].__get__(curve, LinePath)
    except AttributeError:
        return None


def _native_line_points(curve, ends, _native_binary64=_binary64, _native_stored_geometry=stored_geometry):
    """The published points of an exact ``LinePath`` of native coordinates at the float ``ends``, else ``None``.

    ``None`` means "use the general route", decided by identity and exact-type tests only (no
    equality, hash or conversion of a caller's object): another curve class or subclass, an
    accessor that is not the class's own slot (``_line_rows``), rows that are not tuples of
    three, any element whose type is not exactly ``float`` or ``np.float64``, a magnitude
    beyond ``_MAGNITUDE`` or not a number, other ends, or a replaced ``_binary64`` /
    ``stored_geometry``. Those keep their refusals and observable calls. For what it accepts,
    the general route's snapshot and ``_binary64`` conversions are ``float(v)`` after the same
    magnitude test. Both ends are evaluated, equal or not, as the general route does.
    """
    if (_binary64 is not _native_binary64 or stored_geometry is not _native_stored_geometry
            or type(ends) is not tuple or len(ends) != 2 or type(ends[0]) is not float
            or type(ends[1]) is not float):
        return None
    rows = _line_rows(curve)
    if rows is None or type(rows[0]) is not tuple or type(rows[1]) is not tuple:
        return None
    if len(rows[0]) != 3 or len(rows[1]) != 3:
        return None
    values = []
    for v in rows[0]+rows[1]:
        if type(v) is not float and type(v) is not np.float64:
            return None
        value = float(v)
        if not abs(value) <= _MAGNITUDE:
            return None
        values.append(value)
    start, end = values[:3], values[3:]
    points = []
    for t in ends:
        point = tuple(s+t*(e-s) for s, e in zip(start, end))
        if not all(math.isfinite(v) for v in point):
            raise _BudgetExhausted()
        points.append(point)
    return points


def line_published_range(curve, parameter):
    """Boxes of ``LinePath.evaluate(t)`` over every binary64 ``t`` in ``parameter`` (or ``None``).

    Both the scalar fast path and the vectorized route compute ``s + t*(e - s)`` per coordinate,
    rounded once per operation: ``d = fl(e - s)`` is fixed and ``fl(s + fl(t*d))`` is monotone
    in ``t``, so the output over the box lies between the outputs at its float ends.
    """
    ends = _float_box(parameter)
    if ends is None:
        return None
    points = _native_line_points(curve, ends)
    if points is not None:
        return _ends(points)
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
    stored_geometry(curve)      # the evaluator's storage contract, as before (refuses another layout)
    return _ellipse_deviation(curve)


def _ellipse_deviation(curve):
    u = Fraction(1, 2**53)
    start, sweep = (Fraction(_const(value)[0]) for value in (curve.start_angle, curve.sweep_angle))
    da = u*(abs(start)+3*abs(sweep))+Fraction(1, 2**1073)
    et = da+NUMPY_ULPS*(Fraction(1, 2**52)+Fraction(_TINY))
    terms = []
    for c, a, b in zip(curve.center, curve.u_vector, curve.v_vector, strict=True):
        c, a, b = (abs(Fraction(_const(value)[0])) for value in (c, a, b))
        terms.append(et*(a+b)+4*u*(c+2*a+2*b)*(1+et)+Fraction(1, 2**1072))
    return tuple(terms)


# --- CylinderIntersectionCurve (owner decisions 13, 19, 26, 46) -------------------------------
#
# Platform model, continued (items 1-4 above apply; these extend them for the numpy evaluator):
# 5. A float64 ``@`` (``dot``/``matmul``, which may run in BLAS) and ``np.sum`` of n terms round
#    each product and each partial sum at most once, in any order and possibly fused (FMA): the
#    result is within ``g_n * sum |x_i y_i| + n 2**-1074`` of the exact sum, ``g_n = n u/(1 - n u)``,
#    ``u = 2**-53`` (any summation order; Higham, Accuracy and Stability, section 3.1). A term
#    with an exact zero factor is exactly zero and drops out; a single remaining term is one
#    rounded (or fused, the same value) product.
# 2'. ``np.sqrt`` on float64 (0-d and arrays) is correctly rounded, like ``math.sqrt`` (IEEE 754;
#    numpy uses the hardware square root); tested with item 5.
# 6. ``x**2`` on a float (CPython or numpy scalar ``pow``) is within ``LIBM_ULPS`` ulp of the
#    exact square (a correctly rounded square is within half an ulp).
# 7. Recomputing the same float64 expression on the same operands gives the same float: the
#    evaluator's per-pair constants (``_branch_constants``, ``_node_treatment``) and ``reach``
#    are used as the floats they are, and a single-parameter box is the evaluator's own output.
#
# Supported range (decision 46): a ``CylinderIntersectionCurve`` of the exact type whose stored
# support fields and angles are binary64 (or ints of at most 2**52) of magnitude at most 2**1020,
# any parameterization, branch, transform and node treatment the constructor accepts. Outside
# it, or where an enclosure overflows, divides by a box holding zero or enumerates too many
# angle reductions, the bound refuses (``_BudgetExhausted``). Boxes are valid for any width;
# their width shrinks with the parameter box except next to a discriminant zero, where the
# square root amplifies (as the evaluator's own rounding does).

_U = Fraction(1, 2**53)


def _frac(x):
    return Fraction(x[0]), Fraction(x[1])


def _dot(xs, ys):
    """Box of a float64 ``@`` (or ``np.sum`` with ``ys`` ones) of the boxes ``xs`` and ``ys`` (item 5)."""
    terms = [(x, y) for x, y in zip(xs, ys, strict=True)
             if not (x[0] == x[1] == 0 or y[0] == y[1] == 0)]
    if not terms:
        return _const(0.0)
    if len(terms) == 1:
        return _mul(*terms[0])
    lo = hi = magnitude = Fraction(0)
    for x, y in terms:
        corners = [a*b for a in _frac(x) for b in _frac(y)]
        lo += min(corners)
        hi += max(corners)
        magnitude += max(abs(v) for v in corners)
    n = len(terms)
    # The bound needs every product and partial sum finite (Codex cyl r1 HIGH 1): each is at most
    # the absolute sum times (1 + g_n), so refuse unless that stays below the overflow threshold.
    if magnitude*(1+2*n*_U) >= Fraction(2**1023):
        raise _BudgetExhausted()
    error = n*_U/(1-n*_U)*magnitude+n*Fraction(_TINY)
    return _box(_down(lo-error), _up(hi+error))


def _sum(xs):
    """Box of ``np.sum`` over the float boxes ``xs`` (item 5: any order, each addition rounded once)."""
    return _dot(xs, [_const(1.0)]*len(xs))


def _pow2(x):
    """Box of ``x**2`` for a float in ``x`` (item 6)."""
    lo, hi = _frac(x)
    low = Fraction(0) if lo <= 0 <= hi else min(lo*lo, hi*hi)
    high = max(lo*lo, hi*hi)
    error = LIBM_ULPS*(_ULP*high+Fraction(_TINY))
    return _box(_down(low-error), _up(high+error))       # no sign assumed (Codex cyl r1 LOW 5)


def _ksq(k, x):
    """Box of ``fl(fl(k*h)*h)`` for one float ``h`` in ``x``: sign-split, so the two factors agree."""
    return _hull(*(_mul(_mul(k, part), part) for part in _parts(x)))


def _abs(x):
    if x[0] >= 0:
        return x
    if x[1] <= 0:
        return _neg(x)
    return _box(0.0, max(-x[0], x[1]), x[2])


def _trig(engine, x):
    """``(np.sin(x), np.cos(x))`` over the float box ``x`` (item 4)."""
    return _trig_bound(engine, x, NUMPY_ULPS)


#: An angle box reaching beyond this refuses node reduction (it keeps the reduction error tiny).
_NODE_ANGLE_LIMIT = 2.0**30
#: At most this many reduction turns are enumerated; beyond, the reduced angle is only bounded.
_TURNS = 4


def _float_reduction(psi):
    """``psi - 2*math.pi*np.round(psi/(2*math.pi))`` over the float box ``psi`` (``_node_psi``)."""
    period = _const(2*math.pi)
    q = _div(psi, period)
    # Both neighbours at a tie: no assumption on np.round's tie rule (Codex cyl r1 MEDIUM 3).
    first, last = math.ceil(q[0]-.5), math.floor(q[1]+.5)
    if last-first >= _TURNS:
        return [_box(-3.2, 3.2)]           # |psi| <= 2**31: |reduced| <= pi(1 + 2**-20) < 3.2
    p = Fraction(period[0])
    out = []
    for k in range(first, last+1):
        # fl(psi/p) in [k - .5, k + .5] needs psi/p within those ends widened by an ulp.
        low, high = Fraction(2*k-1, 2), Fraction(2*k+1, 2)
        low, high = p*(low-2*_U*abs(low)-Fraction(_TINY)), p*(high+2*_U*abs(high)+Fraction(_TINY))
        part = (max(psi[0], _down(low)), min(psi[1], _up(high)))
        if part[0] <= part[1]:
            out.append(_sub(_box(*part), _mul(period, _const(float(k)))))
    return out


def _exact_reduction(angle, node_angle):
    """``float(d - round(d/2pi)*2pi)``, ``d = angle - node_angle`` exactly (``_node_psi``'s far path)."""
    from .exact_curves import _TWO_PI

    low, high = Fraction(angle[0])-Fraction(node_angle), Fraction(angle[1])-Fraction(node_angle)
    first, last = round(low/_TWO_PI), round(high/_TWO_PI)
    if last-first >= _TURNS:
        return [_box(-3.2, 3.2)]
    out = []
    for k in range(first, last+1):
        lo, hi = max(low, (k-Fraction(1, 2))*_TWO_PI), min(high, (k+Fraction(1, 2))*_TWO_PI)
        if lo <= hi:
            out.append(_box(_nearest(lo-k*_TWO_PI), _nearest(hi-k*_TWO_PI)))
    return out


def _node_psi_box(angle, node_angle):
    """Boxes covering ``_node_psi(angle, node_angle)`` for every float in the box ``angle``."""
    from .exact_curves import _FLOAT_REDUCTION_LIMIT

    if not (abs(angle[0]) <= _NODE_ANGLE_LIMIT and abs(angle[1]) <= _NODE_ANGLE_LIMIT):
        raise _BudgetExhausted()
    limit = _FLOAT_REDUCTION_LIMIT
    out = []
    near = (max(angle[0], -limit), min(angle[1], limit)) if abs(node_angle) <= limit else None
    if near is not None and near[0] <= near[1]:
        out += _float_reduction(_sub(_box(*near), _const(node_angle)))
    far = [angle] if near is None else [
        piece for piece in ((angle[0], min(angle[1], math.nextafter(-limit, -math.inf))),
                            (max(angle[0], math.nextafter(limit, math.inf)), angle[1]))
        if piece[0] <= piece[1]]
    for piece in far:
        out += _exact_reduction(piece, node_angle)
    if not out:
        raise _BudgetExhausted()
    return out


class _Pair:
    """The float constants of one curve's evaluator (item 7), read once per call."""

    def __init__(self, engine, curve):
        from .exact_curves import _branch_constants, _node_treatment

        self.engine = engine
        k = _branch_constants(curve)
        self.e1, self.e2, self.w, self.other = (
            [_const(float(v)) for v in array] for array in (k.e1, k.e2, k.w, k.other_axis))
        self.a = float(k.a)
        self.n0, self.nc, self.ns, self.m = float(k.n0), float(k.nc), float(k.ns), float(k.magnitude)
        self.remainder = float(k.remainder)
        first, second = curve.first, curve.second
        self.origin1 = [_const(_binary64(v)) for v in first.origin]
        self.origin2 = [_const(_binary64(v)) for v in second.origin]
        self.axis1 = [_const(_binary64(v)) for v in first.axis]
        self.r1 = _const(_binary64(first.radius))
        _binary64(second.radius)
        self.r2sq = _const(float(second.radius**2))
        self.nodes = _node_treatment(curve)
        self.reach = (math.sqrt(float(k.cross @ k.cross))*second.radius) if self.nodes else None


def _rotated(pair, trig):
    """``(cosine, sine)`` of ``_root_at_angles`` / ``_node_half``: ``(nc c + ns s)/m``, ``(nc s - ns c)/m``."""
    s, c = trig
    nc, ns, m = _const(pair.nc), _const(pair.ns), _const(pair.m)
    return (_div(_add(_mul(nc, c), _mul(ns, s)), m), _div(_sub(_mul(nc, s), _mul(ns, c)), m))


def _node_half_box(pair, node, angle, trig):
    """Box of ``_node_half(curve, node, angle)[0]`` over the float box ``angle``."""
    cosine, sine = _rotated(pair, trig)
    tau = _const(float(node.tau))
    cos_psi, sin_psi = _mul(tau, cosine), _mul(tau, sine)
    halves = []
    for psi in _node_psi_box(angle, node.angle):
        for part in _parts(psi):
            if part[0] == part[1] == 0:
                halves.append(_const(0.0))
                continue
            if cos_psi[1] >= 0:             # near: copysign(|sin psi| / (2 c), psi)
                # c = sqrt(max(.5*(1 + cos psi), .5)): max and the correctly rounded sqrt are monotone.
                x = _mul(_const(.5), _add(_const(1.0), cos_psi))
                c_near = _box(math.sqrt(max(x[0], .5)), math.sqrt(max(x[1], .5)))
                magnitude = _div(_abs(sin_psi), _mul(_const(2.0), c_near))
                halves.append(magnitude if part[0] > 0 else _neg(magnitude))
            if cos_psi[0] < 0:              # far: sin(psi / 2)
                halves.append(_trig(pair.engine, _mul(_const(.5), part))[0])
    return _hull(*halves)


def _node_disc_box(pair, angle, trig):
    """Box of ``_node_discriminant(curve, nodes, angle)``."""
    s, c = trig
    by_sign = {node.sign: node for node in pair.nodes}
    factors = []
    for sign in (1, -1):
        node = by_sign.get(sign)
        if node is None:
            constant = _const(pair.n0-sign*pair.reach)
            factors.append(_add(_add(constant, _mul(_const(pair.nc), c)), _mul(_const(pair.ns), s)))
        else:
            k = _const(float(-2*node.tau*pair.m))
            factors.append(_ksq(k, _node_half_box(pair, node, angle, trig)))
    return _mul(_mul(_const(-4.0), factors[0]), factors[1])


def _cylinder_point(engine, curve, pair, t, left):
    """Boxes of ``evaluate(t)`` for the floats ``t`` of a box inside (0, 1) on one chart side."""
    mode = curve.parameterization
    one, start, sweep = _const(1.0), _const(curve.start_angle), _const(curve.sweep_angle)
    quarter = _mul(_const(.5*math.pi), t)
    if mode == "left_square":
        value = _square(t)
    elif mode == "right_square":
        value = _sub(one, _pow2(_sub(one, t)))
    elif mode == "both_sine":
        value = _pow2(_trig(engine, quarter)[0])
    else:
        value = t
    angle = _add(start, _mul(sweep, value))
    trig = _trig(engine, angle)
    nc, ns, n0 = _const(pair.nc), _const(pair.ns), _const(pair.n0)
    disc = None
    if mode != "linear":
        end = curve.start_angle+curve.sweep_angle
        anchor = start if left else _const(end)
        if mode == "left_square":
            delta = _mul(_mul(sweep, t), t)
        elif mode == "right_square":
            rest = _sub(one, t)
            delta = _mul(_mul(_neg(sweep), rest), rest)
        else:
            sine, cosine = _trig(engine, quarter)
            delta = _mul(sweep, _pow2(sine)) if left else _mul(_neg(sweep), _pow2(cosine))
        half = _mul(_const(.5), delta)
        middle = _add(anchor, half)
        sh, ch = _trig(engine, half)
        sm, cm = _trig(engine, middle)
        across = _add(_mul(_neg(nc), sm), _mul(ns, cm))
        plain = _mul(_mul(_mul(_const(-16.0), sh), across),
                     _add(n0, _mul(_add(_mul(nc, cm), _mul(ns, sm)), ch)))
        if not pair.nodes:
            disc = plain
        else:
            sa, ca = _trig(engine, anchor)
            fold = _add(_add(n0, _mul(nc, ca)), _mul(ns, sa))
            signs = ([1] if fold[1] >= 0 else [])+([-1] if fold[0] < 0 else [])
            choices = []
            for anchor_sign in signs:
                partner = None
                for node in pair.nodes:              # the evaluator's loop: the last match wins
                    if anchor_sign == -node.sign:
                        partner = _ksq(_const(float(-2*node.tau*pair.m)), _node_half_box(pair, node, angle, trig))
                if partner is None:
                    choices.append(plain)
                else:
                    anchored = _mul(_mul(_const(2.0), sh), across)
                    choices.append(_mul(_mul(_const(-4.0), anchored), partner))
            disc = _hull(*choices)
    s, c = trig
    base = [_add(o, _mul(pair.r1, _add(_mul(c, e1), _mul(s, e2))))
            for o, e1, e2 in zip(pair.origin1, pair.e1, pair.e2, strict=True)]
    offset = [_sub(x, o) for x, o in zip(base, pair.origin2, strict=True)]
    along = _dot(offset, pair.other)
    q = [_sub(x, _mul(along, v)) for x, v in zip(offset, pair.other, strict=True)]
    b = _mul(_const(2.0), _dot(q, pair.w))
    if disc is None:
        if pair.nodes:
            disc = _node_disc_box(pair, angle, trig)
        else:
            if pair.m:
                cosine, sine = _rotated(pair, trig)
            else:
                cosine = sine = _const(0.0)
            inner = _sub(_add(_const(pair.remainder), _ksq(_const(pair.m**2), sine)),
                         _mul(_const(2*pair.n0*pair.m), cosine))
            disc = _mul(_const(4.0), inner)
    root = _hull(*_sqrt_parts(disc))
    z = _div(_add(_neg(b), _mul(_const(float(curve.branch)), root)), _const(2*pair.a))
    points = [_add(x, _mul(z, v)) for x, v in zip(base, pair.axis1, strict=True)]
    rows = [[_const(_binary64(v)) for v in row] for row in curve.transform[:3]]
    return [_add(_dot(points, row[:3]), row[3]) for row in rows]


def _cylinder_storage(curve):
    """The supported range (decision 46) on every stored field, before any path (Codex cyl r1 MEDIUM 4)."""
    if type(curve.branch) is not int or curve.branch not in (-1, 1):
        raise _BudgetExhausted()
    # An exact str: a subclass could compare differently here than in the evaluator (Codex cyl r2).
    if type(curve.parameterization) is not str or curve.parameterization not in (
            "linear", "left_square", "right_square", "both_sine"):
        raise _BudgetExhausted()
    transform = curve.transform
    if type(transform) is not tuple or len(transform) != 4 or any(
            type(row) is not tuple or len(row) != 4 for row in transform):
        raise _BudgetExhausted()
    values = [curve.start_angle, curve.sweep_angle, *(v for row in transform for v in row)]
    for support in (curve.first, curve.second):
        for name in ("origin", "axis", "radial_direction"):
            row = getattr(support, name)
            if type(row) not in (tuple, list, np.ndarray) or (
                    row.shape != (3,) or row.dtype != np.float64
                    if type(row) is np.ndarray else len(row) != 3):
                raise _BudgetExhausted()       # e.g. an object array of floats (Codex cyl r2)
            values += list(row)
        values += [support.radius, support.height, support.start_angle, support.sweep_angle]
    for value in values:
        _binary64(value)


def _cylinder_singleton(curve, t):
    from .errors import GeometryError

    try:
        return _singleton_points(curve, t)
    except GeometryError:
        raise _BudgetExhausted() from None


def cylinder_published_range(engine, curve, parameter):
    """Boxes of ``CylinderIntersectionCurve.evaluate(t)`` over every binary64 ``t`` in the exact
    box ``parameter`` (in [0, 1]); ``None`` when ``parameter`` holds no binary64 ``t``.

    Contract (owner decisions 13, 19, 26): the three world-coordinate boxes enclose the
    evaluator's published output for all four modes and the node charts, under the platform
    model above (items 1-7). An interior box mirrors ``_root``/``_root_at_angles`` operation by
    operation (every ``np.where`` side the boxes allow, the halves of a ``both_sine`` chart
    apart); ``t = 0``, ``t = 1`` and single-float boxes are the evaluator's own output (its
    endpoint snapping is not mirrored). The supported range is stated above. Raises
    ``_BudgetExhausted`` where that cannot be certified.
    """
    from .exact_curves import CylinderIntersectionCurve

    ends = _float_box(parameter)
    if ends is None:
        return None
    if type(curve) is not CylinderIntersectionCurve:
        raise _BudgetExhausted()
    lo, hi = ends
    _cylinder_storage(curve)
    try:
        if lo == hi:
            return _cylinder_singleton(curve, lo)
        pair = _Pair(engine, curve)
        boxes = []
        for t in (lo, hi):
            if t in (0.0, 1.0):
                singleton = _cylinder_singleton(curve, t)
                boxes.append([(float(b.lo), float(b.hi), -1074) for b in singleton])
        inner = (max(lo, _TINY), min(hi, math.nextafter(1.0, 0.0)))
        if inner[0] <= inner[1]:
            if curve.parameterization == "both_sine":
                sides = [((inner[0], min(inner[1], .5)), True),
                         ((max(inner[0], math.nextafter(.5, 1.0)), inner[1]), False)]
            else:
                sides = [(inner, curve.parameterization != "right_square")]
            for (a, b), left in sides:
                if a <= b:
                    boxes.append(_cylinder_point(engine, curve, pair, _box(a, b), left))
    except (ArithmeticError, ValueError, TypeError):
        raise _BudgetExhausted() from None
    return tuple(Box(Fraction(min(b[i][0] for b in boxes)), Fraction(max(b[i][1] for b in boxes)))
                 for i in range(3))


# --- BezierQuadricCurve (owner decisions 19, 26, 61) ------------------------------------------
#
# Platform model, continued (items 1-3 apply: ``_evaluate_scalar`` and the ``BernsteinForm``
# Horner loop are plain Python float operations, ``math.sqrt`` and ``math.sin``/``math.cos``):
# 8. ``x ** m`` for a Python float ``x > 0`` and a Python int ``1 <= m <= _POW_DEGREE`` (CPython
#    converts ``m`` to a double and calls the C library ``pow``) is within ``LIBM_ULPS`` ulp of
#    the exact power: ``|fl(x**m) - x**m| <= K (2**-52 |x**m| + 2**-1074)``. Platform-tested
#    against mpmath (``test_platform_integer_pow_is_within_the_stated_ulp_bound``).
#
# Supported range: a ``BezierQuadricCurve`` of the exact type (any parameterization, branch and
# transform) whose Bernstein forms have degree at most ``_POW_DEGREE``. Every stored constant
# the evaluator uses (start, sweep, Bernstein weights, ``a0``, origin, direction, transform) is
# a float already, so ``_const`` takes it as it is. Where an enclosure overflows, a divisor box
# holds zero (the linear branch's ``b``, which publishes ``inf`` at ``b == 0``; ``a0 == 0``), or a
# power base or degree is outside item 8, the bound refuses (``_BudgetExhausted``).

_POW_DEGREE = 16


def _pow_box(x, m):
    """Box of ``x ** m`` (item 8) over the floats of the positive box ``x``: ``x**m`` is
    increasing there, so the exact powers at the ends, widened by K ulp, bound every result."""
    if not 1 <= m <= _POW_DEGREE or not x[0] > 0:
        raise _BudgetExhausted()
    lo, hi = Fraction(x[0])**m, Fraction(x[1])**m
    return _box(_down(lo-LIBM_ULPS*(_ULP*lo+Fraction(_TINY))), _up(hi+LIBM_ULPS*(_ULP*hi+Fraction(_TINY))))


def _horner(weights, ratio, scale):
    """``BernsteinForm.__call__``'s loop: ``value = value*ratio + w[j]`` (j = m-1 .. 0), then
    ``value*scale``; every operation rounded once (item 1), so the box operations enclose it."""
    m = len(weights)-1
    value = _const(weights[m])
    for j in range(m-1, -1, -1):
        value = _add(_mul(value, ratio), _const(weights[j]))
    return _mul(value, scale)


def _bernstein(form, t):
    """Box of ``form(t)`` (``BernsteinForm.__call__``) over the floats of the box ``t``.

    The evaluator branches on ``t <= .5``: ratio ``t/(1 - t)`` with scale ``(1 - t)**m`` and the
    forward weights, else ``(1 - t)/t`` with ``t**m`` and the backward weights. A box straddling
    ``.5`` is split at ``.5`` / ``nextafter(.5, 1)`` (no float lies between) and both are hulled.
    Each power base is at least ``.5`` (``1 - t`` for ``t <= .5``, else ``t``), so item 8 applies
    and no divisor box holds zero.
    """
    m = form.degree
    if m == 0:
        return _const(form.coeffs[0])
    boxes = []
    if t[0] <= .5:
        left = _box(t[0], min(t[1], .5), t[2])
        rest = _sub(_const(1.0), left)
        boxes.append(_horner(form.forward, _div(left, rest), _pow_box(rest, m)))
    if t[1] > .5:
        right = _box(max(t[0], math.nextafter(.5, 1.0)), t[1], t[2])
        rest = _sub(_const(1.0), right)
        boxes.append(_horner(form.backward, _div(rest, right), _pow_box(right, m)))
    return _hull(*boxes)


def _bq_chart(engine, curve, tau, left):
    """``t`` over the float box ``tau`` and, on a fold chart, ``(f, side, anchor)``.

    Mirrors ``_evaluate_scalar``: ``t = start + sweep*tau`` (linear), else ``f`` = ``tau``,
    ``1.0 - tau``, ``math.sin(.5*math.pi*tau)`` (``tau <= .5``) or ``math.cos(...)`` (item 3;
    ``.5*math.pi`` is an exact halving), ``delta = ((side*sweep)*f)*f`` (``side*sweep`` exact) and
    ``t = anchor + delta``. ``left`` picks the half of a ``both_sine`` chart the box lies in.
    """
    start, sweep = curve.start, curve.sweep
    mode = curve.parameterization
    if mode == "linear":
        return _add(_const(start), _mul(_const(sweep), tau)), None
    end = start+sweep
    if mode == "left_square":
        f, side, anchor = tau, 1.0, start
    elif mode == "right_square":
        f, side, anchor = _sub(_const(1.0), tau), -1.0, end
    elif left:
        f, side, anchor = _libm(engine, _mul(_const(.5*math.pi), tau))[0], 1.0, start
    else:
        f, side, anchor = _libm(engine, _mul(_const(.5*math.pi), tau))[1], -1.0, end
    delta = _mul(_mul(_const(side*sweep), f), f)
    return _add(_const(anchor), delta), (f, side, anchor)


def _bq_root(curve, fs, t, fold):
    """Box of the evaluator's ``s`` over the chart box ``t``: every branch it can take is hulled.

    ``a = a0`` (a float), ``b = B(t)``, ``c = C(t)`` (``_bernstein``). Linear plan: ``-c/b``; a
    ``b`` box holding zero refuses (``b == 0`` publishes ``inf``). Otherwise the radical is
    ``f*sqrt(max((side*sweep)*h(f*f), 0))`` with ``h = fs.h_form(anchor, side*sweep)`` on a fold
    chart, ``sqrt(max(D(t), 0))`` on a linear one (item 2), split into its zero and positive
    parts, and ``b`` into its negative, zero (``sign_b = 1``) and positive parts. Per part:

    * radical zero: ``s = direct = (-b + branch*radical)/(2*a)``;
    * ``sign_b*branch < 0``: ``s = q/a``, ``q = -.5*(b + sign_b*radical)`` (``a`` nonzero);
    * otherwise ``s`` is ``c/q`` (``q != 0``) or ``direct``, and ``c/q`` is kept only when
      ``fl(|fl(c/q - direct)|) <= T``, ``T = fl(fl(2**-48*fl(|b| + radical))/fl(2*|a|))``. All
      boxes are finite, so ``c/q`` is finite or infinite, never NaN, and an infinite quotient is
      rejected. Rounding is monotone and ``T`` is a float, so a kept ``s`` has
      ``|s - direct| <= nextafter(T, inf) <= nextafter(T_hi, inf)`` exactly (else the rounded
      difference would exceed ``T``). Hence ``s`` lies in the ``direct`` box widened by that,
      rounded outward to floats: no quotient by a ``q`` box is formed.
    """
    from .branch_curves import _EPS

    a = _const(fs.a0)
    b = _bernstein(fs.B_forms[0], t)
    c = _bernstein(fs.C_forms[0], t)
    if curve.plan().linear:
        return _div(_neg(c), b)
    if fold is not None:
        f, side, anchor = fold
        sigma = side*curve.sweep
        h = _bernstein(fs.h_form(anchor, sigma), _square(f))
        radicals = [_mul(f, part) for part in _sqrt_parts(_mul(_const(sigma), h))]
    else:
        radicals = _sqrt_parts(_bernstein(fs.D_forms[0], t))
    # A product may underflow to zero: every radical splits again.
    radicals = [part for radical in radicals for part in _parts(radical)]
    two_a = _mul(_const(2.0), a)
    tolerance_divisor = _mul(_const(2.0), _abs(a))
    branch = _const(float(curve.branch))
    roots = []
    for b_part in _parts(b):
        sign = 1.0 if b_part[1] >= 0 else -1.0
        for radical in radicals:
            direct = _div(_add(_neg(b_part), _mul(branch, radical)), two_a)
            if radical[1] == 0:
                roots.append(direct)
            elif sign*curve.branch < 0:
                roots.append(_div(_mul(_const(-.5), _add(b_part, _mul(_const(sign), radical))), a))
            else:
                tolerance = _div(_mul(_const(16*_EPS), _add(_abs(b_part), radical)), tolerance_divisor)
                slack = Fraction(math.nextafter(tolerance[1], math.inf))
                roots.append(_box(_down(Fraction(direct[0])-slack), _up(Fraction(direct[1])+slack)))
    return _hull(*roots)


def _bq_point(engine, curve, tau, left):
    fs = curve.plan().floats()
    t, fold = _bq_chart(engine, curve, tau, left)
    s = _bq_root(curve, fs, t, fold)
    # ``point_scalar``: ``(o + P(t)) + s*d`` per axis.
    o, d = fs.origin_tuple, fs.direction_tuple
    point = [_add(_add(_const(o[i]), _bernstein(fs.P_forms[i][0], t)), _mul(s, _const(d[i])))
             for i in range(3)]
    if not curve._identity:
        m = curve.transform
        point = [_add(_add(_add(_mul(_const(m[i][0]), point[0]), _mul(_const(m[i][1]), point[1])),
                           _mul(_const(m[i][2]), point[2])), _const(m[i][3])) for i in range(3)]
    return point


def bezier_quadric_published_range(engine, curve, parameter):
    """Boxes (Fractions) of ``BezierQuadricCurve.evaluate(tau)`` over every binary64 ``tau`` in
    the exact box ``parameter`` (in [0, 1]); ``None`` when it holds no binary64 ``tau``.

    The scalar evaluator (``_evaluate_scalar``) is mirrored operation by operation on float
    boxes (``_bq_chart``, ``_bernstein``, ``_bq_root``, ``_bq_point``) under the platform model
    (items 1-3 and 8), every discrete branch the boxes allow followed and hulled; a
    ``both_sine`` box is split at ``tau = .5``. A single-float box is the evaluator's own
    output (both signed zeros at zero). Widths shrink linearly with the parameter box except
    where the radicand nears zero on a linear chart (the square root amplifies). Raises
    ``_BudgetExhausted`` outside the supported range stated above.
    """
    from .branch_curves import BezierQuadricCurve

    ends = _float_box(parameter)
    if ends is None:
        return None
    if type(curve) is not BezierQuadricCurve:
        raise _BudgetExhausted()
    lo, hi = ends
    try:
        if lo == hi:
            return _cylinder_singleton(curve, lo)
        if curve.parameterization == "both_sine":
            sides = [((lo, min(hi, .5)), True), ((max(lo, math.nextafter(.5, 1.0)), hi), False)]
        else:
            sides = [((lo, hi), True)]
        boxes = [_bq_point(engine, curve, _box(a, b), left) for (a, b), left in sides if a <= b]
    except (ArithmeticError, ValueError, TypeError):
        raise _BudgetExhausted() from None
    return tuple(Box(Fraction(min(b[i][0] for b in boxes)), Fraction(max(b[i][1] for b in boxes)))
                 for i in range(3))
