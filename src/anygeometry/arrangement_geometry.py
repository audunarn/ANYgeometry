"""Immutable curve paths and analytic predicates for material arrangements.

This module has no mutable topology. It is shared by planning and surface-chart
queries; discretization samples are never used for trim or junction predicates.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from fractions import Fraction
import math
import warnings
import numpy as np

from ._cross3 import _cross3
from .analytic_roots import isolate_real_roots, trigonometric_roots
from .curves import Arc, Straight, Spline
from .errors import GeometryError
from .exact_curves import EXACT_CURVES, BackwardReading, EllipticArc, CylinderIntersectionCurve, authored_reading
from .rational_conic_span import RationalConicSpan
from .algebraic_trim_span import AlgebraicTrimSpan
from .branch_algebra import directrix_of
from .plane_ruled import PlaneRuledSupport
from .quadric_algebra import number_bits
from .branch_curves import BezierQuadricCurve
from .quadric_curves import QuadricIntersectionCurve
from .surfaces import Cylinder, Plane
from contextvars import ContextVar
from functools import lru_cache
from contextlib import contextmanager

# Retained for controlled experiments; full-case benefit is not established.
_JUNCTION_BOUNDS = ContextVar('junction_bounds', default=False)


# Piecewise line/branch rejection: on unless the switch is False. A predicate budget or an explicit
# ``_junction_bounds_policy(False)`` sets False and restores the unfiltered route for exact accounting.
# The default is None (on), an empty context value: the planner's module-state census admits only
# empty context values (0.4.7 gate class C, owner decision 2026-11-24).
_SWEEP_REJECTION = ContextVar('junction_sweep_rejection', default=None)


@contextmanager
def _junction_bounds_policy(enabled):
    token = _JUNCTION_BOUNDS.set(enabled)
    sweep = _SWEEP_REJECTION.set(None if enabled else False)
    try:
        yield
    finally:
        _SWEEP_REJECTION.reset(sweep)
        _JUNCTION_BOUNDS.reset(token)


_SWEEP_EPS = float(np.finfo(float).eps)
_SWEEP_PIECES = 8


def _segment_clear_of_box(p, q, lo, hi):
    """``True`` only when the segment ``p``-``q`` (3 floats each) and the box ``lo``-``hi`` are disjoint
    (separating-axis test: the three box axes, then the three ``d x e_k`` axes)."""
    for k in range(3):
        a, b = p[k], q[k]
        if a > b:
            a, b = b, a
        if b < lo[k] or a > hi[k]:
            return True
    d = (q[0]-p[0], q[1]-p[1], q[2]-p[2])
    gap = [.5*(lo[k]+hi[k])-.5*(p[k]+q[k]) for k in range(3)]
    half = [.5*(hi[k]-lo[k]) for k in range(3)]
    for axis in ((0., d[2], -d[1]), (-d[2], 0., d[0]), (d[1], -d[0], 0.)):
        if abs(axis[0]*gap[0]+axis[1]*gap[1]+axis[2]*gap[2]) > (
                abs(axis[0])*half[0]+abs(axis[1])*half[1]+abs(axis[2])*half[2]):
            return True
    return False


def of_floats(curve):
    """Whether a path has binary64 numbers only; ``True`` for the other curves, which convert theirs, but not for a cylinder
    curve with a tuple of a type of its own, from which NumPy may read other numbers than those that are compared.

    Paths keep the numbers they are given and calculate in their type, so an equal path of integers or single floats
    has other points. A memo must not remember such a path: its answer would be given for the equal one of floats."""
    if type(curve) is CylinderIntersectionCurve:
        return all(type(value) is tuple for support in (curve.first, curve.second)
                   for value in (support.origin, support.axis, support.radial_direction))
    points = curve.controls if type(curve) is BezierPath else (curve.start, curve.end) if type(curve) is LinePath else ()
    return all(type(number) in (float, np.float64) for point in points for number in point)


_IDENTITY_ROWS = ((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))


@lru_cache(maxsize=16384)
def _curve_setup_benign(curve):
    """``True`` when the curve-only set-up of the original route (directrix, plan, end evaluations) does not refuse.

    The original ``curve_junctions`` inverts the end points of each curve on the other; that builds the
    directrix and the plan of a branch curve, which can refuse (for example a directrix that degenerates to a
    line). A shortcut must not turn such a refusal into ``()``, so it declines when the set-up raises.
    """
    try:
        if type(curve) is BezierQuadricCurve and not isinstance(curve.first, PlaneRuledSupport):
            directrix_of(curve.first, number_bits(curve.first))
        if type(curve) in (BezierQuadricCurve, CylinderIntersectionCurve):
            curve.evaluate(0.)
            curve.evaluate(1.)
        return True
    except Exception:
        return False


_MODERATE = 1e50


_STRUCTURAL_STR = frozenset(('parameterization', 'kind'))
_STRUCTURAL_INT = frozenset(('branch',))
_CACHE_FIELDS = frozenset(('_inversions',))
#: Longest container the guard accepts. Control nets and polynomial degrees up to 64 are accepted; the longest
#: container seen in the 67,451 captured tripod calls has 4 entries (a 4x4 transform), and no captured curve is a
#: BezierPath or carries a control net (the branch curves there are plane ruled).
_CONTAINER_CAP = 65


def _is_float_leaf(value):
    kind = type(value)
    return (kind is float or kind is np.float64) and math.isfinite(value) and abs(value) <= _MODERATE


def _is_point3(value):
    """Exactly three float leaves as a plain tuple (no nesting), or a float64 ndarray of shape (3,) (finite, moderate)."""
    if type(value) is tuple:
        return len(value) == 3 and all(_is_float_leaf(item) for item in value)
    return (type(value) is np.ndarray and value.shape == (3,) and value.dtype == np.float64
            and bool(np.all(np.isfinite(value))) and float(np.max(np.abs(value))) <= _MODERATE)


#: Scalar-valued fields (a float leaf, never a container) of the package's own curve / support classes.
_SCALAR_FIELDS = frozenset(('start_angle', 'sweep_angle', 'radius', 'height', 'start', 'sweep'))


def _shape_ok(value):
    """The dimensions the original route assumes for the classes that do not validate them themselves.

    ``LinePath`` points are 3-vectors; ``BezierPath`` controls are an ``(n, 3)`` array or a tuple of ``n >= 2``
    3-tuples (``n`` at most ``_CONTAINER_CAP``); ``EllipticArc`` vectors are 3-vectors. Other dataclasses
    validate their own shapes.
    """
    kind = type(value)
    if kind is LinePath:
        return _is_point3(value.start) and _is_point3(value.end)
    if kind is EllipticArc:
        return _is_point3(value.center) and _is_point3(value.u_vector) and _is_point3(value.v_vector)
    if kind is BezierPath:
        controls = value.controls
        if type(controls) is np.ndarray:
            return controls.ndim == 2 and controls.shape[1] == 3 and 2 <= controls.shape[0] <= _CONTAINER_CAP
        return (type(controls) is tuple and 2 <= len(controls) <= _CONTAINER_CAP
                and all(_is_point3(row) and type(row) is tuple for row in controls))
    return True


def _allowed(value, name, depth):
    """Allow-list walk: ``True`` only for the ordinary case, every unknown kind of value returns ``False``.

    Numbers must be exactly ``float`` or ``np.float64`` (finite, at most ``_MODERATE``); ``int`` only in the
    structural ``branch`` field (+-1); ``str`` only in the structural ``parameterization`` / ``kind`` fields;
    containers are ``tuple`` or float64 ``ndarray`` (no list or other sequence) of at most ``_CONTAINER_CAP``
    entries; the ``_inversions`` result cache is the only dict (never read as input); dataclasses and the
    package's own support objects are walked through ALL their fields, private ones included. Integers,
    bools, ``np.int*``, ``np.float32``, ``Fraction``, ``complex``, object arrays, lists, other mappings and
    anything deeper than 6 levels return ``False``.
    """
    if depth > 6:
        return False
    kind = type(value)
    if kind is float or kind is np.float64:
        return math.isfinite(value) and abs(value) <= _MODERATE
    if kind is int:
        return name in _STRUCTURAL_INT and (value == 1 or value == -1)
    if kind is str:
        return name in _STRUCTURAL_STR
    if kind is tuple:
        return len(value) <= _CONTAINER_CAP and all(_allowed(item, name, depth+1) for item in value)
    if kind is np.ndarray:
        return (value.dtype == np.float64 and 1 <= value.ndim <= 2 and value.size <= 3*_CONTAINER_CAP
                and bool(np.all(np.isfinite(value)))
                and (value.size == 0 or float(np.max(np.abs(value))) <= _MODERATE))
    if kind is dict:
        return name in _CACHE_FIELDS
    if dataclasses.is_dataclass(value):
        if not _shape_ok(value):
            return False
        return all((_is_float_leaf(getattr(value, field.name)) if field.name in _SCALAR_FIELDS and kind is not LinePath
                    else _allowed(getattr(value, field.name), field.name, depth+1)) for field in dataclasses.fields(value)
                   if field.name != 'reversal_of')    # provenance (design section 13), never read by a shortcut
    if getattr(kind, '__module__', '').startswith('anygeometry'):
        fields = dict(getattr(value, '__dict__', {}))
        for cls in kind.__mro__:
            for slot in getattr(cls, '__slots__', ()):
                if hasattr(value, slot):
                    fields[slot] = getattr(value, slot)
        return all((_is_float_leaf(item) if field in _SCALAR_FIELDS else _allowed(item, field, depth+1))
                   for field, item in fields.items())
    return False


def _inputs_moderate(curve):
    """The curve or line is the ordinary case: every value it holds passes ``_allowed`` (never raises).

    With NaN, infinity, huge coordinates, integer / bool / float32 / Fraction values, list containers or large
    degrees the original route can raise or wrap around (``inf - inf``, ``int64`` overflow, an unhashable cache
    key, ``math.comb`` overflow), so every shortcut declines for anything but exactly the allowed shapes.
    """
    if type(curve) is LinePath:
        return _leaves_moderate(curve)
    try:
        hash(curve)                                    # only curves that are values (hashable) are remembered
        return _leaves_moderate_cached(_SameValueAndTypes(curve))
    except Exception:                                  # unhashable (list controls) or any other failure: decide uncached
        return _leaves_moderate(curve)


def _leaves_moderate(curve):
    try:
        return bool(_allowed(curve, '', 0))
    except Exception:
        return False


def _exact_types(value, depth=0):
    """The exact types of everything the allow-list walk inspects, in its traversal order (never the values)."""
    kind = type(value)
    if depth > 6 or kind in (float, np.float64, int, str, dict):
        return kind
    if kind is tuple:
        return (kind, tuple(_exact_types(item, depth+1) for item in value))
    if kind is np.ndarray:
        return (kind, value.dtype.str, value.shape)
    if dataclasses.is_dataclass(value):
        return (kind, tuple(_exact_types(getattr(value, field.name), depth+1) for field in dataclasses.fields(value)))
    if getattr(kind, '__module__', '').startswith('anygeometry'):
        fields = dict(getattr(value, '__dict__', {}))
        for cls in kind.__mro__:
            for slot in getattr(cls, '__slots__', ()):
                if hasattr(value, slot):
                    fields[slot] = getattr(value, slot)
        return (kind, tuple((name, _exact_types(item, depth+1)) for name, item in fields.items()))
    return kind


class _SameValueAndTypes:
    """Memo key: the curve by value, as the memo was always keyed, AND by the exact types the allow-list reads.

    The allow-list decides on exact types, while curve equality does not (``1.0 == 1``, a ``str`` subclass
    equals its ``str``). Keyed by value alone, an answer could be handed to an equal curve with other field
    types, and which of the two was asked first decided both answers. Equal curves of the same exact types
    share one entry, exactly as before; equal curves whose exact types differ get separate entries.
    """
    __slots__ = ('value', 'types')

    def __init__(self, value):
        self.value = value
        self.types = None

    def __hash__(self):
        return hash(self.value)

    def _types(self):
        if self.types is None:
            self.types = _exact_types(self.value)
        return self.types

    def __eq__(self, other):
        if type(other) is not _SameValueAndTypes:
            return False
        if other.value is self.value:
            return True
        return bool(self.value == other.value) and self._types() == other._types()


@lru_cache(maxsize=16384)
def _leaves_moderate_cached(reference):
    return _leaves_moderate(reference.value)


def _shortcut_curve_ok(curve, tolerance):
    """Total guard: any failure while inspecting the curve declines (the guard never raises)."""
    try:
        return bool(_shortcut_curve_ok_inner(curve, tolerance))
    except Exception:
        return False


def _shortcut_curve_ok_inner(curve, tolerance):
    """``False`` for a curve the rejection shortcuts must not decide; they then decline to the original route.

    The single guard of every shortcut path (``_separated_line_pair``, ``_line_clear_of_branch``,
    ``_curve_pair_clear``). Contract: with the shortcuts on, ``curve_junctions`` returns the same values and
    raises the same typed refusals as the original route, except that a pair the shortcut proves apart is
    answered ``()`` also where the original route refuses (owner decision 213). Cancellation poll counts beyond the replay in
    ``_poll_like_original`` and exceptions under ``np.errstate(...='raise')`` are not part of the contract
    (production sets errstate to raise only while it validates a reversed curve, not here).

    A branch curve with a non-identity transform measures its endpoint inversion tolerance in reference
    space (a scale or shear widens the world-space window beyond the padding); an elliptic arc with a
    huge angular phase loses the angle arithmetic (``start + sweep == start``) the enclosure assumes.
    Both keep the original route.
    """
    kind = type(curve)
    if not _inputs_moderate(curve):
        return False
    if kind is BezierQuadricCurve:
        return bool(curve._identity) and _curve_setup_benign(curve)
    if kind is CylinderIntersectionCurve:
        if not (tuple(tuple(float(v) for v in row) for row in curve.transform) == _IDENTITY_ROWS
                and _curve_setup_benign(curve)):
            return False
        try:
            return (curve.parameterization == 'linear'
                    and _angle_error_ok(float(curve.start_angle), float(curve.sweep_angle)))
        except Exception:
            return False
    if kind is EllipticArc:
        start, sweep = float(curve.start_angle), float(curve.sweep_angle)
        return _angle_error_ok(start, sweep)
    return True


_EPS = float(np.finfo(float).eps)


class _IntervalDecline(Exception):
    """The interval computation cannot prove an enclosure: the shortcut declines to the original route."""


def _dn(value):
    return math.nextafter(value, -math.inf)


def _up(value):
    return math.nextafter(value, math.inf)


def _iv(lo, hi):
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise _IntervalDecline
    return (_dn(lo), _up(hi))


def _iv_const(value):
    value = float(value)
    if not math.isfinite(value):
        raise _IntervalDecline
    return (_dn(value), _up(value))


def _iv_add(a, b):
    return _iv(a[0]+b[0], a[1]+b[1])


def _iv_sub(a, b):
    return _iv(a[0]-b[1], a[1]-b[0])


def _iv_neg(a):
    return (-a[1], -a[0])


def _iv_mul(a, b):
    products = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    if not all(math.isfinite(v) for v in products):
        raise _IntervalDecline
    return _iv(min(products), max(products))


def _iv_div_positive(a, divisor):
    if not (divisor > 0. and math.isfinite(divisor)):
        raise _IntervalDecline
    return _iv(a[0]/divisor, a[1]/divisor)


def _iv_dot(u, v):
    """Dot product of two interval 3-vectors, valid for any summation order or fused multiply-add of the float code."""
    total, magnitude = None, 0.
    for x, y in zip(u, v):
        product = _iv_mul(x, y)
        total = product if total is None else _iv_add(total, product)
        magnitude = _up(magnitude+_up(max(abs(x[0]), abs(x[1]))*max(abs(y[0]), abs(y[1]))))
    extra = _up(_up(4*_EPS)*magnitude)
    return _iv(total[0]-extra, total[1]+extra)


def _phase_inside(lower, upper, phase):
    """Over-inclusive test: some ``phase + 2 pi k`` lies in ``[lower, upper]`` widened by ``1e-6``."""
    k = math.ceil((lower-1e-6-phase)/(2*math.pi))
    return phase+2*math.pi*k <= upper+1e-6


def _iv_sincos(lower, upper):
    """Enclosures of sin and cos over ``[lower, upper]``; libm assumption: at most 4 ulp error (widened by 8 eps)."""
    wide = 8*_EPS
    if upper-lower >= 2*math.pi-1e-6:
        return (-1.-wide, 1.+wide), (-1.-wide, 1.+wide)
    sines = (math.sin(lower), math.sin(upper))
    cosines = (math.cos(lower), math.cos(upper))
    s_lo, s_hi = min(sines), max(sines)
    c_lo, c_hi = min(cosines), max(cosines)
    if _phase_inside(lower, upper, math.pi/2):
        s_hi = 1.
    if _phase_inside(lower, upper, -math.pi/2):
        s_lo = -1.
    if _phase_inside(lower, upper, 0.):
        c_hi = 1.
    if _phase_inside(lower, upper, math.pi):
        c_lo = -1.
    return (max(s_lo-wide, -1.-wide), min(s_hi+wide, 1.+wide)), (max(c_lo-wide, -1.-wide), min(c_hi+wide, 1.+wide))


def _cylinder_box_once(curve, t0, t1):
    """Outward-rounded box of ``curve.evaluate(t)`` for every ``t`` in ``[t0, t1]``, built from the formula ``evaluate`` uses.

    Linear chart, identity transform: ``angle = start + sweep t``; ``base = O1 + r (cos e1 + sin e2)``;
    ``q = (base - O2) - ((base - O2) . n2) n2``; ``b = 2 q . w``;
    ``disc = 4 (remainder + m^2 sine^2 - 2 n0 m cosine)``; ``z = (-b + branch sqrt(disc)) / (2 a)``;
    ``point = base + z n1``. Every operation widens by one ulp (so by its rounding), the constants come from the
    same ``_branch_constants`` the float code uses. Raises ``_IntervalDecline`` when a divisor, the
    discriminant (kept above a snap/cancellation margin) or any interval cannot be proven.
    """
    from .exact_curves import _branch_constants, _node_treatment
    if _node_treatment(curve):
        # A certified tangent-node pair evaluates its discriminant by the node factorisation
        # (``exact_curves._node_discriminant``), not by the formula boxed here: decline (conservative).
        raise _IntervalDecline
    c = _branch_constants(curve)
    first, second = curve.first, curve.second
    angle = _iv_add(_iv_const(curve.start_angle), _iv_mul(_iv_const(curve.sweep_angle), (float(t0), float(t1))))
    sn, cs = _iv_sincos(angle[0], angle[1])
    r1 = _iv_const(first.radius)
    base = []
    for k in range(3):
        ring = _iv_add(_iv_mul(cs, _iv_const(c.e1[k])), _iv_mul(sn, _iv_const(c.e2[k])))
        base.append(_iv_add(_iv_const(first.origin[k]), _iv_mul(r1, ring)))
    offset = [_iv_sub(base[k], _iv_const(second.origin[k])) for k in range(3)]
    axis2 = [_iv_const(c.other_axis[k]) for k in range(3)]
    along = _iv_dot(offset, axis2)
    q = [_iv_sub(offset[k], _iv_mul(along, axis2[k])) for k in range(3)]
    b = _iv_mul(_iv_const(2.), _iv_dot(q, [_iv_const(c.w[k]) for k in range(3)]))
    a = float(c.a)
    magnitude = float(c.magnitude)
    if not (a > 0. and magnitude > 0.):
        raise _IntervalDecline
    cosine = _iv_div_positive(_iv_add(_iv_mul(_iv_const(c.nc), cs), _iv_mul(_iv_const(c.ns), sn)), magnitude)
    sine = _iv_div_positive(_iv_sub(_iv_mul(_iv_const(c.nc), sn), _iv_mul(_iv_const(c.ns), cs)), magnitude)
    square = _iv_const(magnitude**2)
    positive = _iv_add(_iv_const(c.remainder), _iv_mul(_iv_mul(square, sine), sine))
    negative = _iv_mul(_iv_mul(_iv_const(2*c.n0), _iv_const(magnitude)), cosine)
    disc = _iv_mul(_iv_const(4.), _iv_sub(positive, negative))
    if not disc[1] > 0.:
        raise _IntervalDecline                    # no positive discriminant: evaluate would refuse or return a fold point
    if t0 <= 0. or t1 >= 1.:
        # ``_root`` replaces z by -b / (2 a) at t == 0 and t == 1 when root^2 <= envelope = 64 eps (b^2 + a r2^2) (and two
        # more conditions, ignored here: declining is conservative). That value need not lie in the box (the root interval
        # need not contain 0 when b is large). Decline unless the discriminant interval proves root^2 > envelope.
        bsq = _up(max(b[0]*b[0], b[1]*b[1]))
        envelope = _up(_up(64*_EPS)*_up(bsq+_up(a*float(second.radius)**2)))
        if not disc[0] > _up(envelope*(1+1e-9)):
            raise _IntervalDecline
    # ``evaluate`` takes ``sqrt(max(disc, 0))`` of the float discriminant, which lies in this interval, so the root
    # lies in [sqrt(max(lo, 0)), sqrt(hi)] (the sqrt interval carries the 1/sqrt(D) amplification of the width of
    # ``disc`` by itself). An interval that reaches 0 only inside the chart (no snap possible there) is clamped at 0.
    root = (0. if disc[0] <= 0. else _dn(math.sqrt(disc[0])), _up(math.sqrt(disc[1])))
    signed = root if curve.branch == 1 else _iv_neg(root)
    z = _iv_div_positive(_iv_add(_iv_neg(b), signed), 2*a)
    lo, hi = [], []
    for k in range(3):
        point = _iv_add(base[k], _iv_mul(z, _iv_const(c.axis[k])))
        lo.append(point[0])
        hi.append(point[1])
    return lo, hi


def _cylinder_box_split(curve, t0, t1, depth):
    try:
        return _cylinder_box_once(curve, t0, t1)
    except _IntervalDecline:
        if depth <= 0:
            raise
    middle = .5*(t0+t1)
    left = _cylinder_box_split(curve, t0, middle, depth-1)
    right = _cylinder_box_split(curve, middle, t1, depth-1)
    return [min(x, y) for x, y in zip(left[0], right[0])], [max(x, y) for x, y in zip(left[1], right[1])]


@lru_cache(maxsize=16384)
def _cylinder_box_cached(curve, t0, t1):
    try:
        return _cylinder_box_split(curve, t0, t1, 3)
    except _IntervalDecline:
        return None
    except (GeometryError, ArithmeticError, ValueError, TypeError, FloatingPointError):
        return None


def _shortcut_bounds(curve, lower, upper):
    """The box a shortcut may use for ``curve`` over ``[lower, upper]`` as float lists; raises ``GeometryError`` to decline.

    Cylinder curves: the interval box above (no hand-derived padding). Other kinds: ``curve.bounds``.
    """
    if type(curve) is CylinderIntersectionCurve:
        box = _cylinder_box_cached(curve, float(lower), float(upper))
        if box is None:
            raise GeometryError('no proven enclosure; the original route decides')
        return box
    lo, hi = curve.bounds(lower, upper)
    return np.asarray(lo).tolist(), np.asarray(hi).tolist()


def _angle_error_ok(start, sweep):
    """The rounding of the angular phase stays below half of the rounding allowance of the enclosures.

    The evaluated angle ``start + sweep * value`` and the angles the bounds are built from differ by a few
    ulp of the largest angle (taken as 8). The enclosures pad their box by ``1e3 * eps`` times the
    coordinate scale, and the angle error moves a point by at most that error times a lever arm no larger
    than the coordinate scale, so ``8 ulp(max |angle|) <= 500 eps`` (a largest angle of about 60 rad) keeps the
    error inside half of the allowance for every radius, axis length and axial range. A phase so large that
    ``start + sweep == start`` is always declined.
    """
    top = max(abs(start), abs(start+sweep), 1.)
    return (math.isfinite(top) and start+sweep != start
            and 8*float(np.spacing(top)) <= 500*float(np.finfo(float).eps))


def _poll_like_original(cancellation_check):
    """The two cancellation polls the original route makes for a pair that returns ``()``.

    ``curve_junctions`` polls on entry (already done), before the ``t = 1`` endpoint candidates and on
    entry to ``_curve_junctions``; a pair certainly apart reaches no other poll.
    """
    if cancellation_check is not None:
        for _ in range(2):
            if cancellation_check():
                raise GeometryError('curve intersection predicate cancelled')


def _coplanar_with_ellipse(ellipse, curve, tolerance):
    """``True`` when the original route could refuse or take its coplanar branch for this ellipse/branch pair."""
    try:
        normal = _cross3(ellipse.u_vector, ellipse.v_vector)
        normal /= np.linalg.norm(normal)
        return plane_roots(curve, normal, float(normal @ ellipse.center), tolerance=tolerance) is None
    except Exception:
        return True


def _line_clear_of_branch(first, second, tolerance):
    """``True`` only when ``curve_junctions(first, second)`` certainly returns ``()``.

    Every junction needs a curve point within ``tolerance`` of the line's segment extended by
    ``tolerance`` in parameter (the window ``point_parameters`` accepts). The outward interval
    enclosures of the curve (whole, then eight parameter pieces) padded by ``tolerance`` and a
    rounding allowance must all be disjoint from that extended segment. Anything unusual
    (other curve types, a degenerate line, non-finite data) keeps the original route.
    """
    if _SWEEP_REJECTION.get() is False:
        return False
    if type(first) is LinePath and type(second) in (BezierQuadricCurve, CylinderIntersectionCurve):
        line, curve = first, second
    elif type(second) is LinePath and type(first) in (BezierQuadricCurve, CylinderIntersectionCurve):
        line, curve = second, first
    else:
        return False
    if not (_shortcut_curve_ok(curve, tolerance) and _shortcut_curve_ok(line, tolerance)):
        return False
    try:
        start = [float(v) for v in line.start]
        end = [float(v) for v in line.end]
        d = [end[k]-start[k] for k in range(3)]
        size = math.sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2])
        if not (size > tolerance and math.isfinite(size) and 0 < tolerance < 1e100):
            return False
        p = [start[k]-tolerance*d[k] for k in range(3)]
        q = [end[k]+tolerance*d[k] for k in range(3)]
        scale = max(1., *(abs(v) for v in p), *(abs(v) for v in q))
        base = tolerance*(1+1e-9)

        def clear(lower, upper):
            try:
                lo, hi = _shortcut_bounds(curve, lower, upper)
            except GeometryError:
                return False
            top = max(scale, *(abs(v) for v in lo), *(abs(v) for v in hi))
            if not math.isfinite(top):
                return False
            pad = base+1e3*_SWEEP_EPS*top
            return _segment_clear_of_box(p, q, [v-pad for v in lo], [v+pad for v in hi])

        if clear(0., 1.):
            return True
        return all(clear(i/_SWEEP_PIECES, (i+1)/_SWEEP_PIECES) for i in range(_SWEEP_PIECES))
    except (GeometryError, ArithmeticError, ValueError, TypeError):
        return False


def _separated_line_pair(first, second, tolerance):
    """Conservative rejection within the existing line/analytic admission.

    Parameter tolerances for lines and ellipses are deliberately included in
    world bounds. Unsupported or transformed-reference predicates retain the
    original route. This does not certify an intersection or skip clipping.
    """
    if not _JUNCTION_BOUNDS.get():
        return False
    if type(first) is LinePath:
        line, other = first, second
    elif type(second) is LinePath:
        line, other = second, first
    else:
        return False
    if type(other) not in (LinePath, EllipticArc, CylinderIntersectionCurve, BezierQuadricCurve, BezierPath):
        return False
    if type(other) is BezierQuadricCurve and not other._identity:
        return False
    if not (_shortcut_curve_ok(other, tolerance) and _shortcut_curve_ok(line, tolerance)):
        return False
    direction = np.asarray(line.end) - line.start
    if np.linalg.norm(direction) <= tolerance:
        raise GeometryError('degenerate arrangement line')
    if type(other) is LinePath and float(np.dot(np.asarray(other.end)-other.start,
                                               np.asarray(other.end)-other.start)) == 0:
        raise GeometryError('degenerate arrangement line')

    def envelope(curve):
        try:
            lo, hi = _shortcut_bounds(curve, 0., 1.)
        except (GeometryError, ArithmeticError, ValueError):
            return None
        lo, hi = np.asarray(lo), np.asarray(hi)
        if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
            return None
        factor = 1.
        if type(curve) is LinePath:
            factor += float(np.linalg.norm(np.asarray(curve.end)-curve.start))
        elif type(curve) is EllipticArc:
            factor = 2. + float(np.linalg.norm(curve.u_vector) + np.linalg.norm(curve.v_vector))
        rounding = 64*np.finfo(float).eps*max(float(np.max(np.abs(lo))), float(np.max(np.abs(hi))), 1.)
        pad = tolerance*factor + rounding
        if not np.isfinite(pad):
            return None
        return np.nextafter(lo-pad, -np.inf), np.nextafter(hi+pad, np.inf)
    a, b = envelope(first), envelope(second)
    return (a is not None and b is not None
            and (np.any(a[1] < b[0]) or np.any(b[1] < a[0])))


@lru_cache(maxsize=16384)
def _cached_enclosure(curve, lower, upper):
    """``_shortcut_bounds(curve, lower, upper)`` cached (the curves are immutable values)."""
    return _shortcut_bounds(curve, lower, upper)


def _box_pair_clear(lo1, hi1, lo2, hi2, pad):
    for k in range(3):
        if lo2[k]-hi1[k] > pad or lo1[k]-hi2[k] > pad:
            return True
    return False


def _curve_pair_clear(first, second, tolerance):
    """``True`` only when ``curve_junctions(first, second)`` certainly returns ``()`` (curve x curve).

    A junction needs a point of each curve within ``tolerance`` times the curve's acceptance
    window of a point of the other (lines: the extended segment; arcs: ``2 + |u| + |v|``,
    the angular window). Outward interval enclosures (whole, then eight pieces) padded by
    those windows and a rounding allowance must be pairwise disjoint. Lines against branch
    curves use ``_line_clear_of_branch``; other types, degenerate or non-finite data keep the
    original route.
    """
    if _SWEEP_REJECTION.get() is False:
        return False
    kinds = (LinePath, EllipticArc, BezierQuadricCurve, CylinderIntersectionCurve)
    if type(first) not in kinds or type(second) not in kinds or (type(first) is LinePath and type(second) is LinePath):
        return False
    if not (of_floats(first) and of_floats(second)):
        return False
    if type(first) is LinePath and type(second) in (BezierQuadricCurve, CylinderIntersectionCurve):
        return False
    if type(second) is LinePath and type(first) in (BezierQuadricCurve, CylinderIntersectionCurve):
        return False
    if not (_shortcut_curve_ok(first, tolerance) and _shortcut_curve_ok(second, tolerance)):
        return False
    for ellipse, other in ((first, second), (second, first)):
        if type(ellipse) is EllipticArc and type(other) in (BezierQuadricCurve, CylinderIntersectionCurve):
            if _coplanar_with_ellipse(ellipse, other, tolerance):
                return False
    try:
        window = 0.
        objects = []
        for curve in (first, second):
            if type(curve) is LinePath:
                start = [float(v) for v in curve.start]
                end = [float(v) for v in curve.end]
                d = [end[k]-start[k] for k in range(3)]
                size = math.sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2])
                if not (size > tolerance and math.isfinite(size)):
                    return False
                objects.append((curve, (start, end, d)))
                window += 1.
            else:
                if type(curve) is EllipticArc:
                    u = [float(v) for v in curve.u_vector]
                    v = [float(x) for x in curve.v_vector]
                    nu, nv = math.sqrt(sum(x*x for x in u)), math.sqrt(sum(x*x for x in v))
                    cross = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
                    if not (math.isfinite(nu+nv) and nu > 0 and nv > 0
                            and math.sqrt(sum(x*x for x in cross)) > 1e-6*nu*nv
                            and math.isfinite(float(curve.sweep_angle)) and float(curve.sweep_angle) != 0.):
                        return False
                    window += 2.+nu+nv
                else:
                    window += 1.
                objects.append((curve, None))
        if not (0 < tolerance < 1e100) or not math.isfinite(window):
            return False
        base = tolerance*(1+1e-9)*window

        def enclosure(item, lower, upper):
            curve, line = item
            if line is not None:
                start, end, d = line
                return ('s', [start[k]-tolerance*d[k] for k in range(3)], [end[k]+tolerance*d[k] for k in range(3)])
            lo, hi = _cached_enclosure(curve, lower, upper)
            return ('b', lo, hi)

        whole = [enclosure(item, 0., 1.) for item in objects]
        top = max(1., *(abs(x) for obj in whole for part in obj[1:] for x in part))
        if not math.isfinite(top):
            return False
        pad = base+1e3*_SWEEP_EPS*top

        def apart(x, y):
            if x[0] == 'b' and y[0] == 'b':
                return _box_pair_clear(x[1], x[2], y[1], y[2], pad)
            seg, box = (x, y) if x[0] == 's' else (y, x)
            return _segment_clear_of_box(seg[1], seg[2], [v-pad for v in box[1]], [v+pad for v in box[2]])

        if apart(whole[0], whole[1]):
            return True
        n = _SWEEP_PIECES

        def pieces(index):
            item = objects[index]
            if item[1] is not None:
                return [whole[index]]
            return [enclosure(item, i/n, (i+1)/n) for i in range(n)]

        second_pieces = pieces(1)
        for piece in pieces(0):
            if apart(piece, whole[1]):
                continue
            if not all(apart(piece, other) for other in second_pieces):
                return False
        return True
    except (GeometryError, ArithmeticError, ValueError, TypeError):
        return False


@dataclass(frozen=True, slots=True)
class LinePath:
    start: tuple
    end: tuple

    def evaluate(self, parameters):
        # Scalar fast path: per coordinate start + t*(end-start), the same
        # float operations in the same order as the vectorized route below.
        # Only exact float and np.float64 scalars and coordinates are
        # eligible (production freeze_edge stores exact np.float64 values);
        # float subclasses and non-scalar parameters fall back to it. A
        # finite result certifies finite intermediates for overflow and
        # invalid operations, so any exceptional value (overflow, inf, nan)
        # also falls back and keeps the vectorized route's behavior,
        # including its np.errstate exceptions. Underflow yields finite
        # results, so the fast path is disabled entirely while NumPy
        # underflow handling is enabled.
        if type(parameters) is float or type(parameters) is np.float64:
            start, end = self.start, self.end
            if (type(start) is tuple and type(end) is tuple
                    and len(start) == 3 and len(end) == 3
                    and all(type(value) is float or type(value) is np.float64
                            for value in start+end)
                    and np.geterr()['under'] == 'ignore'):
                t = float(parameters)
                s0, s1, s2 = map(float, start)
                e0, e1, e2 = map(float, end)
                x0 = s0+t*(e0-s0)
                x1 = s1+t*(e1-s1)
                x2 = s2+t*(e2-s2)
                if x0-x0 == 0. and x1-x1 == 0. and x2-x2 == 0.:
                    return np.array((x0, x1, x2))
        t = np.asarray(parameters, dtype=float)
        return np.asarray(self.start)+t[..., None]*(np.asarray(self.end)-self.start)

    def derivative(self, parameters):
        return np.broadcast_to(np.asarray(self.end)-self.start, np.shape(parameters)+(3,)).copy()

    def subcurve(self, lower, upper):
        return LinePath(tuple(self.evaluate(lower)), tuple(self.evaluate(upper)))

    def bounds(self, lower=0., upper=1.):
        points = self.evaluate((lower, upper))
        return np.nextafter(points.min(axis=0), -np.inf), np.nextafter(points.max(axis=0), np.inf)


@dataclass(frozen=True, slots=True)
class BezierPath:
    controls: tuple

    def evaluate(self, parameters):
        t = np.asarray(parameters, dtype=float)
        work = np.broadcast_to(self.controls, t.shape+np.shape(self.controls)).copy()
        for size in range(len(self.controls)-1, 0, -1):
            work[..., :size, :] = ((1-t[..., None, None])*work[..., :size, :]
                                   + t[..., None, None]*work[..., 1:size+1, :])
        return work[..., 0, :].copy()

    def derivative(self, parameters):
        if len(self.controls) == 1:
            return np.zeros(np.shape(parameters)+(3,))
        return BezierPath(tuple(map(tuple, (len(self.controls)-1)*np.diff(self.controls, axis=0)))).evaluate(parameters)

    def _split(self, t):
        work = np.asarray(self.controls).copy()
        origin = work[0].copy()
        work -= origin
        left, right = [work[0].copy()], [work[-1].copy()]
        for size in range(len(work)-1, 0, -1):
            work[:size] = (1-t)*work[:size]+t*work[1:size+1]
            left.append(work[0].copy()); right.append(work[size-1].copy())
        left, right = np.asarray(left)+origin, np.asarray(right[::-1])+origin
        # Translation back need not recover mixed-magnitude outer endpoints.
        # They are exact inherited controls, not newly computed split points.
        left[0], right[-1] = self.controls[0], self.controls[-1]
        return BezierPath(tuple(map(tuple, left))), BezierPath(tuple(map(tuple, right)))

    def subcurve(self, lower, upper):
        if upper < lower:
            return BezierPath(self.subcurve(upper, lower).controls[::-1])
        left = self if upper == 1 else self._split(upper)[0]
        return left if lower == 0 else left._split(lower/upper)[1]

    def bounds(self, lower=0., upper=1.):
        controls = np.asarray(self.subcurve(lower, upper).controls)
        return np.nextafter(controls.min(axis=0), -np.inf), np.nextafter(controls.max(axis=0), np.inf)

    def transformed(self,matrix):
        matrix=np.asarray(matrix,dtype=float)
        points=np.asarray(self.controls) @ matrix[:3,:3].T+matrix[:3,3]
        return BezierPath(tuple(tuple(point) for point in points))


def freeze_edge(model, edge_id):
    edge = model.edges[edge_id]
    if isinstance(edge.curve, Straight):
        return LinePath(tuple(model.vertex_position(edge.start)), tuple(model.vertex_position(edge.end)))
    if isinstance(edge.curve, Arc):
        frame = model.arc_frame(edge_id)
        return EllipticArc(frame.center, frame.radius*frame.e1, frame.radius*frame.e2, 0., frame.sweep)
    if isinstance(edge.curve, Spline):
        return BezierPath(tuple(map(tuple, model._spline_points(edge))))
    if isinstance(edge.curve, EXACT_CURVES):
        return edge.curve
    raise GeometryError("arrangement curve definition is unsupported")


def _angle_parameter(curve, angle):
    # Root isolation already clips to the stored angular endpoints. Recover
    # their identities before dividing: on a tiny arc, (start+sweep-start)/sweep
    # can leave [0, 1] by many ulps even though the angle is exactly the endpoint.
    if angle == curve.start_angle:
        return 0.0
    if angle == curve.start_angle + curve.sweep_angle:
        return 1.0
    fraction = (angle-curve.start_angle)/curve.sweep_angle
    if -128*np.finfo(float).eps <= fraction <= 1+128*np.finfo(float).eps:
        fraction=min(1.,max(0.,fraction))
    if isinstance(curve, CylinderIntersectionCurve):
        if curve.parameterization == "left_square":
            return math.sqrt(max(0., fraction))
        if curve.parameterization == "right_square":
            return 1-math.sqrt(max(0., 1-fraction))
        if curve.parameterization == "both_sine":
            return 2/math.pi*math.asin(math.sqrt(min(1., max(0., fraction))))
    return fraction


def _reversed(*curves):
    """Whether any curve is reversed: a reader-local backward view or a curve with reversal provenance (design
    section 13). Every public predicate of this module passes such a call through the decision-141 input gate."""
    return any(isinstance(curve, BackwardReading) or getattr(curve, "reversal_of", None) is not None
               for curve in curves)


def plane_roots(curve, normal, offset, *, tolerance=1e-12, cancellation_check=None):
    """Every curve/plane root; None denotes coincidence with the whole curve."""
    if type(curve) is not BackwardReading and _reversed(curve):
        # A reversed copy computes exactly as on main (option B): its inputs pass the gate (B r9, decision 141) and
        # main then runs on the caller's own values, unconverted (B r10: a converted copy changed main's rounding).
        _finite_tolerance(tolerance), _query_point(normal, "plane normal"), _real_binary64(offset, (), "plane offset")
    if type(curve) is BackwardReading:
        # Design section 13: the roots of the authored curve, read backwards; a root whose reflected parameter no
        # longer identifies the contact refuses (Codex revcurve r1 H4).
        band = _finite_tolerance(tolerance)
        tolerance = float(band)                     # contract A: main runs on the binary64 tolerance, normal, offset
        normal = _query_point(normal, "plane normal")
        offset = float(_real_binary64(offset, (), "plane offset"))
        exact_normal, exact_offset = _exact_point(normal), _exact_scalar(offset)
        roots = plane_roots(curve.source, normal, offset, tolerance=tolerance, cancellation_check=cancellation_check)
        if roots is None:
            return None
        # Exact checks (B r3, contract A): the displacement from the authored root within the scalar band's world
        # width (|d|^2 |n|^2 <= tol^2) and the returned point within the band of the plane (B r2 M1).
        def world(p, q):
            d = _exact_difference(p, q)
            return (d is not None and exact_normal is not None and band is not None
                    and sum(x*x for x in d)*sum(n*n for n in exact_normal) <= band*band)
        def on_plane(t):
            p = _exact_point(curve.evaluate(_clamped(t)))
            return (p is not None and exact_normal is not None and exact_offset is not None and band is not None
                    and abs(sum(n*x for n, x in zip(exact_normal, p))-exact_offset) <= band)
        found = []
        for t in reversed(roots):
            mapped = _reflected_root(curve, t, world)
            if not on_plane(mapped):
                raise GeometryError("reversed curve: a reflected parameter misses the authored contact")
            found.append(mapped)
        return tuple(found)
    normal = np.asarray(normal)
    if isinstance(curve, LinePath):
        start = float(normal @ curve.start-offset)
        delta = float(normal @ (np.asarray(curve.end)-curve.start))
        # A line's residual is affine; its endpoint maximum bounds the whole
        # segment. An affine chart can leave a tiny nonzero dot product on a
        # horizontal boundary, which must not lose the winding crossing.
        if max(abs(start),abs(start+delta))<=tolerance:
            return None
        if delta == 0:
            return ()
        root = -start/delta
        return (min(1., max(0., root)),) if -tolerance <= root <= 1+tolerance else ()
    if isinstance(curve, EllipticArc):
        coefficients = (float(normal @ curve.center-offset), float(normal @ curve.u_vector),
                        float(normal @ curve.v_vector), 0., 0.)
        if sum(abs(value) for value in coefficients) <= tolerance:
            return None
        angles = trigonometric_roots(coefficients, start=curve.start_angle,
                                      sweep=curve.sweep_angle, tolerance=4*np.finfo(float).eps,
                                      cancellation_check=cancellation_check)
        return tuple(_angle_parameter(curve, angle) for angle in angles)
    if isinstance(curve, RationalConicSpan):
        from .exact_predicates import exact, exact_dot, exact_vector

        coefficients = exact_vector(normal)
        c = exact_dot(coefficients, curve.center)-exact(offset)
        u = exact_dot(coefficients, curve.radial)
        v = exact_dot(coefficients, curve.tangent)
        if not (c or u or v):
            return None
        a, b = curve.domain
        scale = b-a
        polynomial = (c+u+2*v*a+(c-u)*a*a, 2*scale*(v+(c-u)*a), scale*scale*(c-u))
        return tuple(root.witness for root in isolate_real_roots(
            polynomial, interval=(0,1), tolerance=4*np.finfo(float).eps,
            cancellation_check=cancellation_check))
    if isinstance(curve, CylinderIntersectionCurve):
        from .quadric_curve_events import quadric_roots
        return quadric_roots(curve,np.zeros((3,3)),.5*normal,-offset,
                             tolerance=tolerance,cancellation_check=cancellation_check)
    if isinstance(curve, (QuadricIntersectionCurve, BezierQuadricCurve)):
        from .quadric_algebra import QuadricSupport
        normal = np.asarray(normal, dtype=float)
        origin = tuple(float(v) for v in normal*(offset/float(normal @ normal)))
        return curve.roots_on(QuadricSupport("plane", origin, tuple(float(v) for v in normal)),
                              tolerance=tolerance, cancellation_check=cancellation_check)
    if isinstance(curve, BezierPath):
        # Bernstein-to-power conversion of the scalar plane constraint.
        values = np.asarray(curve.controls) @ normal-offset
        if np.max(np.abs(values)) <= tolerance:
            return None
        degree = len(values)-1
        coefficients = [sum((-1)**(k-i)*math.comb(degree, i)*math.comb(degree-i, k-i)*float(values[i])
                            for i in range(k+1)) for k in range(degree+1)]
        return tuple(min(1., max(0., root.witness)) for root in isolate_real_roots(
            coefficients, tolerance=4*np.finfo(float).eps, cancellation_check=cancellation_check)
            if -tolerance <= root.witness <= 1+tolerance)
    raise GeometryError("arrangement plane predicate is unsupported")


def _clamped(t):
    return min(1., max(0., float(t)))


def _exact_scalar(value):
    """The exact value of the binary64 number main computes with (contract A, owner 2026-12-16: an int, Fraction or
    NumPy number is rounded once to binary64; float32 and float64 are exact), None if not finite."""
    value = float(value)
    return Fraction(value) if math.isfinite(value) else None


def _exact_point(point):
    values = [_exact_scalar(item) for item in np.asarray(point, dtype=float).reshape(-1)]
    return None if any(item is None for item in values) else values


# Decision 141: the exact types a reversed curve accepts, compared by identity (``type(x) is T``), never by
# isinstance or ``==`` (B r8: a proxy or a metaclass could otherwise claim to be one).
_ALLOWED_NUMBERS = (bool, int, float, Fraction,
                    *{np.dtype(code).type for code in '?' + np.typecodes['AllInteger'] + np.typecodes['Float']})
_ALLOWED_KINDS = 'biuf'                               # dtype kinds of a plain array: bool, integer, floating


def _allowed_number(value):
    """An exact Python bool, int, float or Fraction, or an exact NumPy bool, integer or floating scalar type
    (timedelta64 and datetime64 are not among them)."""
    kind = type(value)
    return any(kind is allowed for allowed in _ALLOWED_NUMBERS)


def _allowed_input(value, shape):
    kind = type(value)
    if kind is np.ndarray:                            # a plain array, never a subclass (masked arrays, matrices)
        return value.dtype.kind in _ALLOWED_KINDS and any(value.dtype.type is t for t in _ALLOWED_NUMBERS)
    if shape == ():
        return _allowed_number(value)
    return (kind is tuple or kind is list) and all(_allowed_number(item) for item in value)


def _real_binary64(value, shape, name):
    """The one input gate of a reversed curve (contract A, owner 2026-12-16; strict allowlist, decision 141): an
    allowed number, a plain ndarray of a real dtype, or a tuple/list of allowed numbers, rounded once to binary64 as
    main computes with, finite and of ``shape``; anything else refuses with GeometryError."""
    try:
        if not _allowed_input(value, shape):
            raise TypeError(name)
        array = np.asarray(value)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with np.errstate(all='raise'):
                array = array.astype(float)
    except (TypeError, ValueError, ArithmeticError, Warning) as error:
        raise GeometryError(f"reversed curve: the {name} is not finite real binary64 input") from error
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise GeometryError(f"reversed curve: the {name} is not finite real binary64 input")
    return array


def _finite_tolerance(tolerance):
    """A reversed curve's tolerance as an exact binary64 value (contract A); otherwise a refusal."""
    return Fraction(float(_real_binary64(tolerance, (), "tolerance")))


def _query_point(point, name="query point"):
    """A reversed curve's query point or plane normal: three finite binary64 coordinates (contract A)."""
    return _real_binary64(point, (3,), name)


def _exact_difference(first, second):
    first, second = _exact_point(first), _exact_point(second)
    return None if first is None or second is None else [a-b for a, b in zip(first, second, strict=True)]


def _within(tolerance):
    """``near(p, q)``: whether the evaluated points ``p`` and ``q`` are within ``tolerance``, decided exactly on their
    binary64 values (design section 13, B r3: no rounded difference, norm or tolerance)."""
    band = _exact_scalar(tolerance)
    def near(first, second):
        d = _exact_difference(first, second)
        return d is not None and band is not None and band >= 0 and sum(x*x for x in d) <= band*band
    return near


def _reflected_root(view, t, near):
    """The parameter of ``view`` (a BackwardReading) for its source's parameter ``t``, when ``near`` accepts the two
    evaluated points; otherwise a refusal (design section 13, Codex revcurve r1 H4, B r1 H1: the whole displacement,
    not its normal component)."""
    mapped = 1-t
    if not near(view.evaluate(_clamped(mapped)), view.source.evaluate(_clamped(t))):
        raise GeometryError("reversed curve: a reflected parameter misses the authored contact")
    return mapped


def _authored_terms(curves, own, authored, contact, holds):
    """Design section 13, F2: a predicate on reversed curves decided on their authored curves.

    ``curves`` are the curves asked about, ``own`` main's answer on them (tuples of their parameters), ``authored``
    the answer on their authored curves (tuples of authored parameters). Every returned contact identifies an
    authored contact: each curve's point within ``contact`` of the authored curve's point (B r2 H2), and the predicate
    holds on the returned parameters (``holds``, B r1 H2, B r2 H1); otherwise the predicate refuses. Main's answer is
    returned when it is such an answer for the authored contacts in order (the same number), otherwise the authored
    contacts reflected onto the asked curves where they read backwards."""
    readings = [authored_reading(curve) for curve in curves]
    def point(curve, t):
        return curve.evaluate(_clamped(t))
    def identifies(values, item):
        return holds(values) and all(contact(point(curve, a), point(source, b))
                                     for curve, (source, _reverse), a, b in zip(curves, readings, values, item))
    order = lambda item: tuple(1-t if reverse else t for t, (_s, reverse) in zip(item, readings))
    authored = sorted(authored, key=order)
    if len(own) == len(authored) and all(identifies(mine, theirs) for mine, theirs in zip(sorted(own), authored)):
        return tuple(own)
    result = []
    for item in authored:
        mapped = order(item)
        if not identifies(mapped, item):
            raise GeometryError("reversed curve: a reflected parameter misses the authored contact")
        result.append(mapped)
    return tuple(result)


def point_parameters(curve, point, *, tolerance=1e-10):
    """``_point_parameters_main``; a reversed curve (design section 13) is decided on its authored curve."""
    on = lambda t: _within(tolerance)(curve.evaluate(_clamped(t)), point)
    if type(curve) is BackwardReading:
        tolerance = float(_finite_tolerance(tolerance))     # contract A
        point = _query_point(point)
        found = []
        for t in point_parameters(curve.source, point, tolerance=tolerance):
            mapped = _reflected_root(curve, t, _within(tolerance))
            if not on(mapped):
                raise GeometryError("reversed curve: a reflected parameter misses the authored contact")
            found.append(mapped)
        return tuple(found)
    source, _reverse = authored_reading(curve)
    if source is curve:
        return _point_parameters_main(curve, point, tolerance=tolerance)
    tolerance = float(_finite_tolerance(tolerance))         # contract A
    point = _query_point(point)
    own = _point_parameters_main(curve, point, tolerance=tolerance)
    authored = _point_parameters_main(source, point, tolerance=tolerance)
    return tuple(t for (t,) in _authored_terms((curve,), [(t,) for t in own], [(t,) for t in authored],
                                              _within(tolerance), lambda values: on(values[0])))


def _point_parameters_main(curve, point, *, tolerance=1e-10):
    """All analytic parameters, retaining exact chart endpoint identities.

    Inverting a regularized branch at its transition can amplify an angular
    rounding error. The immutable endpoint definition is an independent exact
    candidate and must not be lost (or misclassified as an interior station).
    A root is that endpoint when the whole piece of the curve between them fits
    in the tolerance, as in planar_stations and in the merge of split parameters:
    the parameter error of a root grows as 1/length on a short curve.
    """
    point=np.asarray(point,dtype=float)
    values=[t for t in (0.,1.) if np.linalg.norm(curve.evaluate(t)-point)<=tolerance]
    endpoints=tuple(values)
    def reaches(t,parameter):
        low,high=curve.bounds(min(t,parameter),max(t,parameter))
        return np.linalg.norm(high-low)<=tolerance
    for parameter in _point_parameters(curve,point,tolerance=tolerance):
        snapped=next((t for t in endpoints if abs(parameter-t)<=128*np.finfo(float).eps),None)
        if snapped is None:
            snapped=next((t for t in endpoints if reaches(t,parameter)),parameter)
        if snapped not in values:
            values.append(snapped)
    return tuple(values)


def _point_parameters(curve, point, *, tolerance=1e-10):
    """All parameters for an exact point on a line or ellipse."""
    point = np.asarray(point)
    if isinstance(curve, LinePath):
        direction = np.asarray(curve.end)-curve.start
        length2 = float(direction @ direction)
        if length2 == 0:
            raise GeometryError("degenerate arrangement line")
        parameter = float((point-curve.start) @ direction)/length2
        if -tolerance <= parameter <= 1+tolerance and np.linalg.norm(curve.evaluate(parameter)-point) <= tolerance:
            return (min(1., max(0., parameter)),)
        return ()
    if isinstance(curve, EllipticArc):
        matrix = np.column_stack((curve.u_vector, curve.v_vector))
        coefficients = np.linalg.lstsq(matrix, point-curve.center, rcond=None)[0]
        if abs(float(coefficients @ coefficients)-1) > tolerance/max(np.linalg.norm(matrix), tolerance):
            return ()
        if np.linalg.norm(matrix @ coefficients+curve.center-point) > tolerance:
            return ()
        angle = math.atan2(coefficients[1], coefficients[0])
        lower, upper = sorted((curve.start_angle, curve.start_angle+curve.sweep_angle))
        roots = []
        for turn in range(math.ceil((lower-angle-tolerance)/math.tau), math.floor((upper-angle+tolerance)/math.tau)+1):
            parameter = (angle+turn*math.tau-curve.start_angle)/curve.sweep_angle
            roots.append(min(1., max(0., parameter)))
        return tuple(roots)
    if isinstance(curve, CylinderIntersectionCurve):
        matrix = np.asarray(curve.transform)
        original = np.linalg.solve(matrix[:3, :3], point-matrix[:3, 3])
        offset = original-curve.first.origin
        e1 = np.asarray(curve.first.radial_direction)
        e2 = _cross3(curve.first.axis, e1)
        angle = math.atan2(float(offset @ e2), float(offset @ e1))
        lower, upper = sorted((curve.start_angle, curve.start_angle+curve.sweep_angle))
        roots = []
        for turn in range(math.ceil((lower-angle-tolerance)/math.tau), math.floor((upper-angle+tolerance)/math.tau)+1):
            parameter = min(1., max(0., _angle_parameter(curve, angle+turn*math.tau)))
            if np.linalg.norm(curve.evaluate(parameter)-point) <= tolerance:
                roots.append(parameter)
        return tuple(roots)
    if isinstance(curve, (QuadricIntersectionCurve, BezierQuadricCurve, RationalConicSpan, AlgebraicTrimSpan)):
        return curve.parameters_of(point, tolerance=tolerance)
    if isinstance(curve, BezierPath):
        controls = np.asarray(curve.controls)
        coordinate = int(np.argmax(np.ptp(controls, axis=0)))
        normal = np.eye(3)[coordinate]
        roots = plane_roots(curve, normal, float(point[coordinate]), tolerance=tolerance)
        return tuple(t for t in (() if roots is None else roots)
                     if np.linalg.norm(curve.evaluate(t)-point) <= tolerance)
    raise GeometryError("arrangement point predicate is unsupported")


def line_curve_junctions(line, curve, *, tolerance=1e-10,cancellation_check=None):
    """All isolated crossings and overlap endpoints of a line and a curve."""
    if _reversed(line, curve):
        _finite_tolerance(tolerance)     # decision 141 input gate (B r9); main runs on the caller's value (B r10)
    direction = np.asarray(line.end)-line.start
    if np.linalg.norm(direction) <= tolerance:
        raise GeometryError("degenerate arrangement line")
    # Two independent planes contain the infinite line. Any isolated common
    # point must be a root of at least one non-coincident plane constraint.
    coordinate = np.eye(3)[int(np.argmin(np.abs(direction)))]
    normal = _cross3(direction, coordinate)
    normal /= np.linalg.norm(normal)
    first_roots = plane_roots(curve, normal, float(normal @ line.start), tolerance=tolerance,
                              cancellation_check=cancellation_check)
    other_normal = _cross3(direction, normal)
    other_normal /= np.linalg.norm(other_normal)
    second_roots = plane_roots(curve, other_normal, float(other_normal @ line.start), tolerance=tolerance,
                               cancellation_check=cancellation_check)
    if first_roots is None and second_roots is None:
        roots = (0., 1., *_point_parameters_main(curve, line.start, tolerance=tolerance),
                 *_point_parameters_main(curve, line.end, tolerance=tolerance))
    else:
        # Either plane can be tangent to a curved path. Enumerate both root
        # sets, then qualify the full line residual; a tangent scalar root's
        # roundoff must not hide a transverse root of the other constraint.
        roots = (*(first_roots or ()), *(second_roots or ()))
    result = []
    for parameter in roots:
        point = curve.evaluate(parameter)
        for line_parameter in _point_parameters_main(line, point, tolerance=tolerance):
            result.append((line_parameter, parameter))
    return tuple(result)


def ellipse_curve_junctions(ellipse, curve, *, tolerance=1e-10,cancellation_check=None):
    """Analytic ellipse intersections with coplanar lines and ellipses."""
    if _reversed(ellipse, curve):
        _finite_tolerance(tolerance)     # decision 141 input gate (B r9); main runs on the caller's value (B r10)
    if isinstance(curve, LinePath):
        return tuple((second, first) for first, second in line_curve_junctions(curve, ellipse, tolerance=tolerance,
                                                                           cancellation_check=cancellation_check))
    normal = _cross3(ellipse.u_vector, ellipse.v_vector)
    normal /= np.linalg.norm(normal)
    roots = plane_roots(curve, normal, float(normal @ ellipse.center), tolerance=tolerance,
                        cancellation_check=cancellation_check)
    if roots is None:
        if isinstance(curve,CylinderIntersectionCurve):
            from .quadric_curve_events import quadric_roots
            if ellipse_on_branch_supports(ellipse,curve,tolerance):
                roots=None
            else:
                inverse=np.linalg.pinv(np.column_stack((ellipse.u_vector,ellipse.v_vector)))
                matrix=inverse.T @ inverse
                center=np.asarray(ellipse.center)
                roots=quadric_roots(curve,matrix,-matrix @ center,float(center @ matrix @ center-1),
                                    tolerance=tolerance/max(np.linalg.norm(inverse),tolerance),
                                    cancellation_check=cancellation_check)
            if roots is None:
                roots=(0.,1.,*_point_parameters_main(curve,ellipse.evaluate(0.),tolerance=tolerance),
                       *_point_parameters_main(curve,ellipse.evaluate(1.),tolerance=tolerance))
        elif isinstance(curve, BezierPath):
            inverse = np.linalg.pinv(np.column_stack((ellipse.u_vector, ellipse.v_vector)))
            controls = (np.asarray(curve.controls)-ellipse.center) @ inverse.T
            degree = len(controls)-1
            power = [[sum(Fraction(float(controls[i, coordinate]))*((-1)**(k-i)
                      * math.comb(degree, i)*math.comb(degree-i, k-i)) for i in range(k+1))
                      for k in range(degree+1)] for coordinate in range(2)]
            polynomial = [Fraction(0)]*(2*degree+1)
            polynomial[0] = Fraction(-1)
            for values in power:
                for i, first in enumerate(values):
                    for j, second in enumerate(values):
                        polynomial[i+j] += first*second
            roots = tuple(root.witness for root in isolate_real_roots(polynomial,
                          tolerance=4*np.finfo(float).eps,cancellation_check=cancellation_check) if 0 <= root.witness <= 1)
        elif not isinstance(curve, EllipticArc):
            raise GeometryError("coincident-plane curve/ellipse predicate is not implemented")
        else:
            inverse = np.linalg.pinv(np.column_stack((ellipse.u_vector, ellipse.v_vector)))
            q0 = inverse @ (np.asarray(curve.center)-ellipse.center)
            qc, qs = inverse @ curve.u_vector, inverse @ curve.v_vector
            coefficients = (float(q0 @ q0+.5*(qc @ qc+qs @ qs)-1),
                            float(2*q0 @ qc), float(2*q0 @ qs),
                            float(.5*(qc @ qc-qs @ qs)), float(qc @ qs))
            if sum(abs(value) for value in coefficients) <= tolerance:
                roots = (0., 1., *_point_parameters_main(curve, ellipse.evaluate(0.), tolerance=tolerance),
                         *_point_parameters_main(curve, ellipse.evaluate(1.), tolerance=tolerance))
            else:
                angles = trigonometric_roots(coefficients, start=curve.start_angle,
                                              sweep=curve.sweep_angle, tolerance=4*np.finfo(float).eps,
                                              cancellation_check=cancellation_check)
                roots = tuple(_angle_parameter(curve, angle) for angle in angles)
    result = []
    for parameter in roots:
        point = curve.evaluate(parameter)
        for ellipse_parameter in _point_parameters_main(ellipse, point, tolerance=tolerance):
            result.append((ellipse_parameter, parameter))
    return tuple(result)


def ellipse_on_branch_supports(ellipse,curve,tolerance):
    """Whole-curve implicit coefficient certificates on both supports.

    This avoids losing an exact common ellipse through floating pseudoinverse
    cancellation. Branch selection remains a separate chart-point inversion.
    """
    if _reversed(ellipse, curve):
        _finite_tolerance(tolerance)     # decision 141 input gate (B r9); main runs on the caller's value (B r10)
    from .member_arrangements import _support_roots
    original=ellipse.transformed(np.linalg.inv(np.asarray(curve.transform)))
    return all(_support_roots(original,parent.surface(),tolerance,lambda:None,certify_roots=False) is None
               for parent in (curve.first,curve.second))


def curve_junctions(first, second, *, tolerance=1e-10,cancellation_check=None):
    """``_curve_junctions_main``; reversed curves (design section 13, F2) are decided on their authored curves."""
    sources = (authored_reading(first)[0], authored_reading(second)[0])
    if isinstance(first, BackwardReading) or isinstance(second, BackwardReading):
        tolerance = float(_finite_tolerance(tolerance))     # a reader-local view: the same input gate (B r8)
    if sources[0] is first and sources[1] is second:
        return _curve_junctions_main(first, second, tolerance=tolerance, cancellation_check=cancellation_check)
    tolerance = float(_finite_tolerance(tolerance))         # contract A
    own = _curve_junctions_main(first, second, tolerance=tolerance, cancellation_check=cancellation_check)
    authored = _curve_junctions_main(*sources, tolerance=tolerance, cancellation_check=cancellation_check)
    meets = lambda values: _within(tolerance)(first.evaluate(_clamped(values[0])), second.evaluate(_clamped(values[1])))
    return _authored_terms((first, second), own, authored, _within(tolerance), meets)


def _curve_junctions_main(first, second, *, tolerance=1e-10,cancellation_check=None):
    if cancellation_check is not None and cancellation_check():
        raise GeometryError('curve intersection predicate cancelled')
    if _separated_line_pair(first, second, tolerance):
        from .runtime_diagnostics import _increment
        _increment('junction_line_bounds_pruned')
        return ()
    if _line_clear_of_branch(first, second, tolerance) or _curve_pair_clear(first, second, tolerance):
        _poll_like_original(cancellation_check)
        return ()
    # Named interval endpoints are independent qualified candidates. A root
    # of a clipped conic can round just beyond its new angular chart; retaining
    # its full world-space endpoint avoids an artificial detached port.
    candidates=[]
    for t in (0.,1.):
        if t != 0. and cancellation_check is not None and cancellation_check():
            raise GeometryError('curve intersection predicate cancelled')
        candidates.extend((t,s) for s in _point_parameters_main(second,first.evaluate(t),tolerance=tolerance))
        candidates.extend((s,t) for s in _point_parameters_main(first,second.evaluate(t),tolerance=tolerance))
    candidates.extend(_curve_junctions(first,second,tolerance=tolerance,
                                      cancellation_check=cancellation_check))
    result = tuple(sorted(dict.fromkeys(candidates)))
    if isinstance(first, _BRANCHES) or isinstance(second, _BRANCHES):
        result = _merge_touching(first, second, result, tolerance)
    return result


_TOUCH = 1e-6
_BRANCHES = (QuadricIntersectionCurve, BezierQuadricCurve)


def _merge_touching(first, second, junctions, tolerance):
    """One junction for a tangential contact.

    Where two curves touch, their exact crossings split into a pair as far apart as
    the square root of the data's rounding, many times the tolerance. Junctions that are
    close along both curves while the curves coincide between them (within tolerance)
    are the same contact: keep the one at a curve end, else their mean.
    """
    if len(junctions) < 2:
        return junctions
    clusters = [[junctions[0]]]
    for item in junctions[1:]:
        t, s = item
        t0, s0 = clusters[-1][-1]
        if (np.linalg.norm(first.evaluate(t)-first.evaluate(t0)) <= _TOUCH
                and np.linalg.norm(second.evaluate(s)-second.evaluate(s0)) <= _TOUCH
                and np.linalg.norm(first.evaluate(.5*(t+t0))-second.evaluate(.5*(s+s0))) <= tolerance):
            clusters[-1].append(item)
        else:
            clusters.append([item])
    result = []
    for cluster in clusters:
        if len(cluster) == 1:
            result.append(cluster[0])
            continue
        ends = [item for item in cluster if item[0] in (0., 1.) or item[1] in (0., 1.)]
        result.append(ends[0] if ends else (sum(item[0] for item in cluster)/len(cluster),
                                            sum(item[1] for item in cluster)/len(cluster)))
    return tuple(result)


def _curve_junctions(first, second, *, tolerance=1e-10,cancellation_check=None):
    if cancellation_check is not None and cancellation_check():
        raise GeometryError('curve intersection predicate cancelled')
    if isinstance(first, QuadricIntersectionCurve) or isinstance(second, QuadricIntersectionCurve):
        from .quadric_events import quadric_pair_junctions
        return quadric_pair_junctions(first, second, tolerance=tolerance, cancellation_check=cancellation_check)
    if isinstance(first, LinePath):
        return line_curve_junctions(first, second, tolerance=tolerance,cancellation_check=cancellation_check)
    if isinstance(second, LinePath):
        return tuple((b, a) for a, b in line_curve_junctions(second, first, tolerance=tolerance,
                                                         cancellation_check=cancellation_check))
    if isinstance(first, EllipticArc):
        return ellipse_curve_junctions(first, second, tolerance=tolerance,cancellation_check=cancellation_check)
    if isinstance(second, EllipticArc):
        return tuple((b, a) for a, b in ellipse_curve_junctions(second, first, tolerance=tolerance,
                                                            cancellation_check=cancellation_check))
    if isinstance(first, CylinderIntersectionCurve) and isinstance(second, CylinderIntersectionCurve):
        from .cylinder_curve_events import branch_junctions
        return branch_junctions(first, second, tolerance=tolerance,cancellation_check=cancellation_check)
    if isinstance(first,BezierPath) and isinstance(second,BezierPath):
        from .bezier_intersections import bezier_junctions
        return bezier_junctions(first,second,tolerance=tolerance,cancellation_check=cancellation_check)
    if isinstance(first,BezierPath) and isinstance(second,CylinderIntersectionCurve):
        from .bezier_intersections import bezier_branch_junctions
        return bezier_branch_junctions(first,second,tolerance=tolerance,cancellation_check=cancellation_check)
    if isinstance(second,BezierPath) and isinstance(first,CylinderIntersectionCurve):
        from .bezier_intersections import bezier_branch_junctions
        return tuple((b,a) for a,b in bezier_branch_junctions(second,first,tolerance=tolerance,
                                                           cancellation_check=cancellation_check))
    if isinstance(first, BezierQuadricCurve) or isinstance(second, BezierQuadricCurve):
        from .branch_events import bezier_quadric_junctions
        return bezier_quadric_junctions(first, second, tolerance=tolerance, cancellation_check=cancellation_check)
    raise GeometryError("general analytic curve-pair arrangement predicate is not implemented")
