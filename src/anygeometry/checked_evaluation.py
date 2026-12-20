"""Checked evaluation of intersection curves (contract C, owner decisions 184 and 185).

What is promised
----------------
``curve.evaluate_checked(t, tolerance)`` returns exactly the array ``curve.evaluate(t)``
returns (bit for bit, same shape), but only after every returned point ``p`` has been
checked directly, after evaluation, against the curve's stored data:

1. ``p`` lies within ``tolerance`` of the first support and within ``tolerance`` of the
   second support (Euclidean distance to the support surface, read from the stored
   binary64 support data as exact rationals), and
2. ``p`` lies on this curve's branch piece in the sense of decision 185: within
   ``reach`` of some point of the exact branch over the curve's chart, where ``reach`` is
   ``4*sqrt(r_small*tolerance)`` on a fold chart (parameterization other than
   ``'linear'``: the chart ends at a fold of the intersection curve) and ``tolerance``
   on a linear chart.  ``r_small`` is the smallest radius among the two supports (a
   curve with no support radius gets ``reach = tolerance``).  A point of the other
   branch is refused.

If any point fails, or cannot be decided, the call raises :class:`CheckedEvaluationRefusal`
(a :class:`GeometryError`) naming the parameter, the reason and the measured values. Nothing
is returned for the other parameters of that call.

What is not promised
--------------------
* Nothing about curve points between checked parameters: the promise is only for the points
  actually handed out.  A chord or mesh edge between two checked points is not covered.
* Nothing about ``evaluate()`` itself, which is unchanged and may return points far off the
  supports on some fold charts; ``evaluate_checked`` refuses those, it does not repair them.
* "On the branch piece" is the reach above, not ``tolerance``: past a fold a returned point may
  be up to ``4*sqrt(r_small*tolerance)`` from the piece while within ``tolerance`` of both
  supports.

The existing certificates (``roots_on`` stations, ``r4_legacy_member_support``) are statements
about the exact curve (the exact branch over the stored chart), not about the float values of
``evaluate()``.  Contract C adds this separate, per-point statement about values handed out.

How it is decided
-----------------
* Support tests.  For a quadric support ``Q(y) = y'My + 2l'y + c`` (cylinder, cone, plane,
  extruded ellipse): pass when ``|Q(p)| + |M| tol^2 <= tol |grad Q(p)|`` (``|M|`` the row-sum
  norm): Q then changes sign within ``tol`` along the gradient, so the support is within
  ``tol``.  Fail when ``|Q(p)| - |M| tol^2 > tol |grad Q(p)|``: proved more than ``tol``
  away.  A float filter with a forward-error allowance decides first; undecided points are
  tested in exact rational arithmetic, and a point still in the band between the two is
  refused as undecided.  A Bezier extrusion support is passed by a float witness
  ``(t*, s*)`` checked exactly: ``|p - P(t*) - s* D| <= tol``; no witness found is a refusal.
* Branch piece.  An upper bound of the distance from ``p`` to the exact branch, from interval
  enclosures of branch points at parameters inside the chart (``p``'s own ruling parameter,
  Newton corrections of it, the chart ends).  A cheap float bound (linearised root along the
  ruling through ``p``'s nearest ruling point, with a forward-error allowance) decides first
  on identity-transform, nonlinear-second-support charts; undecided points use the interval
  bound.  A bound above ``reach`` is a refusal, not a proof that ``p`` is off the piece.
* Affine images (``transform``): ``p`` is pulled back exactly through the inverse transform and
  ``tol`` and ``reach`` are divided by an upper bound of the largest singular value of the
  linear part.

Limits
------
Cost: the exact data is built in every call (no cache, owner decision 188), about 0.45 ms per
point for a scalar call on ordinary joints; pass all parameters of an edge in one array call.
The float filters' error allowances are running error bounds (``64 eps`` times the same
expression in absolute values) argued in the code, not machine-checked; the branch-piece filter
assumes ``math.cos``/``math.sin`` are within one ulp.  An accepted point is subject to them.  Known refusals of
points that are in fact fine: tall or wide Bezier walls against a pipe at ``tolerance=1e-12``
(32 points on 16 curves of the contract-C wall sample, ``reach`` too small there).
"""

from __future__ import annotations

import math
from fractions import Fraction as F

import numpy as np

from .errors import GeometryError
from .exact_predicates import Canonical, _BudgetExhausted, exact_vector

__all__ = ["CheckedEvaluationRefusal", "evaluate_checked", "checked_reach"]

_IDENTITY = ((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
_EPS = 2.0 ** -53
_REACH_FACTOR = 4


class CheckedEvaluationRefusal(GeometryError):
    """A point returned by ``evaluate()`` could not be shown to satisfy contract C.

    ``reason`` is one of ``'first_support'`` / ``'second_support'`` (proved more than
    ``tolerance`` from that support; only on curves without a transform),
    ``'undecided_first_support'`` / ``'undecided_second_support'`` (not shown within
    ``tolerance``, not proved beyond), ``'branch_piece'`` (no point of this branch piece found
    within ``reach``; not a proof that the point is off), ``'undecidable'`` (an exact step
    overflowed or ran out of budget), ``'nonsymmetric_support'`` (a support stored with a
    nonsymmetric matrix: the stored curve is not the supports' intersection, nothing is
    certified) or ``'nonfinite'``.  ``parameter`` is the curve parameter, ``point`` the refused float point,
    ``measured`` an estimate of the distance concerned (float, informative only).
    """

    def __init__(self, reason, parameter, point, tolerance, reach, measured=None):
        self.reason = reason
        self.parameter = float(parameter)
        self.point = tuple(float(v) for v in point)
        self.tolerance = float(tolerance)
        self.reach = float(reach)
        self.measured = None if measured is None else float(measured)
        detail = "" if measured is None else ", measured %.3g" % self.measured
        super().__init__("checked evaluation refused at t=%r: %s (tolerance %.3g, reach %.3g%s)"
                         % (self.parameter, reason, self.tolerance, self.reach, detail))


_SMALL, _LARGE = 2.0 ** -200, 2.0 ** 200


def _in_range(values, small=_SMALL, large=_LARGE):
    """True when each value is zero or of magnitude in [small, large] (float filters' domain)."""
    for value in values:
        size = abs(value)
        if size and not small <= size <= large:
            return False
    return True


def _dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _mat(m, v):
    return [_dot(m[i], v) for i in range(3)]


def _support_form(support, origin):
    from .r4_legacy_member_support import _support_form as form
    return form(support, origin)


def _small_radius(curve):
    """Smallest positive finite support radius, or None."""
    radii = []
    for support in (curve.first, curve.second):
        value = getattr(support, "radius", None)
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            radii.append(value)
    return min(radii) if radii else None


def _curve_kind(curve):
    """'cylinder_pair' / 'bezier' / 'quadric' for the three library classes exactly, else a GeometryError.

    Subclasses are refused (a typed error): an override of ``evaluate`` or of anything the check
    reads could make the values handed out differ from the values checked.  The library defines
    no subclass of these classes."""
    from .branch_curves import BezierQuadricCurve
    from .exact_curves import CylinderIntersectionCurve
    from .quadric_curves import QuadricIntersectionCurve
    cls = type(curve)          # identity comparisons only: no hashing or __eq__ of the class
    if cls is CylinderIntersectionCurve:
        kind = "cylinder_pair"
    elif cls is BezierQuadricCurve:
        kind = "bezier"
    elif cls is QuadricIntersectionCurve:
        kind = "quadric"
    else:
        raise GeometryError("checked evaluation is defined for the cylinder, quadric and Bezier intersection "
                            "curve classes (not subclasses)")
    return kind


def checked_reach(curve, tolerance):
    """The world-space reach of decision 185 for ``curve`` at ``tolerance``."""
    tolerance = float(tolerance)
    if curve.parameterization == "linear":
        return tolerance
    radius = _small_radius(curve)
    if radius is None:
        return tolerance
    # Decision 185 literally: 4*sqrt(r_small*tol) past a fold, even where that is below tol
    # (tol > 16 r_small).  Two correctly rounded square roots and two products err by at most
    # 4 ulp; the factor (1 - 8 eps) rounds the reach down, never widening the promise.
    reach = _REACH_FACTOR * math.sqrt(radius) * math.sqrt(tolerance) * (1 - 8 * _EPS)
    if not math.isfinite(reach) or reach <= 0:
        raise GeometryError("checked evaluation: the fold reach is not a finite positive number")
    # Proved not above the exact value (also for subnormal inputs, where the factor above is no
    # bound): reach^2 <= 16 r_small tol, checked in rationals and stepped down if needed.
    limit = _REACH_FACTOR ** 2 * F(radius) * F(tolerance)
    while reach > 0 and F(reach) ** 2 > limit:
        reach = math.nextafter(reach, 0.)
    if reach <= 0:
        raise GeometryError("checked evaluation: the fold reach is not a finite positive number")
    return reach


class _CurveData:
    """Exact data of one intersection curve, built once per curve object."""

    def __init__(self, curve):
        from .quadric_algebra import QuadricSupport
        self.curve = curve
        kind = _curve_kind(curve)
        self.bezier = kind == "bezier"
        self.cylinder_pair = kind == "cylinder_pair"
        self.branch = curve.branch
        first, second = curve.first, curve.second
        self.origin = exact_vector(first.origin)
        o = self.origin
        if self.cylinder_pair:
            self.start, self.sweep = F(float(curve.start_angle)), F(float(curve.sweep_angle))
            e1 = [float(v) for v in first.radial_direction]
            e2 = [float(v) for v in np.cross(first.axis, first.radial_direction)]
            r = F(float(first.radius))
            self.p_rows = ((F(0),) * 3, tuple(r * F(v) for v in e1), tuple(r * F(v) for v in e2))
            self.d_rows = (exact_vector(first.axis), (F(0),) * 3, (F(0),) * 3)
            self.e1, self.e2 = e1, e2
            quad = lambda s: QuadricSupport("cylinder", tuple(s.origin), tuple(s.axis), float(s.radius))
            self.first_form = _support_form(quad(first), o)
            self.second_form = _support_form(quad(second), o)
            self.second_linear = False
            self.nonsymmetric = False
        else:
            plan = curve.plan()
            from .r4_legacy_member_support import _nonsymmetric
            parents = [plan.second] + ([] if self.bezier else [QuadricSupport.from_surface(first.quadric())])
            # The stored plan expands a nonsymmetric matrix as if symmetric: the stored curve is then
            # not the intersection the symmetric forms below describe (as in the member-support
            # certificate, nothing about such a curve is certified).
            self.nonsymmetric = any(_nonsymmetric(support) for support in parents)
            self.second_form = _support_form(plan.second, o)
            self.second_linear = bool(plan.linear)
            if self.bezier:
                self.start, self.sweep = F(float(curve.start)), F(float(curve.sweep))
                self.power = [[F(v) for v in row] for row in first.exact_power()]
                self.direction = exact_vector(first.direction)
                self.fpower = [np.array([float(v) for v in row]) for row in self.power]
                self.fdir = np.array([float(v) for v in self.direction])
                self.first_form = None
            else:
                self.start, self.sweep = F(float(curve.start_angle)), F(float(curve.sweep_angle))
                self.p_rows, self.d_rows, _ = first.exact_rows()
                self.first_form = _support_form(first.quadric(), o)
        # The piece's parameter interval: the stored chart [start, start + sweep] in exact
        # arithmetic, and for a Bezier wall also inside its directrix domain [0, 1] (the float
        # chart end may round onto 1 while the exact sum lies beyond it).
        self.lo, self.hi = sorted((self.start, self.start + self.sweep))
        if self.bezier:
            self.lo, self.hi = max(self.lo, F(0)), min(self.hi, F(1))
        self.fo = [float(v) for v in o]
        self.forms = [None if f is None else
                      ([[float(v) for v in row] for row in f[0]], [float(v) for v in f[1]], float(f[2]))
                      for f in (self.first_form, self.second_form)]
        self.form_in_range = [f is not None and _in_range([v for row in f[0] for v in row] + f[1] + [f[2]] + self.fo)
                              for f in self.forms]
        t = curve.transform
        self.identity = tuple(tuple(float(v) for v in row) for row in t) == _IDENTITY
        if self.identity:
            self.sigma = F(1)
        else:
            a = [[F(float(t[i][j])) for j in range(3)] for i in range(3)]
            (a0, b0, c0), (d, e, f), (g, h, i) = a
            det = a0 * (e * i - f * h) - b0 * (d * i - f * g) + c0 * (d * h - e * g)
            if det == 0:
                raise GeometryError("checked evaluation needs an invertible curve transform")
            self.inv = [[(e * i - f * h) / det, (c0 * h - b0 * i) / det, (b0 * f - c0 * e) / det],
                        [(f * g - d * i) / det, (a0 * i - c0 * g) / det, (c0 * d - a0 * f) / det],
                        [(d * h - e * g) / det, (b0 * g - a0 * h) / det, (a0 * e - b0 * d) / det]]
            self.shift = [F(float(t[i][3])) for i in range(3)]
            ata = [[sum(a[k][i] * a[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
            bound = max(sum(abs(v) for v in row) for row in ata)      # >= largest eigenvalue of A'A
            # sigma >= sqrt(bound) in integer arithmetic (no float range limit):
            # sqrt(bound) = sqrt(bound * 4^k) / 2^k <= (isqrt(ceil(bound * 4^k)) + 1) / 2^k.
            k = 64
            scaled = bound * 4 ** k
            ceiling = -(-scaled.numerator // scaled.denominator)
            self.sigma = F(math.isqrt(ceiling) + 1, 2 ** k)
        self.fast = None if (self.bezier or not self.identity or self.second_linear) else self._fast_constants()
        self.fast_in_range = self.fast is not None and _in_range(
            [v for group in self.fast[:2] for row in group for v in row] + [v for row in self.fast[2] for v in row]
            + list(self.fast[3]) + [self.fast[4]] + self.fo, 2.0 ** -300, 2.0 ** 300)

    # ------------------------------------------------------------------ reference frame

    def pull(self, point):
        p = [F(float(v)) for v in point]
        if not self.identity:
            d = [p[i] - self.shift[i] for i in range(3)]
            p = _mat(self.inv, d)
        return [p[i] - self.origin[i] for i in range(3)]

    # ------------------------------------------------------------------ support tests

    @staticmethod
    def quadric_test(form, y, tol):
        """'pass' / 'fail' / 'band' (exact), and a float distance estimate."""
        m, l, c = form
        my = _mat(m, y)
        q = _dot(y, my) + 2 * _dot(l, y) + c
        g = [2 * (my[i] + l[i]) for i in range(3)]
        g2 = _dot(g, g)
        norm = max(sum(abs(v) for v in row) for row in m)
        slack = norm * tol * tol
        dist = abs(float(q)) / math.sqrt(float(g2)) if g2 else math.inf
        lhs = abs(q) + slack
        if lhs * lhs <= tol * tol * g2:
            return "pass", dist
        excess = abs(q) - slack
        if excess > 0 and excess * excess > tol * tol * g2:
            return "fail", dist
        return "band", dist

    def float_test(self, index, point, tol):
        """Float filter of :meth:`quadric_test`: 'pass' / 'fail' / None (undecided)."""
        if self.forms[index] is None or not self.identity or not self.form_in_range[index]:
            return None
        m, l, c = self.forms[index]
        o = self.fo
        y0, y1, y2 = float(point[0]) - o[0], float(point[1]) - o[1], float(point[2]) - o[2]
        # Every input (form entries, y, tol) is zero or in [2^-200, 2^200], so every product
        # below (at most four factors) is a normal number or zero and the relative error model
        # holds; otherwise the exact test decides.
        if not _in_range((y0, y1, y2, tol)):
            return None
        # The subtraction p - o is not exact in floats: its rounding (<= eps |p_i - o_i|) is
        # charged through |y| below as an extra relative error of each y_i.
        q, size, gerr, norm = c, abs(c), 0.0, 0.0
        grad = []
        for i, yi in enumerate((y0, y1, y2)):
            a, b, d = m[i][0] * y0, m[i][1] * y1, m[i][2] * y2
            my = a + b + d
            q += yi * (my + 2 * l[i])
            size += abs(yi) * (abs(a) + abs(b) + abs(d) + 2 * abs(l[i]))
            grad.append(2 * (my + l[i]))
            gerr += 2 * (abs(a) + abs(b) + abs(d) + abs(l[i]))
            norm = max(norm, abs(m[i][0]) + abs(m[i][1]) + abs(m[i][2]))
        root = math.hypot(*grad)            # no squaring: no underflow of |grad|^2
        if not (math.isfinite(q) and math.isfinite(root) and math.isfinite(size)):
            return None
        err = 64 * _EPS * size
        low = root * (1 - 8 * _EPS) - 64 * _EPS * gerr
        high = root * (1 + 8 * _EPS) + 64 * _EPS * gerr
        slack = norm * tol * tol * (1 + 8 * _EPS)
        if low > 0 and abs(q) + err + slack <= tol * low * (1 - 8 * _EPS):
            return "pass"
        if abs(q) - err - slack > tol * high * (1 + 8 * _EPS):
            return "fail"
        return None

    def bezier_witness(self, y, tau, tol):
        """Exact test of a float Newton witness on the Bezier extrusion: ('pass'|'fail', distance)."""
        p = np.array([float(v) for v in y])
        d = self.fdir
        dd = float(d @ d)
        t = float(self.curve._chart(np.atleast_1d(float(tau)))[0][0])
        n = len(self.fpower)
        for _ in range(30):
            value = sum(self.fpower[k] * t ** k for k in range(n))
            d1 = sum(k * self.fpower[k] * t ** (k - 1) for k in range(1, n))
            d2 = sum(k * (k - 1) * self.fpower[k] * t ** (k - 2) for k in range(2, n)) if n > 2 else 0 * p
            r = value - p
            r = r - d * float(r @ d) / dd
            j = d1 - d * float(d1 @ d) / dd
            h = float(j @ j) + float(r @ d2)
            if not h or not math.isfinite(h):
                break
            step = float(r @ j) / h
            t -= step
            if not math.isfinite(t) or abs(step) < 1e-17:
                break
        if not math.isfinite(t):
            return "fail", math.inf
        t = min(max(t, 0.0), 1.0)          # a witness on the wall itself (directrix domain [0, 1])
        value = sum(self.fpower[k] * t ** k for k in range(n))
        s = float((p - value) @ d) / dd
        if not math.isfinite(s):
            return "fail", math.inf
        T, S = F(t), F(s)
        diff = [y[i] - sum(self.power[k][i] * T ** k for k in range(len(self.power))) - S * self.direction[i]
                for i in range(3)]
        d2 = _dot(diff, diff)
        return ("pass" if d2 <= tol * tol else "fail"), math.sqrt(float(d2))

    # ------------------------------------------------------------------ branch piece: exact bound

    def ruling(self, engine, u):
        """Ruling point and direction boxes at the rational parameter ``u`` (angle or Bezier t)."""
        from .r4_legacy_member_support import _sincos_box
        box = engine.box(u)
        if self.bezier:
            p = []
            for i in range(3):
                total = engine.box(F(0))
                for vector in reversed(self.power):
                    total = engine.add(engine.mul(total, box), vector[i])
                p.append(total)
            return p, [engine.box(v) for v in self.direction]
        sine, cosine = _sincos_box(engine, box)
        row = lambda rows: [engine.add(rows[0][i], engine.add(engine.mul(rows[1][i], cosine),
                                                             engine.mul(rows[2][i], sine))) for i in range(3)]
        return row(self.p_rows), row(self.d_rows)

    def abc(self, engine, p, d):
        m, l, c = self.second_form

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

    def branch_distance(self, u, y, notes=None):
        """Proved upper bound of |y - C(u)| on the exact branch at parameter ``u``, or None.

        Every witness parameter passes here: one outside the piece's interval ``[lo, hi]`` is never
        used.  An exhausted exact budget is recorded in ``notes`` (the refusal is then
        'undecidable', not 'branch_piece').
        """
        if not self.lo <= u <= self.hi:
            return None
        engine = Canonical(1)
        try:
            p, d = self.ruling(engine, u)
            a, b, c = self.abc(engine, p, d)
            if self.second_linear:
                s = engine.neg(engine.div(c, b))
            else:
                rad = engine.sub(engine.square(b), engine.mul(4, engine.mul(a, c)))
                if rad.lo < 0:
                    return None
                s = engine.div(engine.add(engine.neg(b), engine.mul(self.branch, engine.sqrt(rad))),
                               engine.mul(2, a))
            total = F(0)
            for i in range(3):
                x = engine.add(p[i], engine.mul(s, d[i]))
                far = max(abs(y[i] - x.lo), abs(y[i] - x.hi))
                total += far * far
            # float(total) rounds to nearest; step up so the returned float bounds the exact sqrt.
            bound = math.nextafter(math.sqrt(math.nextafter(float(total), math.inf)), math.inf)
            return bound
        except _BudgetExhausted:
            if notes is not None:
                notes.append("budget")
            return None
        except (ZeroDivisionError, GeometryError, OverflowError):
            return None

    def own_parameter(self, y, tau):
        """The point's own ruling parameter (float): nearest ruling line by Gauss-Newton."""
        yy = np.array([float(v) for v in y])
        if self.bezier:
            d = self.fdir
            dd = float(d @ d)
            t = float(self.curve._chart(np.atleast_1d(float(tau)))[0][0])
            n = len(self.fpower)
            for _ in range(20):
                value = sum(self.fpower[k] * t ** k for k in range(n))
                d1 = sum(k * self.fpower[k] * t ** (k - 1) for k in range(1, n))
                r = value - yy
                r -= d * float(r @ d) / dd
                j = d1 - d * float(d1 @ d) / dd
                jj = float(j @ j)
                if not jj or not math.isfinite(jj):
                    break
                step = float(r @ j) / jj
                t -= step
                if not math.isfinite(t) or abs(step) < 1e-17:
                    break
            return t
        p0, p1, p2 = [np.array([float(v) for v in row]) for row in self.p_rows]
        d0, d1, d2 = [np.array([float(v) for v in row]) for row in self.d_rows]
        if self.cylinder_pair:
            return math.atan2(float(yy @ self.e2), float(yy @ self.e1))
        theta = float(self.curve._chart(np.atleast_1d(float(tau)))[0][0])
        for _ in range(20):
            c, s = math.cos(theta), math.sin(theta)
            base, direc = p0 + c * p1 + s * p2, d0 + c * d1 + s * d2
            dd = float(direc @ direc)
            if not dd:
                break
            r = yy - base
            along = float(r @ direc) / dd
            perp = r - along * direc
            dbase, ddir = -s * p1 + c * p2, -s * d1 + c * d2
            j = dbase + along * ddir
            j = j - direc * float(j @ direc) / dd
            jj = float(j @ j)
            if not jj or not math.isfinite(jj):
                break
            step = float(perp @ j) / jj
            theta += step
            if not math.isfinite(theta) or abs(step) < 1e-17:
                break
        return theta

    def membership(self, y, tau, reach, notes=None):
        """Smallest proved upper bound of dist(y, branch piece) found; stops once it is <= reach.

        An exhausted exact budget on the way is recorded in ``notes``."""
        lo, hi = self.lo, self.hi
        if lo > hi:
            return math.inf
        u0 = self.own_parameter(y, tau)
        if not math.isfinite(u0):
            u0 = float(lo + hi) / 2
        if not self.bezier:
            mid = float(lo + hi) / 2
            u0 += 2 * math.pi * round((mid - u0) / (2 * math.pi))
        clamp = lambda u: min(max(u, lo), hi)
        u0 = clamp(F(u0))
        best = math.inf
        result = self.branch_distance(u0, y, notes)
        if result is not None:
            best = result
        if best <= reach:
            return best
        u = u0          # Newton on the second support along fixed ruling stations (regular through a fold)
        m, l, c = self.second_form
        for _ in range(4):
            try:
                engine = Canonical(1)
                p, d = self.ruling(engine, u)
                pm = [(x.lo + x.hi) / 2 for x in p]
                dm = [(x.lo + x.hi) / 2 for x in d]
                s = sum((y[i] - pm[i]) * dm[i] for i in range(3)) / _dot(dm, dm)
                x = [pm[i] + s * dm[i] for i in range(3)]
                q = _dot(x, _mat(m, x)) + 2 * _dot(l, x) + c
                h = F(1, 2 ** 20)
                p2, d2 = self.ruling(engine, u + h)
                x2 = [(p2[i].lo + p2[i].hi) / 2 + s * (d2[i].lo + d2[i].hi) / 2 for i in range(3)]
                q2 = _dot(x2, _mat(m, x2)) + 2 * _dot(l, x2) + c
                if q2 == q:
                    break
                u = clamp(u - q * h / (q2 - q))
                u = clamp(F(round(u * 2 ** 100), 2 ** 100))
            except _BudgetExhausted:
                if notes is not None:
                    notes.append("budget")
                break
            except (ZeroDivisionError, GeometryError, OverflowError):
                break
            result = self.branch_distance(u, y, notes)
            if result is not None:
                best = min(best, result)
            if best <= reach:
                return best
        for end, inward in ((lo, 1), (hi, -1)):
            for nudge in (F(0), F(1, 2 ** 52), F(1, 2 ** 44)):
                result = self.branch_distance(clamp(end + inward * nudge), y, notes)
                if result is not None:
                    best = min(best, result)
                    break
            if best <= reach:
                return best
        return best

    # ------------------------------------------------------------------ branch piece: float bound

    def _fast_constants(self):
        rows = lambda r: [tuple(float(v) for v in row) for row in r]
        m, l, c = self.second_form
        low, high = self.lo, self.hi
        # Chart ends rounded inward, so every float parameter between them lies on the chart.
        lo, hi = float(low), float(high)
        if F(lo) < low:
            lo = math.nextafter(lo, math.inf)
        if F(hi) > high:
            hi = math.nextafter(hi, -math.inf)
        return (rows(self.p_rows), rows(self.d_rows), [tuple(float(v) for v in row) for row in m],
                tuple(float(v) for v in l), float(c), lo, hi)

    def fast_membership(self, point, tau, reach):
        """True when a float bound with a running error allowance puts ``point`` within ``reach``.

        At a float ruling parameter u on the chart let x* = P(u) + s D(u) (s the float computed
        below, P and D the exact ruling point and direction).  Along the ruling
        Q(x* + h D) = Q* + G* h + A* h^2 with G* = D.grad Q(x*), A* = D'MD.  When sign G* is the
        branch's sign and G*^2 > 8 |A* Q*|, the branch root at u is h = -2Q*/(G* + sign(G*)
        sqrt(G*^2 - 4A*Q*)), so |h| <= 2|Q*|/|G*| and
        dist(p, branch piece) <= |p - x*| + 2 |Q*| |D| / |G*|.

        Q*, G*, A*, x* and |D| are replaced by the float values with error bounds
        ``64 eps`` times the same expression evaluated in absolute values (inputs rounded once:
        the float rows, cos and sin within an ulp; about 20 roundings per value, so ``64 eps``
        covers gamma_20 with room).  ``p - o`` in floats is charged ``eps |p - o|``.
        """
        (p0, p1, p2), (d0, d1, d2), m, l, c, lo, hi = self.fast
        o = self.fo
        y = [float(point[i]) - o[i] for i in range(3)]
        if self.cylinder_pair:
            e1, e2 = self.e1, self.e2
            u = math.atan2(_dot(y, e2), _dot(y, e1))
        else:
            u = self.own_parameter(y, tau)
        if not math.isfinite(u) or not lo <= hi:
            return False
        u += 2 * math.pi * round((.5 * (lo + hi) - u) / (2 * math.pi))
        u = min(max(u, lo), hi)
        cu, su = math.cos(u), math.sin(u)
        acu, asu = abs(cu), abs(su)
        base = [p0[i] + cu * p1[i] + su * p2[i] for i in range(3)]
        base_abs = [abs(p0[i]) + acu * abs(p1[i]) + asu * abs(p2[i]) for i in range(3)]
        d = [d0[i] + cu * d1[i] + su * d2[i] for i in range(3)]
        d_abs = [abs(d0[i]) + acu * abs(d1[i]) + asu * abs(d2[i]) for i in range(3)]
        dd = _dot(d, d)
        if not dd or not math.isfinite(dd):
            return False
        s = sum((y[i] - base[i]) * d[i] for i in range(3)) / dd
        x = [base[i] + s * d[i] for i in range(3)]
        x_abs = [base_abs[i] + abs(s) * d_abs[i] for i in range(3)]
        mx = [m[i][0] * x[0] + m[i][1] * x[1] + m[i][2] * x[2] for i in range(3)]
        mx_abs = [abs(m[i][0]) * x_abs[0] + abs(m[i][1]) * x_abs[1] + abs(m[i][2]) * x_abs[2] for i in range(3)]
        q = c + sum(x[i] * (mx[i] + 2 * l[i]) for i in range(3))
        q_abs = abs(c) + sum(x_abs[i] * (mx_abs[i] + 2 * abs(l[i])) for i in range(3))
        g = 2 * sum(d[i] * (mx[i] + l[i]) for i in range(3))
        g_abs = 2 * sum(d_abs[i] * (mx_abs[i] + abs(l[i])) for i in range(3))
        md_abs = [abs(m[i][0]) * d_abs[0] + abs(m[i][1]) * d_abs[1] + abs(m[i][2]) * d_abs[2] for i in range(3)]
        big_a = sum(d[i] * (m[i][0] * d[0] + m[i][1] * d[1] + m[i][2] * d[2]) for i in range(3))
        a_abs = _dot(d_abs, md_abs)
        # Range guard: every input and every absolute-value aggregate is zero or in
        # [2^-300, 2^300], so each rounding is relative (eps) or, where a single product inside
        # a sum is subnormal, absolute (<= 2^-1075), far below the 64 eps allowance of its
        # aggregate.  (s is used as an exact number, so its own rounding does not matter.)
        if not (self.fast_in_range and _in_range(y + [cu, su, s, reach] + base_abs + d_abs + x_abs + mx_abs
                                                 + [q_abs, g_abs, a_abs], 2.0 ** -300, 2.0 ** 300)):
            return False
        k = 64 * _EPS
        q_hi = abs(q) + k * q_abs
        g_lo = abs(g) - k * g_abs
        a_hi = abs(big_a) + k * a_abs
        d_hi = math.hypot(*d) * (1 + k) + k * math.hypot(*d_abs)
        x_err = k * math.hypot(*x_abs)                                # |x_float - x*|
        y_err = 2 * _EPS * math.hypot(*y)                             # |y_float - (p - o)|
        if not all(math.isfinite(v) for v in (q_hi, g_lo, a_hi, d_hi, x_err, y_err)):
            return False
        if g_lo <= 0 or (g > 0) != (self.branch > 0) or g_lo * g_lo * (1 - k) <= 8 * a_hi * q_hi * (1 + k):
            return False
        off = math.hypot(*(y[i] - x[i] for i in range(3))) * (1 + k) + x_err + y_err
        return (off + 2 * q_hi * d_hi / g_lo) * (1 + k) <= reach * (1 - k)


def _data(curve):
    """The curve's exact data, built for one call.

    Deliberately not cached in module state: the planner's callable manifest reaches this module
    through the curve classes' ``evaluate_checked`` methods and declines qualified planning when
    module state holds unsupported objects (a lock, or cached curves and their data), so a module
    cache would send every later plan in the process to the serial route.  Pass an array of
    parameters to share one build across many points.
    """
    return _CurveData(curve)


def _scaled(dist, data):
    """Informative world distance (None when not finite or not representable)."""
    try:
        value = None if dist is None or not math.isfinite(dist) else dist * float(data.sigma)
    except OverflowError:
        return None
    return value if value is None or math.isfinite(value) else None


def _check_point(data, tau, point, tol, reach):
    """Raise :class:`CheckedEvaluationRefusal` unless ``point`` satisfies contract C.

    Reasons ``first_support`` / ``second_support`` are used only where the point is proved more
    than ``tol`` from that support in world space (identity transform, quadric support); every
    other failure to show a support within ``tol`` is ``undecided_first_support`` /
    ``undecided_second_support``.
    """
    if not all(math.isfinite(float(v)) for v in point):
        raise CheckedEvaluationRefusal("nonfinite", tau, point, tol, reach)
    try:
        y = None
        exact_tol = F(tol) / data.sigma
        for index, name in ((0, "first_support"), (1, "second_support")):
            verdict = data.float_test(index, point, tol)
            dist = None
            if verdict is None:
                if y is None:
                    y = data.pull(point)
                if index == 0 and data.bezier:
                    verdict, dist = data.bezier_witness(y, tau, exact_tol)
                    if verdict != "pass":           # no witness found: not a proof that p is off
                        verdict = "band"
                else:
                    verdict, dist = data.quadric_test(data.first_form if index == 0 else data.second_form,
                                                      y, exact_tol)
            if verdict == "fail" and data.identity:
                raise CheckedEvaluationRefusal(name, tau, point, tol, reach, _scaled(dist, data))
            if verdict != "pass":
                raise CheckedEvaluationRefusal("undecided_" + name, tau, point, tol, reach, _scaled(dist, data))
        if data.fast is not None and data.fast_membership(point, tau, reach):
            return
        if y is None:
            y = data.pull(point)
        local_reach = F(reach) / data.sigma
        notes = []
        bound = data.membership(y, tau, float(local_reach), notes)
        if not (math.isfinite(bound) and F(bound) <= local_reach):
            raise CheckedEvaluationRefusal("undecidable" if notes else "branch_piece", tau, point, tol, reach,
                                           _scaled(bound, data))
    except (ArithmeticError, _BudgetExhausted) as error:          # overflow, division by zero, budget
        raise CheckedEvaluationRefusal("undecidable", tau, point, tol, reach) from error


def evaluate_checked(curve, parameters, tolerance):
    """``curve.evaluate(parameters)``, returned only if every point satisfies contract C.

    See the module docstring for the promise.  ``tolerance`` must be a finite positive number.
    Raises :class:`CheckedEvaluationRefusal` at the first point that fails or cannot be decided.
    """
    try:
        tol = float(tolerance)
    except (TypeError, ValueError, OverflowError) as error:
        raise GeometryError("checked evaluation needs a finite positive tolerance") from error
    if not math.isfinite(tol) or tol <= 0:
        raise GeometryError("checked evaluation needs a finite positive tolerance")
    _curve_kind(curve)
    points = curve.evaluate(parameters)
    # What is checked is what is returned: an owned C-order copy of the binary64 result, which no
    # other code holds a reference to while it is checked, read without conversion.
    if type(points) is not np.ndarray or points.dtype != np.float64 or not points.shape or points.shape[-1] != 3:
        raise GeometryError("checked evaluation needs evaluate() to return a binary64 array of 3D points")
    points = np.array(points, dtype=np.float64, order="C", copy=True)
    reach = checked_reach(curve, tol)
    taus = np.atleast_1d(np.asarray(parameters, dtype=float)).reshape(-1)
    rows = points.reshape(-1, 3)
    if len(taus) != len(rows):
        raise GeometryError("checked evaluation: parameters and points do not match")
    try:
        data = _data(curve)
    except (ArithmeticError, _BudgetExhausted) as error:
        if not len(rows):
            raise GeometryError("checked evaluation: the curve's exact data cannot be built") from error
        raise CheckedEvaluationRefusal("undecidable", taus[0], rows[0], tol, reach) from error
    if data.nonsymmetric and len(rows):
        raise CheckedEvaluationRefusal("nonsymmetric_support", taus[0], rows[0], tol, reach)
    for tau, point in zip(taus, rows):
        _check_point(data, float(tau), point, tol, reach)
    return points
