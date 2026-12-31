"""Curve-level predicates on plane x NURBS section curves (generality slice B1-P4a, architecture 4.4).

A ``PlaneNurbsCurve`` is a chain of arcs, each the graph ``x(s)`` of the zero set of
``G1 = m . H - d1 W`` in a regular box of P1 (``G1`` strictly monotone in ``x``). A
second plane ``n . X = d`` gives ``G2 = n . H - d W`` on the same Bezier sub-patches;
along an arc ``h(s) = G2(s, x(s)) / W`` is the signed (scaled) distance to that plane.

The predicates are statements about the *mathematical* section curve ``C*`` of each arc,
parameterised as P2 parameterises it (reviews B1-P4a rounds 1-2): for ``s`` in
``[s0, s1]`` (the arc limits), the exact zero of ``G1(s, .)`` in the box where ``s`` lies in
the exact gap, and the true end root outside it. ``C*`` is continuous in ``s``. P2 certifies
that its defined points (and its arc joints) lie within ``delta = 2**-50`` of the surface
magnitude of ``C*`` in world space (``PlaneNurbsCurve._rect_ok``: brackets and end-root
intervals are refined until ``sigma_max`` times their chart diagonal is at most ``delta``);
callers compare with model tolerances far above ``delta``. Roots are roots of ``h`` on
``C*``; ``isolated`` means exactly one simple root of ``h`` on ``C*`` over the interval.

Everything is exact: Bernstein coefficients of ``G1``, ``G2`` and ``W`` over knot
rectangles (de Casteljau splitting of the sub-patch coefficients), signs of ``G2`` at
arc points from exact brackets of the ``G1`` root, and monotonicity of ``h`` from the
interval of ``G2_s G1_x - G2_x G1_s`` over a rectangle that contains the arc piece
(``dh/ds`` has the sign of that expression times ``G1_x``, which has one sign in a
regular box). Undecided cases refuse (``PlaneNurbsNotCertified``).

- ``section_roots(curve, n, d)``: intervals of the curve parameter containing every root
  of ``h`` on the curve's domain; each either holds exactly one simple root
  (``isolated``) or is a tiny unresolved interval where ``h`` vanishes to the sign
  budget at an arc end or a domain end.
- ``certify_line_section(curve, start, end, shared, tolerance)``: whether the straight
  segment ``start -> end`` (in the curve's plane) and the curve meet only within
  ``tolerance`` of the ``shared`` points (``True``), certainly cross elsewhere
  (``False``), or undecided (``None``).
"""
from __future__ import annotations

from dataclasses import dataclass
from .curve_parameter_matching import _cooperative_tick
from fractions import Fraction
from itertools import product
import math
from operator import mul

import numpy as np

from .errors import GeometryError
from .plane_nurbs import CURRENT_WORK, PlaneNurbsNotCertified, charge_box, charge_split, depth_limit, sub_patches_of
from .support_curves import (PlaneNurbsCurve, _bisected, _de_casteljau, _halve_scaled, _over_common_denominator, _restriction,
                             _split_at)

MAX_DEPTH = 48
MAX_PIECES = 20000                  # per call: a total work bound (review B1-P4a round 1)
_SIGN_STEPS = 200
_PATCHES: dict = {}


@dataclass(frozen=True)
class SectionRoot:
    """A curve-parameter interval (outward doubles) and a world enclosure of the curve over it.

    ``isolated``: the double interval holds exactly one simple root of h on C* (not so for a crossing between an arc's
    limit and its root, which has no parameter of its own; intervals whose
    doubles overlap another reported interval are merged and not isolated: outward rounding can
    put two exact isolating intervals into one double interval, review B1-P4a round 3).
    ``exact``: the exact parameter interval(s) behind it (Fractions).
    ``passes``: how often the curve goes from one side of h = 0 to the other there, ``None`` when undecided.
    """
    t_lo: float
    t_hi: float
    lower: tuple
    upper: tuple
    isolated: bool
    exact: tuple = ()
    passes: int | None = None


# ------------------------------------------------------------------ exact Bernstein pieces


def _segment(values, lo: Fraction, hi: Fraction):
    """Bernstein coefficients over [lo, hi] (fractions of [0, 1]) of the polynomial with ``values``."""
    if lo == hi:
        point = _de_casteljau(list(values), lo)
        return [point] * len(values)
    right = _split_at(list(values), lo)[1]
    return _split_at(right, (hi - lo) / (1 - lo) if lo < 1 else Fraction(0))[0]


def _rect(coefficients, u_box, v_box, u_range, v_range):
    """Coefficients ``[u][v]`` over the knot rectangle ``u_range x v_range`` inside the box ranges."""
    (a, b), (c, e) = u_box, v_box
    u0, u1 = (u_range[0] - a) / (b - a), (u_range[1] - a) / (b - a)
    v0, v1 = (v_range[0] - c) / (e - c), (v_range[1] - c) / (e - c)
    rows = [_segment(row, v0, v1) for row in coefficients]                      # along v
    columns = [_segment([row[j] for row in rows], u0, u1) for j in range(len(rows[0]))]   # along u
    return [[columns[j][i] for j in range(len(columns))] for i in range(len(columns[0]))]


def _range_over(scaled, u_part, v_part):
    """``_range`` of the rectangle's coefficients: ``scaled`` are integers and their denominator, the parts those of
    ``_restriction`` along u and v. The same two rational numbers, without a rational number per step."""
    (rows, denominator), (u_rows, u_scale), (v_rows, v_scale) = scaled, u_part, v_part
    across = [[sum(map(mul, weights, row)) for row in rows] for weights in v_rows]         # [v][u]
    flat = [sum(map(mul, weights, column)) for weights in u_rows for column in across]
    denominator *= u_scale * v_scale
    return Fraction(min(flat), denominator), Fraction(max(flat), denominator)


def _range(coefficients):
    flat = [value for row in coefficients for value in row]
    return min(flat), max(flat)


def _derivative_ranges(coefficients, u_width, v_width):
    """Ranges of ``d/du`` and ``d/dv`` (knot units) over the rectangle the coefficients describe."""
    p, q = len(coefficients) - 1, len(coefficients[0]) - 1
    du = [p * (coefficients[i + 1][j] - coefficients[i][j]) / u_width
          for i in range(p) for j in range(q + 1)] or [Fraction(0)]
    dv = [q * (coefficients[i][j + 1] - coefficients[i][j]) / v_width
          for i in range(p + 1) for j in range(q)] or [Fraction(0)]
    return (min(du), max(du)), (min(dv), max(dv))


def _multiply(a, b):
    products = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return min(products), max(products)


def _subtract(a, b):
    return a[0] - b[1], a[1] - b[0]


def _patches(surface, n, d):
    key = (surface, tuple(n), d)
    cached = _PATCHES.get(key)
    if cached is None:
        cached = sub_patches_of(tuple(n), d, surface)
        if len(_PATCHES) >= 32:
            _PATCHES.clear()
        _PATCHES[key] = cached
    return cached


# ------------------------------------------------------------------ the engine


def _proportional(n, d, m, d1) -> bool:
    """Whether ``n . X = d`` and ``m . X = d1`` are the same plane (exact)."""
    first = (*n, d)
    second = (*m, d1)
    pivot = next(i for i, value in enumerate(second) if value != 0)
    ratio = Fraction(first[pivot]) / second[pivot]
    return ratio != 0 and all(Fraction(x) == ratio * y for x, y in zip(first, second))


def _affine_quadratic_exclusion(first, second):
    """Exact no-common-zero certificate on the closed unit parameter box.

    Only an exactly affine second polynomial and an at-most-quadratic first
    polynomial restricted to its complete clipped zero line are admitted.
    Endpoints and any interior stationary point must have the same strict
    sign; a crossing, double root or boundary touch is never excluded.
    """
    _cooperative_tick()
    p, q = len(second)-1, len(second[0])-1
    c = second[0][0]
    a, b = second[-1][0]-c, second[0][-1]-c
    if not (a or b) or any(
            value != c + a*(Fraction(i, p) if p else 0) + b*(Fraction(j, q) if q else 0)
            for i, row in enumerate(second) for j, value in enumerate(row)):
        return False
    points = set()
    for u in (Fraction(0), Fraction(1)):
        if b:
            v = -(c+a*u)/b
            if 0 <= v <= 1:
                points.add((u, v))
    for v in (Fraction(0), Fraction(1)):
        if a:
            u = -(c+b*v)/a
            if 0 <= u <= 1:
                points.add((u, v))
    if not points:
        return False
    start, end = min(points), max(points)
    p, q = len(first)-1, len(first[0])-1
    if p+q > 6:
        return False

    def multiply(left, right):
        result = [Fraction(0)]*(len(left)+len(right)-1)
        for i, x in enumerate(left):
            for j, y in enumerate(right):
                result[i+j] += x*y
        return result

    def basis(degree, index, origin, step):
        result = [Fraction(math.comb(degree, index))]
        for _ in range(index):
            result = multiply(result, (origin, step))
        for _ in range(degree-index):
            result = multiply(result, (1-origin, -step))
        return result

    us = [basis(p, i, start[0], end[0]-start[0]) for i in range(p+1)]
    vs = [basis(q, j, start[1], end[1]-start[1]) for j in range(q+1)]
    polynomial = [Fraction(0)]*(p+q+1)
    for i, row in enumerate(first):
        for j, value in enumerate(row):
            for k, coefficient in enumerate(multiply(us[i], vs[j])):
                polynomial[k] += value*coefficient
    while len(polynomial) > 1 and polynomial[-1] == 0:
        polynomial.pop()
    if len(polynomial) > 3:
        return False
    values = [polynomial[0], sum(polynomial)]
    if len(polynomial) == 3 and polynomial[2]:
        stationary = -polynomial[1]/(2*polynomial[2])
        if 0 < stationary < 1:
            values.append(polynomial[0]+stationary*(polynomial[1]+stationary*polynomial[2]))
    return all(value > 0 for value in values) or all(value < 0 for value in values)


class _Arc:
    """One arc of the curve with the second plane's and the weight's box polynomials."""
    _integers = None                                            # id: the coefficients, and they and their derivatives in integers
    _parts = (None, None)                                       # the last rectangle and its restriction matrices

    def __init__(self, curve, arc, g2_patch, w_patch):
        self.curve, self.arc, box = curve, arc, arc.box
        self.u_box, self.v_box = box.u_range, box.v_range
        self.g1 = [list(row) for row in box.coefficients]
        self.g2 = _rect(g2_patch.coefficients, g2_patch.u_range, g2_patch.v_range, box.u_range, box.v_range)
        self.w = _rect(w_patch.coefficients, w_patch.u_range, w_patch.v_range, box.u_range, box.v_range)
        self.slicing = arc.slicing
        self.x_box = box.v_range if arc.slicing == 0 else box.u_range

    def uv(self, s_range, x_range):
        return (s_range, x_range) if self.slicing == 0 else (x_range, s_range)

    def over(self, coefficients, s_range, x_range):
        u_range, v_range = self.uv(s_range, x_range)
        return _rect(coefficients, self.u_box, self.v_box, u_range, v_range)

    def _in_integers(self, coefficients):
        """``(coefficients, values, d/du, d/dv)``: the last three in integers, for the polynomials of this arc."""
        if self._integers is None:
            self._integers = {}
        known = self._integers.get(id(coefficients))
        if known is None:
            p, q = len(coefficients)-1, len(coefficients[0])-1
            u_width, v_width = self.u_box[1]-self.u_box[0], self.v_box[1]-self.v_box[0]
            du = [[p*(coefficients[i+1][j]-coefficients[i][j])/u_width
                   for j in range(q+1)] for i in range(p)] if p else [[Fraction(0)]*(q+1)]
            dv = [[q*(coefficients[i][j+1]-coefficients[i][j])/v_width
                   for j in range(q)] for i in range(p+1)] if q else [[Fraction(0)] for _ in range(p+1)]
            exact = [[Fraction(value) for value in row] for row in coefficients]
            known = self._integers[id(coefficients)] = (coefficients, *map(_over_common_denominator, (exact, du, dv)))
        return known

    def _ranges(self, polynomials, s_range, x_range):
        """``_range(self.over(...))`` of each of ``polynomials`` (of ``_in_integers``)."""
        rectangle = self.uv(s_range, x_range)
        if self._parts[0] != rectangle:
            self._parts = rectangle, {}
        parts = self._parts[1]

        def part(axis, degree):
            found = parts.get((axis, degree))
            if found is None:
                low, high = (self.u_box, self.v_box)[axis]
                lo, hi = ((value - low) / (high - low) for value in rectangle[axis])
                if lo >= 1 and lo != hi:                        # beyond the box: whatever ``_segment`` says there
                    columns = [_segment([Fraction(i == j) for i in range(degree + 1)], lo, hi) for j in range(degree + 1)]
                    found = _over_common_denominator(list(zip(*columns)))
                else:
                    found = _restriction(degree, lo, hi)
                parts[axis, degree] = found
            return found
        return [_range_over(rows, part(0, len(rows[0])-1), part(1, len(rows[0][0])-1)) for rows in polynomials]

    def range_over(self, coefficients, s_range, x_range):
        """``_range(self.over(coefficients, s_range, x_range))``."""
        return self._ranges(self._in_integers(coefficients)[1:2], s_range, x_range)[0]

    def derivative_ranges(self, coefficients, s_range, x_range):
        """Ambient knot derivatives restricted to a possibly degenerate box.

        Differentiate before restriction: a section may be an exact isocurve,
        whose root rectangle has zero width in one coordinate. Differentiating
        the restricted polynomial would lose its transverse derivative.
        """
        return tuple(self._ranges(self._in_integers(coefficients)[2:], s_range, x_range))

    def bracket(self, s, width):
        """An exact x interval (knot units) of at most ``width`` containing the arc's x at ``s``, or
        ``None`` when ``s`` lies outside the gap (an end root's region)."""
        g1 = self._column_signs(self.g1, s)
        low, high = g1[0], g1[-1]
        x0, x1 = self.x_box
        if low == 0:
            return (x0, x0)
        if high == 0:
            return (x1, x1)
        if (low > 0) == (high > 0):
            return None
        size = x1 - x0
        halvings = max(0, math.ceil(size / width) - 1).bit_length()                   # until a cell is at most ``width``
        lo, hi = _bisected(g1, halvings, _cooperative_tick)
        return (x0 + lo * size, x0 + hi * size)

    def rectangle(self, s_lo, s_hi, level=0, parent=None):
        """A knot rectangle (s, x) containing ``C*`` for s in [s_lo, s_hi]; ``parent``: the x range of the
        enclosing piece (or ``None``).

        Where ``G1_s`` is nonnegative or nonpositive over the piece (with the parent's x range), ``x(s)`` is monotone
        (``dx/ds = -G1_s / G1_x``, ``G1_x`` of one sign in a regular box): the x range is the hull of
        exact brackets at the two ends, each refined to the piece's s width. Otherwise ``_tight_x``
        (exact exclusion, ``24 + level`` halvings capped at 40). Where the piece touches an end
        root's slicing interval, ``C*`` may sit at the true root (outside the gap): the root's
        bracket, refined to the piece's size, is included.
        """
        x_range = None
        # Rational supports can have G1(s,x)=W(s)*(x-x0): G1_s over
        # a nonzero-width x box straddles zero even though the exact graph
        # is constant. This is an exact polynomial identity certificate,
        # not a near-zero derivative or approximate factor recognition.
        root_x = [self.curve._ordered_root_rect(self.arc, root)[1] for root in (self.arc.first, self.arc.second)]
        if root_x[0][0] == root_x[0][1] == root_x[1][0] == root_x[1][1]:
            x0 = root_x[0][0]
            full_s = self.u_box if self.slicing == 0 else self.v_box
            if parent is None or parent[0] <= x0 <= parent[1]:
                charge_box()
                restriction = self.over(self.g1, full_s, (x0, x0))
                du, dv = self.derivative_ranges(self.g1, full_s, (x0, x0))
                gx = dv if self.slicing == 0 else du
                if all(value == 0 for row in restriction for value in row) and (gx[0] > 0 or gx[1] < 0):
                    x_range = (x0, x0)
        if x_range is None and parent is not None and s_hi > s_lo:
            g_u, g_v = self.derivative_ranges(self.g1, (s_lo, s_hi), parent)
            g_s, g_x = (g_u, g_v) if self.slicing == 0 else (g_v, g_u)
            # The constant case G1_s == 0 is an exact isocurve, not a
            # failure of monotonicity. Ambient differentiation also preserves
            # G1_x when the parent's transverse enclosure has zero width.
            if (g_s[0] >= 0 or g_s[1] <= 0) and (g_x[0] > 0 or g_x[1] < 0):
                width = (s_hi - s_lo) / 64
                first, second = self.bracket(s_lo, width), self.bracket(s_hi, width)
                if first is not None and second is not None:
                    x_range = (min(first[0], second[0]), max(first[1], second[1]))
        if x_range is None and s_hi > s_lo:
            x_range = self.curve._tight_x(self.arc, s_lo, s_hi, depth=min(24 + level, 40))
        s_range = (s_lo, s_hi)
        target = (s_hi - s_lo)/64 if s_hi > s_lo else (self.x_box[1] - self.x_box[0]) / 2 ** (60 + level)
        for root in (self.arc.first, self.arc.second):
            (rs, _rx) = self.curve._ordered_root_rect(self.arc, root)
            if rs[1] < s_lo or rs[0] > s_hi:
                continue                                        # C* cannot sit at this root here
            (bs, bx) = self.root_bracket(root, target)
            s_range = (min(s_range[0], bs[0]), max(s_range[1], bs[1]))
            x_range = bx if x_range is None else (min(x_range[0], bx[0]), max(x_range[1], bx[1]))
        if x_range is None:
            x_range = self.x_box
        return s_range, x_range

    def mean_value_x(self, s_range, x_range):
        """``x_range`` (an enclosure of the x of ``C*`` over ``s_range``) narrowed by the mean value theorem.

        From one point of ``C*``: the end root whose isolator ``s_range`` touches, else the exact slice at
        ``s_range[0]``. The graph from there may leave ``x_range`` but not the arc's box, so
        ``dx/ds = -G1_s / G1_x`` is bounded over the full width of the box. Without a point or a bounded slope
        ``x_range`` itself. The subdivision enclosures resolve x to a fixed share of the box next to an end root;
        this one follows the width of ``s_range``."""
        charge_box()
        target = (self.x_box[1] - self.x_box[0]) / 2 ** 60
        for root in (self.arc.first, self.arc.second):
            isolator = self.curve._ordered_root_rect(self.arc, root)[0]
            if isolator[0] <= s_range[1] and s_range[0] <= isolator[1]:
                (s0, s1), (x0, x1) = self.root_bracket(root, target)
                break
        else:
            point = self.bracket(s_range[0], target)
            if point is None:
                return x_range
            (s0, s1), (x0, x1) = (s_range[0], s_range[0]), point
        reach = min(s0, s_range[0]), max(s1, s_range[1])
        g_u, g_v = self.derivative_ranges(self.g1, reach, self.x_box)
        g_s, g_x = (g_u, g_v) if self.slicing == 0 else (g_v, g_u)
        if g_x[0] <= 0 <= g_x[1]:
            return x_range
        slope = _multiply((-g_s[1], -g_s[0]), (Fraction(1) / g_x[1], Fraction(1) / g_x[0]))
        shift = _multiply(slope, (s_range[0] - s1, s_range[1] - s0))
        low, high = max(x_range[0], x0 + shift[0]), min(x_range[1], x1 + shift[1])
        return (low, high) if low <= high else x_range

    def beside_limit(self, k, count, a, b, s_from, s_to, sign_from, sign_to, depth, sides):
        """The ``_Context`` of a bit between an arc's limit and its root, in a box of the bit's own size."""
        token = CURRENT_WORK.set(None)                          # not charged: see ``_uncharged_done``
        try:
            s_range = min(s_from, s_to), max(s_from, s_to)
            x_range = self.mean_value_x(s_range, self.x_box)
        finally:
            CURRENT_WORK.reset(token)
        return _Context(self, k, count, a, b, s_from, s_to, s_range, x_range, sign_from, sign_to, depth, sides)

    def column(self, coefficients, s):
        """Coefficients along x of ``coefficients`` on the line s = const (exact)."""
        a, b = self.u_box if self.slicing == 0 else self.v_box
        t = (s - a) / (b - a)
        if self.slicing == 0:
            return [_de_casteljau([row[j] for row in coefficients], t) for j in range(len(coefficients[0]))]
        return [_de_casteljau(list(row), t) for row in coefficients]

    def _column_signs(self, coefficients, s):
        """``column`` times a positive number, in integers: for everything that asks for signs only."""
        rows, _denominator = self._in_integers(coefficients)[1]
        a, b = self.u_box if self.slicing == 0 else self.v_box
        columns = list(zip(*rows)) if self.slicing == 0 else rows
        t = (s - a) / (b - a)
        (weights, *_), _scale = _restriction(len(columns[0]) - 1, t, t)
        return [sum(map(mul, weights, column)) for column in columns]

    def sign_at(self, s):
        """Sign of G2 at the arc's point with slicing coordinate ``s`` (0: undecided to the budget)."""
        g1, g2 = self._column_signs(self.g1, s), self._column_signs(self.g2, s)
        low, high = g1[0], g1[-1]
        if low == 0 or high == 0:
            value = g2[0] if low == 0 else g2[-1]
            return (value > 0) - (value < 0)
        if (low > 0) == (high > 0):
            # outside the gap: C* sits at the end root whose slicing interval holds s
            for root in (self.arc.first, self.arc.second):
                (rs, _rx) = self.curve._ordered_root_rect(self.arc, root)
                if rs[0] <= s <= rs[1]:
                    return self.root_sign(root)
            raise PlaneNurbsNotCertified("section point outside its arc's gap and its end roots")
        # exact bisection in integers: both polynomials over the current interval, times positive numbers
        first, second = g1, g2
        for _ in range(_SIGN_STEPS):
            if min(second) > 0:
                return 1
            if max(second) < 0:
                return -1
            (g1_left, g1_right), (g2_left, g2_right) = _halve_scaled(first), _halve_scaled(second)
            if g1_right[0] == 0:
                return (g2_right[0] > 0) - (g2_right[0] < 0)
            first, second = (g1_right, g2_right) if (g1_right[0] > 0) == (low > 0) else (g1_left, g2_left)
        return 0

    def point_rect(self, s):
        """An (s, x) rectangle around the arc's point with slicing coordinate ``s``: the point ``sign_at`` decides on."""
        width = (self.x_box[1] - self.x_box[0]) / 2 ** 60
        x_range = self.bracket(s, width)
        if x_range is not None:
            return (s, s), x_range
        for root in (self.arc.first, self.arc.second):
            (rs, _rx) = self.curve._ordered_root_rect(self.arc, root)
            if rs[0] <= s <= rs[1]:
                return self.root_bracket(root, width)
        raise PlaneNurbsNotCertified("section point outside its arc's gap and its end roots")

    def _edge(self, root, *, second=True):
        """The root's edge line: ``(g1, g2, fixed, varying_is_s, lo, hi, box_lo, box_hi)`` with ``g1``/``g2``
        restricted to the line (Bernstein in the line's local parameter) and the root's local interval."""
        (s_lo, s_hi), (x_lo, x_hi) = self.curve._ordered_root_rect(self.arc, root)
        if s_lo == s_hi:                                       # on a constant-s edge: x varies
            g1 = self.column(self.g1, s_lo)
            g2 = self.column(self.g2, s_lo) if second else None
            box_lo, box_hi = self.x_box
            fixed, varying_is_s, lo, hi = s_lo, False, x_lo, x_hi
        else:                                                  # on a constant-x edge: s varies
            a, b = self.x_box
            t = (x_lo - a) / (b - a)
            if self.slicing == 0:
                g1 = [_de_casteljau(list(row), t) for row in self.g1]
                g2 = [_de_casteljau(list(row), t) for row in self.g2] if second else None
            else:
                g1 = [_de_casteljau([row[j] for row in self.g1], t) for j in range(len(self.g1[0]))]
                g2 = ([_de_casteljau([row[j] for row in self.g2], t) for j in range(len(self.g2[0]))]
                      if second else None)
            box_lo, box_hi = self.u_box if self.slicing == 0 else self.v_box
            fixed, varying_is_s, lo, hi = x_lo, True, s_lo, s_hi
        width = box_hi - box_lo
        return g1, g2, fixed, varying_is_s, (lo - box_lo) / width, (hi - box_lo) / width, box_lo, width

    def root_bracket(self, root, target):
        """An ordered (s, x) rectangle containing the true end root, its isolating interval refined
        (exact bisection by the sign of G1 on the edge) to at most ``target`` in knot units."""
        # A graph-only reference needs no second predicate or fabricated
        # coefficients: this enclosure uses only the original zero set G1.
        g1, _g2, fixed, varying_is_s, lo, hi, box_lo, width = self._edge(root, second=False)
        g1_lo = _de_casteljau(g1, lo)
        steps = 0
        while lo < hi and g1_lo != 0 and (hi - lo) * width > target and steps < _SIGN_STEPS:
            _cooperative_tick()
            middle = (lo + hi) / 2
            value = _de_casteljau(g1, middle)
            if value == 0:
                lo = hi = middle
                break
            if (value > 0) == (g1_lo > 0):
                lo, g1_lo = middle, value
            else:
                hi = middle
            steps += 1
        if lo < hi and g1_lo == 0:
            hi = lo
        interval = (box_lo + lo * width, box_lo + hi * width)
        return (interval, (fixed, fixed)) if varying_is_s else ((fixed, fixed), interval)

    def root_sign(self, root):
        """Sign of G2 at the true end root (its bracket refined by the sign of G1); 0: undecided."""
        g1, g2, _fixed, _varying, lo, hi, _box_lo, _width = self._edge(root)

        def sign(lo, hi):
            values = _segment(g2, lo, hi)
            return 1 if all(value > 0 for value in values) else -1 if all(value < 0 for value in values) else 0

        g1_lo = _de_casteljau(g1, lo)
        if lo == hi or g1_lo == 0:
            return sign(lo, lo)
        for _ in range(_SIGN_STEPS):
            decided = sign(lo, hi)
            if decided:
                return decided
            middle = (lo + hi) / 2
            value = _de_casteljau(g1, middle)
            if value == 0:
                return sign(middle, middle)
            if (value > 0) == (g1_lo > 0):
                lo, g1_lo = middle, value
            else:
                hi = middle
        return 0

    def monotone(self, s_range, x_range) -> bool:
        """``dh/ds`` certified non-zero over the rectangle."""
        (g1_u, g1_v), (g2_u, g2_v) = (self.derivative_ranges(c, s_range, x_range)
                                      for c in (self.g1, self.g2))
        g1_s, g1_x, g2_s, g2_x = (g1_u, g1_v, g2_u, g2_v) if self.slicing == 0 else (g1_v, g1_u, g2_v, g2_u)
        first, second = _multiply(g2_s, g1_x), _multiply(g2_x, g1_s)
        low, high = first[0] - second[1], first[1] - second[0]
        return low > 0 or high < 0

    def projection_sign(self, s_range, x_range):
        """Sign of ``d/ds (A / W)`` along C* over the rectangle, ``A = G2`` the plane function through the
        origin (``w . H``): ``+1``/``-1`` when certified, else ``None``.

        ``d/ds`` along C* is ``D = d_s - (G1_s / G1_x) d_x``; ``G1_x D(A/W) W**2 = (A_s G1_x - A_x G1_s) W
        - A (W_s G1_x - W_x G1_s)``, bounded by interval products of Bernstein ranges; ``G1_x`` has one
        sign over a regular box's rectangle (else ``None``).
        """
        a, w = (self.range_over(c, s_range, x_range) for c in (self.g2, self.w))
        (g1_u, g1_v), (a_u, a_v), (w_u, w_v) = (self.derivative_ranges(c, s_range, x_range)
                                                for c in (self.g1, self.g2, self.w))
        if self.slicing == 0:
            g1_s, g1_x, a_s, a_x, w_s, w_x = g1_u, g1_v, a_u, a_v, w_u, w_v
        else:
            g1_s, g1_x, a_s, a_x, w_s, w_x = g1_v, g1_u, a_v, a_u, w_v, w_u
        if not (g1_x[0] > 0 or g1_x[1] < 0):
            return None
        first = _subtract(_multiply(a_s, g1_x), _multiply(a_x, g1_s))
        second = _subtract(_multiply(w_s, g1_x), _multiply(w_x, g1_s))
        total = _subtract(_multiply(first, w), _multiply(a, second))
        if total[0] > 0:
            sign = 1
        elif total[1] < 0:
            sign = -1
        else:
            return None
        return sign if g1_x[0] > 0 else -sign

    def world(self, s_range, x_range):
        """Outward double enclosure of the surface over the rectangle (lower, upper)."""
        enclosure = self.curve._chart_box_enclosure(s_range, x_range, self.slicing)
        return tuple(enclosure.lower), tuple(enclosure.upper)


def _pieces(curve):
    """Per arc overlapping the curve's domain: (index, arc, s_lo, s_hi, lo_is_curve_end, hi_is_curve_end,
    lo_is_root, hi_is_root) with exact slicing limits in the arc's s order."""
    arcs = curve._arcs()
    count = len(arcs)
    a, b = (Fraction(value) for value in curve.domain)
    low, high = min(a, b) * count, max(a, b) * count
    result = []
    for k, arc in enumerate(arcs):
        tau0, tau1 = max(low, Fraction(k)) - k, min(high, Fraction(k + 1)) - k
        if tau0 >= tau1:
            continue                                       # no overlap of positive length
        s_a, s_b = arc.s0 + tau0 * (arc.s1 - arc.s0), arc.s0 + tau1 * (arc.s1 - arc.s0)
        result.append([k, arc, tau0, tau1, s_a, s_b])
    return result, count, a, b


def _eliminate_generating_plane(n, d, m, d1):
    """Exact ``(n', d')`` with ``n' . H - d' W = (n . H - d W) - alpha (m . H - d1 W)`` and ``n'[p] = 0`` for a
    largest-magnitude component ``p`` of the generating normal ``m`` (exact Fractions)."""
    mq = tuple(Fraction(x) for x in m)
    p = max(range(3), key=lambda k: abs(mq[k]))
    if mq[p] == 0:
        return n, d
    alpha = Fraction(n[p]) / mq[p]
    return (tuple(Fraction(n[k]) - alpha * mq[k] for k in range(3)), Fraction(d) - alpha * Fraction(d1))


# Plain source-declared tuple classes, not typing.NamedTuple: see ``exact_curves._DoubleNode``. The planner refuses to run
# parallel when a loaded module holds a class with annotations of that kind.
class BoundaryEnd(tuple):
    """Where an edge truly starts or ends: the ``side`` of a line or plane (-1, 0, 1; 0: on it or undecided) and
    ``corners``, a callable for the corner points of a box around the point."""
    __slots__ = ()
    _fields = ('side', 'corners')

    def __new__(cls, side, corners):
        return tuple.__new__(cls, (side, corners))

    def __getnewargs__(self):                     # copy and pickle rebuild through __new__
        return tuple(self)

    @property
    def side(self):
        return self[0]

    @property
    def corners(self):
        return self[1]

    def __repr__(self):
        return f'BoundaryEnd(side={self[0]!r}, corners={self[1]!r})'

    def on_side(self, side):
        """The same end on another side."""
        return BoundaryEnd(side, self[1])


def point_end(point, height) -> BoundaryEnd:
    """The end of a straight edge, an exact point at a signed ``height`` over the line or plane."""
    return BoundaryEnd((height > 0) - (height < 0), lambda: (point,))


def joint_crossing(end, start, height, along):
    """Where the straight piece between the true ends of two consecutive edges crosses a line or plane: a range of
    ``along``, or ``None`` when it does not. ``height`` is the signed height of a point over that line or plane; both
    are affine, so the range over the hull of the two boxes comes from pairs of corners.

    Two edges end within the joint tolerance of each other, not at one point, so the edges alone are not a closed
    boundary: what passes between the two ends misses it there or meets it twice. This piece closes it."""
    if end.side == start.side != 0:
        return None
    corners = [(height(point), along(point)) for joint in (end, start) for point in joint.corners()]
    values = [at for above, at in corners if above == 0]
    values += [at + (other - at) * above / (above - below) for above, at in corners if above > 0
               for below, other in corners if below < 0]
    return (min(values), max(values)) if values else None


def joint_crossings(ends, height, along, each=None):
    """``(decided, low, high)`` per ``joint_crossing`` of a loop; ``ends``: per edge, in order around the loop, its
    ``(start, end)``. ``decided``: the two ends are certainly on different sides. ``each()``, if given, is asked first for
    every piece."""
    for (_start, end), (start, _end) in zip(ends, ends[1:] + ends[:1]):
        if each is not None:
            each()
        found = joint_crossing(end, start, height, along)
        if found is not None:
            yield (end.side * start.side < 0, *found)


def closing_crossings(ends, height, along, clear=0, each=None):
    """How many of the straight pieces that close a loop at its joints a ray meets, or ``None`` when undecided.
    ``along(point)`` is positive ahead of the ray's origin; a crossing within ``clear`` of it is undecided."""
    count = 0
    for decided, low, high in joint_crossings(ends, height, along, each):
        if high < -clear:
            continue
        if low <= clear or not decided:
            return None
        count += 1
    return count


class _Limit(tuple):
    """Where a walked piece starts or ends on the true curve. ``sign``: of G2 at the point ``s`` the walk stops at. An
    arc's limit is a rational beside its root; there ``root`` is that root, ``out`` the far end of its isolating
    interval (beyond it ``C*`` is the root itself) and ``at`` the sign at the root, which is the curve's end."""
    __slots__ = ()
    _fields = ('view', 's', 'sign', 'root', 'out', 'at')

    def __new__(cls, view, s, sign, root, out, at):
        return tuple.__new__(cls, (view, s, sign, root, out, at))

    def __getnewargs__(self):
        return tuple(self)

    @property
    def view(self):
        return self[0]

    @property
    def s(self):
        return self[1]

    @property
    def sign(self):
        return self[2]

    @property
    def root(self):
        return self[3]

    @property
    def out(self):
        return self[4]

    @property
    def at(self):
        return self[5]

    def __repr__(self):
        return '_Limit(' + ', '.join(f'{name}={value!r}' for name, value in zip(self._fields, self)) + ')'

    @property
    def side(self):
        """The side the curve ends on; where the end lies on G2 = 0, the side it comes from."""
        return self.at or self.sign

    def rects(self):
        """(u, v) knot rectangles around the end, and around the point beside it if that gave ``side``."""
        if self.root is not None:
            yield self.view.uv(*self.view.root_bracket(self.root, (self.view.x_box[1] - self.view.x_box[0]) / 2 ** 60))
        if self.root is None or not self.at:
            yield self.view.uv(*self.view.point_rect(self.s))


def _uncharged_done(classify, context) -> bool:
    """Whether ``classify`` settles the bit beside an arc's limit from its first box, which is not charged: the bit is
    no part of the ordinary walk and rarely matters. Anything else is left to the walk, which charges."""
    token = CURRENT_WORK.set(None)
    try:
        return classify(context) == "done"
    except PlaneNurbsNotCertified:
        return False
    finally:
        CURRENT_WORK.reset(token)


def _limit(view, s, tau, second) -> _Limit:
    sign, arc = view.sign_at(s), view.arc
    root = arc.second if second else arc.first
    if tau != int(second) or root.axis == arc.slicing:          # inside the arc, or the arc stops at the root itself
        return _Limit(view, s, sign, None, s, sign)
    out = root.hi if (arc.s1 > arc.s0) == second else root.lo
    return _Limit(view, s, sign, root, out, view.root_sign(root))


def _second_patches(curve, n, d):
    """``patches`` of ``_engine`` for the plane ``n . X = d``."""
    m, d1, _mm, _limit, _l = curve._plane_slab()
    if _proportional(n, d, m, d1):
        raise PlaneNurbsNotCertified("the second plane is the curve's own plane (coincident)")
    # Exact equality elimination (after the coincidence refusal above): with G1 = m.H - d1 W the curve's
    # generating plane function, G2' = G2 - alpha G1 for the exact rational alpha = n[p]/m[p] (p a largest
    # |m| component) is the second-plane function of n' = n - alpha m, d' = d - alpha d1. On the true section
    # G1 = 0, so G2'/W = G2/W there: roots, signs and tangential derivatives are unchanged, every enclosure
    # of the quantity on C* stays valid, and a plane parallel to the generating plane becomes the nonzero
    # constant c W (no root, no subdivision). No approximation, tolerance or tightening is involved.
    n, d = _eliminate_generating_plane(n, d, m, d1)
    g2_patches = _patches(curve.surface, n, d)
    w_patches = _patches(curve.surface, (Fraction(0),) * 3, Fraction(-1))
    return lambda arc: (g2_patches[arc.box.patch], w_patches[arc.box.patch])


def _engine(curve, n, d, classify, max_depth, patches=None):
    """Run ``classify(arc_view, s_range, x_range, world, depth, signs)`` over every arc piece of the curve
    (exact subdivision in s); ``classify`` returns "done", "split" or raises. Two arcs stop at two points beside the
    root they share; where the root lies on the other side of G2 = 0 than an arc's limit, the bit up to it is walked too.

    Returns the ``_Limit`` of the curve at t = 0 and t = 1.

    ``patches(arc) -> (g2_patch, w_patch)`` replaces the second plane ``n . X = d`` by any per-box
    polynomial (objects with ``coefficients``, ``u_range``, ``v_range``), e.g. a chart line (B1-P4c).
    """
    max_depth = depth_limit(max_depth)                          # the audit's depth limit, when active
    patches = patches or _second_patches(curve, n, d)
    pieces, count, a, b = _pieces(curve)
    examined = 0
    first = last = None
    for k, arc, tau0, tau1, s_a, s_b in pieces:
        view = _Arc(curve, arc, *patches(arc))
        # signs of h at the piece ends on C* itself (the zero at s, or the end root outside the gap):
        # the true root is not C*(s0) when s0 lies inside the gap (review B1-P4a round 2)
        start_, end_ = _limit(view, s_a, tau0, False), _limit(view, s_b, tau1, True)
        # the curve passes between the root and the arc's limit where these lie on different sides
        walks = [(s_a, s_b, start_.sign, end_.sign, ())]
        if start_.at * start_.sign < 0:
            walks.insert(0, (start_.out, s_a, start_.at, start_.sign, ()))
        # a root that two arcs share on G2 = 0, neither limit there: the curve crosses it, coming from and going to
        # ``sides`` (at the curve's own ends that is the joint's matter). Known limit: a curve that only touches there,
        # or stays on one side as far as can be decided, is not reported
        if first is not None and last.sign and start_.sign and last.side * start_.side < 0 \
                and not (last.at and start_.at):
            walks.insert(0, (start_.out, s_a, 0, start_.sign, (last.side, start_.side)))
        if end_.at * end_.sign < 0:
            walks.append((s_b, end_.out, end_.sign, end_.at, ()))
        first, last = first or start_, end_
        # depth is measured against the arc: a piece of a short sub-curve starts deep (an undecided
        # tiny piece is then reported or refused at once instead of being split as a full tree)
        stack = []
        for s_from, s_to, sign_from, sign_to, sides in reversed(walks):
            span, width = abs(arc.s1 - arc.s0), abs(s_to - s_from)
            start = 0
            while start < max_depth - 1 and width * 2 ** (start + 1) <= span:
                start += 1
            if s_from != s_a or s_to != s_b:
                context = view.beside_limit(k, count, a, b, s_from, s_to, sign_from, sign_to, start, sides)
                if _uncharged_done(classify, context):
                    continue
            stack.append((s_from, s_to, sign_from, sign_to, start, None))
        while stack:
            s_from, s_to, sign_from, sign_to, depth, parent = stack.pop()
            examined += 1
            charge_box()
            if examined > MAX_PIECES:
                raise PlaneNurbsNotCertified(f"section predicate budget of {MAX_PIECES} pieces exhausted")
            lo, hi = min(s_from, s_to), max(s_from, s_to)
            s_range, x_range = view.rectangle(lo, hi, depth, parent)
            context = _Context(view, k, count, a, b, s_from, s_to, s_range, x_range, sign_from, sign_to, depth)
            verdict = classify(context)
            if verdict == "done":
                continue
            if depth >= max_depth:
                raise PlaneNurbsNotCertified("section predicate undecided at depth (tangency or contact)")
            for fraction in (Fraction(1, 2), Fraction(1, 3), Fraction(2, 3), Fraction(1, 4), Fraction(3, 4)):
                middle = s_from + fraction * (s_to - s_from)
                sign_middle = view.sign_at(middle)
                if sign_middle != 0:
                    break
            else:
                # no decided sign (e.g. a piece on a chart line): halve (the last fraction shrank by 3/4)
                middle, sign_middle = (s_from + s_to) / 2, 0
            charge_split()
            stack.append((middle, s_to, sign_middle, sign_to, depth + 1, x_range))
            stack.append((s_from, middle, sign_from, sign_middle, depth + 1, x_range))
    return (first, last) if a < b else (last, first)


@dataclass
class _Context:
    view: _Arc
    k: int
    count: int
    a: Fraction
    b: Fraction
    s_from: Fraction
    s_to: Fraction
    s_range: tuple
    x_range: tuple
    sign_from: int
    sign_to: int
    depth: int
    sides: tuple = ()                   # at a root on G2 = 0 that two arcs share: the sides the curve crosses from, to

    def solid(self) -> bool:
        """Positive width in both directions (a degenerate rectangle is a point or an edge line where
        the curve may collapse to its end root: zero G2 there is a root, not a coincidence)."""
        return self.s_range[1] > self.s_range[0] and self.x_range[1] > self.x_range[0]

    def g2_range(self):
        return self.view.range_over(self.view.g2, self.s_range, self.x_range)

    def w_max(self):
        return self.view.range_over(self.view.w, self.s_range, self.x_range)[1]

    def world(self):
        return self.view.world(self.s_range, self.x_range)

    def taus(self):
        """The arc's own parameter, 0 to 1 from limit to limit, at s_from and s_to."""
        arc = self.view.arc
        return [(s - arc.s0) / (arc.s1 - arc.s0) for s in (self.s_from, self.s_to)]

    def beyond_limit(self) -> bool:
        """Whether this is a piece of the bit between an arc's limit and its root."""
        values = self.taus()
        return min(values) >= 1 or max(values) <= 0

    def t_exact(self):
        """Exact interval of the curve parameter for s in [s_from, s_to]."""
        values = self.taus()
        # the bit between an arc's limit and its root has no parameter of its own: the curve passes it between the
        # last parameters before the limit and the limit itself, whose point is the root
        if self.beyond_limit():
            bit = Fraction(1, 2 ** MAX_DEPTH)
            values = (1 - bit, Fraction(1)) if min(values) >= 1 else (Fraction(0), bit)
            limits = [((self.k + tau) / self.count - self.a) / (self.b - self.a) for tau in values]
            return max(Fraction(0), min(limits)), min(Fraction(1), max(limits))
        values = [((self.k + tau) / self.count - self.a) / (self.b - self.a) for tau in values]
        return min(values), max(values)

    def t_interval(self):
        """Outward double interval of the curve parameter for s in [s_from, s_to]."""
        low, high = self.t_exact()
        return max(0.0, math.nextafter(float(low), -math.inf)), min(1.0, math.nextafter(float(high), math.inf))


# ------------------------------------------------------------------ predicates


def world_end(limit) -> BoundaryEnd:
    """A ``_Limit`` with the corners of its world box."""
    return BoundaryEnd(limit.side, lambda: [tuple(map(Fraction, corner)) for u, v in limit.rects()
                                            for corner in product(*zip(*limit.view.world(*limit.view.uv(u, v))))])


def curve_limit(curve, which, n=None, d=None, patches=None) -> _Limit:
    """The curve's true end at t = ``which`` (0 or 1) as ``_engine`` returns it, without walking the curve."""
    pieces, _count, a, b = _pieces(curve)
    second = (which == 1) == (a < b)
    _k, arc, tau0, tau1, s_a, s_b = pieces[-1 if second else 0]
    view = _Arc(curve, arc, *(patches or _second_patches(curve, n, d))(arc))
    return _limit(view, s_b if second else s_a, tau1 if second else tau0, second)


def _quadratic_affine_disjoint(first, second) -> bool:
    """Prove that two exact Bernstein patches have no common real zero.

    Only a total-degree <=2 polynomial and an affine polynomial are admitted.
    Eliminate one coordinate exactly; a negative quadratic discriminant (or a
    nonzero constant) excludes every real zero, including outside the patch.
    Unsupported degrees, coefficients, contacts and crossings return False.
    """
    binomial = ((1,), (1, 1), (1, 2, 1))

    def power(rows):
        if type(rows) not in (list, tuple) or not 1 <= len(rows) <= 3:
            return None
        if any(type(row) not in (list, tuple) for row in rows):
            return None
        width = len(rows[0])
        if not 1 <= width <= 3 or any(len(row) != width for row in rows):
            return None
        if any(type(value) is not Fraction for row in rows for value in row):
            return None
        p, q = len(rows)-1, width-1
        result = {}
        for i, row in enumerate(rows):
            _cooperative_tick()
            for j, value in enumerate(row):
                for k in range(p-i+1):
                    for l in range(q-j+1):
                        key = (i+k, j+l)
                        term = (value * binomial[p][i] * binomial[p-i][k]
                                * binomial[q][j] * binomial[q-j][l] * (-1)**(k+l))
                        result[key] = result.get(key, Fraction(0)) + term
        result = {key: value for key, value in result.items() if value}
        return None if any(i+j > 2 for i, j in result) else result

    conic, affine = power(first), power(second)
    if conic is None or affine is None or any(i+j > 1 for i, j in affine):
        return False
    a, b, c = (affine.get(key, Fraction(0)) for key in ((1, 0), (0, 1), (0, 0)))
    if not b:
        if not a:
            return False
        conic = {(j, i): value for (i, j), value in conic.items()}
        a, b = b, a
    # v = slope*u + intercept is equivalent to the affine equation: b != 0.
    slope, intercept = -a/b, -c/b
    coefficients = [Fraction(0)] * 3
    for (i, j), value in conic.items():
        for k in range(j+1):
            coefficients[i+k] += value * binomial[j][k] * slope**k * intercept**(j-k)
    constant, linear, quadratic = coefficients
    if not quadratic:
        return not linear and bool(constant)
    return linear*linear - 4*quadratic*constant < 0


def section_roots(curve: PlaneNurbsCurve, n, d, *, max_depth: int = MAX_DEPTH,
                  refine: int = 40, affine_exclusion: bool = False, ends: list | None = None) -> tuple[SectionRoot, ...]:
    """Intervals containing every root of ``n . C(t) = d`` on the curve (see the module docstring);
    isolated roots are refined by exact bisection to ``refine`` halvings of their arc piece. ``ends`` receives the
    curve's ``BoundaryEnd`` at t = 0 and t = 1."""
    n = tuple(Fraction(value) for value in n)
    d = Fraction(d)
    if not any(n):
        raise PlaneNurbsNotCertified("the second plane needs a non-zero normal")
    # The engine itself runs to the ACTIVE depth limit; the classifier's closure must use the same effective
    # depth, otherwise it keeps asking to refine an isolated simple root past the depth the engine refuses at
    # (and the root is lost to an 'undecided at depth' refusal although its sign/monotonicity proof stood).
    # Every existence, monotonicity and sign proof below is unchanged, and an undecided piece at the effective
    # depth still refuses; with no active budget ``depth_limit`` returns ``max_depth`` (behaviour unchanged).
    max_depth = depth_limit(max_depth)
    found: list[SectionRoot] = []

    def classify(context: _Context) -> str:
        if affine_exclusion:
            view = context.view
            if not hasattr(view, '_affine_cut_excluded'):
                charge_box()
                view._affine_cut_excluded = _affine_quadratic_exclusion(view.g1, view.g2)
            if view._affine_cut_excluded:
                return "done"
        low, high = context.g2_range()
        if low == high == 0 and context.solid():
            raise PlaneNurbsNotCertified("the second plane contains a piece of the curve (coincident)")
        if low > 0 or high < 0:
            return "done"                                      # no root: G2 has one sign over the piece
        signs = (context.sign_from, context.sign_to)
        if 0 not in signs and context.view.monotone(context.s_range, context.x_range):
            if signs[0] != signs[1]:
                if context.depth < min(refine, max_depth - 1):
                    return "split"                              # refine the isolated root
                t_lo, t_hi = context.t_interval()
                lower, upper = context.world()
                found.append(SectionRoot(t_lo, t_hi, lower, upper, not context.beyond_limit(), (context.t_exact(),), 1))
            return "done"
        if 0 in signs and context.depth >= max_depth - 1:
            t_lo, t_hi = context.t_interval()
            lower, upper = context.world()
            passes = 1 if context.sides else None
            found.append(SectionRoot(t_lo, t_hi, lower, upper, False, (context.t_exact(),), passes))
            return "done"
        # Preserve every completed interval proof and every reduced depth gate.
        # This exact algebra is attempted only where the original default-depth
        # classifier would split and the engine would immediately refuse.
        if (max_depth == MAX_DEPTH and context.depth >= max_depth
                and _quadratic_affine_disjoint(context.view.g1, context.view.g2)):
            return "done"
        return "split"

    passed = _engine(curve, n, d, classify, max_depth)
    if ends is not None:
        ends.extend(map(world_end, passed))
    return _merged(sorted(found, key=lambda item: (item.t_lo, item.t_hi)))


def second_try(error) -> bool:
    """Whether another try may follow ``error``: a missing certificate, never a cancellation or another type."""
    return type(error) is GeometryError or isinstance(error, PlaneNurbsNotCertified)


def attempt(action, charged=lambda result: True):
    """``action()``, or ``None`` when it is falsy, not certified or out of budget: an extra attempt at a check that
    has failed.

    It runs on a Work of its own, with what is left of the budget. Success adds its work to the caller's; after a
    failure the caller's Work (counters and value caches) is as if there had been no attempt. The work not charged to
    the caller, of failed attempts and of results that ``charged`` excepts, is bounded by one more budget
    (``extra_boxes``). A nested account (``attempt_scope``: the mesher's station query) does the same, and every
    account it charges has room for the attempt; an attempt inside its attempt is counted there also when it ends in
    another error (``counts_errors``). Any other work context gets no attempts and answers as
    without them. ``action`` keeps what it learns to itself: only its result may reach the caller."""
    from .plate_joint_memory import kept_if_charged
    return kept_if_charged(lambda: _attempt(action, charged))


def _attempt(action, charged):
    """The result of ``attempt``, and whether its work was charged."""
    from collections import ChainMap
    from copy import copy
    from .section_audit import Work
    work = CURRENT_WORK.get()
    if work is None:
        try:
            return action() or None, True                       # there is no account
        except PlaneNurbsNotCertified:
            return None, False
    if type(work) is not Work:
        scope = getattr(type(work), "attempt_scope", None)
        return (None, False) if scope is None else scope(work, action, charged)
    limit = work.max_boxes
    inner = getattr(work, "is_attempt", False)                  # an attempt pays for the failed ones inside it
    spare = limit - work.boxes if inner else min(limit - work.boxes, limit - getattr(work, "extra_boxes", 0))
    if spare <= 0:
        return None, False
    own = copy(work)
    own.max_boxes, own.is_attempt = spare, True
    own.boxes = own.subdivisions = own.denied = 0
    caches = "tight_x_cache", "chart_point_cache"
    for name in caches:
        setattr(own, name, ChainMap({}, getattr(work, name)))
    counted, free = getattr(work, "counts_errors", False), True
    token = CURRENT_WORK.set(own)
    try:
        try:
            result = action() or None
            if counted:                                         # the question is part of the attempt
                free = result is None or own.denied > 0 or not charged(result)
        except PlaneNurbsNotCertified:
            result = None
        finally:
            CURRENT_WORK.reset(token)
        failed = result is None or own.denied > 0
        free = failed or (free if counted else not charged(result))
    except BaseException:
        if counted:
            work.max_boxes -= spare - own.max_boxes + min(own.boxes, own.max_boxes)
        raise
    extra = spare - own.max_boxes + (min(own.boxes, own.max_boxes) if free else 0)
    if inner:
        work.max_boxes -= extra
    else:
        work.extra_boxes = getattr(work, "extra_boxes", 0) + extra
    if failed:
        return None, False
    if not free:
        work.boxes += own.boxes
        work.subdivisions += own.subdivisions
    for name in caches:
        getattr(work, name).update(getattr(own, name).maps[0])
    return result, not free


def plain_bounds(curve, lower, upper):
    return curve.bounds(lower, upper)


def fine_bounds(curve: PlaneNurbsCurve, lower, upper):
    """``curve.bounds(lower, upper)`` with the x range of every arc narrowed by ``_Arc.mean_value_x``."""
    lows, highs = [], []
    for arc, s_range, x_range in curve._arc_rects(lower, upper):
        view = curve._graph_view(arc)
        # evaluated points are midpoints of brackets of at most 2**-60 of the box (``_arc_rects``)
        widen = Fraction(1, 2 ** 59) * (view.x_box[1] - view.x_box[0])
        low, high = view.mean_value_x(s_range, x_range)
        x_range = max(x_range[0], low - widen), min(x_range[1], high + widen)
        enclosure = curve._chart_box_enclosure(s_range, x_range, arc.slicing)
        lows.append(enclosure.lower)
        highs.append(enclosure.upper)
    return np.min(np.asarray(lows), axis=0), np.max(np.asarray(highs), axis=0)


def _root_piece(curve, n, d, interval):
    """The arc view, context builder and exact slicing ends of one exact parameter interval of the curve."""
    n, d = tuple(Fraction(value) for value in n), Fraction(d)
    m, d1, _mm, _limit, _l = curve._plane_slab()
    if _proportional(n, d, m, d1):
        raise PlaneNurbsNotCertified("the second plane is the curve's own plane (coincident)")
    n, d = _eliminate_generating_plane(n, d, m, d1)             # the same exact elimination as the engine
    arcs = curve._arcs()
    count = len(arcs)
    a, b = (Fraction(value) for value in curve.domain)
    paths = [(a + Fraction(t) * (b - a)) * count for t in interval]
    k = min(count - 1, max(0, math.floor(sum(paths) / 2)))
    if not all(k <= path <= k + 1 for path in paths):
        raise PlaneNurbsNotCertified("a root interval is not inside one arc of the section path")
    arc = arcs[k]
    view = _Arc(curve, arc, _patches(curve.surface, n, d)[arc.box.patch],
                _patches(curve.surface, (Fraction(0),) * 3, Fraction(-1))[arc.box.patch])
    ends = [arc.s0 + (path - k) * (arc.s1 - arc.s0) for path in paths]

    def context(s_from, s_to, sign_from, sign_to, depth, parent):
        s_range, x_range = view.rectangle(min(s_from, s_to), max(s_from, s_to), depth, parent)
        return _Context(view, k, count, a, b, s_from, s_to, s_range, x_range, sign_from, sign_to, depth)
    return view, context, ends, abs(arc.s1 - arc.s0)


def holds_simple_root(curve: PlaneNurbsCurve, n, d, root: SectionRoot, interval) -> bool:
    """Whether ``interval`` (exact) is a part of the isolated ``root``'s interval that holds the root itself:
    the root is the only one there, so a strict sign change of ``h`` over the part decides it."""
    if not root.isolated or len(root.exact) != 1:
        return False
    (low, high), (first, last) = root.exact[0], interval
    if not low <= first < last <= high:
        return False
    view, _context, ends, _span = _root_piece(curve, n, d, interval)
    return view.sign_at(ends[0]) * view.sign_at(ends[1]) == -1


def refine_root(curve: PlaneNurbsCurve, n, d, root: SectionRoot, accept):
    """The isolated ``root`` halved further, only as far as ``accept(root)`` needs, or ``None``.

    Nothing is decided anew: the interval already holds exactly one simple root, and every halving keeps the
    half over which ``h`` changes sign strictly (exact signs), so existence and uniqueness are inherited.
    The active depth limit bounds the halvings of this separate bisection as it bounds ``section_roots`` (never
    below ``2**-MAX_DEPTH`` of the arc); each halving charges one box and one split. An undecided sign, an
    exhausted depth or budget, or an interval that is not an isolated root returns ``None`` and charges nothing
    (``attempt``): the caller keeps its refusal."""
    return attempt(lambda: _refine_root(curve, n, d, root, accept))


def _refine_root(curve, n, d, root, accept):
    if not root.isolated or len(root.exact) != 1:
        return None
    view, context, (s_from, s_to), span = _root_piece(curve, n, d, root.exact[0])
    sign_from, sign_to = view.sign_at(s_from), view.sign_at(s_to)
    if sign_from * sign_to != -1:
        return None
    depth, parent = 0, None
    while depth < MAX_DEPTH and abs(s_to - s_from) * 2 ** (depth + 1) <= span:
        depth += 1
    for depth in range(depth + 1, min(MAX_DEPTH, depth + depth_limit(MAX_DEPTH)) + 1):
        _cooperative_tick()
        charge_box()
        charge_split()
        for fraction in (Fraction(1, 2), Fraction(1, 3), Fraction(2, 3), Fraction(1, 4), Fraction(3, 4)):
            middle = s_from + fraction * (s_to - s_from)
            sign_middle = view.sign_at(middle)
            if sign_middle:
                break
        else:
            return None
        if sign_middle == sign_from:
            s_from = middle
        else:
            s_to = middle
        piece = context(s_from, s_to, sign_from, sign_to, depth, parent)
        parent = piece.x_range
        t_lo, t_hi = piece.t_interval()
        lower, upper = piece.world()
        finer = SectionRoot(t_lo, t_hi, lower, upper, True, (piece.t_exact(),))
        if accept(finer):
            return finer
    return None


def _merged(items) -> tuple[SectionRoot, ...]:
    """Intervals whose doubles overlap are merged (union of parameters and boxes), never isolated."""
    result: list[SectionRoot] = []
    for item in items:
        if result and item.t_lo <= result[-1].t_hi:
            last = result.pop()
            # only crossings beside an arc's limit add up; other neighbours stay undecided
            known = not last.isolated and not item.isolated and None not in (last.passes, item.passes)
            item = SectionRoot(last.t_lo, max(last.t_hi, item.t_hi),
                               tuple(map(min, last.lower, item.lower)), tuple(map(max, last.upper, item.upper)),
                               False, last.exact + item.exact, last.passes + item.passes if known else None)
        result.append(item)
    return tuple(result)


def projection_monotone(curve: PlaneNurbsCurve, w, *, max_depth: int = 40):
    """``+1``/``-1``: ``w . C*(t)`` is strictly increasing/decreasing in the curve parameter ``t`` over the
    curve's domain (certified, so C* is injective there); ``None``: not certified.

    Per arc piece the sign of ``d/ds (w . S)`` along C* (``projection_sign``), turned into ``d/dt`` by the
    arc's slicing direction (``s1 - s0``) and the domain direction (``b - a``); all pieces must agree.
    """
    n = tuple(Fraction(value) for value in w)
    if not any(n):
        return None
    found: set = set()
    a, b = curve.domain
    direction = 1 if b > a else -1

    def classify(context: _Context) -> str:
        sign = context.view.projection_sign(context.s_range, context.x_range)
        if sign is None:
            return "split"
        arc = context.view.arc
        found.add(sign * (1 if arc.s1 > arc.s0 else -1) * direction)
        if len(found) > 1:
            raise PlaneNurbsNotCertified("the projection is not monotone")
        return "done"

    try:
        _engine(curve, n, Fraction(0), classify, max_depth)
    except PlaneNurbsNotCertified:
        return None
    return found.pop() if len(found) == 1 else None


def _plane_normal(curve: PlaneNurbsCurve):
    m, _d, _mm, _limit, _l = curve._plane_slab()
    return m


def _prefix_within(piece, at_start: bool, p, w, tol, bounds=plain_bounds) -> bool:
    """The part of a monotone piece next to its joint end where ``w . (P - p) <= |w| tol`` (where contacts
    with a segment departing along ``-w`` can lie) is within ``JOINT_BALL tol`` of ``p`` (review B1-P5
    round 1: monotone departure alone bounds the contacts to a slab, not to the joint ball).

    The ball is the joint's departure stretch: two branches meeting at an angle ``theta`` stay within
    ``tol`` of each other over about ``tol / sin(theta / 2)``, so the fixed ball admits departure angles
    down to about 15 degrees; flatter joints are refused (review B1-P5 round 2)."""
    wx = [Fraction(float(value)) for value in w]
    near, far = (0.0, 1.0) if at_start else (1.0, 0.0)
    reach = tol * Fraction(float(np.linalg.norm(w))) * (1 + Fraction(1, 2 ** 20))

    def corners(a, b):
        lower, upper = bounds(piece, min(a, b), max(a, b))
        return [[Fraction(lower[k] if (i >> k) & 1 == 0 else upper[k]) for k in range(3)] for i in range(8)]
    # at a joint the prefix is tiny (the curve's end sits on p): candidate prefixes of 2**-k of the piece,
    # each certified (the rest beyond, the prefix inside the joint ball), instead of a full bisection
    # the cut must sit beyond |w| tol in w yet within the ball: candidate chord lengths of 1.2-7 tol
    # (parameter fractions from the piece's chord; each candidate is certified, failure only refuses)
    chord = float(np.linalg.norm(np.asarray(piece.evaluate(far)) - np.asarray(piece.evaluate(near))))
    if not chord > 0:
        return False
    for factor in (1.2, 1.6, 2.2, 3.0, 4.0, 5.3, 7.0):
        charge_box()
        cut = near + (far - near) * min(1.0, factor * float(tol) / chord)
        # the piece is certified monotone in w away from the joint: beyond the cut its offset is at least
        # the offset at the cut, so the enclosure of that one point decides
        # contacts lie within tol of the segment, whose points have w . (Q - p) <= 0: a contact P has
        # w . (P - p) <= |w| tol (review B1-P5 round 2: projected crossings of tolerance-coplanar segments)
        beyond = min(sum(x * (c - y) for x, c, y in zip(wx, corner, p)) for corner in corners(cut, cut)) > reach
        if not beyond:
            continue
        from .section_audit import JOINT_BALL
        ball = JOINT_BALL * tol
        return all(sum((c - y) ** 2 for c, y in zip(corner, p)) <= ball * ball for corner in corners(near, cut))
    return False


def _exact_point3(point):
    return [value if type(value) is Fraction else Fraction(float(value)) for value in point]


def certify_line_section(curve: PlaneNurbsCurve, start, end, shared=(), tolerance: float = 0.0,
                         *, max_depth: int | None = None, coplanar_tolerance: float | None = None):
    """Whether the segment ``start -> end`` (in the curve's plane) and the curve intersect only within
    ``tolerance`` of the ``shared`` points: ``True``; a point of ``C*`` certified within ``tolerance``
    of the segment and farther than ``tolerance`` from every shared point (a contact the segment's
    plane crosses there): ``False``; undecided (touching, near an unshared segment end): ``None``.

    Intersections are the roots of ``h`` (signed distance to the plane through the segment, normal
    to the curve's plane) whose points lie on the segment, as the existing line-pair predicates
    decide intersection points (not proximity). A curve piece is cleared when ``G2`` has one sign
    over it (no root), when its world box lies within the tolerance of a shared point, or when the
    box projects outside the segment (``lambda`` outside [0, 1]); a monotone piece with equal end
    signs has no root. A simple root (monotone piece, opposite end signs) whose box lies entirely
    within the tolerance of the segment (exact corner distances; the distance to a segment is convex)
    and farther than the tolerance from every shared point is a contact (review B1-P4a round 2: a
    projected crossing of a segment parallel to the curve's plane is not one). A piece smaller
    than ``tolerance / 16`` that is still undecided refuses (touching at the tolerance scale). A caller's own
    ``max_depth`` (default ``MAX_DEPTH``) is the last word: no extra attempts beyond it.
    """
    extra, max_depth = max_depth is None, MAX_DEPTH if max_depth is None else max_depth
    a = _exact_point3(start)
    b = _exact_point3(end)
    e = [y - x for x, y in zip(a, b)]
    m = _plane_normal(curve)
    n = (e[1] * m[2] - e[2] * m[1], e[2] * m[0] - e[0] * m[2], e[0] * m[1] - e[1] * m[0])
    if not any(n):
        return None
    d = sum(x * y for x, y in zip(n, a))
    tol = Fraction(float(tolerance))
    # precondition: the segment lies in the curve's plane within the tolerance (review B1-P4a round 1:
    # otherwise h's roots are only projected crossings)
    _m, d1, mm, _limit, _l = curve._plane_slab()
    flat = tol if coplanar_tolerance is None else Fraction(float(coplanar_tolerance))
    if any((sum(x * y for x, y in zip(m, end_point)) - d1) ** 2 > flat * flat * mm for end_point in (a, b)):
        return None
    points = [[Fraction(float(value)) for value in point] for point in shared]
    a_shared, b_shared = a in points, b in points
    ee = sum(value * value for value in e)
    crossing = [False]
    limit = depth_limit(max_depth)                              # the depth at which the engine refuses

    def corners(lower, upper):
        return [[Fraction(lower[k] if (index >> k) & 1 == 0 else upper[k]) for k in range(3)] for index in range(8)]

    def near_shared(box):
        return any(all(sum((c - p) ** 2 for c, p in zip(corner, point)) <= tol * tol for corner in box)
                   for point in points)

    def within_segment(box):
        # every corner (hence the whole box: the distance to a segment is convex) within the tolerance
        for corner in box:
            lam = min(Fraction(1), max(Fraction(0), sum((c - x) * y for c, x, y in zip(corner, a, e)) / ee))
            if sum((c - x - lam * y) ** 2 for c, x, y in zip(corner, a, e)) > tol * tol:
                return False
        return True

    def box_distance_squared(lower, upper, point):
        return sum(max(Fraction(lo) - p, p - Fraction(hi), Fraction(0)) ** 2 for lo, hi, p in zip(lower, upper, point))

    def away_from_shared(lower, upper):
        # every point of the box farther than the tolerance from every shared point
        for point in points:
            gap = sum(max(Fraction(lo) - p, p - Fraction(hi), Fraction(0)) ** 2
                      for lo, hi, p in zip(lower, upper, point))
            if gap <= tol * tol:
                return False
        return True

    curve_ends = [_exact_point3(curve.evaluate(value)) for value in (0.0, 1.0)]

    def departs(context, bounds=plain_bounds) -> bool:
        """A piece at a curve end lying within the tolerance of a shared segment end ``p``, separating from
        the segment along ``w = unit(away_curve) - unit(away_segment)``: certified monotone in ``w``, moving
        to ``+w`` while the segment moves to ``-w`` (``w . away_segment < 0``). Intersections then only lie in
        the prefix where ``w . (P - p)`` is within ``|w| tol`` of the joint: joint contacts (B1-P5b: no
        tolerance-scale refinement, which the audit's depth limit cannot afford on metre-long curves)."""
        t_lo, t_hi = context.t_exact()
        for end_value, end_point in ((Fraction(0), curve_ends[0]), (Fraction(1), curve_ends[1])):
            if end_value not in (t_lo, t_hi):
                continue
            for p, other in ((a, b), (b, a)):
                if p not in points or sum((x - y) ** 2 for x, y in zip(end_point, p)) > tol * tol:
                    continue
                tangent = np.asarray(curve.derivative(float(end_value)), dtype=float)
                away_curve = tangent if end_value == t_lo else -tangent
                away_segment = np.asarray([float(y - x) for x, y in zip(p, other)])
                norms = float(np.linalg.norm(away_curve)), float(np.linalg.norm(away_segment))
                if not all(norms) or not all(math.isfinite(value) for value in norms):
                    continue
                w = away_curve / norms[0] - away_segment / norms[1]
                if float(np.linalg.norm(w)) <= 1e-12:
                    continue
                piece = curve.subcurve(float(t_lo), float(t_hi))
                sign = projection_monotone(piece, w)
                if sign is not None and (sign if end_value == t_lo else -sign) == 1 \
                        and float(np.dot(w, away_segment)) < 0 \
                        and _prefix_within(piece, end_value == t_lo, p, w, tol, bounds):
                    return True
        return False

    def classify(context: _Context) -> str:
        low, high = context.g2_range()
        if low == high == 0 and context.solid():
            raise PlaneNurbsNotCertified("the segment's plane contains a piece of the curve (coincident)")
        if low > 0 or high < 0:
            return "done"                                       # no root of h on this piece
        lower, upper = context.world()
        box = corners(lower, upper)
        if near_shared(box):
            return "done"
        if departs(context):
            return "done"
        lambdas = [sum((c - x) * y for c, x, y in zip(corner, a, e)) / ee for corner in box]
        # beyond an end the nearest segment point is that end: cleared only farther than the
        # tolerance from it (review B1-P4a round 3: a contact 5e-5 past the end was cleared)
        # beyond an end that is a shared joint, contacts are joint contacts (B1-P4c round 1)
        if (max(lambdas) < 0 and (a_shared or box_distance_squared(lower, upper, a) > tol * tol)) or \
                (min(lambdas) > 1 and (b_shared or box_distance_squared(lower, upper, b) > tol * tol)):
            return "done"
        signs = (context.sign_from, context.sign_to)
        if 0 not in signs and context.view.monotone(context.s_range, context.x_range):
            if signs[0] == signs[1]:
                return "done"                                   # monotone without a sign change: no root
            # (an isolated root not yet separated from the joints or the segment ends: refine)
            if away_from_shared(lower, upper) and within_segment(box):
                crossing[0] = True                              # a simple root on the segment, off the joints
                return "done"
        diameter = sum((Fraction(hi) - Fraction(lo)) ** 2 for lo, hi in zip(lower, upper))
        if tol > 0 and diameter * 256 <= tol * tol:
            raise PlaneNurbsNotCertified("line x section contact undecided at the tolerance scale")
        if extra and context.depth >= limit:
            # the engine would refuse: on a large support the piece can still be wider than the joint
            if signs[0] * signs[1] == -1 and context.view.monotone(context.s_range, context.x_range):
                # its one simple root, halved further until the root's own box is in the ball of a shared point
                t_lo, t_hi = context.t_interval()
                root = SectionRoot(t_lo, t_hi, lower, upper, True, (context.t_exact(),))
                if refine_root(curve, n, d, root, lambda finer: near_shared(corners(finer.lower, finer.upper))):
                    return "done"
            if attempt(lambda: departs(context, fine_bounds)):
                return "done"
        return "split"

    try:
        _engine(curve, n, d, classify, max_depth)
    except PlaneNurbsNotCertified:
        return False if crossing[0] else None
    return False if crossing[0] else True
