"""Where a line, spline, arc or elliptic arc comes within tolerance of a cylinder or cone face, with nothing missed.

Sampling a curve cannot show that it stays clear between two samples. Put into
the equation of a cylinder or cone, these curves give a polynomial, so the
places where they enter and leave the tolerance band around the surface are
polynomial roots, which are isolated exactly. A stretch within the band is then
cut by the real sides and holes of the face, with bounds that hold between
points, and what is left is counted: one ``CROSS`` for a passage, one
``TANGENT`` for a dip towards the surface and back, one ``TOUCH_POINT`` for a
curve end. What cannot be decided is refused, never called clear.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import atan, atan2, ceil, comb, cos, hypot, isqrt, lcm, pi, sin, sqrt, tan

import numpy as np

from . import _quadric_side_margin
from ._curve_plane_contacts import SAMPLE_STEP, _bend_bound, _rounding
from .analytic_roots import isolate_real_roots
from .curves import Arc, Spline, Straight
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import exact_cross, exact_vector
from .line_ranges import LineRange
from .predicates import IntersectionKind
from .surfaces import Cone, Cylinder


# Diagnostic of a contact left undecided.
CURVE_QUADRIC_CONTACT_REFUSED = "curve_quadric_contact_refused"
CURVE_QUADRIC_CONTACT_SAMPLED = "curve_quadric_contact_sampled_not_proved"

MAX_DEGREE = 20         # of a spline; the polynomials have twice the degree and their cost grows with it
NARROW = 16             # a radius of fewer tolerances than this is no surface to speak of
LEAVE = 1000              # an end has a contact of its own once the curve is this many tolerances off the face
SPLINE_WORK = 2500000    # ``_Sides.MOST_WORK`` for a spline on a cylinder, about 0.4 s
ROOT_BITS = 60          # a root is known to this fraction of the interval it is sought in
_BITS = 100             # irrational circle data are carried as rationals this fine


class CurveQuadricRefusal(GeometryError):
    """A contact of a curve and a cylinder or cone face that could not be settled."""


class CurveQuadricBoxRefusal(CurveQuadricRefusal):
    """The same, only because a side of the face is an intersection curve, which is known here by boxes alone.

    Contacts that the samples find next to such a side may be answered, but not as proved, and never "clear".
    """


# ---------------------------------------------------------------- polynomials, coefficients by ascending power

def _times(first, second):
    result = [Fraction(0)] * (len(first) + len(second) - 1)
    for i, a in enumerate(first):
        if a:
            for j, b in enumerate(second):
                result[i + j] += a * b
    return result


def _plus(first, second, factor=1):
    size = max(len(first), len(second))
    first, second = (list(row) + [Fraction(0)] * (size - len(row)) for row in (first, second))
    return [a + factor * b for a, b in zip(first, second)]


def _slope(polynomial):
    return [power * value for power, value in enumerate(polynomial)][1:] or [Fraction(0)]


def _at(polynomial, place):
    value = Fraction(0)
    for coefficient in reversed(polynomial):
        value = value * place + coefficient
    return value


def _roots(polynomial, lower, upper):
    """Middles of the isolated roots in a closed interval; none of a constant.

    The number of sign changes of the Bernstein coefficients is at least the number of roots inside, and equal to it
    where it is 0 or 1. All of it is integer arithmetic. Roots that will not separate go to ``isolate_real_roots``.
    """

    degree = max((power for power, value in enumerate(polynomial) if value), default=0)
    if lower >= upper or not degree:
        return []
    width, local = upper - lower, [Fraction(0)]
    for coefficient in reversed(polynomial[:degree + 1]):
        local = _plus(_times(local, (lower, width)), [coefficient])
    local = local[:degree + 1]
    common = lcm(*(value.denominator for value in local))
    power = [value.numerator * (common // value.denominator) for value in local]
    choose = [comb(degree, column) for column in range(degree + 1)]
    common = lcm(*choose)
    net = [sum(comb(row, column) * (common // choose[column]) * power[column] for column in range(row + 1))
           for row in range(degree + 1)]
    found, pending = set(), [(0, 0, net)]
    while pending:
        place, depth, net = pending.pop()
        size = 1 << depth
        if not net[0]:
            found.add(Fraction(place, size))
        if not net[-1]:
            found.add(Fraction(place + 1, size))
        signs = [value > 0 for value in net if value]
        changes = sum(one != other for one, other in zip(signs, signs[1:]))
        if not changes:
            continue
        if changes == 1 and net[0] and net[-1]:
            found.add(_bisected(power, place, depth, net[0] > 0))
            continue
        if depth == 48:
            return [(root.lower + root.upper) / 2 for root in isolate_real_roots(
                polynomial, interval=(lower, upper), tolerance=Fraction(1, 2 ** ROOT_BITS))]
        first, second, level = [net[0] << degree], [net[-1] << degree], net
        for step in range(1, degree + 1):
            level = [one + other for one, other in zip(level, level[1:])]
            first.append(level[0] << (degree - step))
            second.append(level[-1] << (degree - step))
        pending += [(2 * place, depth + 1, first), (2 * place + 1, depth + 1, second[::-1])]
    return sorted(lower + width * place for place in found)


def _bisected(power, place: int, depth: int, positive: bool) -> Fraction:
    """The one root of an integer polynomial between ``place`` and ``place + 1`` over ``2**depth``."""

    while depth < ROOT_BITS:
        place, depth = 2 * place + 1, depth + 1
        value, size = 0, 1
        for coefficient in reversed(power):
            value = value * place + coefficient * size
            size <<= depth
        if not value:
            return Fraction(place, 1 << depth)
        if (value > 0) != positive:
            place -= 1
    return Fraction(2 * place + 1, 2 << depth)


def _fine(value: Fraction, scale: Fraction) -> Fraction:
    """``value`` to within ``scale / 2**_BITS``, with a short denominator."""

    shift = _BITS - (scale.numerator.bit_length() - scale.denominator.bit_length())
    unit = Fraction(2) ** shift
    return Fraction(round(value * unit)) / unit


def _fine_root(value: Fraction) -> Fraction:
    shift = 2 * _BITS + abs(value.numerator.bit_length() - value.denominator.bit_length())
    return Fraction(isqrt(value.numerator * value.denominator << (2 * shift)), value.denominator << shift)


# ---------------------------------------------------------------- the curve

@dataclass(frozen=True, slots=True)
class _Chart:
    """A piece of the curve as ``rows / weights``, polynomials in ``s`` from ``first`` to ``last``."""

    rows: tuple          # three polynomials, one for each coordinate
    weights: list
    first: Fraction
    last: Fraction
    turn: tuple | None = None       # (centre angle, sign, start angle, sweep) of a circular piece
    ends: tuple = (0.0, 1.0)        # the curve parameters at ``first`` and ``last``

    def parameter(self, place) -> float:
        # The ends are the ends exactly: an angle taken back from its tangent is not.
        if place == self.first:
            return self.ends[0]
        if place == self.last:
            return self.ends[1]
        if self.turn is None:
            return float(place)
        centre, sign, start, sweep = self.turn
        return min(self.ends[1], max(self.ends[0], (centre + sign * 2.0 * atan(float(place)) - start) / sweep))

    def place(self, parameter: float) -> Fraction:
        if self.turn is None:
            value = Fraction(parameter)
        else:
            centre, sign, start, sweep = self.turn
            value = Fraction(tan(0.5 * sign * (start + sweep * parameter - centre)))
        return min(self.last, max(self.first, value))


def _bezier_chart(points) -> _Chart:
    from .r4_support_events import bezier_power

    power = bezier_power(tuple(points))
    return _Chart(tuple(zip(*power)), [Fraction(1)], Fraction(0), Fraction(1))


def _turning_charts(centre, across, along, start: float, sweep: float) -> list[_Chart]:
    """``centre + across cos(x) + along sin(x)`` for ``x`` from ``start`` over ``sweep``, in pieces of at most 2 rad."""

    pieces = max(1, ceil(abs(sweep) / 2.0))
    sign = 1.0 if sweep > 0.0 else -1.0
    charts = []
    for index in range(pieces):
        middle = start + sweep * (index + 0.5) / pieces
        half = atan2(sin(middle), cos(middle)) / 2.0
        flip = -1 if abs(half) > pi / 4.0 else 1
        if flip < 0:
            half -= pi / 2.0 if half > 0.0 else -pi / 2.0
        # A rational rotation next to the middle; the angle it really turns by is what counts.
        ratio = Fraction(round(tan(half) * 2 ** 30), 2 ** 30)
        middle += 2.0 * (atan(float(ratio)) - half)
        cosine, sine = flip * (1 - ratio * ratio) / (1 + ratio * ratio), flip * 2 * ratio / (1 + ratio * ratio)
        near = tuple(cosine * a + sine * b for a, b in zip(across, along))
        side = tuple(int(sign) * (cosine * b - sine * a) for a, b in zip(across, along))
        ends = [Fraction(tan(0.5 * sign * (start + sweep * (index + step) / pieces - middle))) for step in (0, 1)]
        # With s = tan(half the angle): cos = (1 - s^2) / (1 + s^2), sin = 2 s / (1 + s^2).
        rows = tuple([c + a, 2 * b, c - a] for c, a, b in zip(centre, near, side))
        charts.append(_Chart(rows, [Fraction(1), Fraction(0), Fraction(1)], *ends, (middle, sign, start, sweep),
                             (index / pieces, (index + 1) / pieces)))
    return charts


def curve_charts(model, edge) -> list[_Chart] | None:
    """The curve the stored numbers define, or ``None`` for a kind that is not handled here."""

    curve = edge.curve
    if type(curve) is Straight:
        return [_bezier_chart(exact_vector(model.vertex_position(item)) for item in (edge.start, edge.end))]
    if type(curve) is LineRange:
        return [_bezier_chart(exact_vector(curve.exact_point(end)) for end in (0, 1))]
    if type(curve) is Spline:
        points = model._spline_points(edge)  # noqa: SLF001
        return [_bezier_chart(map(exact_vector, points))] if len(points) <= MAX_DEGREE + 1 else None
    if type(curve) is EllipticArc:
        return _turning_charts(*map(exact_vector, (curve.center, curve.u_vector, curve.v_vector)),
                               float(curve.start_angle), float(curve.sweep_angle))
    if type(curve) is not Arc:
        return None
    from .curved_intersections import _exact_circumcircle

    circle = _exact_circumcircle([model.vertex_position(item) for item in (edge.start, curve.via_vertex, edge.end)])
    if circle is None:
        return None
    centre, radial, _square, axis, axis_square = circle
    scale = max(map(abs, (*centre, *radial)))
    length = _fine_root(axis_square)
    along = (value / length for value in exact_cross(axis, radial))
    return _turning_charts(*(tuple(_fine(value, scale) for value in row) for row in (centre, radial, along)),
                           0.0, float(model.arc_frame(edge.id).sweep))


# ---------------------------------------------------------------- the surface

class _Support:
    """A cylinder or cone as ``rho = r(z)``, and the polynomials of a curve chart against it."""

    def __init__(self, surface) -> None:
        self.origin, self.axis = exact_vector(surface.origin), exact_vector(surface.axis)
        self.square = sum(value * value for value in self.axis)
        if type(surface) is Cone:
            self.radius = Fraction(surface.radius_start)
            self.slope = (Fraction(surface.radius_end) - self.radius) / Fraction(surface.height)
        else:
            self.radius, self.slope = Fraction(surface.radius), Fraction(0)
        self.lean = _fine(_fine_root(1 + self.slope * self.slope), Fraction(1)) if self.slope else Fraction(1)
        axis = np.asarray([float(value) for value in self.axis])
        self.unit = axis / np.linalg.norm(axis)
        self.base = np.asarray([float(value) for value in self.origin])

    def bind(self, chart: _Chart) -> _Bound:
        weights = chart.weights
        rows = [_plus(row, weights, -start) for row, start in zip(chart.rows, self.origin)]
        height = [Fraction(0)]
        for row, value in zip(rows, self.axis):
            height = _plus(height, row, value)
        square = [Fraction(0)]
        for row in rows:
            square = _plus(square, _times(row, row))
        square = _plus(square, _times(height, height), -1 / self.square)       # rho^2 w^2
        radius = _plus([self.radius * value for value in weights], height, self.slope / self.square)    # r w
        return _Bound(chart, square, radius, _plus(square, _times(radius, radius), -1), float(self.lean))

    def radius_at(self, point) -> float:
        return float(self.radius) + float(self.slope) * float((point - self.base) @ self.unit)


@dataclass(frozen=True, slots=True)
class _Bound:
    """One chart against the surface: ``rho^2 w^2``, ``r w`` and ``(rho^2 - r^2) w^2``."""

    chart: _Chart
    square: list
    radius: list
    level: list
    lean: float

    def shifted(self, by: Fraction):
        """``rho^2 - (r + by)^2``, times ``w^2``."""

        weights = self.chart.weights
        twice = _times(_plus([2 * value for value in self.radius], weights, by), weights)
        return _plus(self.level, twice, -by)

    def state(self, out, inn, by: Fraction, place) -> int:
        """1 or -1 beyond the band outside or inside, 0 within it."""

        weight, radius = _at(self.chart.weights, place), _at(self.radius, place)
        if radius + by * weight <= 0 or _at(out, place) > 0:
            return 1
        return -1 if radius - by * weight > 0 and _at(inn, place) < 0 else 0

    def climb(self):
        """The derivative of ``rho^2 - r^2``, times ``w^3``."""

        weights = self.chart.weights
        return _plus(_times(_slope(self.level), weights), _times(self.level, _slope(weights)), -2)

    def turns(self, lower, upper):
        """Where ``rho^2 - r^2`` turns."""

        return _roots(self.climb(), lower, upper)

    def dips(self, lower, upper, by: Fraction):
        """Where ``rho - r`` can turn between two places where it is at most ``by``.

        On a cone that is not quite where ``rho^2 - r^2`` turns.
        """

        found = self.turns(lower, upper)
        if self.lean == 1.0:
            return found
        weights = self.chart.weights
        fall = _slope(weights)
        square = _plus(_times(_slope(self.square), weights), _times(self.square, fall), -2)
        radius = _plus(_times(_slope(self.radius), weights), _times(self.radius, fall), -1)
        # There (rho^2 - r^2)' is 2 (rho - r) r', so it lies between plus and minus 2 by r'. Mostly it never does.
        climb, most = self.climb(), _times(radius, weights)
        limits = [_plus(climb, most, factor * by) for factor in (-2, 2)]
        if _at(limits[0], lower) * _at(limits[1], lower) > 0 and not any(_roots(limit, lower, upper) for limit in limits):
            return found
        # rho' = r', squared: ((rho^2)')^2 = 4 rho^2 r'^2. The roots of rho' = -r' are no turns and do no harm.
        both = _plus(_times(square, square), _times(self.square, _times(radius, radius)), -4)
        return sorted({*found, *_roots(both, lower, upper)})

    def height(self, place) -> float:
        """Signed distance to the surface (to its tangent cone line, on the near side)."""

        weight = _at(self.chart.weights, place)
        rho = sqrt(max(0.0, float(_at(self.square, place) / weight ** 2)))
        reach = rho + float(_at(self.radius, place) / weight)
        if reach <= 0.0:
            return hypot(rho, reach)
        return float(_at(self.level, place) / weight ** 2) / reach / self.lean


# ---------------------------------------------------------------- the sides and holes

def _intersection_curves() -> tuple[type, ...]:
    """The curves in which a cylinder or cone face can meet another face, other than lines, arcs and ellipses."""

    from .branch_curves import BezierQuadricCurve
    from .exact_curves import CylinderIntersectionCurve
    from .quadric_curves import QuadricIntersectionCurve

    return CylinderIntersectionCurve, QuadricIntersectionCurve, BezierQuadricCurve


class _Sides:
    """The boundary of a face as chords in space that know how far the boundary leaves them.

    Rows: start (3), end (3), margin, edge, its two parameters, the margin aimed at, whether the piece of an
    intersection curve is known to be one short arc.
    """

    PIECES = 256
    BOXES = 32
    MOST_BOXES = 2000       # of smaller boxes; contacts next to an intersection curve need fewer than 1,000
    MOST_WORK = 10000000    # chords looked at, about 1 s; contacts beside a side need up to a few 100,000

    def __init__(self, model, face_id: int, support: _Support, tolerance: float) -> None:
        self.model, self.support, self.tolerance = model, support, tolerance
        self.boxes = self.others = self.work = 0
        self.most_work = self.MOST_WORK
        self.forms = {}
        face = model.faces[face_id]
        rows = []
        for loop in (face.loop, *face.holes):
            first = len(rows)
            for oriented in loop:
                pieces = self.pieces(oriented.edge)
                ends = (0.0, 1.0) if oriented.forward else (1.0, 0.0)
                rows.append(self._divided(oriented.edge, *ends, pieces))
            # Sides that do not evaluate to the same corner are joined, so that every loop is closed.
            sides = rows[first:]
            for before, after in zip(sides, sides[1:] + sides[:1]):
                if tuple(before[-1, 3:6]) != tuple(after[0, :3]):
                    rows.append(np.asarray([[*before[-1, 3:6], *after[0, :3], 0.0, -1.0, 0.0, 0.0, 0.0, 0.0]]))
        self.boxes = self.others = 0    # what every face needs does not count
        self.replace(np.vstack(rows))
        self.slack = 8.0 * float(np.finfo(float).eps) * float(np.abs(self.rows[:, :6]).max())

    def replace(self, rows) -> None:
        self.rows = rows
        self.middle = 0.5 * (rows[:, :3] + rows[:, 3:6])
        self.reach = 0.5 * np.linalg.norm(rows[:, 3:6] - rows[:, :3], axis=1) + rows[:, 6]

    def pieces(self, edge_id: int) -> int:
        curve = type(self.model.edges[edge_id].curve)
        return 1 if curve in (Straight, LineRange) else self.PIECES if curve in (Spline, Arc, EllipticArc) else self.BOXES

    def quadrics(self, edge_id: int):
        """The two quadrics an intersection curve lies on, or ``None``."""

        if edge_id not in self.forms:
            curve = self.model.edges[edge_id].curve
            self.forms[edge_id] = _quadric_side_margin.forms(curve) if type(curve) in _intersection_curves() else None
        return self.forms[edge_id]

    def _divided(self, edge_id: int, first: float, last: float, pieces: int, arc: bool = False):
        from .curved_intersections import _curve_bounds, _edge_points

        edge = self.model.edges[edge_id]
        parameters = np.linspace(first, last, pieces + 1)
        points = np.asarray(_edge_points(self.model, edge_id, parameters))
        aim = 1.0e-3 * self.tolerance
        # Pieces of one short arc of an intersection curve are such arcs themselves.
        arcs, found = np.zeros(pieces), _quadric_side_margin.margins(self.quadrics(edge_id), points) if arc else None
        if type(edge.curve) in (Straight, LineRange):
            margin = np.zeros(pieces)
        elif type(edge.curve) in (Spline, Arc, EllipticArc):
            rounding = _rounding(self.model, edge)
            margin = np.full(pieces, _bend_bound(self.model, edge) * ((last - first) / pieces) ** 2 / 8.0 + rounding)
            aim = rounding + max(aim, rounding)
        elif found is not None and np.all(np.isfinite(found[0])):
            margin, ends = found
            arcs[:] = 1.0
            aim = ends + np.maximum(aim, ends)
        else:
            # Any other curve is somewhere in its box.
            self.boxes += pieces
            self.others += 0 if type(edge.curve) in _intersection_curves() else pieces
            refusal = CurveQuadricRefusal if self.others else CurveQuadricBoxRefusal
            if self.boxes > self.MOST_BOXES:
                raise refusal("the curve runs too close along a side of the face that only has bounds")
            boxes = [_curve_bounds(self.model, edge_id, *sorted(pair)) for pair in zip(parameters, parameters[1:])]
            margin = np.asarray([np.linalg.norm(np.maximum(box.upper, np.maximum(one, other))
                                                - np.minimum(box.lower, np.minimum(one, other)))
                                 for box, one, other in zip(boxes, points, points[1:])])
            if not np.all(np.isfinite(margin)):
                raise refusal("a side of the face has no finite bounds")
            aim = np.full(pieces, 0.05 * self.tolerance)
            quadrics = self.quadrics(edge_id)
            if quadrics is not None:
                # Its box shows that a piece goes nowhere else; how the quadrics bend says how far it leaves its chord.
                balls = np.asarray([np.linalg.norm(np.maximum(np.abs(box.upper - one), np.abs(box.lower - one)))
                                    for box, one in zip(boxes, points)])
                sharp, ends = _quadric_side_margin.margins(quadrics, points, balls)
                known = np.isfinite(sharp)
                arcs[known], margin[known] = 1.0, sharp[known]
                aim[known] = (ends + np.maximum(1.0e-3 * self.tolerance, ends))[known]
        return np.column_stack((points[:-1], points[1:], margin, np.full(pieces, float(edge_id)),
                                parameters[:-1], parameters[1:], np.broadcast_to(aim, pieces), arcs))

    def near(self, one, other, off: float, limit: float) -> tuple[float, float]:
        """Bounds of the least and the greatest distance from a piece of curve to the boundary.

        The piece leaves its chord from ``one`` to ``other`` by at most ``off``. The first bound is sharp only up to
        ``limit``. The second holds because the distance to one straight chord is greatest at an end of the piece.
        """

        centre, off = 0.5 * (one + other), off + self.slack
        around = 0.5 * float(np.linalg.norm(other - one)) + off + limit
        for attempt in range(13):
            # Chords further away than this cannot matter.
            within = np.flatnonzero(np.sum((self.middle - centre) ** 2, axis=1)
                                    <= ((self.reach + around) * (1.0 + 1.0e-9) + self.slack) ** 2)
            rows = self.rows[within]
            if not len(rows):
                return np.inf, np.inf
            self.work += 2000 + len(self.rows) // 4 + len(rows)     # numpy's calls, the filter and the comparison
            if self.work > self.most_work:
                raise CurveQuadricRefusal("finding the curve's distance to the sides of the face takes too long")
            distance = _between(one, other, rows[:, :3], rows[:, 3:6])
            blocking = distance - rows[:, 6] - off <= limit
            # A side need not be known much better than the piece of the curve; that is divided next.
            enough = rows[:, 10] if around == off + limit else np.maximum(rows[:, 10], 0.25 * off)
            coarse = np.flatnonzero(blocking & (rows[:, 6] > enough))
            # A close chord that is already fine decides, whatever the others would give.
            if attempt == 12 or not len(coarse) or (
                    np.any(blocking & (rows[:, 6] <= enough)) and not np.array_equal(one, other)):
                break
            self.divide(within[coarse], enough[coarse])
        low = float(np.min(distance - rows[:, 6])) - off
        if low <= limit and not np.array_equal(one, other):
            distance = np.maximum(*(_between(end, end, rows[:, :3], rows[:, 3:6]) for end in (one, other)))
        return low, float(np.min(distance + rows[:, 6])) + off

    def divide(self, coarse, aims) -> None:
        """Divide the chords ``coarse`` until the boundary leaves them by about ``aims``."""

        parts, start = [], 0
        for row, margin in zip(coarse, aims):
            edge_id, first, last = int(self.rows[row, 7]), self.rows[row, 8], self.rows[row, 9]
            arc = bool(self.rows[row, 11])
            pieces = 8 if self.pieces(edge_id) == self.BOXES and not arc else (
                min(self.PIECES, 1 + ceil((2.0 * self.rows[row, 6] / margin) ** 0.5)))
            parts += [self.rows[start:row], self._divided(edge_id, first, last, pieces, arc)]
            start = row + 1
        self.replace(np.vstack((*parts, self.rows[start:])))
        self.work += 1000 * len(coarse) + len(self.rows)

    def clear(self, one, other, off: float, limit: float):
        """The parts of a piece of curve that are further than ``limit`` from every side, as shares of its chord.

        What lies between them is within ``2 * limit`` of a side. The piece leaves its chord by at most ``off``, no more
        than a fifth of ``limit``. ``None`` when a side is not known well enough.
        """

        centre, run, off, aim = 0.5 * (one + other), other - one, off + self.slack, 0.04 * limit
        length = float(np.linalg.norm(run))
        if not length or off > 0.21 * limit:
            return None
        around = 0.5 * length + off + 2.0 * limit
        for _attempt in range(13):
            within = np.flatnonzero(np.sum((self.middle - centre) ** 2, axis=1)
                                    <= ((self.reach + around) * (1.0 + 1.0e-9) + self.slack) ** 2)
            rows = self.rows[within]
            if not len(rows):
                return [(0.0, 1.0)]
            self.work += 2000 + len(self.rows) // 4 + len(rows)
            if self.work > self.most_work:
                raise CurveQuadricRefusal("finding the curve's distance to the sides of the face takes too long")
            close = _between(one, other, rows[:, :3], rows[:, 3:6]) - rows[:, 6] - off <= 2.0 * limit
            coarse = np.flatnonzero(close & (rows[:, 6] > aim))
            if not len(coarse):
                break
            self.divide(within[coarse], np.full(len(coarse), aim))
        else:
            return None
        rows = rows[close]
        # Within this of a chord the curve is within twice the limit of the side; further away, beyond the limit.
        first, last = _along(one, run, rows[:, :3], rows[:, 3:6], 2.0 * limit - rows[:, 6] - off)
        parts, reached = [], 0.0
        for index in np.argsort(first):
            if first[index] > last[index]:
                continue
            if first[index] > reached + 1.0e-9:
                parts.append((reached, min(1.0, float(first[index]))))
            reached = max(reached, float(last[index]))
            if reached >= 1.0:
                return parts
        return parts + [(reached, 1.0)]

    def surround(self, point) -> bool:
        """Whether the foot on the surface of a point within the band lies in the material.

        Counts the boundary along the ruling through the foot, in the direction in which the surface widens, so away
        from the tip of a cone. That needs no angle and has no seam: a ruling that is traversed twice counts twice.
        The boundary must be further from the point than from its chords and than the point is from the surface; then
        the chords can take the place of the boundary without one of them passing the foot.
        """

        support, slope = self.support, float(self.support.slope)
        here = point - support.base
        height = float(here @ support.unit)
        outward = here - height * support.unit
        length = float(np.linalg.norm(outward))
        if not length:
            return False            # the tip of the cone: a face that comes near it is refused earlier
        outward = outward / length
        ruling = support.unit + slope * outward
        if slope < 0.0:
            ruling = -ruling
        across = np.cross(support.unit, outward)
        first, last = self.rows[:, :3] - point, self.rows[:, 3:6] - point
        one, other = first @ across, last @ across
        spans = (one > 0.0) != (other > 0.0)
        first, last = first[spans], last[spans]
        share = (one[spans] / (one[spans] - other[spans]))[:, None]
        crossing = first + share * (last - first)
        # The foot is square to the ruling from the point.
        return bool(np.count_nonzero((crossing @ outward > -length) & (crossing @ ruling > 0.0)) % 2)

    def least_radius(self) -> float:
        """At most the smallest radius of the support along the face."""

        heights = np.concatenate(((self.rows[:, :3] - self.support.base) @ self.support.unit,
                                  (self.rows[:, 3:6] - self.support.base) @ self.support.unit))
        margin = float(self.rows[:, 6].max())
        slope = float(self.support.slope)
        return float(self.support.radius) + min(slope * (float(heights.min()) - margin),
                                                slope * (float(heights.max()) + margin))


def _along(one, run, starts, ends, reach):
    """From where to where ``one + share * run`` is within ``reach`` of each segment: one interval, as they are convex."""

    def within(square, half, rest):
        # square * s^2 + 2 * half * s + rest <= 0
        under = half * half - square * rest
        root = np.sqrt(np.maximum(under, 0.0))
        lone = square <= 1.0e-30 * float(run @ run)
        safe = np.where(lone, 1.0, square)
        none = np.where(lone, rest > 0.0, under < 0.0)
        first = np.where(none, np.inf, np.where(lone, -np.inf, (-half - root) / safe))
        return first, np.where(none, -np.inf, np.where(lone, np.inf, (-half + root) / safe))

    side = ends - starts
    length = np.linalg.norm(side, axis=1)
    axis = side / np.where(length > 0.0, length, 1.0)[:, None]
    first, last = np.full(len(starts), np.inf), np.full(len(starts), -np.inf)
    for corner in (starts, ends):
        away = one - corner
        low, high = within(np.full(len(starts), float(run @ run)), away @ run,
                           np.sum(away * away, axis=1) - reach * reach)
        first, last = np.minimum(first, low), np.maximum(last, high)
    # Between the corners: within reach of the endless line, and not past either end of the segment.
    away = one - starts
    at, step = np.sum(away * axis, axis=1), axis @ run
    across, turn = away - at[:, None] * axis, run - step[:, None] * axis
    low, high = within(np.sum(turn * turn, axis=1), np.sum(across * turn, axis=1),
                       np.sum(across * across, axis=1) - reach * reach)
    level = np.abs(step) <= 1.0e-15 * float(np.linalg.norm(run))
    safe = np.where(level, 1.0, step)
    enter, leave = -at / safe, (length - at) / safe
    enter, leave = np.minimum(enter, leave), np.maximum(enter, leave)
    beside = (at >= 0.0) & (at <= length)
    low = np.maximum(low, np.where(level, np.where(beside, -np.inf, np.inf), enter))
    high = np.minimum(high, np.where(level, np.where(beside, np.inf, -np.inf), leave))
    found = (low <= high) & (reach > 0.0) & (length > 0.0)
    first, last = np.where(found, np.minimum(first, low), first), np.where(found, np.maximum(last, high), last)
    return np.where(reach > 0.0, first, np.inf), np.where(reach > 0.0, last, -np.inf)


def _between(one, other, starts, ends):
    """Distances from one segment to many; a segment may be a point."""

    def to_segments(points, first, last):
        run, away = last - first, points - first
        square = np.sum(run * run, axis=-1)
        along = np.clip(np.sum(away * run, axis=-1) / np.where(square > 0.0, square, 1.0), 0.0, 1.0)
        return np.linalg.norm(away - along[..., None] * run, axis=-1)

    result = to_segments(one, starts, ends)
    if np.array_equal(one, other):
        return result
    result = np.minimum.reduce((result, to_segments(other, starts, ends), to_segments(starts, one, other),
                                to_segments(ends, one, other)))
    # The closest points can both be inside their segments.
    run, side, away = other - one, ends - starts, starts - one
    normal = np.cross(run, side)
    square = np.sum(normal * normal, axis=1)
    safe = np.where(square > 0.0, square, 1.0)
    first = np.sum(np.cross(away, side) * normal, axis=1) / safe
    second = np.sum(np.cross(away, run) * normal, axis=1) / safe
    inner = (square > 0.0) & (first > 0.0) & (first < 1.0) & (second > 0.0) & (second < 1.0)
    return np.where(inner, np.minimum(result, np.abs(np.sum(away * normal, axis=1)) / np.sqrt(safe)), result)


# ---------------------------------------------------------------- the contacts

@dataclass(frozen=True, slots=True)
class QuadricContact:
    """One contact, between ``lower`` and ``upper`` where a sample of it can lie.

    ``at_side`` says that its foot on the surface is within tolerance of a side of the face; it is known for a spline
    on a cylinder only.
    """

    kind: IntersectionKind
    parameter: float
    lower: float
    upper: float
    at_side: bool = False


@dataclass(frozen=True, slots=True)
class QuadricContacts:
    """``contacts`` in parameter order; ``separation`` is a proved distance beyond the tolerance when there is none.

    ``taken`` are the parameter ranges these contacts account for: every part of the curve within tolerance of the
    face, and from an end that touches it as far as what it meets belongs to that end, at most one sample step.
    """

    contacts: tuple[QuadricContact, ...]
    separation: float = 0.0
    taken: tuple[tuple[float, float], ...] = ()


INSIDE, NEAR, BESIDE = "inside", "near a side", "beside"


def quadric_contacts(model, edge_id: int, face_id: int, tolerance: float) -> QuadricContacts | None:
    """Every contact of a curve and a cylinder or cone face, or ``None`` for a pair of another kind."""

    surface, edge = model.faces[face_id].surface, model.edges[edge_id]
    if type(surface) not in (Cylinder, Cone):
        return None
    charts = curve_charts(model, edge)
    if charts is None:
        return None
    return _Query(model, edge, face_id, surface, charts, tolerance).answer()


class _Query:
    def __init__(self, model, edge, face_id: int, surface, charts, tolerance: float) -> None:
        self.model, self.edge, self.face_id, self.tolerance = model, edge, face_id, tolerance
        straight = type(edge.curve) in (Straight, LineRange)
        # The evaluated curve is this close to the one treated here.
        self.rounding = _rounding(model, edge) if not straight else 4.0 * float(np.finfo(float).eps) * max(
            float(np.abs(model.vertex_position(item)).max()) for item in (edge.start, edge.end))
        self.bend = 0.0 if straight else _bend_bound(model, edge)
        self.support = _Support(surface)
        self.bounds = [self.support.bind(chart) for chart in charts]
        self.starts = [bound.chart.parameter(bound.chart.first) for bound in self.bounds]
        self.band = tolerance + self.rounding
        self.sides = None

    def point(self, parameter: float):
        from .curved_intersections import _edge_points

        return np.asarray(_edge_points(self.model, self.edge.id, (parameter,))[0])

    def height(self, parameter: float) -> float:
        index = max(0, sum(start <= parameter for start in self.starts) - 1)
        bound = self.bounds[index]
        return bound.height(bound.chart.place(parameter))

    def answer(self) -> QuadricContacts:
        stretches = self.stretches()
        if not stretches:
            return QuadricContacts((), max(0.0, self.clearance() - self.tolerance))
        self.sides = _Sides(self.model, self.face_id, self.support, self.tolerance)
        spline_on_cylinder = type(self.edge.curve) is Spline and not self.support.slope
        if spline_on_cylinder:
            self.sides.most_work = SPLINE_WORK
        self.refuse_near_tip()
        groups = [(stretch, *group) for stretch in stretches for group in self.groups(stretch)]
        if not groups:
            return QuadricContacts(())
        ends = {end: self.belongs(end, groups) for end in (0.0, 1.0)
                if any(lower <= end <= upper for _stretch, lower, upper, _inside in groups) and self.reaches(end)}
        found = [QuadricContact(IntersectionKind.TOUCH_POINT, end, end, end) for end in ends]
        for stretch, lower, upper, inside in groups:
            found.extend(self.events(stretch, lower, upper, inside, ends))
        if self.rounding > 0.01 * self.tolerance and any(
                item.kind is not IntersectionKind.CROSS
                and abs(self.height(item.parameter)) > self.tolerance - self.rounding for item in found):
            raise CurveQuadricRefusal("the curve's own rounding hides whether it comes within the tolerance")
        if spline_on_cylinder:
            found = [item if item.parameter in ends else replace(item, at_side=self.at_side(item.parameter))
                     for item in found]
        taken = [(lower, upper) for _stretch, lower, upper, _inside in groups]
        taken += [(max(0.0, end - far), min(1.0, end + far)) for end, far in ends.items()]
        return QuadricContacts(tuple(sorted(found, key=lambda item: item.parameter)), taken=tuple(taken))

    # ---- where the curve is within tolerance of the endless surface

    def stretches(self):
        """``[(chart, first place, last place), ...]`` for every stretch within the band."""

        by = Fraction(self.band) * self.support.lean
        result, before = [], None
        for index, bound in enumerate(self.bounds):
            chart = bound.chart
            out, inn = bound.shifted(by), bound.shifted(-by)
            cuts = sorted({*_roots(out, chart.first, chart.last), *_roots(inn, chart.first, chart.last)})
            for lower, upper in zip([chart.first, *cuts], [*cuts, chart.last]):
                if lower == upper:
                    continue
                state = bound.state(out, inn, by, (lower + upper) / 2)
                if state == 0:
                    if before == 0:
                        last = result[-1]
                        if last[-1][0] == index:
                            last[-1] = (index, last[-1][1], upper)
                        else:
                            last.append((index, lower, upper))
                    else:
                        result.append([(index, lower, upper)])
                elif before == -state:
                    raise CurveQuadricRefusal("a passage through the surface is narrower than its isolated roots")
                before = state
        return result

    def clearance(self) -> float:
        """At most the distance from the whole curve to the endless surface."""

        least, reach = np.inf, 0.0
        for bound in self.bounds:
            chart = bound.chart
            places = [chart.first, *bound.turns(chart.first, chart.last), chart.last]
            if not self.support.slope:
                least = min(least, *(abs(bound.height(place)) for place in places))
                continue
            # rho^2 - r^2 runs one way between its turns; divided by at most rho + |r| it bounds the distance.
            levels = [float(_at(bound.level, place) / _at(chart.weights, place) ** 2) for place in places]
            if min(levels) * max(levels) <= 0.0:
                return 0.0                      # it passes through the other half of the double cone
            least = min(least, *map(abs, levels))
        if self.support.slope:
            from .curved_intersections import _curve_bounds

            box = _curve_bounds(self.model, self.edge.id, 0.0, 1.0)
            far = float(np.linalg.norm(np.maximum(np.abs(box.lower - self.support.base),
                                                  np.abs(box.upper - self.support.base))))
            reach = far + float(self.support.radius) + abs(float(self.support.slope)) * far
            least = least / reach / float(self.support.lean)
        return max(0.0, float(least) * (1.0 - 1.0e-12) - self.rounding)

    def refuse_near_tip(self) -> None:
        narrow = NARROW * self.band * float(self.support.lean)
        if self.sides.least_radius() >= narrow:
            return
        if not self.support.slope:
            raise CurveQuadricRefusal("the cylinder's radius is too close to the tolerance")
        # The surface is that narrow only this close to its tip.
        away = Fraction(2.0 * narrow * float(self.support.lean)) / abs(self.support.slope)
        tip = [start - axis * self.support.radius / self.support.slope
               for start, axis in zip(self.support.origin, self.support.axis)]
        for bound in self.bounds:
            chart = bound.chart
            square = [Fraction(0)]
            for row, value in zip(chart.rows, tip):
                offset = _plus(row, chart.weights, -value)
                square = _plus(square, _times(offset, offset))
            square = _plus(square, _times(chart.weights, chart.weights), -away * away)
            if _at(square, chart.first) <= 0 or _roots(square, chart.first, chart.last):
                raise CurveQuadricRefusal("the curve comes too close to the tip of the cone")

    # ---- what of it lies over the material

    def label(self, lower: float, upper: float) -> str | None:
        """Where a piece of the curve lies, or ``None`` when it must be divided to tell."""

        one, other = self.point(lower), self.point(upper)
        off = self.bend * (upper - lower) ** 2 / 8.0 + self.rounding
        low, high = self.sides.near(one, other, off, self.band)
        if low > self.band:
            return INSIDE if self.sides.surround(one) else BESIDE
        if high <= self.band or float(np.linalg.norm(other - one)) + off <= 0.125 * self.tolerance or not lower < 0.5 * (lower + upper) < upper:
            return NEAR
        return None

    def groups(self, stretch):
        """``(lower, upper, inside)`` of the parts of a stretch that are not clearly beside the material.

        ``inside`` lists the pieces of it that are clearly inside, more than the tolerance from every side.
        """

        first, last = (self.bounds[index].chart.parameter(place)
                       for index, place in ((stretch[0][0], stretch[0][1]), (stretch[-1][0], stretch[-1][2])))
        pending, result, count = [(first, last)], [], 0
        current = None
        while pending:
            count += 1
            if count > 2000:
                raise CurveQuadricRefusal("the curve runs too close along a side of the face")
            lower, upper = pending.pop()
            label = self.label(lower, upper)
            if label is None:
                middle = 0.5 * (lower + upper)
                pending += [(middle, upper), (lower, middle)]
            elif label is BESIDE:
                current = None
            else:
                if current is None:
                    current = [lower, upper, []]
                    result.append(current)
                current[1] = upper
                if label is INSIDE:
                    current[2].append((lower, upper))
        return [tuple(group) for group in result]

    def reaches(self, parameter: float) -> bool:
        """Whether a point of the curve within the band is within tolerance of the closed material."""

        point = self.point(parameter)
        low, high = self.sides.near(point, point, self.rounding, self.band)
        if high <= self.band:
            return True
        if low > self.band:
            return self.sides.surround(point)
        raise CurveQuadricRefusal("a contact is too close to the tolerance from a side of the face")

    def at_side(self, parameter: float) -> bool:
        """Whether the foot on the cylinder of a contact is within tolerance of a side."""

        away = self.point(parameter) - self.support.base
        out = away - (away @ self.support.unit) * self.support.unit
        foot = self.support.base + (away - out) + out * (float(self.support.radius) / float(np.linalg.norm(out)))
        return self.sides.near(foot, foot, self.rounding, self.band)[1] <= self.band

    def belongs(self, end: float, groups) -> float:
        """How far from a touching end, in the curve's parameter, the contact of that end goes.

        An arc with rounded coordinates that ends along the face dips through it and returns next to its end. That is
        one contact: the curve stays within ``LEAVE`` tolerances of the face. Coordinates rounded to ``q`` give a dip of
        about ``q^2 / (2 radius)``, 5e-6 for 1 mm and a radius of 0.1 m. A curve that goes further away, as through a
        pipe to its far wall, meets the face again there.
        """

        leave = max(2.0 * self.band, min(LEAVE * self.tolerance, 0.01 * self.sides.least_radius()))
        by, far = Fraction(leave) * self.support.lean, SAMPLE_STEP
        window = (0.0, SAMPLE_STEP) if end == 0.0 else (1.0 - SAMPLE_STEP, 1.0)
        for bound in self.bounds:
            chart = bound.chart
            lower, upper = max(window[0], chart.ends[0]), min(window[1], chart.ends[1])
            if lower < upper:
                for limit in (bound.shifted(by), bound.shifted(-by)):
                    far = min(far, *(abs(chart.parameter(place) - end)
                                     for place in _roots(limit, chart.place(lower), chart.place(upper))), SAMPLE_STEP)
        # Beside a side, or over a hole, it leaves the face without leaving the surface.
        parts = [(lower, upper) for _stretch, lower, upper, _inside in groups]
        if end:
            parts = [(1.0 - upper, 1.0 - lower) for lower, upper in reversed(parts)]
        for (_, last), (first, _) in zip(parts, parts[1:]):
            if first >= far:
                break
            if not self.stays(*sorted(abs(end - place) for place in (last, first)), leave):
                return 0.5 * (last + first)
        return far

    def stays(self, first: float, last: float, limit: float) -> bool:
        """Whether a piece within ``limit`` of the surface is known to stay that close to the material too.

        Over the material it does. Beside it, or over a hole, its distance to the nearest side counts: up to ``limit``
        it stays, beyond twice that it leaves. A piece that would need too many chords is taken to leave: then its next
        contact is reported. When the sides themselves take too long, there is no answer for the curve at all.
        """

        # The curve leaves its chords by no more than this; the sides may lie off the surface by the tolerance.
        pieces = 1 + ceil(sqrt(self.bend / limit) * (last - first))
        if self.rounding > 0.075 * limit or pieces > 500:
            return False
        places = [first + (last - first) * index / pieces for index in range(pieces)] + [last]
        for lower, upper in zip(places, places[1:]):
            off = self.bend * (upper - lower) ** 2 / 8.0 + self.rounding
            parts = self.sides.clear(self.point(lower), self.point(upper), off, limit)
            if parts is None:
                return False
            # No side is as close to such a part as the surface is, so its whole foot is on one side of them all.
            if not all(self.sides.surround(self.point(lower + 0.5 * (one + other) * (upper - lower)))
                       for one, other in parts):
                return False
        return True

    # ---- what happens there

    def events(self, stretch, lower: float, upper: float, inside, ends) -> list[QuadricContact]:
        """The passages and dips of one part of a stretch, without what a touching end of the curve takes."""

        start, stop = lower, upper
        if 0.0 in ends:
            start = max(start, ends[0.0])
        if 1.0 in ends:
            stop = min(stop, 1.0 - ends[1.0])
        if start >= stop:
            return []
        turns, passages, by = [], [], Fraction(self.band) * self.support.lean
        for (before, _first, end), (after, begin, _last) in zip(stretch, stretch[1:]):
            # A turn or a passage at the joint of two pieces can be found in both or in neither.
            before, after = self.bounds[before], self.bounds[after]
            joint = after.chart.parameter(begin)
            if start < joint < stop:
                turns.append((joint, after.height(begin)))
                if _at(before.level, end) * _at(after.level, begin) <= 0:
                    passages.append(joint)
        for index, first, last in stretch:
            bound = self.bounds[index]
            for place in bound.dips(first, last, by):
                parameter = bound.chart.parameter(place)
                if start < parameter < stop:
                    turns.append((parameter, bound.height(place)))
            passages += [value for value in map(bound.chart.parameter, _roots(bound.level, first, last))
                         if start <= value <= stop]
        # Far from the origin the evaluated curve may lie this much to either side of the one treated here.
        shift = self.rounding if self.rounding > 0.01 * self.tolerance else 0.0
        zero = 1.0e-6 * self.tolerance
        heights = [(start, self.height(start)), *sorted(turns), (stop, self.height(stop))]
        path = _simple(heights, zero)
        found = _events(path, sorted(passages), zero)
        if shift:
            if any(abs(value) > self.tolerance - shift for _place, value in path[1:-1]):
                # Whether it leaves the tolerance at this turn decides how much of the curve is one contact.
                raise CurveQuadricRefusal("the curve's own rounding hides whether it comes within the tolerance")
            clean = len(path) == 2 and path[0][1] * path[1][1] < 0.0
            others = [[(at, value + by) for at, value in path] for by in (-shift, shift)] + [_simple(heights, 2.0 * shift)]
            if shift > 0.125 * self.tolerance and not clean or any(
                    [item.kind for item in found] != [item.kind for item in _events(other, None, zero)]
                    for other in others):
                raise CurveQuadricRefusal("the curve's own rounding hides what it does at the surface")
        if not found:
            if (start, stop) != (lower, upper):
                return []
            if not inside:
                raise CurveQuadricRefusal("the curve reaches only the edge of the face, within the tolerance")
            # The curve passes through the surface beside the face and only grazes the face itself.
            nearest = min((place for piece in inside for place in piece), key=lambda place: abs(self.height(place)))
            return [QuadricContact(IntersectionKind.TANGENT, nearest, start, stop)]
        for contact in found:
            if any(one <= contact.parameter <= other for one, other in inside):
                continue
            if not self.reaches(contact.parameter):
                raise CurveQuadricRefusal("the curve passes the surface beside the face, within the tolerance of a side")
        return found


def _simple(path, zero: float):
    """``path`` without the turns that rise or fall by no more than ``zero``, and without points that are no turn."""

    path = list(path)
    while True:
        for index in range(1, len(path) - 1):
            before, here, after = (path[place][1] for place in (index - 1, index, index + 1))
            if min(before, after) <= here <= max(before, after):
                del path[index]
                break
        else:
            steps = [(abs(path[index][1] - path[index + 1][1]), index) for index in range(1, len(path) - 2)]
            if not steps or min(steps)[0] > zero:
                return path
            index = min(steps)[1]
            del path[index:index + 2]


def _events(path, passages, zero: float) -> list[QuadricContact]:
    """Passages and dips along ``path``, the signed heights at its ends and turns.

    A path that ends on the side it began has one touch for each dip towards the surface, also where the dip goes
    through it by less than the tolerance. A path that ends on the other side has every passage, and a touch for each
    turn that stops short of one. Without ``passages`` only the kinds are right.
    """

    at = [item[0] for item in path]
    level = [0.0 if abs(item[1]) <= zero else item[1] for item in path]
    off = [index for index, value in enumerate(level) if value]
    cross, tangent = IntersectionKind.CROSS, IntersectionKind.TANGENT
    if not off:
        middle = len(path) // 2
        return [QuadricContact(tangent, at[middle] if len(path) > 2 else 0.5 * (at[0] + at[-1]), at[0], at[-1])]
    if level[off[0]] * level[off[-1]] > 0.0:
        side = 1.0 if level[off[0]] > 0.0 else -1.0
        raised = [side * item[1] for item in path]
        dips = [index for index in range(1, len(path) - 1) if raised[index - 1] > raised[index] < raised[index + 1]]
        parts = [max(range(one, other + 1), key=raised.__getitem__) for one, other in zip(dips, dips[1:])]
        bounds = [at[0], *(at[index] for index in parts), at[-1]]
        return [QuadricContact(tangent, at[index], one, other) for one, index, other in zip(bounds, dips, bounds[1:])]
    found = []
    for place, (one, other) in enumerate(zip(off, off[1:])):
        if level[one] * level[other] < 0.0:
            between = [value for value in passages if at[one] <= value <= at[other]] if passages is not None else [at[one]]
            if other > one + 1:
                crossing = at[one + 1]          # it turns on the surface itself, and goes on
            elif between:
                crossing = between[len(between) // 2]
            else:
                raise CurveQuadricRefusal("a passage through the surface has no isolated root")
            found.append(QuadricContact(cross, crossing, at[one], at[other]))
        elif other > one + 1:
            found.append(QuadricContact(tangent, at[one + 1], at[one], at[other]))
        after = off[place + 2] if place + 2 < len(off) else None
        if after is not None and level[one] * level[other] > 0.0 < level[other] * level[after] and (
                abs(level[one]) > abs(level[other]) < abs(level[after])):
            found.append(QuadricContact(tangent, at[other], at[one], at[after]))
    return found
