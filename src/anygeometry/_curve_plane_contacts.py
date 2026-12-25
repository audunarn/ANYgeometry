"""Where a spline, arc or elliptic arc comes within tolerance of a plane, with nothing missed.

The curve/face query samples the curve, which cannot show that it stays clear
between two samples. Against a plane it can be decided: the height above the
plane is a polynomial for a Bezier spline and ``c + a cos + b sin`` for an arc,
so its turning points are known and it is monotone between them. The stored
numbers are read as exact rationals. A turning point that cannot be told apart
from the tolerance counts as a contact, never as clearance.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from heapq import heappop, heappush
from math import atan2, ceil, comb, cos, floor, nextafter, pi, sin

import numpy as np

from .analytic_roots import isolate_real_roots
from .curves import Arc, Spline, Straight
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import exact_cross, exact_dot, exact_vector
from .line_ranges import LineRange
from .surfaces import CoonsSurface, Plane


# Diagnostics of a curve/face or member/material answer: a proved touch of a flat face; a contact left undecided.
CURVE_TOUCHES_FLAT_FACE = "curve_touches_flat_face"
CURVE_PLANE_CONTACT_REFUSED = "curve_plane_contact_refused"
# A contact with a flat face that exact predicates do not see: the planner may not place it, so connecting checks that.
PLATE_CONTACT_WITHIN_TOLERANCE = "plate_contact_within_tolerance"

# The curve/face query samples a curve at 257 even parameters.
SAMPLE_STEP = 1.0 / 256.0


class CurveTouchRefusal(GeometryError):
    """A contact of a curve and a flat face that could not be settled."""


@dataclass(frozen=True, slots=True)
class PlaneContact:
    """One stretch of the curve that reaches the plane.

    ``lower`` and ``upper`` are the nearest turning points or ends outside the
    tolerance (0 or 1 when the stretch runs to the curve's end), or the turning
    point that parts two contacts of one stretch within tolerance. ``crossing``
    says that they lie on opposite sides. ``parameter`` is the turning point or
    end nearest the plane, ``None`` when only a crossing between ``lower`` and
    ``upper`` is known. ``at_end`` says that a curve end is within tolerance;
    ``dips`` are then the turning points of that stretch. ``alone`` marks one of
    several contacts of a stretch, which share their bounds.
    """

    lower: float
    upper: float
    crossing: bool
    parameter: float | None
    at_end: bool
    least: float = 0.0      # no point of the stretch is nearer the plane than this
    alone: bool = False
    dips: tuple[float, ...] = ()


def _root(value: Fraction) -> tuple[Fraction, Fraction]:
    """Rationals around the square root, relative width about 1e-15."""

    if value <= 0:
        return Fraction(0), Fraction(0)
    # float() of a tiny or huge rational would lose it, so scale by a power of four first.
    shift = (value.numerator.bit_length() - value.denominator.bit_length()) // 2
    scale = Fraction(4) ** shift
    near = float(value / scale) ** 0.5
    low, high = Fraction(near) * Fraction(2) ** shift, Fraction(near) * Fraction(2) ** shift
    slack = Fraction(1, 2 ** 51)
    low, high = low * (1 - slack), high * (1 + slack)
    assert low * low <= value <= high * high
    return low, high


def _spline_heights(points, normal, origin):
    """Turning points of the height polynomial: ``(parameter, height, error)``."""

    offset = exact_dot(normal, origin)
    controls = [exact_dot(normal, exact_vector(point)) - offset for point in points]
    steps = [after - before for before, after in zip(controls, controls[1:])]
    found = [(0.0, controls[0], Fraction(0))]
    if any(step > 0 for step in steps) and any(step < 0 for step in steps):
        degree = len(steps)
        power = [sum((-1) ** (row - column) * comb(degree - 1, row) * comb(row, column) * steps[column]
                     for column in range(row + 1)) for row in range(degree)]
        bend = degree * (degree - 1) * max(abs(after - before) for before, after in zip(steps, steps[1:]))
        for root in isolate_real_roots(power, interval=(0, 1)):
            middle, width = (root.lower + root.upper) / 2, root.upper - root.lower
            if not 0 < middle < 1:
                continue
            level = controls
            while len(level) > 1:
                level = [(1 - middle) * before + middle * after for before, after in zip(level, level[1:])]
            found.append((float(middle), level[0], bend * width * width / 8))
    found.append((1.0, controls[-1], Fraction(0)))
    return found


def _harmonic_heights(constant, cosine, sine_factor, sine_square, start, sweep, first, last):
    """The same for ``constant + cosine cos(x) + sine sin(x)`` with ``sine = sine_factor sqrt(sine_square)``."""

    low, high = _root(cosine * cosine + sine_factor * sine_factor * sine_square)
    # The evaluated angle is itself rounded, so a large start angle moves the evaluated heights.
    rounding = high * Fraction(abs(start) + abs(sweep)) / 2 ** 50
    reach, error = (low + high) / 2, (high - low) / 2 + rounding
    scale = max(abs(cosine), high, Fraction(1, 2 ** 900))
    phase = atan2(float(sine_factor * _root(sine_square)[1] / scale), float(cosine / scale))
    bottom, top = sorted((start, start + sweep))
    turning = []
    for index in range(ceil((bottom - phase) / pi), floor((top - phase) / pi) + 1):
        parameter = (phase + index * pi - start) / sweep
        if 0.0 < parameter < 1.0:
            turning.append((parameter, constant + (reach if index % 2 == 0 else -reach), error))
    return [(0.0, first, rounding), *sorted(turning), (1.0, last, rounding)]


def _sweep(model, edge) -> float:
    arc = _close_arc(model, edge)
    return float(model.arc_frame(edge.id).sweep) if arc is None else arc[3]


def _radius(model, edge) -> float:
    arc = _close_arc(model, edge)
    return float(model.arc_frame(edge.id).radius) if arc is None else float(np.linalg.norm(arc[1]))


def _harmonic(model, edge, normal, origin, own=False):
    """The arguments of ``_harmonic_heights`` for an arc or elliptic arc, ``None`` for a straight one."""

    def height(point):
        return exact_dot(normal, exact_vector(point)) - exact_dot(normal, origin)

    curve = edge.curve
    if type(curve) is Arc:
        from .curved_intersections import _exact_circumcircle

        points = [model.vertex_position(item) for item in (edge.start, curve.via_vertex, edge.end)]
        circle = _exact_circumcircle(points)
        if circle is None:
            return None
        centre, radial, _radius_square, axis, axis_square = circle
        return (height(centre), exact_dot(normal, radial), exact_dot(normal, exact_cross(axis, radial)),
                1 / axis_square, 0.0, _sweep(model, edge) if own else float(model.arc_frame(edge.id).sweep),
                height(points[0]), height(points[2]))
    # Evaluation reads the stored angles, so a reversed copy needs nothing more.
    first, last = curve.evaluate((0.0, 1.0))
    return (height(curve.center), exact_dot(normal, exact_vector(curve.u_vector)),
            exact_dot(normal, exact_vector(curve.v_vector)), Fraction(1),
            float(curve.start_angle), float(curve.sweep_angle), height(first), height(last))


def _controls(model, edge):
    """The Bezier points of a spline or a straight line, ``None`` for another curve."""

    if type(edge.curve) is Straight:
        return [model.vertex_position(vertex) for vertex in (edge.start, edge.end)]
    return model._spline_points(edge) if type(edge.curve) is Spline else None  # noqa: SLF001


def _heights(model, edge, normal, origin, own=False):
    controls = _controls(model, edge)
    if controls is not None:
        return _spline_heights(controls, normal, origin)
    if type(edge.curve) in (Arc, EllipticArc):
        terms = _harmonic(model, edge, normal, origin, own)
        return None if terms is None else _harmonic_heights(*terms)
    return None


def _distance_along(model, edge, normal, origin, *, own: bool = False):
    """The signed distance to the plane as a function of the parameter, from the stored numbers.

    ``own`` takes the parameter of ``_points``, which the kernel's differs from where an arc's points are close.
    Exact but for the last rounding for a spline; for an arc within its
    ``_rounding``. An evaluated point far from the origin is much coarser.
    """

    length = _root(exact_dot(normal, normal))[1]
    controls = _controls(model, edge)
    if controls is not None:
        offset = exact_dot(normal, origin)
        controls = [(exact_dot(normal, exact_vector(point)) - offset) / length
                    for point in controls]

        def distance(parameter):
            level, after = controls, Fraction(parameter)
            while len(level) > 1:
                level = [one + after * (other - one) for one, other in zip(level, level[1:])]
            return float(level[0])

        return distance
    arc = _close_arc(model, edge) if own else None
    if arc is not None:                         # from the start, as in ``_points``: the centre can be far away
        first = float((exact_dot(normal, exact_vector(arc[0])) - exact_dot(normal, origin)) / length)
        radial, across = (float(exact_dot(normal, exact_vector(vector)) / length) for vector in arc[1:3])
        return lambda parameter: first - 2.0 * sin(0.5 * arc[3] * parameter) ** 2 * radial + (
            sin(arc[3] * parameter) * across)
    constant, cosine, sine_factor, sine_square, start, sweep, _first, _last = _harmonic(model, edge, normal, origin)
    constant, cosine, sine = constant / length, cosine / length, sine_factor * _root(sine_square)[1] / length

    def distance(parameter):
        angle = start + sweep * parameter
        return float(constant + cosine * Fraction(cos(angle)) + sine * Fraction(sin(angle)))

    return distance


def plane_contacts(model, edge, normal, origin, tolerance: float, own: bool = False):
    """``(contacts, clearance)`` of a curve and the plane through ``origin``, or ``None`` for another curve.

    The contacts are in parameter order, one for every stretch within
    ``tolerance`` and one for every passage from side to side. ``clearance`` is
    a lower bound of the distance to the plane, zero when there is a contact.
    ``own`` gives the parameters on the arc of ``_points``.
    """

    normal, origin = exact_vector(normal), exact_vector(origin)
    heights = _heights(model, edge, normal, origin, own)
    if heights is None:
        return None
    length_low, length_high = _root(exact_dot(normal, normal))
    if not length_low:
        return None
    band = Fraction(tolerance) * length_high
    # -1 and +1: certainly outside the tolerance on that side; 0: reaches it, or cannot be told.
    sides = [0 if abs(height) - error <= band else 1 if height > 0 else -1 for _t, height, error in heights]
    contacts, index, last = [], 0, len(heights) - 1
    while index <= last:
        if sides[index]:
            if index < last and sides[index + 1] == -sides[index]:
                contacts.append(PlaneContact(heights[index][0], heights[index + 1][0], True, None, False))
            index += 1
            continue
        stop = index
        while stop < last and not sides[stop + 1]:
            stop += 1
        ends = [item for item in (0, last) if index <= item <= stop]
        # At a curve end the sampled answer stands, unless only the rounding brought the end in here.
        if any(error > band / 100 and (not ends or abs(height) > band)
               for _t, height, error in heights[index:stop + 1]):
            raise CurveTouchRefusal("the curve's own rounding hides its distance to the plane")
        before, after = max(index - 1, 0), min(stop + 1, last)
        contacts.extend(_stretch(heights[before:after + 1], sides[before] * sides[after] < 0, ends and [
            item - before for item in ends], length_high, band))
        index = stop + 1
    if contacts:
        return tuple(contacts), 0.0
    least = min(abs(height) - error for _t, height, error in heights) / length_high
    return (), max(0.0, nextafter(float(least), 0.0))


def _stretch(heights, crossing: bool, ends, length, band) -> list[PlaneContact]:
    """The contacts of one stretch within tolerance; ``heights`` starts and stops with the points around it."""

    first, last = heights[0][0], heights[-1][0]
    inner = range(1, len(heights) - 1)
    least = _least(heights, length)
    if ends:
        nearest = min(ends, key=lambda item: abs(heights[item][1]))
        return [PlaneContact(first, last, crossing, heights[nearest][0], True, least,
                             dips=tuple(heights[item][0] for item in inner if item not in ends))]
    if len(inner) == 1:
        return [PlaneContact(first, last, crossing, heights[1][0], False, least)]
    at = [item[0] for item in heights]
    if not crossing:
        # A touch at every dip towards the plane, parted where the curve is farthest between.
        side = 1 if heights[0][1] > 0 else -1
        level = [side * item[1] for item in heights]
        dips = [item for item in inner if level[item - 1] > level[item] < level[item + 1]]
        parts = [max(range(one, other + 1), key=level.__getitem__) for one, other in zip(dips, dips[1:])]
        bounds = [first, *(at[item] for item in parts), last]
        return [PlaneContact(lower, upper, False, at[item], False, least, len(dips) > 1)
                for lower, item, upper in zip(bounds, dips, bounds[1:])]
    # From side to side with turning points on the way: every passage, and every turn that stops short of one.
    # A turn this near the plane is on it: its own parameter is rounded.
    level = [0 if abs(item[1]) <= 1.0e-6 * band else item[1] for item in heights]
    off = [item for item in range(len(heights)) if level[item]]
    found = []
    for place, (one, other) in enumerate(zip(off, off[1:])):
        if level[one] * level[other] < 0:
            found.append(PlaneContact(at[one], at[other], True, None, False, alone=True))
        elif other > one + 1:
            found.append(PlaneContact(at[one], at[other], False, at[one + 1], False, alone=True))
        after = off[place + 2] if place + 2 < len(off) else None
        if after is not None and level[one] * level[other] > 0 < level[other] * level[after] and (
                abs(level[one]) > abs(level[other]) < abs(level[after])):
            found.append(PlaneContact(at[one], at[after], False, at[other], False, alone=True))
    return found


def _least(heights, length) -> float:
    if not (all(height > error for _t, height, error in heights) or all(-height > error for _t, height, error in heights)):
        return 0.0
    return max(0.0, nextafter(float(min(abs(height) - error for _t, height, error in heights) / length), 0.0))


@dataclass(frozen=True, slots=True)
class SettledContacts:
    """The sampled candidates, corrected where they miss or repeat a contact.

    ``touches`` holds the parameters that are proved touches inside the closed
    face material. ``separation`` is a proved distance beyond the tolerance,
    infinite when the curve reaches the plane beside the face and the plane
    therefore says nothing about the distance to it. ``placed`` are the contacts
    already shown to lie in the closed face material, ``sides`` those of them
    that the trim of the face leaves out: the diagnostic
    ``plate_contact_within_tolerance``.
    """

    candidates: list
    touches: frozenset
    placed: frozenset
    separation: float
    sides: frozenset = frozenset()


def flat_support(model, face_id: int, tolerance: float):
    """``(normal, origin, slack)`` of a flat face: a Plane, or a topology patch with all sides in one plane.

    ``slack`` bounds how far the patch leaves that plane (rounded corners). A
    patch that leaves it by more than a hundredth of ``tolerance`` is not flat,
    nor is one whose line carriers do not meet at its corners.
    """

    face = model.faces[face_id]
    surface = face.surface
    if type(surface) is Plane:
        return exact_cross(exact_vector(surface.u_vector), exact_vector(surface.v_vector)), surface.origin, 0.0
    if type(surface) is not CoonsSurface or surface.has_boundaries or len(face.corners) != 4:
        return None
    starts = [(model.edges[side[0].edge], side[0].forward) for side in face.sides()]
    origin, *others = (exact_vector(model.vertex_position(edge.start if forward else edge.end))
                       for edge, forward in starts)
    across = [tuple(b - a for a, b in zip(*pair)) for pair in ((origin, others[1]), (others[0], others[2]))]
    normal = exact_cross(*across)
    length = _root(exact_dot(normal, normal))[0]
    if not length:
        return None
    reach = Fraction(0)
    for oriented in face.loop:
        edge = model.edges[oriented.edge]
        ends = [exact_vector(model.vertex_position(vertex)) for vertex in (edge.start, edge.end)]
        heights = [] if type(edge.curve) in (Straight, LineRange) else _heights(model, edge, normal, origin)
        if heights is None:
            return None
        if type(edge.curve) is LineRange and any(
                tuple(map(float, edge.curve.exact_point(end))) != tuple(map(float, point))
                for end, point in enumerate(ends)):
            return None
        heights = [*heights, *((None, exact_dot(normal, point) - exact_dot(normal, origin), 0) for point in ends)]
        reach = max(reach, *(abs(height) + error for _t, height, error in heights))
    # The patch is the sum of two side blends less the corner blend, each within ``reach`` of the plane.
    slack = nextafter(float(3 * reach / length), np.inf) if reach else 0.0
    return (normal, origin, slack) if slack <= 0.01 * tolerance else None


class _Material:
    """The closed material of a flat face, as chords in its plane that know how far the side leaves them.

    ``margin`` bounds that for each chord. Chords near a point that is asked
    about are divided until their margin no longer matters.
    """

    PIECES = 256

    def __init__(self, model, face_id: int, origin, unit, tolerance: float, share: float = 1.0e-3) -> None:
        self.model, self.origin, self.near, self.share = model, origin, tolerance, share
        self.face_id, self._sharper = face_id, None
        first = np.eye(3)[int(np.argmin(np.abs(unit)))]
        first = first - (first @ unit) * unit
        first = first / np.linalg.norm(first)
        self.normal = unit
        self.axes = np.vstack((first, np.cross(unit, first)))
        face = model.faces[face_id]
        self.loops = [self._chords(loop) for loop in (face.loop, *face.holes)]
        # The arithmetic from a stored point to a distance in the plane: it goes by the size of the plate.
        self.rounding = 8.0 * float(np.finfo(float).eps) * (
            tolerance + max(float(np.abs(rows[:, :4]).max()) for rows in self.loops))

    @staticmethod
    def covers(model, face_id: int) -> bool:
        """Whether every side is of a kind whose distance to its chords is bounded here."""

        face = model.faces[face_id]
        return all(type(model.edges[oriented.edge].curve) in (Straight, LineRange, Spline, Arc, EllipticArc)
                   for loop in (face.loop, *face.holes) for oriented in loop)

    def _chords(self, loop):
        """Rows of a closed loop: start and end in the plane, margin, edge, its two parameters, margin aimed at."""

        rows = []
        for oriented in loop:
            curve = self.model.edges[oriented.edge].curve
            pieces = 1 if type(curve) in (Straight, LineRange) else self.PIECES
            side = self._divided(oriented.edge, *((0.0, 1.0) if oriented.forward else (1.0, 0.0)), pieces)
            if rows and tuple(rows[-1][-1, 2:4]) != tuple(side[0, :2]):
                rows.append(self._joint(rows[-1], side))
            rows.append(side)
        if tuple(rows[-1][-1, 2:4]) != tuple(rows[0][0, :2]):
            rows.append(self._joint(rows[-1], rows[0]))
        return np.vstack(rows)

    @staticmethod
    def _joint(before, after):
        return np.asarray([[*before[-1, 2:4], *after[0, :2], 0.0, -1.0, 0.0, 0.0, 0.0]])

    def _divided(self, edge_id: int, first: float, last: float, pieces: int):
        edge = self.model.edges[edge_id]
        parameters = np.linspace(first, last, pieces + 1)
        points = (_points(self.model, edge_id, parameters) - self.origin) @ self.axes.T
        margin = rounding = 0.0
        if type(edge.curve) not in (Straight, LineRange):
            rounding = _rounding(self.model, edge, own=True)
            margin = _bend_bound(self.model, edge, own=True) * ((last - first) / pieces) ** 2 / 8.0 + rounding
        return np.column_stack((points[:-1], points[1:], np.full(pieces, margin), np.full(pieces, float(edge_id)),
                                parameters[:-1], parameters[1:],
                                np.full(pieces, rounding + max(self.share * self.near, rounding))))

    def sharper(self):
        """The same material with margins that matter only for a distance within rounding of the tolerance."""

        if self._sharper is None:
            self._sharper = _Material(self.model, self.face_id, self.origin, self.normal, self.near, 1.0e-7)
        return self._sharper

    def _refine(self, here, within: float = 0.0) -> None:
        for index in range(len(self.loops)):
            for _ in range(8):
                rows = self.loops[index]
                coarse = np.flatnonzero((rows[:, 4] > rows[:, 8]) & (
                    _to_segments(here, rows[:, :2], rows[:, 2:4]) <= rows[:, 4] + 2.0 * self.near + within))
                if not len(coarse):
                    break
                parts, start = [], 0
                for row in coarse:
                    pieces = min(self.PIECES, 1 + ceil((2.0 * rows[row, 4] / rows[row, 8]) ** 0.5))
                    parts += [rows[start:row], self._divided(int(rows[row, 5]), rows[row, 6], rows[row, 7], pieces)]
                    start = row + 1
                self.loops[index] = np.vstack((*parts, rows[start:]))

    def holds(self, point, index: int) -> bool:
        """Whether a point's foot in the plane is inside a loop, as nearly as its chords are divided."""

        here = self.axes @ (point - self.origin)
        self._refine(here)
        return _surrounds(self.loops[index], here)

    def beside(self, point, rounding: float, within: float = 0.0) -> tuple[float, float]:
        """Lower and upper bound of the distance from a point's foot in the plane to the material.

        ``rounding`` is how far the evaluated point can be from the curve's own;
        a distance up to ``within`` is bounded sharply, as one near the tolerance is.
        """

        here = self.axes @ (point - self.origin)
        self._refine(here, within)
        rounding += self.rounding
        low, high = 0.0, 0.0
        for index, rows in enumerate(self.loops):
            distance = _to_segments(here, rows[:, :2], rows[:, 2:4])
            clear = float(np.min(distance - rows[:, 4])) - rounding
            if clear > 0.0 and _surrounds(rows, here) == (index == 0):
                continue
            low = max(low, clear)
            # Off two loops at once, the nearer boundary need not be material.
            high = np.inf if high else float(np.min(distance + rows[:, 4])) + rounding
        return low, high

    def beside_piece(self, first, last, off: float, bends, rounding: float) -> float:
        """At most the distance from the material to the foot of a piece of curve between two points.

        The piece leaves its chord by at most ``off``, and by at most the
        largest of ``bends`` (vectors) and ``rounding`` in any one direction.
        """

        start, end = self.axes @ (first - self.origin), self.axes @ (last - self.origin)
        self._refine(start)
        self._refine(end)
        off, rounding = off + self.rounding, rounding + self.rounding
        low, run = 0.0, end - start
        for index, rows in enumerate(self.loops):
            if _surrounds(rows, start) == (index == 0):
                continue
            one, other = rows[:, :2], rows[:, 2:4]
            side = other - one
            meets = (_cross(run, one - start) * _cross(run, other - start) <= 0.0) & (
                _cross(side, start - one) * _cross(side, end - one) <= 0.0) & (_cross(side, run) != 0.0)
            distance = np.where(meets, 0.0, np.minimum.reduce((
                _to_segments(start, one, other), _to_segments(end, one, other),
                _to_segments(one, start[None], end[None]), _to_segments(other, start[None], end[None])))) - off
            # Off the line through a side, only the bend across that line counts.
            length = np.linalg.norm(side, axis=1)
            across = np.column_stack((-side[:, 1], side[:, 0])) / np.where(length > 0.0, length, 1.0)[:, None]
            near, far = (np.sum((point - one) * across, axis=1) for point in (start, end))
            beyond = np.where(near * far > 0.0, np.minimum(np.abs(near), np.abs(far)), 0.0)
            beyond = beyond - np.abs((bends @ self.axes.T) @ across.T).max(axis=0) - rounding
            low = max(low, float(np.min(np.maximum(distance, beyond) - rows[:, 4])))
        return low


    def apart(self, first, last, heights, bends, rounding: float) -> tuple[float, float]:
        """At most the distance in space from the sides to a piece of curve, and about where on its chord that is.

        The piece leaves its chord by at most the largest of ``bends`` (vectors) and ``rounding``. Each side is separated from the chord by a slab across the
        line between their nearest points, so an inexact pair of such points only lowers the bound.
        """

        start, end = self.axes @ (first - self.origin), self.axes @ (last - self.origin)
        self._refine(start, self.near)
        self._refine(end, self.near)
        rows = np.vstack(self.loops)
        one, other = (np.column_stack((rows[:, k:k + 2], np.zeros(len(rows)))) for k in (0, 2))
        start, end = np.array((*start, heights[0])), np.array((*end, heights[1]))
        run, side, gap = end - start, other - one, start - one
        a, b, c = float(run @ run), side @ run, np.sum(side * side, axis=1)
        d, e = gap @ run, np.sum(side * gap, axis=1)
        full = np.where(c > 0.0, c, 1.0)
        # Where the lines are nearest, seen along the side: a curve can run almost beside it.
        over, off_side = run - (b / full)[:, None] * side, gap - (e / full)[:, None] * side
        square = np.sum(over * over, axis=1)
        choices = [np.clip(-np.sum(off_side * over, axis=1) / np.where(square > 0.0, square, 1.0), 0.0, 1.0),
                   np.zeros(len(rows)), np.ones(len(rows))]
        choices += [np.clip((there * b - d) / (a or 1.0), 0.0, 1.0) for there in (0.0, 1.0)]
        bends = np.column_stack((bends @ self.axes.T, bends @ self.normal))
        least, where = np.full(len(rows), -np.inf), np.zeros(len(rows))
        for along in choices:
            there = np.clip((e + along * b) / full, 0.0, 1.0)
            across = gap + along[:, None] * run - there[:, None] * side
            for _ in range(2):                  # square to a side it stands on: a side is long beside the distance
                length = np.linalg.norm(across, axis=1)
                across = across / np.where(length > 0.0, length, 1.0)[:, None]
                lean = np.where((there > 0.0) & (there < 1.0), np.sum(across * side, axis=1) / full, 0.0)
                across = across - lean[:, None] * side
            across = across / np.maximum(np.linalg.norm(across, axis=1), 1.0)[:, None]
            bound = np.minimum(np.sum(gap * across, axis=1), np.sum((gap + run) * across, axis=1)) - np.maximum(
                np.sum(side * across, axis=1), 0.0) - np.abs(bends @ across.T).max(axis=0)
            better = bound > least
            least, where = np.where(better, bound, least), np.where(better, along, where)
        nearest = int(np.argmin(least - rows[:, 4]))
        return float(least[nearest] - rows[nearest, 4]) - rounding - self.rounding, float(where[nearest])


def _points(model, edge_id: int, parameters) -> np.ndarray:
    """Points of a curve within its ``_rounding``, also where an arc's three points lie close together.

    The kernel's own circle through such points is off by far more than that (``_off_circle``).
    """

    from .curved_intersections import _edge_points

    arc = _close_arc(model, model.edges[edge_id])
    if arc is None:
        return _edge_points(model, edge_id, parameters)
    start, radial, across, sweep = arc
    angles = sweep * np.asarray(parameters, dtype=float)[:, None]
    return start - 2.0 * np.sin(0.5 * angles) ** 2 * radial + np.sin(angles) * across


def _close_arc(model, edge):
    """Start, radial, across and sweep of an arc with two of its points within half a radius, else ``None``."""

    if type(edge.curve) is not Arc:
        return None
    places = [model.vertex_position(vertex) for vertex in (edge.start, edge.curve.via_vertex, edge.end)]
    if min(np.linalg.norm(one - other) for one, other in zip(places, (places[1], places[2], places[0]))) >= (
            0.5 * float(model.arc_frame(edge.id).radius)):
        return None
    arc = _exact_arc(*(tuple(map(float, place)) for place in places))
    return None if arc is None else (places[0], *arc)


def _off_circle(model, edge_id: int, tolerance: float) -> bool:
    """Whether the kernel's circle leaves the one through an arc's three points by over a hundredth of the tolerance."""

    from .curved_intersections import _edge_points

    if _close_arc(model, model.edges[edge_id]) is None:
        return False
    places = np.linspace(0.0, 1.0, 9)
    apart = _edge_points(model, edge_id, places) - _points(model, edge_id, places)
    return not float(np.linalg.norm(apart, axis=1).max()) <= 0.01 * tolerance


@lru_cache(maxsize=1024)
def _exact_arc(start, via, end):
    """From the centre to the start, the same turned by a right angle, and the sweep: each rounded once."""

    from .curved_intersections import _exact_circumcircle

    circle = _exact_circumcircle((start, via, end))
    if circle is None:
        return None
    centre, radial, square, axis, axis_square = circle
    turned, last = exact_cross(axis, radial), tuple(a - b for a, b in zip(exact_vector(end), centre))
    length = _root(axis_square)[1]
    sweep = atan2(float(exact_dot(last, turned) / length / square), float(exact_dot(last, radial) / square))
    return (np.asarray([float(value) for value in radial]), np.asarray([float(value / length) for value in turned]),
            sweep if sweep > 0.0 else sweep + 2.0 * pi)


class FlatTrim(tuple):
    """The trim polygons of a flat face with a curved side, asked by the point in space.

    The polygons cut the corners of such a side by up to 0.5 % of its radius. ``material`` divides its chords near the
    point instead. The outer loop of a topology patch is its unit square and stays.
    """

    material: _Material
    patch: bool

    def holds(self, uv, point) -> bool:
        from .curved_intersections import _point_in_polygon

        outer = _point_in_polygon(uv, self[0]) if self.patch else self.material.holds(point, 0)
        return outer and not any(self.material.holds(point, index) for index in range(1, len(self)))


def flat_trim(model, face_id: int, loops, tolerance: float):
    """``loops``, as a ``FlatTrim`` where the polygons do not follow the sides of a flat face."""

    face = model.faces[face_id]
    straight = all(type(model.edges[side.edge].curve) in (Straight, LineRange)
                   for loop in (face.loop, *face.holes) for side in loop)
    if straight or not _Material.covers(model, face_id):
        return loops
    flat = flat_support(model, face_id, tolerance)
    if flat is None:
        return loops
    trim = FlatTrim(loops)
    trim.patch = type(face.surface) is CoonsSurface
    trim.material = _Material(model, face_id, *_float_plane(flat), tolerance)
    return trim


def _float_plane(flat):
    """Origin and unit normal of a flat support as arrays."""

    normal, origin, _slack = flat
    scale = max(abs(value) for value in normal)
    unit = np.asarray([float(value / scale) for value in normal])
    return np.asarray([float(value) for value in origin]), unit / np.linalg.norm(unit)


def _rounding(model, edge, *, own: bool = False) -> float:
    """How far an evaluated point of a curve can be from the one its stored numbers define.

    ``own`` is for a point of ``_points``, which is sharper for an arc; the cylinder rule uses the kernel's points.
    """

    curve, eps = edge.curve, float(np.finfo(float).eps)
    controls = _controls(model, edge)
    if controls is not None:
        return max(4.0, 0.5 * len(controls) + 1.0) * eps * float(np.abs(controls).max())
    if type(curve) is Arc:
        # Counted from the start, a short arc of a large circle has only its own length to round.
        arc = _close_arc(model, edge) if own else None
        size = 2.0 * float(model.arc_frame(edge.id).radius) if arc is None else 3.0 * _radius(model, edge) * min(1.0, arc[3])
        points = [model.vertex_position(vertex) for vertex in (edge.start, curve.via_vertex, edge.end)]
    else:
        points = [curve.center]
        size = (2.0 + abs(curve.start_angle) + abs(curve.sweep_angle)) * float(
            np.linalg.norm(curve.u_vector) + np.linalg.norm(curve.v_vector))
    return 4.0 * eps * (float(np.abs(points).max()) + size)


def _cross(first, second):
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _to_segments(points, starts, ends):
    """Distances from points to segments, broadcast together."""

    run, away = ends - starts, points - starts
    square = np.sum(run * run, axis=-1)
    along = np.clip(np.sum(away * run, axis=-1) / np.where(square > 0.0, square, 1.0), 0.0, 1.0)
    return np.linalg.norm(away - along[..., None] * run, axis=-1)


def _surrounds(rows, here) -> bool:
    spans = (rows[:, 1] > here[1]) != (rows[:, 3] > here[1])
    one, run = rows[spans, :2], rows[spans, 2:4] - rows[spans, :2]
    return bool(np.count_nonzero(here[0] < run[:, 0] * (here[1] - one[:, 1]) / run[:, 1] + one[:, 0]) % 2)


def settle(model, edge_id: int, face_id: int, candidates, loops, chart, tolerance: float,
           parameter_tolerance: float) -> SettledContacts | None:
    """Check sampled contacts against the proved ones; ``None`` when the pair is not a curve and a flat face.

    A contact the samples found once, and named rightly, keeps its sampled
    values. A missed crossing is located, a touch is placed at the turning
    point, and several samples of one such contact become one. Contacts at the
    curve's own ends are left as sampled.

    An arc that the kernel evaluates off its circle (``_off_circle``) is taken
    on the exact circle throughout, its samples and the reported points too.
    A contact found by the search in the material has its distance to the
    material as residual, not the one to the plane. Its face parameter names
    the foot of the point on the plane, or the nearest place of a chart that
    ends sooner: beside a side the foot is up to the tolerance off the material.
    """

    from .curved_intersections import _curve_derivative, _edge_points, _inside_face, _on_patch_side, _support_projection

    own_circle = _off_circle(model, edge_id, tolerance)
    flat = flat_support(model, face_id, tolerance)
    if flat is None:
        return None
    normal, origin, slack = flat
    result = plane_contacts(model, model.edges[edge_id], normal, origin, tolerance + slack, own_circle)
    if result is None:
        return None
    contacts, clearance = result
    if not contacts:
        return SettledContacts([] if own_circle else list(candidates), frozenset(), frozenset(),
                               max(0.0, clearance - slack - tolerance))
    plane_origin = origin
    origin, unit = _float_plane(flat)
    # Beside a side of another kind the caller's own trim rule decides.
    bounded = _Material.covers(model, face_id)
    material = loops.material if isinstance(loops, FlatTrim) else None

    own_height = _distance_along(model, model.edges[edge_id], normal, exact_vector(plane_origin), own=True)
    height = own_height if own_circle else _distance_along(
        model, model.edges[edge_id], normal, exact_vector(plane_origin))
    rounding = _rounding(model, model.edges[edge_id], own=True)
    evaluate = _points if own_circle else _edge_points

    def candidate(parameter):
        point = evaluate(model, edge_id, (parameter,))[0]
        _projected, uv, residual, _normal = _support_projection(model, face_id, point, (), chart)
        return parameter, point, uv, residual

    def proved(found):
        """A contact that the search in the material found, with its distance to the material for residual."""

        parameter, _point, uv, residual = found
        point = _points(model, edge_id, (parameter,))[0]
        away = material.beside(point, rounding, tolerance)[1]
        if away == 0.0:
            if residual > tolerance:            # by rounding only
                raise CurveTouchRefusal("a proved touch could not be projected on the face")
            return found
        # The search has shown it within tolerance; the distance is an upper bound, which rounding can put above that.
        return parameter, point, uv, min(float(np.hypot(abs(own_height(parameter)) + slack, away)), tolerance)

    def parallel(parameter):
        tangent = _direction(model, edge_id, parameter) if own_circle else _curve_derivative(model, edge_id, parameter)
        return abs(float(tangent @ unit)) <= model.tolerance.angular * float(np.linalg.norm(tangent))

    if own_circle:
        candidates = [candidate(item[0]) for item in candidates]
    sampled = [item for item in candidates if item[3] <= tolerance]
    kept = [item for item in sampled if not any(entry.lower <= item[0] <= entry.upper for entry in contacts)]
    touches, placed, sides, searched, passed = set(), set(), set(), set(), {}

    def at_plate(end):
        """Whether a curve end in the plane lies at the face, so that the sampled answer stands around it."""

        nonlocal material
        if abs(height(end)) > tolerance + slack:
            return False
        point = _points(model, edge_id, (end,))[0]
        if bounded:
            material = material or _Material(model, face_id, origin, unit, tolerance)
            merge = model.tolerance.merge_length
            return material.beside(point, rounding, merge)[0] <= merge
        if _inside_face(model, face_id, candidate(end)[2], loops, point):
            return True
        chains = [np.asarray(_edge_points(model, oriented.edge, np.linspace(0.0, 1.0, _Material.PIECES + 1)))
                  for loop in (model.faces[face_id].loop, *model.faces[face_id].holes) for oriented in loop]
        return min(float(_to_segments(point, chain[:-1], chain[1:]).min()) for chain in chains) <= (
            model.tolerance.merge_length)

    def later(end, passage):
        """Whether a passage next to an end is more than one sample step away from it."""

        turn, beyond, step = (passage.upper, passage.lower, 1.0 - SAMPLE_STEP) if end else (
            passage.lower, passage.upper, SAMPLE_STEP)
        return abs(turn - end) >= SAMPLE_STEP or (
            abs(beyond - end) > SAMPLE_STEP and height(step) * height(turn) >= 0.0)

    def leaves(end, passage):
        """Whether the curve goes away from the face before a passage within one sample step of an end."""

        from ._curve_quadric_contacts import LEAVE

        if later(end, passage):
            return False
        limit = LEAVE * tolerance
        # There is one turning point between them, and the curve is farthest from the plane there.
        return abs(height(passage.upper if end else passage.lower)) > limit or bounded and _leaves_beside(
            model, edge_id, face_id, unit, end, _passage(height, passage.lower, passage.upper), tolerance, limit)

    # The passage next to a curve's end: with rounded coordinates, a tangential end dips a
    # little through the plane and comes back close by. A curve that goes farther away, or
    # over a hole, meets the face again there: that is a contact of its own.
    passages = [(contacts[inner], contacts[outer], end) for end, outer, inner in ((0.0, 0, 1), (1.0, -1, -2))
                if len(contacts) > 1 and contacts[outer].at_end and contacts[inner].crossing and not contacts[inner].alone
                and contacts[outer].lower <= contacts[inner].upper and contacts[inner].lower <= contacts[outer].upper
                and not leaves(end, contacts[inner])]
    for contact in contacts:
        # Contacts that share a stretch are counted by the turning points, not by the samples on their bounds.
        here = [] if contact.alone and contact.crossing else [
            item for item in sampled if contact.lower <= item[0] <= contact.upper
            and not (contact.alone and item[0] in (contact.lower, contact.upper))]
        single = _left_after_merging(here, parameter_tolerance)
        if contact.at_end:
            # A curve that ends on the plane, as a bilge or a rounded corner does, keeps its sampled answer.
            beside = [item for passage, own, _end in passages if own is contact
                      for item in sampled if passage.lower <= item[0] <= passage.upper]
            kept.extend(here or ([] if any(_inside_face(model, face_id, item[2], loops, item[1]) for item in beside)
                                 else [candidate(contact.parameter)]))
            if any(_inside_face(model, face_id, item[2], loops, item[1]) for item in here):
                continue
            # An end off the plate can still be followed by a touch on it: at a turn, or where it comes over the edge.
            farther = [dip for dip in contact.dips if np.linalg.norm(
                evaluate(model, edge_id, (0.0, 1.0)) - evaluate(model, edge_id, (dip,)), axis=1
            ).min() > model.tolerance.merge_length]
            if not (farther or bounded) or any(
                    at_plate(end) for end in (0.0, 1.0) if end in (contact.lower, contact.upper)):
                continue
            here, single = [], None
            if farther:
                contact = replace(contact, parameter=min(farther, key=lambda dip: abs(height(dip))))
        held = [item for item in here if _inside_face(model, face_id, item[2], loops, item[1])]
        if contact.crossing:
            own = [end for passage, _own, end in passages if passage is contact] if not single else []
            if held:
                kept.extend(here if single or any(map(at_plate, own)) else [min(held, key=lambda item: (item[3], item[0]))])
                continue
        elif not bounded:
            found = here if single and parallel(single[0]) else [candidate(contact.parameter)]
            if min(item[3] for item in found) > tolerance:
                raise CurveTouchRefusal("a proved touch could not be projected on the face")
            kept.extend(found)
            touches.update(item[0] for item in found)
            continue
        if bounded and material is None:
            material = _Material(model, face_id, origin, unit, tolerance)
        if contact.crossing:
            # Nothing sampled in the material: the crossing itself decides, unless it is the one that was sampled.
            located = candidate(_passage(height, contact.lower, contact.upper))
            passed[id(contact)] = located[0]
            if any(abs(item[0] - located[0]) <= parameter_tolerance for item in here):
                kept.extend(here)
                continue
            # The samples step over a return this close to an end; there their answer stands.
            if not here and any(abs(located[0] - end) < SAMPLE_STEP and at_plate(end) for end in own):
                continue
            if located[3] > tolerance and (
                    material.beside(_points(model, edge_id, located[:1])[0], rounding)[0] <= tolerance if bounded
                    else _inside_face(model, face_id, located[2], loops, located[1])):
                raise CurveTouchRefusal("a proved crossing could not be projected on the face")
            kept.append(located)
            continue
        sample = single[0] if single and parallel(single[0]) else None
        parameter = _touch_in_material(model, edge_id, contact.parameter if sample is None else sample,
                                       contact, material, own_height, candidate, tolerance, slack)
        if parameter is None:
            searched.add((contact.lower, contact.upper))
            continue
        found = held if held and parameter == sample else [
            proved(single if parameter == sample else candidate(parameter))]
        kept.extend(found)
        touches.update(item[0] for item in found)
        placed.update(item[0] for item in found)

    # The trim knows no tolerance: at a side it can leave out a contact that is there in space. Where a stretch has
    # none, the distance to the closed material decides. An end and the dip next to it count as one contact.
    dips = {id(own): passage for passage, own, end in passages if not later(end, passage)}
    for contact in contacts if bounded else ():
        if not (contact.at_end or contact.crossing) or any(contact is passage for passage in dips.values()):
            continue
        group = [contact, *([dips[id(contact)]] if id(contact) in dips else [])]
        # A chart that ends at a side holds a point beyond it at the side; its distance tells.
        here = [item for item in kept if item[3] <= tolerance
                and any(one.lower <= item[0] <= one.upper for one in group)]
        if any(item[0] in placed or _inside_face(model, face_id, item[2], loops, item[1])
               or item[0] in (0.0, 1.0) and _on_patch_side(model, face_id, item[2], loops) for item in here):
            continue
        group = [one for one in group if (one.lower, one.upper) not in searched]
        starts = [(end, one) for one in group if one.at_end for end in (0.0, 1.0)
                  if end in (one.lower, one.upper) and abs(height(end)) <= tolerance + slack]
        starts += [(passed[id(one)] if id(one) in passed else _passage(height, one.lower, one.upper), one)
                   for one in group if one.crossing]
        if starts:
            material = material or _Material(model, face_id, origin, unit, tolerance)
        for start, one in starts:
            if not (one.alone or one.dips) and _goes_by(
                    model, edge_id, start, one, material, own_height, tolerance, slack):
                continue
            parameter = _touch_in_material(model, edge_id, start, one, material, own_height, candidate, tolerance,
                                           slack)
            if parameter is None:
                continue
            found = next((item for item in here if item[0] == parameter), None) or candidate(parameter)
            kept = [item for item in kept if item[0] != parameter] + [proved(found)]
            sides.add(parameter)
            break
    kept.sort(key=lambda item: item[0])
    return SettledContacts(kept, frozenset(touches), frozenset(placed | sides), np.inf, frozenset(sides))


def _leaves_beside(model, edge_id, face_id, unit, end, back, tolerance, limit) -> bool:
    """Whether a curve that keeps to the plane gets farther than about ``limit`` from the material before ``back``.

    Up to ``limit`` it stays, beyond twice that it leaves. What would need too many chords is taken to leave: then its
    next contact is reported.
    """

    from ._curve_quadric_contacts import CurveQuadricRefusal, _Sides
    edge = model.edges[edge_id]
    bend, rounding = _bend_bound(model, edge, own=True), _rounding(model, edge, own=True)
    pieces = 1 + ceil((bend / limit) ** 0.5 * abs(back - end))
    if rounding > 0.075 * limit or pieces > 500:
        return True
    sides = _Sides(model, face_id, None, tolerance)
    axes = np.linalg.svd(unit[None])[2][1:].T
    places = np.linspace(end, back, pieces + 1)
    points = _points(model, edge_id, places)
    off = bend * (abs(back - end) / pieces) ** 2 / 8.0 + rounding
    for one, other in zip(points, points[1:]):
        try:
            parts = sides.clear(one, other, off, limit)
        except CurveQuadricRefusal:             # too many sides to look at
            return True
        # The chords are fine enough by now to tell on which side of them such a part lies.
        chords = np.hstack((sides.rows[:, :3] @ axes, sides.rows[:, 3:6] @ axes))
        if parts is None or any(not _surrounds(chords, (one + 0.5 * (first + last) * (other - one)) @ axes)
                                for first, last in parts):
            return True
    return False


def _left_after_merging(items, parameter_tolerance: float):
    """The one item left by the caller's merging of neighbours (smallest residual), or ``None``."""

    last = items[0] if items else None
    for item in items[1:]:
        if abs(item[0] - last[0]) > parameter_tolerance:
            return None
        if item[3] < last[3]:
            last = item
    return last


def _passage(height, lower: float, upper: float) -> float:
    """The parameter where the height changes sign between two parameters."""

    below = height(lower)
    if not below * height(upper) < 0.0:
        raise CurveTouchRefusal("a proved crossing has no sign change in the evaluated curve")
    while True:
        middle = 0.5 * (lower + upper)
        if not lower < middle < upper:
            return middle
        value = height(middle)
        if value == 0.0:
            return middle
        if (value < 0.0) == (below < 0.0):
            lower = middle
        else:
            upper = middle


def _goes_by(model, edge_id, start, contact, material, height, tolerance, slack) -> bool:
    """Whether the curve is out of the tolerance of the plane before it can get from ``start`` to the material.

    Quick to see for a curve that goes through the plane well beside the face. The height must be monotone either side
    of ``start`` within the stretch, so not for one of several passages in a stretch, nor for an end with dips.
    """

    edge = model.edges[edge_id]
    near = material.beside(_points(model, edge_id, (start,))[0], _rounding(model, edge, own=True))[0]
    reach = (near - tolerance) / _speed_bound(model, edge)
    if reach <= 0.0:
        return False
    ends = [end for end in (max(start - reach, contact.lower), min(start + reach, contact.upper)) if end != start]
    spread = slack if type(edge.curve) in (Spline, Straight) else slack + _rounding(model, edge, own=True)
    return all(abs(height(end)) > tolerance + spread for end in ends)


def _touch_in_material(model, edge_id, touch, contact, material, height, candidate, tolerance, slack, sharp=False):
    """A parameter near ``touch`` at which the curve is within tolerance of the closed material, or ``None``.

    The curve stays within tolerance of the plane for some way either side of
    the turning point, so it can reach a face whose edge lies beside it. That
    stretch is searched piece by piece: a piece is dropped only when its chord,
    less the most the curve can leave a chord, stays out of reach. ``slack`` is
    how far the face itself can leave the plane. A stretch that comes too near
    the tolerance itself, or takes too many pieces, is searched once more, ``sharp``, with the distance in
    space of each piece instead of its height and its distance in the plane.
    """

    edge, band = model.edges[edge_id], tolerance + slack
    rounding = _rounding(model, edge, own=True)

    def reached(parameter):
        _low, high = material.beside(_points(model, edge_id, (parameter,))[0], rounding)
        away = abs(height(parameter))
        return float(np.hypot(away + slack, high)) <= tolerance or (
            high == 0.0 and away <= band and candidate(parameter)[3] <= tolerance)

    if reached(touch):
        return touch
    ends = []
    for far in (contact.lower, contact.upper):
        near = touch
        for _ in range(200):
            middle = 0.5 * (near + far)
            if abs(height(far)) <= band or not min(near, far) < middle < max(near, far):
                break
            if abs(height(middle)) <= band:
                near = middle
            else:
                far = middle
        ends.append(far)
    bend, bends = _bend_bound(model, edge, own=True), _bends(model, edge)
    pending, undecided = [(0.0, *ends)], False
    for _ in range(1000):
        if not pending:
            break
        _order, lower, upper = heappop(pending)
        first, last = _points(model, edge_id, (lower, upper))
        share = (upper - lower) ** 2 / 8.0
        off = bend * share + rounding
        one, other = height(lower), height(upper)
        above = min(abs(one), abs(other)) - float(np.abs(bends @ material.normal).max()) * share
        above = max(above if one * other > 0.0 else 0.0, contact.least)
        above -= slack if type(edge.curve) in (Spline, Straight) else slack + rounding
        clear = max(material.beside_piece(first, last, off, bends * share, rounding), 0.0)
        if np.hypot(clear, max(above, 0.0)) > tolerance:
            continue
        middle, least = 0.5 * (lower + upper), 4.0 * (rounding + material.rounding)
        done = np.linalg.norm(last - first) + off <= (least if sharp else max(1.0e-3 * tolerance, least))
        if sharp:
            if clear > 0.0:                     # beside the material all along, so a side is what is nearest
                distance, along = material.apart(first, last, (one, other), bends * share, rounding)
                if distance - slack > tolerance:
                    continue
                nearest = lower + along * (upper - lower)
                if reached(nearest):
                    return nearest
                done = done or bend * share <= rounding + material.rounding
        if reached(middle):
            return middle
        if not lower < middle < upper or done:
            undecided = True        # too near the tolerance itself to say
            continue
        for piece in ((lower, middle), (middle, upper)):
            heappush(pending, (max(piece[0] - touch, touch - piece[1], 0.0), *piece))
    if (undecided or pending) and not sharp:
        return _touch_in_material(model, edge_id, touch, contact, material.sharper(), height, candidate, tolerance,
                                  slack, sharp=True)
    if pending or undecided:
        raise CurveTouchRefusal("a touch beside the face edge could not be placed")
    return None


def _direction(model, edge_id: int, parameter: float):
    """The derivative of an arc of ``_points`` with two points close together."""

    _start, radial, across, sweep = _close_arc(model, model.edges[edge_id])
    return sweep * (np.cos(sweep * parameter) * across - np.sin(sweep * parameter) * radial)


def _bends(model, edge):
    """Vectors of which one, in every direction, reaches as far as the second derivative anywhere."""

    controls = _controls(model, edge)
    if controls is None:
        # It is sweep^2 (cos(x) u + sin(x) v), and no direction sees more of that than root 2 of u or of v.
        arc = _exact_arc(*(tuple(map(float, model.vertex_position(vertex))) for vertex in (
            edge.start, edge.curve.via_vertex, edge.end))) if type(edge.curve) is Arc else (
                edge.curve.u_vector, edge.curve.v_vector, edge.curve.sweep_angle)
        if arc is None:
            return _bend_bound(model, edge, own=True) * 3.0 ** 0.5 * np.eye(3)
        return 2.0 ** 0.5 * (1.0 + 1.0e-9) * arc[2] ** 2 * np.asarray(arc[:2], dtype=float)
    controls = np.asarray(controls)
    degree = len(controls) - 1
    if degree < 2:
        return np.zeros((1, 3))
    return degree * (degree - 1) * (1.0 + 1.0e-9) * np.diff(controls, 2, axis=0)


def _speed_bound(model, edge) -> float:
    """At least the length of the first derivative with respect to the edge parameter, everywhere, and above zero."""

    curve = edge.curve
    controls = _controls(model, edge)
    if controls is not None:
        bound = (len(controls) - 1) * float(np.linalg.norm(np.diff(controls, axis=0), axis=1).max())
    elif type(curve) is Arc:
        bound = _radius(model, edge) * abs(_sweep(model, edge))
    else:
        bound = abs(curve.sweep_angle) * float(np.linalg.norm(curve.u_vector) + np.linalg.norm(curve.v_vector))
    return max(bound * (1.0 + 1.0e-9), float(np.finfo(float).tiny))


def _bend_bound(model, edge, *, own: bool = False) -> float:
    """At least the length of the second derivative with respect to the edge parameter, everywhere."""

    curve = edge.curve
    controls = _controls(model, edge)
    if controls is not None:
        degree = len(controls) - 1
        bound = 0.0 if degree < 2 else degree * (degree - 1) * float(
            np.linalg.norm(np.diff(controls, 2, axis=0), axis=1).max())
    elif type(curve) is Arc:
        frame = model.arc_frame(edge.id)
        bound = _radius(model, edge) * _sweep(model, edge) ** 2 if own else (
            float(frame.radius) * float(frame.sweep) ** 2)
    else:
        bound = curve.sweep_angle ** 2 * float(np.linalg.norm(curve.u_vector) + np.linalg.norm(curve.v_vector))
    return bound * (1.0 + 1.0e-9)
