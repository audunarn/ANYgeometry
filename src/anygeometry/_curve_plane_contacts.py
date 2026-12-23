"""Where a spline, arc or elliptic arc comes within tolerance of a plane, with nothing missed.

The curve/face query samples the curve, which cannot show that it stays clear
between two samples. Against a plane it can be decided: the height above the
plane is a polynomial for a Bezier spline and ``c + a cos + b sin`` for an arc,
so its turning points are known and it is monotone between them. The stored
numbers are read as exact rationals. A turning point that cannot be told apart
from the tolerance counts as a contact, never as clearance.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from math import atan2, ceil, comb, floor, nextafter, pi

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
    ``upper`` is known. ``at_end`` says that a curve end is within tolerance.
    """

    lower: float
    upper: float
    crossing: bool
    parameter: float | None
    at_end: bool
    least: float = 0.0      # no point of the stretch is nearer the plane than this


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


def _heights(model, edge, normal, origin):
    def height(point):
        return exact_dot(normal, exact_vector(point)) - exact_dot(normal, origin)

    curve = edge.curve
    if type(curve) is Spline:
        return _spline_heights(model._spline_points(edge), normal, origin)  # noqa: SLF001
    if type(curve) is Arc:
        from .curved_intersections import _exact_circumcircle

        points = [model.vertex_position(item) for item in (edge.start, curve.via_vertex, edge.end)]
        circle = _exact_circumcircle(points)
        if circle is None:
            return None
        centre, radial, _radius_square, axis, axis_square = circle
        return _harmonic_heights(
            height(centre), exact_dot(normal, radial), exact_dot(normal, exact_cross(axis, radial)),
            1 / axis_square, 0.0, float(model.arc_frame(edge.id).sweep), height(points[0]), height(points[2]))
    if type(curve) is EllipticArc:
        # Evaluation reads the stored angles, so a reversed copy needs nothing more.
        first, last = curve.evaluate((0.0, 1.0))
        return _harmonic_heights(
            height(curve.center), exact_dot(normal, exact_vector(curve.u_vector)),
            exact_dot(normal, exact_vector(curve.v_vector)), Fraction(1),
            float(curve.start_angle), float(curve.sweep_angle), height(first), height(last))
    return None


def plane_contacts(model, edge, normal, origin, tolerance: float):
    """``(contacts, clearance)`` of a curve and the plane through ``origin``, or ``None`` for another curve.

    The contacts are in parameter order, one for every stretch within
    ``tolerance`` and one for every passage from side to side. ``clearance`` is
    a lower bound of the distance to the plane, zero when there is a contact.
    """

    normal, origin = exact_vector(normal), exact_vector(origin)
    heights = _heights(model, edge, normal, origin)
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
            item - before for item in ends], length_high))
        index = stop + 1
    if contacts:
        return tuple(contacts), 0.0
    least = min(abs(height) - error for _t, height, error in heights) / length_high
    return (), max(0.0, nextafter(float(least), 0.0))


def _stretch(heights, crossing: bool, ends, length) -> list[PlaneContact]:
    """The contacts of one stretch within tolerance; ``heights`` starts and stops with the points around it."""

    first, last = heights[0][0], heights[-1][0]
    inner = range(1, len(heights) - 1)
    if ends or len(inner) == 1:
        nearest = min(ends or inner, key=lambda item: abs(heights[item][1]))
        return [PlaneContact(first, last, crossing, heights[nearest][0], bool(ends), _least(heights, length))]
    if crossing:
        # Several turning points within tolerance: each passage through the plane stands alone.
        signed = [item for item in heights if item[1]]
        return [PlaneContact(one[0], other[0], True, None, False)
                for one, other in zip(signed, signed[1:]) if one[1] * other[1] < 0]
    # A touch at every turning point that is nearer than its neighbours, parted where the curve is farthest between.
    away = [abs(height) for _t, height, _error in heights]
    near = [item for item in inner if away[item] < away[item - 1] and away[item] <= away[item + 1]]
    parts = [max(range(one, other + 1), key=away.__getitem__) for one, other in zip(near, near[1:])]
    bounds = [first, *(heights[item][0] for item in parts), last]
    return [PlaneContact(lower, upper, False, heights[item][0], False, _least(heights, length))
            for lower, item, upper in zip(bounds, near, bounds[1:])]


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
    therefore says nothing about the distance to it. ``placed`` are the touches
    already shown to lie in the closed face material.
    """

    candidates: list
    touches: frozenset
    placed: frozenset
    separation: float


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

    def __init__(self, model, face_id: int, origin, unit, tolerance: float) -> None:
        from .curved_intersections import _edge_points

        self.model, self.origin, self.near = model, origin, tolerance
        first = np.eye(3)[int(np.argmin(np.abs(unit)))]
        first = first - (first @ unit) * unit
        first = first / np.linalg.norm(first)
        self.axes = np.vstack((first, np.cross(unit, first)))
        face = model.faces[face_id]
        edges = {oriented.edge for loop in (face.loop, *face.holes) for oriented in loop}
        self.rounding = max(_rounding(_edge_points(model, edge, (0.0, 0.5, 1.0))) for edge in edges)
        self.fine = max(1.0e-3 * tolerance, 2.0 * self.rounding)
        self.loops = [self._chords(loop) for loop in (face.loop, *face.holes)]

    @staticmethod
    def covers(model, face_id: int) -> bool:
        """Whether every side is of a kind whose distance to its chords is bounded here."""

        face = model.faces[face_id]
        return all(type(model.edges[oriented.edge].curve) in (Straight, LineRange, Spline, Arc, EllipticArc)
                   for loop in (face.loop, *face.holes) for oriented in loop)

    def _chords(self, loop):
        """Rows of a closed loop: start and end in the plane, margin, edge and its two parameters."""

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
        return np.asarray([[*before[-1, 2:4], *after[0, :2], 0.0, -1.0, 0.0, 0.0]])

    def _divided(self, edge_id: int, first: float, last: float, pieces: int):
        from .curved_intersections import _edge_points

        edge = self.model.edges[edge_id]
        parameters = np.linspace(first, last, pieces + 1)
        points = (np.asarray(_edge_points(self.model, edge_id, parameters)) - self.origin) @ self.axes.T
        margin = 0.0 if pieces == 1 else (
            _bend_bound(self.model, edge) * ((last - first) / pieces) ** 2 / 8.0 + self.rounding)
        return np.column_stack((points[:-1], points[1:], np.full(pieces, margin), np.full(pieces, float(edge_id)),
                                parameters[:-1], parameters[1:]))

    def _refine(self, here) -> None:
        for index in range(len(self.loops)):
            for _ in range(8):
                rows = self.loops[index]
                coarse = np.flatnonzero((rows[:, 4] > self.fine) & (
                    _to_segments(here, rows[:, :2], rows[:, 2:4]) <= rows[:, 4] + 2.0 * self.near))
                if not len(coarse):
                    break
                parts, start = [], 0
                for row in coarse:
                    pieces = min(self.PIECES, 1 + ceil((rows[row, 4] / (self.fine - self.rounding)) ** 0.5))
                    parts += [rows[start:row], self._divided(int(rows[row, 5]), rows[row, 6], rows[row, 7], pieces)]
                    start = row + 1
                self.loops[index] = np.vstack((*parts, rows[start:]))

    def beside(self, point) -> tuple[float, float]:
        """Lower and upper bound of the distance from a point's foot in the plane to the material."""

        here = self.axes @ (point - self.origin)
        self._refine(here)
        low, high = 0.0, 0.0
        for index, rows in enumerate(self.loops):
            distance = _to_segments(here, rows[:, :2], rows[:, 2:4])
            clear = float(np.min(distance - rows[:, 4]))
            if clear > 0.0 and _surrounds(rows, here) == (index == 0):
                continue
            low = max(low, clear)
            # Off two loops at once, the nearer boundary need not be material.
            high = np.inf if high else float(np.min(distance + rows[:, 4]))
        return low, high

    def beside_chord(self, first, last) -> float:
        """At most the distance from the material to the foot of the segment between two points."""

        start, end = self.axes @ (first - self.origin), self.axes @ (last - self.origin)
        self._refine(start)
        self._refine(end)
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
                _to_segments(one, start[None], end[None]), _to_segments(other, start[None], end[None]))))
            low = max(low, float(np.min(distance - rows[:, 4])))
        return low


def _rounding(points) -> float:
    """How far evaluation can move a point of a curve near ``points``."""

    return 8.0 * float(np.finfo(float).eps) * float(np.abs(points).max())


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
    """

    from .curved_intersections import _curve_derivative, _edge_points, _inside_face, _support_projection

    flat = flat_support(model, face_id, tolerance)
    if flat is None:
        return None
    normal, origin, slack = flat
    result = plane_contacts(model, model.edges[edge_id], normal, origin, tolerance + slack)
    if result is None:
        return None
    contacts, clearance = result
    if not contacts:
        return SettledContacts(list(candidates), frozenset(), frozenset(), max(0.0, clearance - slack - tolerance))
    origin = np.asarray([float(value) for value in origin])
    scale = max(abs(value) for value in normal)
    unit = np.asarray([float(value / scale) for value in normal])
    unit = unit / np.linalg.norm(unit)
    # Beside a side of another kind the caller's own trim rule decides.
    bounded = _Material.covers(model, face_id)
    material = None

    def height(parameter):
        return float((_edge_points(model, edge_id, (parameter,))[0] - origin) @ unit)

    def candidate(parameter):
        point = _edge_points(model, edge_id, (parameter,))[0]
        _projected, uv, residual, _normal = _support_projection(model, face_id, point, (), chart)
        return parameter, point, uv, residual

    def parallel(parameter):
        tangent = _curve_derivative(model, edge_id, parameter)
        return abs(float(tangent @ unit)) <= model.tolerance.angular * float(np.linalg.norm(tangent))

    sampled = [item for item in candidates if item[3] <= tolerance]
    kept = [item for item in sampled if not any(entry.lower <= item[0] <= entry.upper for entry in contacts)]
    touches, placed = set(), set()
    for contact in contacts:
        here = [item for item in sampled if contact.lower <= item[0] <= contact.upper]
        single = _left_after_merging(here, parameter_tolerance)
        if contact.at_end:
            # A curve that ends on the plane, as a bilge or a rounded corner does, keeps its sampled answer.
            kept.extend(here or [candidate(contact.parameter)])
            continue
        held = [item for item in here if _inside_face(model, face_id, item[2], loops)]
        if contact.crossing:
            if held:
                kept.extend(here if single else [min(held, key=lambda item: (item[3], item[0]))])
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
            # Nothing sampled in the material: the crossing itself decides.
            located = candidate(_passage(height, contact.lower, contact.upper))
            if located[3] > tolerance and (material.beside(located[1])[0] <= tolerance if bounded
                                           else _inside_face(model, face_id, located[2], loops)):
                raise CurveTouchRefusal("a proved crossing could not be projected on the face")
            kept.append(located)
            continue
        sample = single[0] if single and parallel(single[0]) else None
        parameter = _touch_in_material(model, edge_id, contact.parameter if sample is None else sample,
                                       contact, material, height, candidate, tolerance, slack)
        if parameter is None:
            continue
        found = (held or here) if parameter == sample else [candidate(parameter)]
        if found[0][3] > tolerance:
            raise CurveTouchRefusal("a proved touch could not be projected on the face")
        kept.extend(found)
        touches.update(item[0] for item in found)
        placed.update(item[0] for item in found)
    kept.sort(key=lambda item: item[0])
    return SettledContacts(kept, frozenset(touches), frozenset(placed), np.inf)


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


def _touch_in_material(model, edge_id, touch, contact, material, height, candidate, tolerance, slack):
    """A parameter near ``touch`` at which the curve is within tolerance of the closed material, or ``None``.

    The curve stays within tolerance of the plane for some way either side of
    the turning point, so it can reach a face whose edge lies beside it. That
    stretch is searched piece by piece: a piece is dropped only when its chord,
    less the most the curve can leave a chord, stays out of reach. ``slack`` is
    how far the face itself can leave the plane.
    """

    from .curved_intersections import _edge_points

    def reached(parameter):
        _low, high = material.beside(_edge_points(model, edge_id, (parameter,))[0])
        if high == 0.0:
            return candidate(parameter)[3] <= tolerance
        return float(np.hypot(abs(height(parameter)) + slack, high)) + rounding <= tolerance

    rounding = _rounding(_edge_points(model, edge_id, (contact.lower, touch, contact.upper)))
    if reached(touch):
        return touch
    band = tolerance + slack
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
    bend = _bend_bound(model, model.edges[edge_id])
    pending, undecided = [(0.0, *ends)], False
    for _ in range(1000):
        if not pending:
            break
        _order, lower, upper = heappop(pending)
        first, last = _edge_points(model, edge_id, (lower, upper))
        off = bend * (upper - lower) ** 2 / 8.0 + rounding
        one, other = height(lower), height(upper)
        above = min(abs(one), abs(other)) - off if one * other > 0.0 else 0.0
        above = max(above, contact.least) - slack
        if np.hypot(max(material.beside_chord(first, last) - off, 0.0), max(above, 0.0)) > tolerance:
            continue
        middle = 0.5 * (lower + upper)
        if reached(middle):
            return middle
        if not lower < middle < upper or np.linalg.norm(last - first) + off <= max(1.0e-3 * tolerance, 4.0 * rounding):
            undecided = True        # too near the tolerance itself to say
            continue
        for piece in ((lower, middle), (middle, upper)):
            heappush(pending, (max(piece[0] - touch, touch - piece[1], 0.0), *piece))
    if pending or undecided:
        raise CurveTouchRefusal("a touch beside the face edge could not be placed")
    return None


def _bend_bound(model, edge) -> float:
    """At least the length of the second derivative with respect to the edge parameter, everywhere."""

    curve = edge.curve
    if type(curve) is Spline:
        controls = model._spline_points(edge)  # noqa: SLF001
        degree = len(controls) - 1
        bound = 0.0 if degree < 2 else degree * (degree - 1) * float(
            np.linalg.norm(np.diff(controls, 2, axis=0), axis=1).max())
    elif type(curve) is Arc:
        frame = model.arc_frame(edge.id)
        bound = float(frame.radius) * float(frame.sweep) ** 2
    else:
        bound = curve.sweep_angle ** 2 * float(np.linalg.norm(curve.u_vector) + np.linalg.norm(curve.v_vector))
    return bound * (1.0 + 1.0e-9)
