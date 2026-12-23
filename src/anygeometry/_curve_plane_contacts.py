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
    tolerance (0 or 1 when the stretch runs to the curve's end). ``crossing``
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
    if max(error for _t, _height, error in heights) > band / 100:
        raise CurveTouchRefusal("the curve's own rounding hides its distance to the plane")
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
        nearest = min(ends or range(index, stop + 1), key=lambda item: abs(heights[item][1]))
        before, after = max(index - 1, 0), min(stop + 1, last)
        stretch = heights[before:after + 1]
        least = Fraction(0)
        if all(height > error for _t, height, error in stretch) or all(-height > error for _t, height, error in stretch):
            least = min(abs(height) - error for _t, height, error in stretch) / length_high
        contacts.append(PlaneContact(
            heights[before][0], heights[after][0], sides[before] * sides[after] < 0,
            heights[nearest][0], bool(ends), max(0.0, nextafter(float(least), 0.0))))
        index = stop + 1
    if contacts:
        return tuple(contacts), 0.0
    least = min(abs(height) - error for _t, height, error in heights) / length_high
    return (), max(0.0, nextafter(float(least), 0.0))


@dataclass(frozen=True, slots=True)
class SettledContacts:
    """The sampled candidates, corrected where they miss or repeat a contact.

    ``touches`` holds the parameters that are proved touches inside the closed
    face material. ``separation`` is a proved distance beyond the tolerance,
    infinite when the curve reaches the plane beside the face and the plane
    therefore says nothing about the distance to it.
    """

    candidates: list
    touches: frozenset
    separation: float


def flat_support(model, face_id: int, tolerance: float):
    """``(normal, origin, slack)`` of a flat face: a Plane, or a topology patch with all sides in one plane.

    ``slack`` bounds how far the patch leaves that plane (rounded corners). A
    patch that leaves it by more than a tenth of ``tolerance`` is not flat.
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
        if type(edge.curve) in (Straight, LineRange):
            offset = exact_dot(normal, origin)
            heights = [(end, exact_dot(normal, exact_vector(point)) - offset, 0)
                       for end, point in enumerate(_ends(model, edge))]
        else:
            heights = _heights(model, edge, normal, origin)
        if heights is None:
            return None
        reach = max(reach, *(abs(height) + error for _t, height, error in heights))
    # The patch is the sum of two side blends less the corner blend, each within ``reach`` of the plane.
    slack = nextafter(float(3 * reach / length), np.inf) if reach else 0.0
    return (normal, origin, slack) if slack <= 0.1 * tolerance else None


def _ends(model, edge):
    return model.vertex_position(edge.start), model.vertex_position(edge.end)


class _Material:
    """The closed material of a flat face as polygons in its plane, with a bound on their error.

    A curved side is a chain of chords; ``margin`` bounds how far the side
    leaves them, so a point nearer the boundary than that is not decided.
    """

    PIECES = 256

    def __init__(self, model, face_id: int, normal, origin) -> None:
        self.origin = np.asarray([float(value) for value in origin])
        scale = max(abs(value) for value in normal)
        unit = np.asarray([float(value / scale) for value in normal])
        self.normal = unit / np.linalg.norm(unit)
        first = np.eye(3)[int(np.argmin(np.abs(self.normal)))]
        first = first - (first @ self.normal) * self.normal
        first = first / np.linalg.norm(first)
        self.axes = np.vstack((first, np.cross(self.normal, first)))
        self.margin = 0.0
        face = model.faces[face_id]
        self.loops = [self._polygon(model, loop) for loop in (face.loop, *face.holes)]

    def _polygon(self, model, loop):
        points = []
        for oriented in loop:
            edge = model.edges[oriented.edge]
            straight = type(edge.curve) in (Straight, LineRange)
            chain = (np.asarray(_ends(model, edge)) if straight else np.asarray(
                model.evaluate_edge_many(oriented.edge, np.linspace(0.0, 1.0, self.PIECES + 1))))
            if not straight:
                self.margin = max(self.margin, self._sagitta(model, edge, chain))
            points.append((chain if oriented.forward else chain[::-1])[:-1])
        return (np.vstack(points) - self.origin) @ self.axes.T

    def _sagitta(self, model, edge, chain) -> float:
        if type(edge.curve) in (Spline, Arc, EllipticArc):
            return _bend_bound(model, edge) / self.PIECES ** 2 / 8.0
        # No bound at hand: a smooth side stays well within one chord of its chain.
        return float(np.linalg.norm(np.diff(chain, axis=0), axis=1).max())

    def beside(self, point) -> tuple[float, float]:
        """``(distance, clear)``: how far a point's foot is from the polygons, and from their boundary."""

        here = self.axes @ (point - self.origin)
        distance, clear = 0.0, np.inf
        for index, polygon in enumerate(self.loops):
            edge = float(np.min(_to_segments(here, polygon, np.roll(polygon, -1, axis=0))))
            if _surrounds(polygon, here) != (index == 0):
                distance = max(distance, edge)
            clear = min(clear, edge)
        return distance, clear

    def beside_chord(self, first, last) -> float:
        """At most the distance from the polygons to the foot of the segment between two points."""

        start, end = self.axes @ (first - self.origin), self.axes @ (last - self.origin)
        distance = 0.0
        for index, polygon in enumerate(self.loops):
            if _surrounds(polygon, start) == (index == 0) or _surrounds(polygon, end) == (index == 0):
                continue
            after = np.roll(polygon, -1, axis=0)
            run = end - start
            sides = (_cross(run, polygon - start) * _cross(run, after - start) <= 0.0) & (
                _cross(after - polygon, start - polygon) * _cross(after - polygon, end - polygon) <= 0.0)
            # A chord collinear with an edge counts as meeting it only where the distances say so.
            if np.any(sides & (_cross(after - polygon, run) != 0.0)):
                continue
            distance = max(distance, float(min(
                _to_segments(start, polygon, after).min(), _to_segments(end, polygon, after).min(),
                _to_segments(polygon, start[None], end[None]).min())))
        return distance


def _cross(first, second):
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _to_segments(points, starts, ends):
    """Distances from points to segments, broadcast together."""

    run, away = ends - starts, points - starts
    square = np.sum(run * run, axis=-1)
    along = np.clip(np.sum(away * run, axis=-1) / np.where(square > 0.0, square, 1.0), 0.0, 1.0)
    return np.linalg.norm(away - along[..., None] * run, axis=-1)


def _surrounds(polygon, here) -> bool:
    after = np.roll(polygon, -1, axis=0)
    spans = (polygon[:, 1] > here[1]) != (after[:, 1] > here[1])
    run, away = after[spans] - polygon[spans], here - polygon[spans]
    return bool(np.count_nonzero(here[0] < run[:, 0] * away[:, 1] / run[:, 1] + polygon[spans, 0]) % 2)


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
    material = None if not contacts else _Material(model, face_id, normal, origin)

    def height(parameter):
        return float((_edge_points(model, edge_id, (parameter,))[0] - material.origin) @ material.normal)

    def candidate(parameter):
        point = _edge_points(model, edge_id, (parameter,))[0]
        _projected, uv, residual, _normal = _support_projection(model, face_id, point, (), chart)
        return parameter, point, uv, residual

    def parallel(parameter):
        tangent = _curve_derivative(model, edge_id, parameter)
        return abs(float(tangent @ material.normal)) <= model.tolerance.angular * float(np.linalg.norm(tangent))

    sampled = [item for item in candidates if item[3] <= tolerance]
    kept = [item for item in sampled if not any(entry.lower <= item[0] <= entry.upper for entry in contacts)]
    touches = set()
    for contact in contacts:
        here = [item for item in sampled if contact.lower <= item[0] <= contact.upper]
        single = bool(here) and here[-1][0] - here[0][0] <= parameter_tolerance
        if contact.crossing:
            held = [item for item in here if _inside_face(model, face_id, item[2], loops)]
            if single and held:
                kept.extend(here)
            elif held:
                kept.append(min(held, key=lambda item: (item[3], item[0])))
            else:
                # Nothing sampled in the material: the crossing itself decides.
                located = candidate(_passage(height, contact.lower, contact.upper))
                if located[3] > tolerance and material.beside(located[1])[0] <= tolerance:
                    raise CurveTouchRefusal("a proved crossing could not be projected on the face")
                kept.append(located)
        elif contact.at_end:
            # A curve that ends on the plane, as a bilge or a rounded corner does, keeps its sampled answer.
            kept.extend(here or [candidate(contact.parameter)])
        else:
            sample = single and parallel(here[0][0])
            parameter = _touch_in_material(model, edge_id, here[0][0] if sample else contact.parameter,
                                           contact, material, height, tolerance)
            if parameter is None:
                continue
            touch = here[0] if sample and parameter == here[0][0] else candidate(parameter)
            if touch[3] > tolerance:
                raise CurveTouchRefusal("a proved touch could not be projected on the face")
            kept.append(touch)
            touches.add(parameter)
    kept.sort(key=lambda item: item[0])
    separation = np.inf if contacts else max(0.0, clearance - slack - tolerance)
    return SettledContacts(kept, frozenset(touches), separation)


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


def _touch_in_material(model, edge_id, touch, contact, material, height, tolerance):
    """A parameter near ``touch`` at which the curve is within tolerance of the closed material, or ``None``.

    The curve stays within tolerance of the plane for some way either side of
    the turning point, so it can reach a face whose edge lies beside it. That
    stretch is searched piece by piece: a piece is dropped only when its chord,
    less the most the curve can leave a chord, stays out of reach.
    """

    from .curved_intersections import _edge_points

    def reading(parameter):
        distance, clear = material.beside(_edge_points(model, edge_id, (parameter,))[0])
        reached = float(np.hypot(height(parameter), distance)) <= tolerance
        return reached and (clear >= material.margin or not material.margin)

    if reading(touch):
        return touch
    ends = []
    for far in (contact.lower, contact.upper):
        near = touch
        for _ in range(200):
            middle = 0.5 * (near + far)
            if abs(height(far)) <= tolerance or not min(near, far) < middle < max(near, far):
                break
            if abs(height(middle)) <= tolerance:
                near = middle
            else:
                far = middle
        ends.append(far)
    bend = _bend_bound(model, model.edges[edge_id])
    pending, undecided = [(0.0, *ends)], False
    for _ in range(400):
        if not pending:
            break
        _order, lower, upper = heappop(pending)
        first, last = _edge_points(model, edge_id, (lower, upper))
        off = bend * (upper - lower) ** 2 / 8.0 + material.margin
        if np.hypot(max(material.beside_chord(first, last) - off, 0.0), contact.least) > tolerance:
            continue
        middle = 0.5 * (lower + upper)
        if reading(middle):
            return middle
        if not lower < middle < upper or np.linalg.norm(last - first) + off <= max(
                1.0e-3 * tolerance, 2.0 * material.margin):
            # Too near the edge of the tolerance, or of a curved side, to say.
            undecided = True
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
