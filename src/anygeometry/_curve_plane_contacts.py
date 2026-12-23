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
from math import atan2, ceil, comb, floor, nextafter, pi

import numpy as np

from .analytic_roots import isolate_real_roots
from .curves import Arc, Spline, Straight
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import exact_cross, exact_dot, exact_vector
from .surfaces import CoonsSurface, Plane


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
    reach, error = (low + high) / 2, (high - low) / 2
    scale = max(abs(cosine), high, Fraction(1, 2 ** 900))
    phase = atan2(float(sine_factor * _root(sine_square)[1] / scale), float(cosine / scale))
    bottom, top = sorted((start, start + sweep))
    turning = []
    for index in range(ceil((bottom - phase) / pi), floor((top - phase) / pi) + 1):
        parameter = (phase + index * pi - start) / sweep
        if 0.0 < parameter < 1.0:
            turning.append((parameter, constant + (reach if index % 2 == 0 else -reach), error))
    return [(0.0, first, Fraction(0)), *sorted(turning), (1.0, last, Fraction(0))]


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
    if type(curve) is EllipticArc and curve.reversal_of is None:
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
        nearest = min(ends or range(index, stop + 1), key=lambda item: abs(heights[item][1]))
        before, after = max(index - 1, 0), min(stop + 1, last)
        contacts.append(PlaneContact(
            heights[before][0], heights[after][0], sides[before] * sides[after] < 0,
            heights[nearest][0], bool(ends)))
        index = stop + 1
    if contacts:
        return tuple(contacts), 0.0
    least = min(abs(height) - error for _t, height, error in heights) / length_high
    return (), max(0.0, nextafter(float(least), 0.0))


# Diagnostic of a curve/face or member/material answer that contains a proved touch of a flat face.
CURVE_TOUCHES_FLAT_FACE = "curve_touches_flat_face"


class CurveTouchRefusal(GeometryError):
    """A touch whose place in the face material could not be settled."""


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
    patch that leaves it by more than a thousandth of ``tolerance`` is not flat.
    """

    face = model.faces[face_id]
    surface = face.surface
    if type(surface) is Plane:
        return exact_cross(exact_vector(surface.u_vector), exact_vector(surface.v_vector)), surface.origin, 0.0
    if type(surface) is not CoonsSurface or surface.has_boundaries or len(face.corners) != 4:
        return None
    starts = [(model.edges[side[0].edge], side[0].forward) for side in face.sides()]
    corners = [model.vertex_position(edge.start if forward else edge.end) for edge, forward in starts]
    origin = corners[0]
    normal = np.cross(corners[2] - origin, corners[3] - corners[1])
    length = float(np.linalg.norm(normal))
    if not np.isfinite(length) or length <= 0.0:
        return None
    normal = normal / length
    reach = 0.0
    for oriented in face.loop:
        edge = model.edges[oriented.edge]
        if type(edge.curve) is Straight:
            points = [model.vertex_position(edge.start), model.vertex_position(edge.end)]
        elif type(edge.curve) is Spline:
            points = model._spline_points(edge)  # noqa: SLF001
        elif type(edge.curve) is Arc:
            frame = model.arc_frame(oriented.edge)
            points = [frame.center + frame.radius * (first * frame.e1 + second * frame.e2)
                      for first in (-1.0, 1.0) for second in (-1.0, 1.0)]
        else:
            return None
        reach = max(reach, float(np.max(np.abs((np.asarray(points) - origin) @ normal))))
    # The patch is the sum of two side blends less the corner blend, each within ``reach`` of the plane.
    slack = 3.0 * reach
    return (normal, origin, slack) if slack <= 1.0e-3 * tolerance else None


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
    unit = np.asarray([float(value) for value in normal])
    unit = unit / np.linalg.norm(unit)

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
    touches = set()
    for contact in contacts:
        here = [item for item in sampled if contact.lower <= item[0] <= contact.upper]
        single = bool(here) and here[-1][0] - here[0][0] <= parameter_tolerance
        if contact.crossing:
            if single:
                kept.extend(here)
            elif here:
                kept.append(min(here, key=lambda item: (
                    not _inside_face(model, face_id, item[2], loops), item[3], item[0])))
            else:
                kept.append(candidate(_passage(height, contact.lower, contact.upper)))
        elif contact.at_end:
            # A curve that ends on the plane, as a bilge or a rounded corner does, keeps its sampled answer.
            kept.extend(here or [candidate(contact.parameter)])
        else:
            touch = here[0] if single and parallel(here[0][0]) else candidate(contact.parameter)
            touch = _touch_in_material(model, edge_id, face_id, touch, contact, loops, chart, height, tolerance)
            if touch is not None:
                kept.append(touch)
                touches.add(touch[0])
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


def _touch_in_material(model, edge_id, face_id, touch, contact, loops, chart, height, tolerance):
    """The touch, moved along the curve if need be, inside the closed face material; ``None`` when it misses the face.

    The curve stays within tolerance of the plane for a short way either side
    of the turning point, so it can reach a face whose edge lies just beside.
    """

    from .curved_intersections import (
        _PlaneChart, _edge_points, _inside_material, _point_in_polygon, _point_on_polygon_boundary,
        _support_projection, _surface_point_derivatives)

    plane = type(model.faces[face_id].surface) is Plane
    # A Plane's own frame need not cover the face, so its (u, v) is not clipped; a patch is its clipped square.
    chart = _PlaneChart(True) if plane else chart
    outline = loops if plane else loops[1:]

    def reading(parameter):
        point = _edge_points(model, edge_id, (parameter,))[0]
        _projected, uv, residual, _normal = _support_projection(model, face_id, point, (), chart)
        return parameter, point, uv, residual

    def inside(record, reach):
        _parameter, _point, uv, residual = record
        if residual > reach:
            return False
        _at, du, dv = _surface_point_derivatives(model, face_id, uv)
        to_length = np.linalg.qr(np.column_stack((du, dv)), mode="r").T
        around = [(loop - uv) @ to_length for loop in outline]
        here = np.zeros(2)
        if plane:
            return _inside_material(here, around, reach)
        return not any(_point_in_polygon(here, hole) and not _point_on_polygon_boundary(here, hole, reach)
                       for hole in around)

    def within(parameter):
        return abs(height(parameter)) <= tolerance

    if inside(touch, tolerance):
        return touch
    ends = []
    for far in (contact.lower, contact.upper):
        near = touch[0]
        while not within(far):
            middle = 0.5 * (near + far)
            if not min(near, far) < middle < max(near, far):
                far = near
            elif within(middle):
                near = middle
            else:
                far = middle
        ends.append(far)
    reach = max(float(np.linalg.norm(point - touch[1])) for point in _edge_points(model, edge_id, ends)) + tolerance
    if not inside(reading(touch[0]), reach):
        return None
    records = [reading(float(value)) for value in np.linspace(ends[0], ends[1], 33)]
    found = [record for record in records if inside(record, tolerance)]
    if not found:
        step = max(float(np.linalg.norm(after[1] - before[1])) for before, after in zip(records, records[1:]))
        if any(inside(record, step + tolerance) for record in records):
            raise CurveTouchRefusal("a touch beside the face edge could not be placed")
        return None
    best, far = min(found, key=lambda record: abs(record[0] - touch[0])), touch[0]
    for _ in range(40):
        middle = reading(0.5 * (best[0] + far))
        if inside(middle, tolerance):
            best = middle
        else:
            far = middle[0]
    return best
