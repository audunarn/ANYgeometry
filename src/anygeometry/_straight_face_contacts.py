"""Contacts of a straight segment with a face that straight-line clipping cannot take.

The member/material query asks here when ``clip_line_to_face`` refuses a face (curved trim, or a support that
is not a plane). An answer is given only where it can be worked out from the stored numbers: a Plane with any
boundary of straight, arc, Bezier spline and elliptic arc edges; a Cylinder bounded by rulings and circles
about its axis; a bilinear patch with four straight sides. Everything else, and every contact that is close to
a touch, gives ``None`` so that the caller keeps its refusal. The sampled curve/face query is not used: it
reports crossings next to a curved side as clear and a segment lying in a ruled face as separate points.

A face's boundary is read in a flat chart (the plane itself, or the unrolled cylinder). Membership is ray
parity against the true curves, closed: a point within the band of the boundary is in the material.

A contact is a matter of distance. A crossing segment is within tolerance of the support over one short stretch,
``tolerance / sine`` to each side of the crossing and cut at the segment's own ends; only that stretch is held
against the material. A width along the segment is never used as a width beside it.

``contacts_the_clip_misses`` serves the plates that clipping does take. The clip compares exact numbers and knows no
tolerance: a side that rounding moved by 1e-17 past the segment is missed. What the clip did find is never changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import acos, atan2, cos, hypot, inf, pi, sin, sqrt

import numpy as np

from .curves import Arc, Spline, Straight
from .errors import GeometryError
from .exact_curves import EllipticArc
from .surfaces import CoonsSurface, Cylinder, Plane, RuledSurface

GRAZE = 16.0            # a support is grazed when the segment passes within this many tolerances of touching it
PLANE_SINE = 1.0e-6     # flatter crossings of a plane are refused
CURVED_SINE = 1.0e-3    # flatter crossings of a cylinder or a patch are refused
_BUDGET = 4000          # pieces looked at while deciding one distance or one root
_EPSILON = float(np.finfo(float).eps)


class _Unsettled(Exception):
    """The contact cannot be proved either way."""


# --- boundary pieces in a flat chart -------------------------------------------------------------------------
# Each piece has: point(t), tangent(t), deviation(low, high) from the chord, the parameters where it may cross
# a line (crossings) and where it runs parallel to one (turns).

def _segment_distance(point, first, second) -> float:
    edge = second - first
    squared = float(edge @ edge)
    along = 0.0 if squared == 0.0 else min(1.0, max(0.0, float((point - first) @ edge) / squared))
    return float(np.linalg.norm(point - first - along * edge))


def _bernstein_roots(values) -> list[float]:
    """Parameters in [0, 1] where a Bezier height can be zero (a near-zero stretch gives one of them)."""

    scale = max(map(abs, values), default=0.0)
    if scale == 0.0:
        raise _Unsettled                                        # the curve runs along the line
    found: list[float] = []
    pending = [(0.0, 1.0, list(values))]
    budget = _BUDGET
    while pending:
        low, high, items = pending.pop()
        budget -= 1
        if budget < 0:
            raise _Unsettled
        if min(items) > 1.0e-14 * scale or max(items) < -1.0e-14 * scale:
            continue
        if high - low <= 1.0e-12:
            found.append(0.5 * (low + high))
            continue
        left, right = [items[0]], [items[-1]]
        while len(items) > 1:
            items = [0.5 * (a + b) for a, b in zip(items, items[1:])]
            left.append(items[0])
            right.append(items[-1])
        middle = 0.5 * (low + high)
        pending.append((low, middle, left))
        pending.append((middle, high, right[::-1]))
    unique: list[float] = []
    for item in sorted(found):
        if not unique or item - unique[-1] > 1.0e-9:
            unique.append(item)
    return unique


class _Line:
    def __init__(self, first, second):
        self.first, self.second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)

    def point(self, parameter):
        return self.first + parameter * (self.second - self.first)

    def tangent(self, parameter):
        return self.second - self.first

    def deviation(self, low, high):
        return 0.0

    def crossings(self, start, direction, normal):
        height = float(normal @ (self.second - self.first))
        offset = float(normal @ (start - self.first))
        if height == 0.0:
            return [] if offset else [0.0, 1.0]                 # along the line: its ends are the breaks
        return [offset / height]

    def turns(self, normal):
        return []


class _Circular:
    """``centre + cosine * cos(angle) + sine * sin(angle)``, angle running from ``start`` over ``sweep``."""

    def __init__(self, centre, cosine, sine, start, sweep):
        self.centre, self.cosine, self.sine = (np.asarray(item, dtype=float) for item in (centre, cosine, sine))
        self.start, self.sweep = float(start), float(sweep)

    def point(self, parameter):
        angle = self.start + self.sweep * parameter
        return self.centre + self.cosine * cos(angle) + self.sine * sin(angle)

    def tangent(self, parameter):
        angle = self.start + self.sweep * parameter
        return self.sweep * (self.sine * cos(angle) - self.cosine * sin(angle))

    def deviation(self, low, high):
        step = self.sweep * (high - low)
        return step * step / 8.0 * float(np.linalg.norm(self.cosine) + np.linalg.norm(self.sine))

    def _parameters_of(self, angle, period):
        """Every parameter from 0 to 1 whose angle is ``angle`` up to multiples of ``period``."""

        step = period / abs(self.sweep)
        turn = (angle - self.start) / self.sweep
        first = turn - np.floor((turn + 1.0e-9) / step) * step
        found = []
        while first <= 1.0 + 1.0e-9:
            found.append(float(first))
            first += step
        return found

    def crossings(self, start, direction, normal):
        a, b = float(normal @ self.cosine), float(normal @ self.sine)
        constant = float(normal @ (self.centre - start))
        amplitude = hypot(a, b)
        if amplitude == 0.0 or abs(constant) > amplitude * (1.0 + 1.0e-12):
            return []
        phase = atan2(b, a)
        spread = acos(max(-1.0, min(1.0, -constant / amplitude)))
        return (self._parameters_of(phase + spread, 2.0 * pi)
                + self._parameters_of(phase - spread, 2.0 * pi))

    def turns(self, normal):
        return self._parameters_of(atan2(float(normal @ self.sine), float(normal @ self.cosine)), pi)


class _Bezier:
    def __init__(self, controls):
        self.controls = np.asarray(controls, dtype=float)
        degree = len(self.controls) - 1
        second = np.diff(self.controls, 2, axis=0)
        self.curvature = degree * (degree - 1) * float(np.max(np.linalg.norm(second, axis=1))) if degree > 1 else 0.0

    def point(self, parameter):
        items = self.controls
        while len(items) > 1:
            items = (1.0 - parameter) * items[:-1] + parameter * items[1:]
        return items[0]

    def tangent(self, parameter):
        items = np.diff(self.controls, axis=0) * (len(self.controls) - 1)
        while len(items) > 1:
            items = (1.0 - parameter) * items[:-1] + parameter * items[1:]
        return items[0]

    def deviation(self, low, high):
        return (high - low) ** 2 / 8.0 * self.curvature

    def crossings(self, start, direction, normal):
        return _bernstein_roots([float(normal @ (control - start)) for control in self.controls])

    def turns(self, normal):
        steps = [float(normal @ step) for step in np.diff(self.controls, axis=0)]
        return _bernstein_roots(steps) if any(steps) else []


def _within(piece, point, band) -> bool:
    """Whether ``point`` is within ``band`` of the piece."""

    pending = [(0.0, 1.0)]
    budget = _BUDGET
    while pending:
        low, high = pending.pop()
        budget -= 1
        if budget < 0:
            raise _Unsettled
        distance = _segment_distance(point, piece.point(low), piece.point(high))
        bend = piece.deviation(low, high)
        if distance - bend > band:
            continue
        if distance + bend <= band or bend <= 0.25 * band:       # the latter: within 1.25 bands, call it on
            return True
        middle = 0.5 * (low + high)
        pending.extend(((low, middle), (middle, high)))
    return False


class _Chart:
    """The face's boundary loops, outer first."""

    def __init__(self, loops):
        self.loops = loops
        self.pieces = [piece for loop in loops for piece in loop]

    def on_boundary(self, point, band) -> bool:
        return any(_within(piece, point, band) for piece in self.pieces)

    def _parity(self, loop, point) -> bool:
        for turn in range(12):
            angle = 0.7390851332151607 + 0.519 * turn
            direction = np.asarray((cos(angle), sin(angle)))
            normal = np.asarray((-direction[1], direction[0]))
            inside, clean = False, True
            for piece in loop:
                for parameter in piece.crossings(point, direction, normal):
                    if not -1.0e-9 <= parameter <= 1.0 + 1.0e-9:
                        continue
                    if float(direction @ (piece.point(parameter) - point)) <= 0.0:
                        continue
                    tangent = piece.tangent(parameter)
                    if (parameter < 1.0e-9 or parameter > 1.0 - 1.0e-9
                            or abs(float(normal @ tangent)) <= 1.0e-6 * float(np.linalg.norm(tangent))):
                        clean = False                           # through a joint or along a side: another ray
                        break
                    inside = not inside
                if not clean:
                    break
            if clean:
                return inside
        raise _Unsettled

    def state(self, point, band) -> str:
        if self.on_boundary(point, band):
            return "on"
        if not self._parity(self.loops[0], point):
            return "out"
        return "out" if any(self._parity(hole, point) for hole in self.loops[1:]) else "in"

    def breaks(self, first, second, band):
        """Parameters of the chart segment where it can enter, leave or come nearest to the boundary."""

        direction = second - first
        length = float(np.linalg.norm(direction))
        unit = direction / length
        normal = np.asarray((-unit[1], unit[0]))
        found = [0.0, 1.0]
        for piece in self.pieces:
            # Crossings, and where a side comes nearest without crossing: its joints and its turns.
            for parameter in (*piece.crossings(first, unit, normal), *piece.turns(normal), 0.0, 1.0):
                if -1.0e-9 <= parameter <= 1.0 + 1.0e-9:
                    along = float((piece.point(parameter) - first) @ unit) / length
                    if -band / length <= along <= 1.0 + band / length:
                        found.append(min(1.0, max(0.0, along)))
        return sorted(found)

    def intervals(self, first, second, band):
        """Material stretches and lone touches of the chart segment, as parameters of the segment."""

        direction = second - first
        length = float(np.linalg.norm(direction))
        ordered = [0.0]
        for item in self.breaks(first, second, band):
            if item - ordered[-1] > band / length:
                ordered.append(item)
        ordered[-1] = 1.0
        stretches: list[list[float]] = []
        for low, high in zip(ordered, ordered[1:]):
            state = self.state(first + 0.5 * (low + high) * direction, band)
            if state == "on" and (high - low) * length > 2.0 * band:
                # Running along a side. A part that leaves it without a break is not proved.
                if any(self.state(first + (low + part * (high - low)) * direction, band) != "on"
                       for part in (0.25, 0.75)):
                    raise _Unsettled
            if state == "out":
                continue
            if stretches and low <= stretches[-1][1]:
                stretches[-1][1] = high
            else:
                stretches.append([low, high])
        points = [item for item in ordered
                  if not any(low <= item <= high for low, high in stretches)
                  and self.on_boundary(first + item * direction, band)]
        return stretches, points


def _closest_to(a0, a1, b0, b1) -> tuple[float, float]:
    """The distance between two segments, and the fraction along the first where it is reached."""

    u, v, gap = a1 - a0, b1 - b0, b0 - a0
    squared_u = float(u @ u)

    def fraction(point):
        return 0.0 if squared_u == 0.0 else min(1.0, max(0.0, float((point - a0) @ u) / squared_u))

    found = [(_segment_distance(a0, b0, b1), 0.0), (_segment_distance(a1, b0, b1), 1.0),
             (_segment_distance(b0, a0, a1), fraction(b0)), (_segment_distance(b1, a0, a1), fraction(b1))]
    normal = np.cross(u, v)
    squared = float(normal @ normal)
    if squared > 1.0e-18 * squared_u * float(v @ v):
        along = float(np.cross(gap, v) @ normal) / squared
        other = float(np.cross(gap, u) @ normal) / squared
        if 0.0 <= along <= 1.0 and 0.0 <= other <= 1.0:
            found.append((abs(float(gap @ normal)) / sqrt(squared), along))
    return min(found)


def _meets_square(first, second) -> bool:
    """Whether the segment from ``first`` to ``second`` has a point in the unit square."""

    low, high = 0.0, 1.0
    for a, b in zip(first, second):
        if a == b:
            if not 0.0 <= a <= 1.0:
                return False
            continue
        enter, leave = sorted((-a / (b - a), (1.0 - a) / (b - a)))
        low, high = max(low, enter), min(high, leave)
    return low <= high


def _met(board, chart, segment, low, high, crossing):
    """The contact of ``[low, high]``, the stretch of a crossing segment within tolerance of the support."""

    tolerance = segment.tolerance
    at = min(high, max(low, crossing))

    def image(parameter):
        return chart(segment.start + parameter * segment.vector)

    state = board.state(image(at), tolerance)
    first, second = image(low), image(high)
    length = float(np.linalg.norm(second - first))
    if length > 100.0 * tolerance:                              # a shallow crossing: long enough to go in and out
        stretches, points = board.intervals(first, second, tolerance)
        if len(stretches) + len(points) > 1:
            raise _Unsettled                                    # in and out of the material within tolerance
        if state == "out" and (stretches or points):            # the material is met beside the crossing
            local = points[0] if points else min(stretches[0], key=lambda item: abs(low + item * (high - low) - at))
            return [("point", low + local * (high - low), "on")]
    elif state == "out" and length > 0.0:
        # Outside at the crossing, the stretch meets the material only by coming to its boundary.
        near = sorted(board.breaks(first, second, tolerance), key=lambda item: abs(low + item * (high - low) - at))
        for local in near:
            if board.on_boundary(first + local * (second - first), tolerance):
                return [("point", low + local * (high - low), "on")]
    return [] if state == "out" else [("point", at, state)]


def _swept_off(frame, direction, level) -> float:
    """How far the arc, over its own sweep, leaves ``level`` along the unit ``direction``."""

    a, b = float(frame.e1 @ direction), float(frame.e2 @ direction)
    constant = float(frame.center @ direction) - level
    low, high = sorted((0.0, frame.sweep))
    phase = atan2(b, a)
    angles = [low, high] + [item for item in (phase + turn * pi for turn in range(-3, 4)) if low <= item <= high]
    return max(abs(constant + frame.radius * (a * cos(item) + b * sin(item))) for item in angles)


# --- supports -------------------------------------------------------------------------------------------------

def _apart(geometry, face, segment) -> bool:
    """Whether the segment certainly misses the face, from a box of its boundary's own geometry.

    For the face kinds answered here the material lies in the convex hull of its boundary curves: a plane
    region in that of its loop, a cylinder region bounded by rulings and circles in that of its full circles,
    a bilinear patch in that of its corners. Each curve lies in the box taken for it.
    """

    points = []
    for loop in (face.loop, *face.holes):
        for oriented in loop:
            edge = geometry.edges[oriented.edge]
            curve = edge.curve
            points += (geometry.vertex_position(edge.start), geometry.vertex_position(edge.end))
            if type(curve) is Arc:
                frame = geometry.arc_frame(oriented.edge)
                points += [frame.center - frame.radius, frame.center + frame.radius]
            elif type(curve) is Spline:
                points += list(geometry._spline_points(edge))  # noqa: SLF001
            elif type(curve) is EllipticArc:
                reach = np.abs(curve.u_vector) + np.abs(curve.v_vector)
                points += [np.asarray(curve.center) - reach, np.asarray(curve.center) + reach]
            elif type(curve) is not Straight:
                return False
    stacked = np.asarray(points, dtype=float)
    lower, upper = stacked.min(axis=0), stacked.max(axis=0)
    margin = GRAZE * segment.tolerance + 1.0e-6 * float(np.max(upper - lower))
    return bool(np.any(np.minimum(segment.start, segment.end) > upper + margin)
                or np.any(np.maximum(segment.start, segment.end) < lower - margin))



@dataclass
class _Segment:
    start: np.ndarray
    end: np.ndarray
    tolerance: float

    def __post_init__(self):
        self.vector = self.end - self.start
        self.length = float(np.linalg.norm(self.vector))


def _exact(vector):
    return tuple(Fraction(float(item)) for item in vector)


def _dot(first, second):
    return sum(a * b for a, b in zip(first, second))


def _cross(first, second):
    return (first[1] * second[2] - first[2] * second[1], first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0])


def _minus(first, second):
    return tuple(a - b for a, b in zip(first, second))


def _lying(chart, first, second, tolerance):
    """The answer of a segment that lies in the support, from its chart image."""

    stretches, points = chart.intervals(first, second, tolerance)
    return [("range", low, high) for low, high in stretches] + [("point", item, "on") for item in points]


def _plane(geometry, face, segment):
    surface = face.surface
    origin = _exact(surface.origin)
    normal = _cross(_exact(surface.u_vector), _exact(surface.v_vector))
    unit = np.asarray(surface.normal, dtype=float)
    first_axis = np.asarray(surface.u_vector, dtype=float)
    first_axis = first_axis / np.linalg.norm(first_axis)
    second_axis = np.cross(unit, first_axis)

    def flat(vector):
        return np.asarray((float(vector @ first_axis), float(vector @ second_axis)))

    def chart(point):
        return flat(np.asarray(point, dtype=float) - surface.origin)

    def off(point) -> float:
        return abs(float((np.asarray(point, dtype=float) - surface.origin) @ unit))

    tolerance = segment.tolerance
    if _apart(geometry, face, segment):
        return []
    loops = []
    for loop in (face.loop, *face.holes):
        pieces = []
        for oriented in loop:
            edge = geometry.edges[oriented.edge]
            curve = edge.curve
            ends = [geometry.vertex_position(edge.start), geometry.vertex_position(edge.end)]
            if type(curve) is Straight:
                defining = ends
                piece = _Line(chart(ends[0]), chart(ends[1]))
            elif type(curve) is Arc:
                frame = geometry.arc_frame(oriented.edge)
                via = geometry.vertex_position(curve.via_vertex)
                # A nearly straight arc has a huge radius, and its evaluated circle is then not sharp enough.
                if (frame.radius * 64.0 * _EPSILON > tolerance
                        or abs(float(np.linalg.norm(via - frame.center)) - frame.radius) > tolerance
                        # The whole swept arc, not just its three points, lies in the plane.
                        or _swept_off(frame, unit, float(np.asarray(surface.origin) @ unit)) > tolerance):
                    return None
                defining = [*ends, via]
                piece = _Circular(chart(frame.center), frame.radius * flat(frame.e1), frame.radius * flat(frame.e2),
                                  0.0, frame.sweep)
            elif type(curve) is Spline:
                defining = list(geometry._spline_points(edge))  # noqa: SLF001
                piece = _Bezier([chart(point) for point in defining])
            elif type(curve) is EllipticArc:
                if abs(curve.start_angle) + abs(curve.sweep_angle) > 64.0 * pi:
                    return None
                u, v = np.asarray(curve.u_vector), np.asarray(curve.v_vector)
                defining = [curve.center, np.asarray(curve.center) + u, np.asarray(curve.center) + v]
                piece = _Circular(chart(curve.center), flat(u), flat(v), curve.start_angle, curve.sweep_angle)
            else:
                return None
            if max(off(point) for point in defining) > tolerance:
                return None
            # The chart curve must run between the edge's own vertices.
            for parameter, point in ((0.0, ends[0]), (1.0, ends[1])):
                if float(np.linalg.norm(piece.point(parameter) - chart(point))) > tolerance:
                    return None
            pieces.append(piece)
            # Close what is left between the curve's end and the vertex it shares with the next edge.
            for parameter, point in ((0.0, ends[0]), (1.0, ends[1])):
                if np.any(piece.point(parameter) != chart(point)):
                    pieces.append(_Line(piece.point(parameter), chart(point)))
        loops.append(pieces)
    board = _Chart(loops)

    heights = [_dot(normal, _minus(_exact(point), origin)) for point in (segment.start, segment.end)]
    size = sqrt(float(_dot(normal, normal)))
    far = [abs(float(item)) / size > tolerance for item in heights]
    if not any(far):
        return _lying(board, chart(segment.start), chart(segment.end), tolerance)
    if all(far) and (heights[0] > 0) == (heights[1] > 0):
        return []
    sine = abs(float(heights[1] - heights[0])) / size / segment.length
    if sine <= PLANE_SINE:
        raise _Unsettled
    step = heights[1] - heights[0]
    bound = Fraction(tolerance) * Fraction(size)
    near_low, near_high = sorted(((-bound - heights[0]) / step, (bound - heights[0]) / step))
    low, high = max(Fraction(0), near_low), min(Fraction(1), near_high)
    if low > high:
        return []                                               # ends short of the plane
    return _met(board, chart, segment, float(low), float(high), float(-heights[0] / step))


def _cylinder(geometry, face, segment):
    surface = face.surface
    axis = np.asarray(surface.axis, dtype=float)
    radial = np.asarray(surface.radial_direction, dtype=float)
    around = np.asarray(surface.circumferential_direction, dtype=float)
    radius, tolerance = float(surface.radius), segment.tolerance

    def cylindrical(point):
        offset = np.asarray(point, dtype=float) - surface.origin
        a, b, height = float(offset @ radial), float(offset @ around), float(offset @ axis)
        return atan2(b, a), height, hypot(a, b)

    def near(angle, reference):
        return angle - 2.0 * pi * round((angle - reference) / (2.0 * pi))

    if _apart(geometry, face, segment):
        return []
    # The boundary unrolled to (radius * angle, height): rulings and circles are straight there.
    loops = []
    bounds = None
    for loop in (face.loop, *face.holes):
        pieces, previous, first_point = [], None, None
        for oriented in loop:
            edge = geometry.edges[oriented.edge]
            curve = edge.curve
            ids = (edge.start, edge.end) if oriented.forward else (edge.end, edge.start)
            ends = [cylindrical(geometry.vertex_position(item)) for item in ids]
            if any(abs(item[2] - radius) > tolerance for item in ends):
                return None
            angle = ends[0][0]
            if previous is not None:
                angle = near(angle, previous[0])
            elif bounds is not None:
                angle = bounds[0] + (angle - bounds[0]) % (2.0 * pi)
            if type(curve) is Straight:
                if radius * abs(near(ends[1][0], angle) - angle) > tolerance:
                    return None                                 # not a ruling
                end_angle = angle
            elif type(curve) is Arc:
                frame = geometry.arc_frame(oriented.edge)
                centre = cylindrical(frame.center)
                turn = float(np.cross(frame.e1, frame.e2) @ axis)
                # The swept arc stays on the parallel of its first end.
                level = float(np.asarray(surface.origin) @ axis) + ends[0][1]
                if (centre[2] > tolerance or _swept_off(frame, axis, level) > tolerance
                        or abs(frame.radius - radius) > tolerance or abs(ends[0][1] - ends[1][1]) > tolerance):
                    return None                                 # not a circle about the axis
                sweep = frame.sweep if turn > 0 else -frame.sweep
                end_angle = angle + (sweep if oriented.forward else -sweep)
                if abs(near(ends[1][0], end_angle) - end_angle) * radius > tolerance:
                    return None
            else:
                return None
            start = np.asarray((radius * angle, ends[0][1]))
            stop = np.asarray((radius * end_angle, ends[1][1]))
            if previous is not None and float(np.linalg.norm(start - previous[1])) > tolerance:
                return None
            if previous is not None and np.any(previous[1] != start):
                pieces.append(_Line(previous[1], start))        # no gap between one edge and the next
            first_point = start if first_point is None else first_point
            pieces.append(_Line(start, stop))
            previous = (end_angle, stop)
        if float(np.linalg.norm(previous[1] - first_point)) > tolerance:
            return None                                         # goes round the cylinder
        if np.any(previous[1] != first_point):
            pieces.append(_Line(previous[1], first_point))
        if bounds is None:
            low = min(float(piece.first[0]) for piece in pieces) / radius
            high = max(float(piece.first[0]) for piece in pieces) / radius
            if high - low > 2.0 * pi - 1.0e-6:
                return None
            bounds = (low, high)
        loops.append(pieces)
    board = _Chart(loops)

    def unrolled(point):
        angle, height, _rho = cylindrical(point)
        return np.asarray((radius * near(angle, 0.5 * (bounds[0] + bounds[1])), height))

    offset = segment.start - surface.origin
    across = offset - float(offset @ axis) * axis
    motion = segment.vector - float(segment.vector @ axis) * axis
    rho = [cylindrical(segment.start)[2], cylindrical(segment.end)[2]]
    if float(np.linalg.norm(motion)) <= tolerance:              # parallel to the axis
        if all(abs(item - radius) <= tolerance for item in rho):
            first, second = unrolled(segment.start), unrolled(segment.end)
            if abs(first[0] - second[0]) > tolerance:
                raise _Unsettled
            return _lying(board, first, np.asarray((first[0], second[1])), tolerance)
        if all(abs(item - radius) > GRAZE * tolerance for item in rho):
            return []
        raise _Unsettled
    a = float(motion @ motion)
    nearest = -float(across @ motion) / a
    closest = float(np.linalg.norm(across + nearest * motion))
    if closest > radius + GRAZE * tolerance:
        return []
    if closest >= radius - GRAZE * tolerance:                    # grazing
        if not any(abs(item - radius) <= GRAZE * tolerance for item in rho) and not 0.0 <= nearest <= 1.0:
            return []
        raise _Unsettled
    def reach(rho_at):
        return sqrt(max(0.0, (rho_at - closest) * (rho_at + closest)) / a)

    half, inner, outer = reach(radius), reach(radius - tolerance), reach(radius + tolerance)
    middle = 0.5 * (bounds[0] + bounds[1])
    found = []
    for side in (-1.0, 1.0):
        parameter = nearest + side * half
        low, high = sorted((nearest + side * inner, nearest + side * outer))
        low, high = max(0.0, low), min(1.0, high)               # the stretch within tolerance of the wall
        if low > high:
            continue
        spot = across + parameter * motion
        sine = abs(float(spot @ motion)) / (float(np.linalg.norm(spot)) * segment.length)
        if sine <= CURVED_SINE or ((high - low) * segment.length) ** 2 > 2.0 * radius * tolerance:
            raise _Unsettled                                    # too long to be straight when unrolled
        reference = near(cylindrical(segment.start + parameter * segment.vector)[0], middle)

        def chart(point, reference=reference):
            angle, height, _rho = cylindrical(point)
            return np.asarray((radius * near(angle, reference), height))

        found += _met(board, chart, segment, low, high, parameter)
    return found


def _patch_corners(geometry, face, tolerance):
    """``p00, p10, p01, p11`` of a bilinear patch whose four sides are the face's four straight edges."""

    if face.holes or len(face.loop) != 4:
        return None
    edges = [geometry.edges[item.edge] for item in face.loop]
    if any(type(edge.curve) is not Straight for edge in edges):
        return None
    ring = [geometry.vertex_position(edge.start if item.forward else edge.end)
            for edge, item in zip(edges, face.loop)]
    surface = face.surface
    if type(surface) is RuledSurface:
        rails = (surface.first_boundary, surface.second_boundary)
    elif not surface.has_boundaries:
        return ring[0], ring[1], ring[3], ring[2]
    elif len(surface.left) == 2 and len(surface.right) == 2:
        rails = (surface.bottom, surface.top)
    else:
        return None
    if any(len(rail) != 2 for rail in rails):
        return None
    corners = (rails[0][0], rails[0][1], rails[1][0], rails[1][1])
    cycle = (corners[0], corners[1], corners[3], corners[2])
    for order in (cycle, cycle[::-1]):
        for shift in range(4):
            if all(np.linalg.norm(ring[i] - order[(i + shift) % 4]) <= tolerance for i in range(4)):
                return corners
    return None


def _line_distance(point, segment) -> float:
    offset = point - segment.start
    along = float(offset @ segment.vector) / segment.length ** 2
    return float(np.linalg.norm(offset - along * segment.vector))


def _near_sides(sides, segment, margin) -> None:
    """Refuse a segment within the margin of two sides at places apart along it: it may run in the patch."""

    slack = margin / segment.length
    touched = []
    for first, second in sides:
        side = second - first
        normal = np.cross(side, segment.vector)
        length = float(np.linalg.norm(normal))
        if length <= 1.0e-9 * float(np.linalg.norm(side)) * segment.length:
            if _line_distance(first, segment) <= margin:
                raise _Unsettled                                # along a side
            continue
        if abs(float((first - segment.start) @ normal)) / length > margin:
            continue
        along = float(np.cross(first - segment.start, side) @ np.cross(segment.vector, side)) / length ** 2
        on_side = float(np.cross(segment.start - first, segment.vector) @ np.cross(side, segment.vector)) / length ** 2
        if -1.0e-3 <= on_side <= 1.0 + 1.0e-3 and -slack <= along <= 1.0 + slack:
            touched.append(along * segment.length)
    if touched and max(touched) - min(touched) > 100.0 * margin:
        raise _Unsettled


def _separate(hull, piece, tolerance) -> bool:
    """Whether some direction shows the piece of segment and the hull of four points farther apart than that."""

    base = hull[0]
    hull, piece = hull - base, piece - base
    if float(np.maximum(hull.min(axis=0) - piece.max(axis=0), piece.min(axis=0) - hull.max(axis=0)).max()) > tolerance:
        return True
    along = piece[1] - piece[0]
    for first, second in ((hull[3], hull[2] - hull[1]), (along, hull[2]), (along, hull[1])):
        axis = np.asarray((first[1] * second[2] - first[2] * second[1], first[2] * second[0] - first[0] * second[2],
                           first[0] * second[1] - first[1] * second[0]))
        length = float(np.linalg.norm(axis))
        if length == 0.0:
            continue
        hull_at, piece_at = hull @ axis, piece @ axis
        if max(piece_at.min() - hull_at.max(), hull_at.min() - piece_at.max()) > tolerance * length:
            return True
    return False


def _clear(p00, b, c, d, segment, judged) -> None:
    """Refuse unless the segment, away from the ``judged`` ranges, stays farther than tolerance from the patch.

    A subpatch of a bilinear patch lies in the hull of its four corners. Without this a segment running in the
    patch, whose line has its only root far outside, would be answered as no contact.
    """

    pending, left = [], 0.0
    # Only the segment's own part of each range: a root beyond an end adds no piece to prove.
    own = sorted((max(0.0, low), min(1.0, high)) for low, high in judged if high > 0.0 and low < 1.0)
    for low, high in (*own, (1.0, 1.0)):
        if low > left:
            pending.append((left, low, 0.0, 1.0, 0.0, 1.0))
        left = max(left, high)
    budget = _BUDGET
    while pending:
        t0, t1, u0, u1, v0, v1 = pending.pop()
        budget -= 1
        if budget < 0:
            raise _Unsettled
        hull = np.asarray([p00 + u * b + v * c + u * v * d for u in (u0, u1) for v in (v0, v1)])
        piece = np.asarray((segment.start + t0 * segment.vector, segment.start + t1 * segment.vector))
        if _separate(hull, piece, segment.tolerance):
            continue
        sizes = ((t1 - t0) * segment.length,
                 float(max(np.linalg.norm(hull[2] - hull[0]), np.linalg.norm(hull[3] - hull[1]))),
                 float(max(np.linalg.norm(hull[1] - hull[0]), np.linalg.norm(hull[3] - hull[2]))))
        if max(sizes) <= 2.0 * segment.tolerance:
            raise _Unsettled
        widest = sizes.index(max(sizes))
        for half in (0, 1):
            item = [t0, t1, u0, u1, v0, v1]
            item[2 * widest + 1 - half] = 0.5 * (item[2 * widest] + item[2 * widest + 1])
            pending.append(tuple(item))


def _patch(geometry, face, segment):
    tolerance = segment.tolerance
    corners = _patch_corners(geometry, face, tolerance)
    if corners is None:
        return None
    if _apart(geometry, face, segment):
        return []
    p00, p10, p01, p11 = (np.asarray(item, dtype=float) for item in corners)
    b, c, d = p10 - p00, p01 - p00, p11 - p10 - p01 + p00
    size = max(float(np.linalg.norm(item)) for item in (b, c, p11 - p00, segment.vector))
    margin = max(GRAZE * tolerance, 1.0e-6 * size)
    sides = ((p00, p10), (p10, p11), (p11, p01), (p01, p00))
    _near_sides(sides, segment, margin)
    normal = np.cross(b, c)
    if float(np.linalg.norm(normal)) > 0.0:
        unit = normal / np.linalg.norm(normal)
        if abs(float((p11 - p00) @ unit)) <= margin and all(
                abs(float((point - p00) @ unit)) <= margin for point in (segment.start, segment.end)):
            raise _Unsettled                                    # lies in the plane of a flat patch

    # Points of the segment's line on the patch surface, from two planes through the line: exact coefficients
    # of  alpha + beta*u + gamma*v + delta*u*v = 0.
    start = _exact(segment.start)
    w = _minus(_exact(segment.end), start)
    e00, e10, e01, e11 = (_exact(item) for item in (p00, p10, p01, p11))
    eb, ec = _minus(e10, e00), _minus(e01, e00)
    ed = _minus(_minus(e11, e10), ec)
    axis = min(range(3), key=lambda i: abs(w[i]))
    n1 = _cross(w, tuple(Fraction(int(i == axis)) for i in range(3)))
    n2 = _cross(w, n1)
    f = [(_dot(n, _minus(e00, start)), _dot(n, eb), _dot(n, ec), _dot(n, ed)) for n in (n1, n2)]
    (a1, b1, c1, d1), (a2, b2, c2, d2) = f
    pairs: list[tuple[float, float]] = []
    if d1 == 0 and d2 == 0:
        det = b1 * c2 - b2 * c1
        if det:
            pairs.append((float((c1 * a2 - c2 * a1) / det), float((b2 * a1 - b1 * a2) / det)))
        elif not any(_cross(eb, ec)):
            raise _Unsettled                                    # a patch without area
    else:
        big_a, big_b, big_c = d2 * a1 - d1 * a2, d2 * b1 - d1 * b2, d2 * c1 - d1 * c2
        alpha, beta, gamma, delta = f[1] if abs(d2) >= abs(d1) else f[0]
        swapped = abs(big_b) > abs(big_c)
        if swapped:
            big_b, big_c, beta, gamma = big_c, big_b, gamma, beta
        if big_c == 0:
            if big_a == 0:
                raise _Unsettled                                # the line lies on the surface
        else:
            qa = -delta * big_b
            qb = beta * big_c - gamma * big_b - delta * big_a
            qc = alpha * big_c - gamma * big_a

            def other(first):
                return -(float(big_a) + float(big_b) * first) / float(big_c)

            values: list[float] = []
            if qa == 0:
                if qb:
                    values = [float(-qc / qb)]
                elif qc == 0:
                    raise _Unsettled
            else:
                disc = qb * qb - 4 * qa * qc
                if disc > 0:
                    root = sqrt(float(disc))
                    half = -0.5 * (float(qb) + (root if qb >= 0 else -root))
                    values = [half / float(qa), float(qc) / half] if half else [0.0]
                else:
                    u = float(-qb / (2 * qa))
                    u, v = (other(u), u) if swapped else (u, other(u))
                    spot = p00 + u * b + v * c + u * v * d
                    if disc == 0 or (-0.1 <= u <= 1.1 and -0.1 <= v <= 1.1 and _line_distance(spot, segment) <= margin):
                        raise _Unsettled                        # a touch, or close to one
            pairs = [(other(value), value) if swapped else (value, other(value)) for value in values]

    found, judged = [], []
    for u, v in pairs:
        if not (-0.5 <= u <= 1.5 and -0.5 <= v <= 1.5):
            continue
        spot = p00 + u * b + v * c + u * v * d
        parameter = float((spot - segment.start) @ segment.vector) / segment.length ** 2
        across = np.cross(b + v * d, c + u * d)
        sine = abs(float(across @ segment.vector)) / (float(np.linalg.norm(across)) * segment.length)
        # Within tolerance of the surface this far to each side of the crossing: the flatter, the farther.
        reach = tolerance / (max(sine, _EPSILON) * segment.length)
        if sine > CURVED_SINE:
            # Out to where the twist could bring the surface back, the line is only farther from it.
            su, sv = b + v * d, c + u * d
            twist = float(np.linalg.norm(d) * np.linalg.norm(su) * np.linalg.norm(sv))
            far = segment.length if twist == 0.0 else min(
                sine * float(np.linalg.norm(across)) ** 2 / (2.0 * twist), size / 8.0)
            window = max(2.0 * reach, far / segment.length)
            judged.append((parameter - window, parameter + window))
        low, high = max(0.0, parameter - reach), min(1.0, parameter + reach)
        if low > high:
            continue                                            # ends short of the surface
        if not sine > CURVED_SINE:
            raise _Unsettled
        # Over this stretch the surface is its tangent plane, if the twist is below tolerance there.
        if (tolerance / sine) ** 2 * float(np.linalg.norm(d)) > tolerance * float(np.linalg.norm(across)):
            raise _Unsettled
        ends = [segment.start + item * segment.vector for item in (low, high)]
        gap, fraction = min(_closest_to(ends[0], ends[1], first, second) for first, second in sides)
        at = min(high, max(low, parameter))
        if gap <= tolerance:
            state = "on"
            here = segment.start + at * segment.vector
            if min(_segment_distance(here, first, second) for first, second in sides) > tolerance:
                at = low + fraction * (high - low)              # met beside the crossing: report it there
        else:
            tangents = np.column_stack((b + v * d, c + u * d))
            images = [np.asarray((u, v)) + np.linalg.lstsq(tangents, end - spot, rcond=None)[0] for end in ends]
            if not _meets_square(*images):
                continue
            state = "in"
        found.append(("point", at, state))
    _clear(p00, b, c, d, segment, judged)
    return found


def straight_face_contacts(geometry, face_id: int, start, end, tolerance: float):
    """The segment's parameter ranges and points on the face material, or ``None`` when not proved.

    Each item is ``("range", low, high)`` or ``("point", parameter, "in" or "on")``, parameters in [0, 1].
    """

    face = geometry.faces[face_id]
    handler = {Plane: _plane, Cylinder: _cylinder, RuledSurface: _patch, CoonsSurface: _patch}.get(type(face.surface))
    if handler is None:
        return None
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    magnitude = float(max(np.max(np.abs(start)), np.max(np.abs(end))))
    segment = _Segment(start, end, tolerance + 64.0 * _EPSILON * magnitude)
    try:
        return handler(geometry, face, segment)
    except (_Unsettled, ArithmeticError, AttributeError, GeometryError, ValueError):
        return None


# --- plates that clipping takes -------------------------------------------------------------------------------

class UndecidedPlateContact(Exception):
    """The segment is so close to the plate that contact can neither be proved nor excluded.

    ``places`` holds every contact there can be, in the form of the answer, or nothing when that is not known.
    """

    def __init__(self, places=()):
        super().__init__()
        self.places = places


def _nearest(vector, low, high) -> tuple[float, float]:
    """The distance between the segments 0-``vector`` and ``low``-``high``, and the station on the first.

    Each value compared is the distance between a point of one and a point of the other, so none is too small.
    """

    (ux, uy, uz), (wx, wy, wz) = vector, low
    vx, vy, vz = high[0] - wx, high[1] - wy, high[2] - wz
    uu, vv, uv = ux * ux + uy * uy + uz * uz, vx * vx + vy * vy + vz * vz, ux * vx + uy * vy + uz * vz
    uw, vw = ux * wx + uy * wy + uz * wz, vx * wx + vy * wy + vz * wz
    pairs = [(0.0, -vw / vv), (1.0, (uv - vw) / vv), (min(1.0, max(0.0, uw / uu)), 0.0),
             (min(1.0, max(0.0, (uw + uv) / uu)), 1.0)]
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    squared = nx * nx + ny * ny + nz * nz
    if squared > 0.0:
        station = ((wy * vz - wz * vy) * nx + (wz * vx - wx * vz) * ny + (wx * vy - wy * vx) * nz) / squared
        if 0.0 < station < 1.0:
            pairs.append((station, (station * uv - vw) / vv))
    best = None
    for station, other in pairs:
        other = min(1.0, max(0.0, other))
        x, y, z = station * ux - wx - other * vx, station * uy - wy - other * vy, station * uz - wz - other * vz
        distance = x * x + y * y + z * z
        if best is None or distance < best[0]:
            best = (distance, station)
    return sqrt(best[0]), best[1]


def _off_side(first, second, station, side) -> float:
    """How far the point at ``station`` of the segment is from a side."""

    (ax, ay, az), (bx, by, bz), ((px, py, pz), (qx, qy, qz)) = first, second, side
    x, y, z = ax + station * (bx - ax) - px, ay + station * (by - ay) - py, az + station * (bz - az) - pz
    ex, ey, ez = qx - px, qy - py, qz - pz
    squared = ex * ex + ey * ey + ez * ez
    along = 0.0 if squared == 0.0 else min(1.0, max(0.0, (x * ex + y * ey + z * ez) / squared))
    return hypot(x - along * ex, y - along * ey, z - along * ez)


def _stretch(first, second, side, station, tolerance) -> tuple[float, float]:
    """The stations within ``tolerance`` of a side, around one that is. A side is convex: they are one interval."""

    def near(at):
        return _off_side(first, second, at, side) <= tolerance

    unit = tolerance / hypot(*_minus(second, first))
    ends = []
    for limit, way in ((0.0, -1.0), (1.0, 1.0)):
        inside, step = station, unit
        while True:                                             # a contact is mostly a few tolerances long
            outside = min(1.0, max(0.0, station + way * step))
            if not near(outside):
                break
            inside, step = outside, 2.0 * step
            if outside == limit:
                break
        while abs(outside - inside) > 0.01 * unit:
            middle = 0.5 * (inside + outside)
            if middle in (inside, outside):
                break
            inside, outside = (middle, outside) if near(middle) else (inside, middle)
        ends.append(inside)
    return ends[0], ends[1]


def _together(spots, slack) -> list[list]:
    """The spots in groups that overlap, or are ``slack`` apart at most."""

    groups: list[list] = []
    reach = 0.0
    for item in sorted(spots, key=lambda spot: spot[:4]):
        if not groups or item[0] > reach + slack:
            groups.append([])
            reach = item[1]
        groups[-1].append(item)
        reach = max(reach, item[1])
    return groups


def contacts_the_clip_misses(loops, plane, fitted, start, end, tolerance, rounding, found, verdict, holds, clip):
    """Contacts within ``tolerance`` of a plate that its exact clip did not report.

    ``loops`` are the plate's stored corners and ``plane`` its (origin, unit normal), ``fitted`` to them or stored.
    ``rounding`` is how far storing the coordinates can have moved the two against each other. Nothing is decided in
    the first ``rounding`` past the tolerance, nor, over the material of a fitted plane, in what its corners lie off
    it: ``UndecidedPlateContact``. ``found`` holds the clip's own (low, high) stations on the segment; ``verdict``
    is "parallel" when it called the segment parallel to the plate and off it, "in plane" when it clipped it there.
    ``holds(point)`` tells whether the material has the foot of ``point``; ``clip()`` gives the (ranges, points) of
    the segment's image in the plane.

    The answer has items ``("range", low, high)`` and ``("point", station, "in" or "on")``, stations in [0, 1].
    Nothing else can be missed: a point within tolerance of the plate is within tolerance of a side, or it is over
    the material and close to the plane. Height is linear along the segment, so the second is so at an end, or the
    segment passes a side, or it crosses the material, and that the clip reports unless it said ``parallel``.
    """

    (ox, oy, oz), (nx, ny, nz) = plane
    heights = [nx * (x - ox) + ny * (y - oy) + nz * (z - oz) for x, y, z in (start, end)]
    off = max([abs(nx * (x - ox) + ny * (y - oy) + nz * (z - oz)) for loop in loops for x, y, z in loop])
    band = tolerance + rounding + off
    if min(heights) > band or max(heights) < -band:
        return []
    # Measured from the start of the segment: far from the origin the coordinates themselves lose the digits.
    ax, ay, az = start
    vector = (end[0] - ax, end[1] - ay, end[2] - az)
    # Only the part of the segment that is close to the plane can be near a side; it is cut out with room to spare.
    low, high = 0.0, 1.0
    rate = heights[1] - heights[0]
    if abs(rate) > 4.0 * band:
        low, high = sorted(((-2.0 * band - heights[0]) / rate, (2.0 * band - heights[0]) / rate))
        low, high = max(0.0, low - 1.0e-9), min(1.0, high + 1.0e-9)
    box = [(min(low * step, high * step) - band, max(low * step, high * step) + band) for step in vector]
    (lx, hx), (ly, hy), (lz, hz) = box
    near = []
    for loop in loops:
        x, y, z = loop[-1]
        previous = (x - ax, y - ay, z - az)
        for x, y, z in loop:
            corner = (x - ax, y - ay, z - az)
            px, py, pz = previous
            x, y, z = corner
            if not (px < lx and x < lx or px > hx and x > hx or py < ly and y < ly or py > hy and y > hy
                    or pz < lz and z < lz or pz > hz and z > hz):
                distance, station = _nearest(vector, previous, corner)
                if distance <= tolerance + rounding:
                    near.append((distance, station, (previous, corner)))
            previous = corner
    ends_near = verdict != "in plane" and min(map(abs, heights)) <= band
    if not near and not ends_near and verdict != "parallel":
        return []

    length = hypot(*vector)
    slack, far = 4.0 * tolerance / length, 1000.0 * tolerance / length
    first, second = (0.0, 0.0, 0.0), vector
    warp = off if fitted else 0.0
    parallel = verdict == "parallel"
    unsure = [station for distance, station, _side in near if distance > tolerance]
    near = [item for item in near if item[0] <= tolerance]
    doubt = tolerance + warp + rounding

    def settled(answer):
        if any(high > low for low, high in found):              # what the clip says of a stretch in the plane stays
            return answer
        reported = [*found, *(item[1:3] if item[0] == "range" else item[1:2] * 2 for item in answer)]
        if any(not any(low - slack <= station <= high + slack for low, high in reported) for station in unsure):
            # As if storing the coordinates had hidden the contact: it matters only when that is another answer.
            other = contacts_the_clip_misses(loops, plane, fitted, start, end, tolerance + rounding, 0.0, found,
                                             verdict, holds, clip)
            if len(other) != len(answer) or any(
                    here[0] != there[0] or abs(here[1] - there[1]) > slack
                    or here[0] == "range" and abs(here[2] - there[2]) > slack for here, there in zip(answer, other)):
                raise UndecidedPlateContact([*answer, *other])
        return answer

    ranges, spots = [], []                                      # spots: (low, high, distance, station, state)
    if verdict != "in plane":
        close = [abs(height) <= tolerance for height in heights]
        if not found and (all(close) or parallel and any(close)):   # lies on the plate
            low_end, high_end = 0.0, 1.0
            if not all(close):                                  # drifts off: only the part within tolerance counts
                part = (tolerance - min(map(abs, heights))) / abs(heights[1] - heights[0])
                low_end, high_end = (0.0, part) if close[0] else (1.0 - part, 1.0)
            stretches, touches = clip()
            for low, high in [*stretches, *((item, item) for item in touches)]:
                low, high = max(low, low_end), min(high, high_end)
                if high - low > slack:
                    ranges.append((low, high))
                elif high >= low:
                    spots.append((low, high, 0.0, low, "on"))
        elif not found and parallel and heights[0] * heights[1] < 0.0:
            crossing = heights[0] / (heights[0] - heights[1])
            stretches, touches = clip()
            if any(low - slack <= crossing <= high + slack for low, high in stretches):
                raise UndecidedPlateContact                     # passes through, too flat for a point
        else:
            for limit, point in ((0.0, start), (1.0, end)):
                height = abs(heights[int(limit)])
                if height > doubt or not holds(point):
                    continue
                if height <= tolerance:
                    spots.append((limit, limit, height, limit, "in"))
                elif not found and all(_off_side(first, second, limit, side) > tolerance for _d, _s, side in near):
                    raise UndecidedPlateContact                 # e.g. within the warp of a plate that is not quite flat
            if near and not found and all(tolerance < abs(height) <= doubt for height in heights):
                raise UndecidedPlateContact

    # Sides the segment runs along, less what is reported already.
    known = sorted([item for item in found if item[1] > item[0]] + ranges)
    beside = []
    for _distance, _station, side in near:
        low, high = sorted(min(1.0, max(0.0, _dot(second, corner) / length / length)) for corner in side)
        if high - low > slack and _off_side(first, second, low, side) <= tolerance >= _off_side(first, second, high, side):
            beside.append((low, high))
    for low, high in sorted(beside):
        whole = high - low
        for a, b in known:
            if b <= low:
                continue
            if a >= high:
                break
            if a - low > far:
                ranges.append((low, a))
            low = max(low, b)
        if high - low > (far if high - low < whole else slack):
            ranges.append((low, high))
        known = sorted([item for item in found if item[1] > item[0]] + ranges)
    if known or found and verdict == "in plane":                # a range is reported without the points beside it
        for _distance, station, side in near:
            if any(a - slack <= station <= b + slack for a, b in known):
                continue
            low, high = _stretch(first, second, side, station, tolerance)
            if high - low > far and not any(low <= b + slack and high >= a - slack for a, b in known):
                ranges.append((low, high))                      # but this is no point
                known.append((low, high))
        return settled([("range", low, high) for low, high in sorted(ranges)])
    if not near and not spots:
        return settled([])

    crossing = heights[0] / (heights[0] - heights[1]) if heights[0] != heights[1] else None
    for distance, station, side in near:
        low, high = _stretch(first, second, side, station, tolerance)
        if crossing is not None and low <= crossing <= high:
            distance, station = -1.0, crossing                  # where the clip would have put it
        spots.append((low, high, distance, station, "on"))
    spots += [(low, high, -2.0, low, None) for low, high in found]
    answer = []
    groups = _together(spots, slack)
    reach = tolerance / abs(heights[1] - heights[0]) if crossing is not None else 0.0
    if any(after[0][0] - before[-1][0] <= 2.0 * reach for before, after in zip(groups, groups[1:])):
        # So flat that it may be within tolerance from one side of the plate to the next: then that is one contact.
        spots += [(max(low, crossing - reach), min(high, crossing + reach), inf, 0.0, "over") for low, high in clip()[0]
                  if low <= crossing + reach and high >= crossing - reach]
        groups = _together(spots, slack)
    for group in groups:
        if any(item[4] is None for item in group):
            continue                                            # the clip reported this contact
        places = [item[0] for item in group if item[4] != "over"]
        if not places:                                          # reaches the tolerance just where the material begins
            if group[-1][1] - group[0][0] > slack:
                raise UndecidedPlateContact
            continue
        best = min(group, key=lambda spot: spot[2])
        if not found and len(places) < len(group) and max(places) - min(places) > far:
            ranges.append((min(item[0] for item in group), max(item[1] for item in group)))
        else:                                                   # ranges would displace the points of the clip
            answer.append(("point", best[3], "on" if any(item[4] == "on" for item in group) else "in"))
    if ranges and answer:
        raise UndecidedPlateContact
    return settled([("range", low, high) for low, high in sorted(ranges)] or answer)
