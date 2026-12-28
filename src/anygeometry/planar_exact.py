"""Exact planar charts and line clipping (robust-predicate slice R1a).

Every decision here is made in exact rational arithmetic on stored doubles
(``exact_predicates`` T1/T4), so it is independent of floating-point rounding:

* :class:`ExactPlane` is the affine chart ``origin + u U + v V`` of a ``Plane``
  record; ``uv(X)`` gives the exact coordinates of the orthogonal projection
  of ``X`` (Cramer with ``N = U x V``), the rational counterpart of
  ``Plane.local_uv``'s least-squares solve.
* :class:`ExactLine` is ``anchor + s direction`` with exact anchor and
  direction; :func:`plane_plane_line` builds the intersection line of two
  plane records exactly (generated-curve definition, inventory A7).
* :func:`clip_line_to_region` clips a line in a chart against a straight-edged
  region (outer loop minus holes): exact crossing parameters, every gap
  classified by exact point-in-region, closed intervals plus isolated touch
  points, as ``polygon.intersection(line)`` would report them for the exact
  inputs.
* :func:`coplanar_contacts` finds where the boundaries of two straight-edged
  regions of one plane touch within a length tolerance, decided exactly on the
  stored points (docs/coplanar-boundary-contact.md).

Floats leave this module only as coordinates (``to_float``).
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Sequence

from .errors import GeometryError
from .exact_predicates import Outcome, exact, exact_cross, exact_dot, exact_vector, point_in_polygon

__all__ = [
    "ExactLine",
    "ExactPlane",
    "canonical_face_plane",
    "clip_line_to_region",
    "coplanar_contacts",
    "plane_plane_line",
    "point_in_region",
    "region_is_simple",
    "to_float",
]


def to_float(values) -> tuple[float, ...]:
    return tuple(float(value) for value in values)


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _scale(a, k):
    return tuple(x * k for x in a)


@dataclass(frozen=True)
class ExactPlane:
    """The exact affine chart of a ``Plane`` record (origin, u_vector, v_vector)."""

    origin: tuple
    u_vector: tuple
    v_vector: tuple

    @classmethod
    def from_plane(cls, plane) -> "ExactPlane":
        return cls(exact_vector(plane.origin), exact_vector(plane.u_vector), exact_vector(plane.v_vector))

    def __post_init__(self):
        normal = exact_cross(self.u_vector, self.v_vector)
        scale = exact_dot(normal, normal)
        if scale == 0:
            raise GeometryError("plane parameter vectors must be independent")
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "_scale", scale)
        object.__setattr__(self, "_dual_u", exact_cross(self.v_vector, normal))
        object.__setattr__(self, "_dual_v", exact_cross(normal, self.u_vector))

    def uv(self, point) -> tuple[Fraction, Fraction]:
        """Exact chart coordinates of the orthogonal projection of ``point``."""
        offset = _sub(exact_vector(point), self.origin)
        return exact_dot(offset, self._dual_u) / self._scale, exact_dot(offset, self._dual_v) / self._scale

    def uv_direction(self, vector) -> tuple[Fraction, Fraction]:
        vector = exact_vector(vector)
        return exact_dot(vector, self._dual_u) / self._scale, exact_dot(vector, self._dual_v) / self._scale

    def world(self, u, v) -> tuple:
        return _add(self.origin, _add(_scale(self.u_vector, exact(u)), _scale(self.v_vector, exact(v))))

    def offset(self) -> Fraction:
        """``N . origin`` (the plane is ``N . X = offset``)."""
        return exact_dot(self.normal, self.origin)


@dataclass(frozen=True)
class ExactLine:
    """``anchor + s * direction`` with exact anchor and non-zero exact direction."""

    anchor: tuple
    direction: tuple

    @classmethod
    def from_floats(cls, point, direction) -> "ExactLine":
        return cls(exact_vector(point), exact_vector(direction))

    def __post_init__(self):
        if all(value == 0 for value in self.direction):
            raise GeometryError("degenerate line direction")

    def at(self, s) -> tuple:
        return _add(self.anchor, _scale(self.direction, exact(s)))

    def squared_speed(self) -> Fraction:
        return exact_dot(self.direction, self.direction)

    def plane_parameter(self, plane: ExactPlane) -> Fraction | None:
        """Parameter of the crossing with ``plane``, or ``None`` when exactly parallel."""
        denominator = exact_dot(plane.normal, self.direction)
        if denominator == 0:
            return None
        return exact_dot(plane.normal, _sub(plane.origin, self.anchor)) / denominator


def canonical_face_plane(points: Sequence) -> ExactPlane | None:
    """The exact plane through stored loop vertices in their authored frame.

    Origin = the first vertex; ``U`` = the first later vertex not equal to it;
    ``V`` = the last vertex (scanning backwards) whose offset is not exactly
    parallel to ``U``. ``None`` when every vertex is collinear. A deterministic
    function of the stored doubles (no SVD, no thresholds).
    """
    vertices = [exact_vector(point) for point in points]
    origin = vertices[0]
    first = next((_sub(point, origin) for point in vertices[1:] if any(_sub(point, origin))), None)
    if first is None:
        return None
    for point in reversed(vertices[1:]):
        second = _sub(point, origin)
        if any(exact_cross(first, second)):
            return ExactPlane(origin, first, second)
    return None


def plane_plane_line(first: ExactPlane, second: ExactPlane) -> ExactLine | None:
    """The exact intersection line of two planes, or ``None`` when exactly parallel.

    Direction ``N1 x N2``; anchor = the point of the line closest to the first
    plane's origin (exact Cramer solution of ``N1.x = N1.O1, N2.x = N2.O2,
    D.x = D.O1``).
    """
    direction = exact_cross(first.normal, second.normal)
    if all(value == 0 for value in direction):
        return None
    rows = (first.normal, second.normal, direction)
    right = (first.offset(), second.offset(), exact_dot(direction, first.origin))
    determinant = exact_dot(rows[0], exact_cross(rows[1], rows[2]))
    # Cramer: x = (r0 (n2 x d) + r1 (d x n1) + r2 (n1 x n2)) / det
    terms = (exact_cross(rows[1], rows[2]), exact_cross(rows[2], rows[0]), exact_cross(rows[0], rows[1]))
    anchor = tuple(sum(right[i] * terms[i][k] for i in range(3)) / determinant for k in range(3))
    return ExactLine(anchor, direction)


def _cross2(a, b) -> Fraction:
    return a[0] * b[1] - a[1] * b[0]


def point_in_region(point, loops: Sequence[Sequence]) -> Outcome:
    """``ABOVE`` inside, ``EQUAL`` on a boundary, ``BELOW`` outside; ``loops[0]`` outer, the rest holes.

    Prerequisite (checked by callers with :func:`region_is_simple`): simple,
    non-degenerate loops whose holes lie inside the outer loop.
    """
    if not loops:
        raise GeometryError("a region needs at least its outer loop")
    outer = point_in_polygon(point, loops[0])
    if outer is not Outcome.ABOVE:
        return outer
    for hole in loops[1:]:
        inside_hole = point_in_polygon(point, hole)
        if inside_hole is Outcome.EQUAL:
            return Outcome.EQUAL
        if inside_hole is Outcome.ABOVE:
            return Outcome.BELOW
    return Outcome.ABOVE


def clip_line_to_region(anchor_uv, direction_uv, loops: Sequence[Sequence]):
    """Exact intersection of the chart line ``anchor + s direction`` with a closed region.

    ``loops`` are straight-edged chart polygons (exact rational vertices), the
    first the outer boundary, the rest holes (prerequisite: :func:`region_is_simple`).
    Returns ``(intervals, points)``: sorted closed parameter intervals
    ``(s0, s1)``, ``s0 < s1``, where the line is in the region (including runs
    along a boundary edge), split at every boundary point the line passes (as
    a polygon overlay nodes them), and sorted isolated parameters where it only
    touches the region.
    """
    a = tuple(exact(value) for value in anchor_uv)
    d = tuple(exact(value) for value in direction_uv)
    if d[0] == 0 and d[1] == 0:
        raise GeometryError("line direction vanishes in the chart")
    speed = d[0] * d[0] + d[1] * d[1]
    events: set[Fraction] = set()
    for loop in loops:
        vertices = [tuple(exact(value) for value in vertex) for vertex in loop]
        for p, q in zip(vertices, vertices[1:] + vertices[:1]):
            edge = (q[0] - p[0], q[1] - p[1])
            offset = (p[0] - a[0], p[1] - a[1])
            denominator = _cross2(d, edge)
            if denominator != 0:
                w = _cross2(offset, d) / denominator
                if 0 <= w <= 1:
                    events.add(_cross2(offset, edge) / denominator)
            elif _cross2(offset, d) == 0:                         # collinear edge: both ends are events
                events.add((offset[0] * d[0] + offset[1] * d[1]) / speed)
                events.add(((q[0] - a[0]) * d[0] + (q[1] - a[1]) * d[1]) / speed)
    ordered = sorted(events)

    def member(s) -> bool:
        return point_in_region((a[0] + s * d[0], a[1] + s * d[1]), loops) is not Outcome.BELOW

    # Every event is a boundary point of the line. As the polygon overlay does,
    # a run of included gaps is split at each event it contains (e.g. where it
    # passes a reflex vertex of the boundary), so each interval is one gap.
    intervals: list[tuple[Fraction, Fraction]] = [
        (left, right) for left, right in zip(ordered, ordered[1:]) if member((left + right) / 2)]
    covered = {end for interval in intervals for end in interval}
    points = [s for s in ordered if s not in covered and member(s)]
    return intervals, points


def _segments_cross(p, q, r, t) -> bool:
    """Whether closed segments pq and rt share a point (exact)."""
    def orientation(a, b, c):
        value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (value > 0) - (value < 0)

    def on(a, b, c):
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    o1, o2, o3, o4 = orientation(p, q, r), orientation(p, q, t), orientation(r, t, p), orientation(r, t, q)
    if o1 != o2 and o3 != o4:
        return True
    return ((o1 == 0 and on(p, q, r)) or (o2 == 0 and on(p, q, t))
            or (o3 == 0 and on(r, t, p)) or (o4 == 0 and on(r, t, q)))


def region_is_simple(loops: Sequence[Sequence]) -> bool:
    """Exact validity of a straight-edged region: every loop has at least three
    vertices, no two edges meet except consecutive edges of one loop at their
    shared vertex, and every loop has non-zero exact area."""
    edges = []
    for index, loop in enumerate(loops):
        vertices = [tuple(exact(value) for value in vertex) for vertex in loop]
        if len(vertices) < 3:
            return False
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(vertices, vertices[1:] + vertices[:1]))
        if area == 0:
            return False
        count = len(vertices)
        edges.extend((index, k, count, vertices[k], vertices[(k + 1) % count]) for k in range(count))
    for i, (loop_a, k_a, count_a, p, q) in enumerate(edges):
        for loop_b, k_b, count_b, r, t in edges[i + 1:]:
            if loop_a == loop_b and (k_b - k_a) % count_a in (1, count_a - 1):
                shared = q if (k_b - k_a) % count_a == 1 else p
                other_a = p if shared is q else q
                other_b = t if shared is r else r
                # adjacent edges may only share their common vertex (no overlap, no fold-back)
                cross = (other_a[0] - shared[0]) * (other_b[1] - shared[1]) - (other_a[1] - shared[1]) * (other_b[0] - shared[0])
                dot = (other_a[0] - shared[0]) * (other_b[0] - shared[0]) + (other_a[1] - shared[1]) * (other_b[1] - shared[1])
                if cross == 0 and dot > 0:
                    return False
                continue
            if _segments_cross(p, q, r, t):
                return False
    # Holes lie inside the outer loop and outside every other hole (no nesting).
    exact_loops = [[tuple(exact(value) for value in vertex) for vertex in loop] for loop in loops]
    for index, hole in enumerate(exact_loops[1:], start=1):
        if any(point_in_polygon(vertex, exact_loops[0]) is Outcome.BELOW for vertex in hole):
            return False
        for other_index, other in enumerate(exact_loops[1:], start=1):
            if other_index != index and any(point_in_polygon(vertex, other) is Outcome.ABOVE for vertex in hole):
                return False
    return True


def _integer_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _integer_difference(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _squared_distance(point, start, end, normal, size):
    """Exact ``(n, d)`` with ``n / d`` the squared distance of ``point`` from the segment, all projected along the
    integer vector ``normal`` (``size`` its square) onto a plane; with ``normal`` zero and ``size`` 1 it is in space."""
    offset, along = _integer_difference(point, start), _integer_difference(end, start)
    rise, slope = _integer_dot(offset, normal), _integer_dot(along, normal)
    station, length = size * _integer_dot(offset, along) - rise * slope, size * _integer_dot(along, along) - slope * slope
    if station > 0:
        if station < length:
            return (size * _integer_dot(offset, offset) - rise * rise) * length - station * station, length * size
        offset = _integer_difference(point, end)
        rise = _integer_dot(offset, normal)
    return size * _integer_dot(offset, offset) - rise * rise, size


def coplanar_contacts(first, second, plane, tolerance, known=(), overlaps=False):
    """Where the boundaries of two straight-edged regions of ``plane`` touch, or ``None`` if ``known`` has it all.

    ``first`` and ``second`` are loops of stored points (the outer loop, then holes; closed, simple and of non-zero
    area, as the caller has checked). They are compared as they are projected onto ``plane``, exactly.

    * A corner touches an edge of the other region if it is within ``tolerance`` of it.
    * Two edges touch along a line if they are side by side for more than ``tolerance``, at least two corners at their
      ends touch the other edge, more than ``tolerance`` from each other, and the regions lie on opposite sides. The line
      runs between the outermost of these corners. The distance from an edge is convex, so all of the line is within
      ``tolerance`` of both edges, not only its ends.
    * A corner that touches but is on no such line is a point of contact.

    ``known`` holds, for each part of an answer that the caller has, its points (a line goes from the first to the last).
    It is complete if each contact is within ``tolerance`` of one part, a line of a part with several points, and no such
    part is shorter than that. Otherwise the answer is ``(lines, points)`` of corners, a corner being ``(region, loop,
    index)``. It is refused if a point of ``known`` is not explained by the contacts, if regions touch on the same side of
    an edge (they overlap, or one is thinner than ``tolerance``), or if corners are within ``tolerance`` in the plane but
    not in space. A complete answer with a point that is not explained is refused too, unless ``overlaps`` says that
    ``known`` has some area, too small for the caller to call it an overlap: that is left to the caller.
    """
    names, after, before, stored = ([], []), {}, {}, {}
    for side, region in enumerate((first, second)):
        for loop, ring in enumerate(region):
            made = [(side, loop, index) for index in range(len(ring))]
            names[side].extend(made)
            for name, other, point in zip(made, made[1:] + made[:1], ring):
                after[name], before[other], stored[name] = other, name, tuple(map(float, point))

    # Everything exact is done in integers: all numbers times one power of two (a stored double is n / 2**k).
    def ratios(point):
        try:
            return [float(value).as_integer_ratio() for value in point]
        except (OverflowError, ValueError) as error:
            raise GeometryError("non-finite geometric quantity") from error

    def integers(rows, scale):
        return [tuple(n * (scale // d) for n, d in row) for row in rows]

    rows = [ratios(point) for point in stored.values()]
    parts = [[ratios(point) for point in part] for part in known]
    origin, *axes = (ratios(vector) for vector in (plane.origin, plane.u_vector, plane.v_vector))
    scale = max(d for row in (*rows, origin, *(row for part in parts for row in part)) for _, d in row)
    corners = dict(zip(stored, integers(rows, scale)))
    u, v = integers(axes, max(d for row in axes for _, d in row))
    normal = u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]
    shared = math.gcd(*normal)
    if not shared:
        raise GeometryError("plane parameter vectors must be independent")
    normal = tuple(value // shared for value in normal)
    size = _integer_dot(normal, normal)
    limit, unit = float(tolerance).as_integer_ratio()
    limit, unit = (limit * scale) ** 2, unit ** 2

    def within(point, start, end, *metric):
        n, d = _squared_distance(point, start, end, *(metric or (normal, size)))
        return n * unit <= limit * d

    # A corner is compared with the edges whose box it is near. The projection moves each point by its height over the
    # plane, so in space the distance may be more by that much of both. A difference of two doubles is rounded
    # monotonically, so nothing that touches is left out.
    level = _integer_dot(integers([origin], scale)[0], normal)
    height = max(abs(_integer_dot(point, normal) - level) for point in corners.values())
    reach = float(tolerance)
    if height:
        reach = (reach + 2. * ((math.isqrt(height * height // size) + 1) / scale)) * (1. + 2. ** -40)
    # Points and edges are ordered along a direction that no edge of an ordinary model is square to, so that few points
    # have a place near that of a short edge. The sum is rounded by less than ``blur``.
    blur = 2. ** -48 * max(abs(value) for place in stored.values() for value in place)

    def place_of(place):
        return .3671 * place[0] + .5243 * place[1] + .7683 * place[2]           # a vector no longer than 1

    def in_order(points):
        """The ``(name, stored, integers)`` with their places in the order of these, for :func:`those_on`."""
        points = sorted(((place_of(point[1]), point) for point in points), key=lambda item: item[0])
        return [place for place, _ in points], [point for _, point in points]

    def those_on(points, ends, *exact_ends):
        """The names of the points that are within the tolerance of the line between two stored ends."""
        places, points = points
        low, high = sorted(map(place_of, ends))
        extent = [(a, b) if a < b else (b, a) for a, b in zip(*ends)]
        found = []
        some = slice(bisect_left(places, low - 2. * reach - blur), bisect_right(places, high + 2. * reach + blur))
        for name, place, point in points[some]:
            if not any(v - b > reach or a - v > reach for v, (a, b) in zip(place, extent)) and within(point, *exact_ends):
                found.append(name)
        return found

    boxes = [[(min(values), max(values)) for values in zip(*(stored[name] for name in names[side]))] for side in (0, 1)]
    touching, meeting = {}, {}
    for side in (0, 1):
        close = [name for name in names[side] if not any(value - b > reach or a - value > reach
                                                         for value, (a, b) in zip(stored[name], boxes[1 - side]))]
        points = in_order((name, stored[name], corners[name]) for name in close)
        for edge in names[1 - side] if close else ():
            end = after[edge]
            for name in those_on(points, (stored[edge], stored[end]), corners[edge], corners[end]):
                touching.setdefault(name, []).append(edge)
                for own in (before[name], name):
                    meeting.setdefault((edge, own) if side else (own, edge), []).append(name)
    if not touching:
        if known and not overlaps:
            raise GeometryError("coplanar_contact_unresolved")
        return None

    def product(a, b):
        return size * _integer_dot(a, b) - _integer_dot(a, normal) * _integer_dot(b, normal)

    def along(edge):
        return _integer_difference(corners[after[edge]], corners[edge])

    def on_left(edge):
        """Whether the region is to the left of its edge, seen against ``normal``."""
        side, loop, _ = edge
        if (side, loop) not in left:
            ring, area = [corners[name] for name in names[side] if name[1] == loop], 0
            for p, q in zip(ring, ring[1:]):
                p, q = _integer_difference(p, ring[0]), _integer_difference(q, ring[0])
                area += _integer_dot(normal, (p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]))
            left[side, loop] = (area > 0) == (loop == 0)
        return left[side, loop]

    left, lines, overlap = {}, [], False
    for (one, two), found in sorted(meeting.items()):
        if len(found) < 2:
            continue
        # Measured along both edges, and the corners in order along the longer one, so that the regions may change places.
        ways, beside = {one: along(one), two: along(two)}, True
        lengths = {edge: product(way, way) for edge, way in ways.items()}

        def station(name, edge):
            return product(_integer_difference(corners[name], corners[edge]), ways[edge])

        for edge, other in ((one, two), (two, one)):
            low, high = sorted((station(other, edge), station(after[other], edge)))
            shared_length = min(lengths[edge], high) - max(0, low)
            beside = beside and shared_length > 0 and shared_length ** 2 * unit > limit * size * lengths[edge]
        if not beside:
            continue
        longer = max((one, two), key=lambda edge: (lengths[edge], stored[edge], stored[after[edge]]))
        found = sorted(found, key=lambda name: (station(name, longer), stored[name]))
        if within(corners[found[0]], corners[found[-1]], corners[found[-1]]):
            continue
        if (on_left(one) != on_left(two)) == (product(*ways.values()) > 0):
            lines.append((found[0], found[-1]))
        else:
            overlap = True

    touched = in_order((name, stored[name], corners[name]) for name in sorted(touching))

    def corners_on(first, last):
        return those_on(touched, (stored[first], stored[last]), corners[first], corners[last])

    on_line = {name for line in lines for name in corners_on(*line)}
    points = []
    for name in sorted(touching, key=lambda name: (-len(touching[name]), stored[name], name)):  # first one with others near it
        if name not in on_line:
            points.append(name)
            on_line.update(corners_on(name, name))

    # Which part of the known answer has which corner; a line has to be on one part.
    has, long, whole = {}, set(), True
    for number, (part, places) in enumerate(zip(parts, known)):
        part = integers((part[0], part[-1]), scale)
        if len(places) > 1:
            long.add(number)
            whole = whole and not within(*part, part[1])
        for name in those_on(touched, (places[0], places[-1]), *part):
            has.setdefault(name, set()).add(number)
    whole = (whole and all(has.get(p, set()) & has.get(q, set()) & long for p, q in lines)
             and all(name in has for name in points))
    if whole and overlaps:
        return None
    left_over = [((number, k), place, *integers([point], scale)) for number, (part, places) in enumerate(zip(parts, known))
                 for k, (point, place) in enumerate(zip(part, places))]
    ordered = in_order(left_over)
    explained = {name for line in (*lines, *((name, name) for name in touching))
                 for name in those_on(ordered, [stored[end] for end in line], *(corners[end] for end in line))}
    if len(explained) == len(left_over):
        if whole:
            return None
        if not overlap and all(within(corners[name], corners[edge], corners[after[edge]], (0, 0, 0), 1)
                               for name, edges in touching.items() for edge in edges):
            return lines, points
    raise GeometryError("coplanar_contact_unresolved")
