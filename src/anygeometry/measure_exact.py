"""Exact distance and normal for ``editing.measure``: points, straight and circular edges, simple faces.

What is measured here is the entity itself, never a sample of it. The scope is
kept small on purpose:

* edges that are straight or circular arcs;
* flat faces bounded by such edges, holes included.

A cylinder or cone face bounded by circles about the axis and by straight
generators is calculated here as well, from a point only, and so is its normal
and that of a flat face with a display map. These numbers come from the
surface itself and not from samples, but they are not claimed to be exact: they
are returned with the reason, and the caller marks them as approximate.

Everything else raises :class:`NotExact` with the reason, and the caller gives
a sampled number that is marked as approximate (:mod:`anygeometry.measure_sampled`).

**Accuracy.** ``tol = max(model length tolerance, 1e-12 * largest |coordinate|)``.
Each thing that is taken for something simpler (a boundary for lying in a
plane or on a cylinder, two edge ends for one corner) must agree with it to
``tol/8``. The distance is right to ``tol`` and the nearest points returned lie on
their entities to ``tol``, not to the last bit. A curve counts as circular only
where it is so to rounding, and numbers that are too large to be computed with
to ``tol/8`` (a far stored origin, a huge angle) are not exact.

**Curves.** All pairs have closed forms, except an arc with a segment or with
another arc that is not about the same axis. Those are searched by branch and
bound: each piece lies in the triangle of its ends and the crossing of its end
tangents, and a pair of pieces is dropped when the triangles prove that it
cannot come ``tol/8`` closer than the best pair found. A search that does not
settle is not exact.

**Flat faces.** The nearest points of a segment or an arc and a flat face lie
on the boundary of the face, or at an end of the curve, at its crossing of the
plane or at an extreme of its height. The latter count only where their foot is
inside the trim. A foot within ``tol/2`` of the boundary needs no decision: the
boundary is as near. Elsewhere the parity of a ray's crossings decides, along a
ray that stays clear of every corner and every tangency.

**Cylinder and cone faces.** The distance from a point to the surface has one
local minimum, at the point's own azimuth. The ray is a generator, turned
through less than the distance to the boundary where it would run along one.
"""

from __future__ import annotations

import math

import numpy as np

from .errors import GeometryError
from .nurbs_intersection_faces import require_not_curve_trimmed
from .nurbs_sweep_chart import has_sweep_chart
from .surfaces import Cone, CoonsSurface, Cylinder, Plane, RuledSurface

_EPS = float(np.finfo(float).eps)
_BUDGET = 60_000        # pairs of pieces one search may look at
_DIRECTION = 1e-6       # radians a normal may be off
_SMALLEST = 1e-30       # the least tolerance: they must not underflow either
_LARGEST = 1e50         # fourth powers of lengths are formed
_OWN = 16               # points each way where a face's own map is asked for its normal
_CUTS = 9               # pieces an arc is first split into: at most 40 degrees each


class NotExact(Exception):
    """The entity or the pair is outside what this module measures; the text says why."""


def _unsettled():
    raise NotExact("the search for the nearest points did not settle")


def _dot(a, b):
    return np.sum(a * b, axis=-1)


# ------------------------------------------------------------------ curves


class Segment:
    def __init__(self, a, b):
        self.a, self.b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)

    def at(self, t):
        t = np.asarray(t, dtype=float)[:, None]
        return (1.0 - t) * self.a + t * self.b

    def hull(self, low, high):
        return np.stack((self.at(low), self.at(high)), axis=1)

    def cuts(self):
        return np.asarray((0.0, 1.0))


class Arc:
    """``centre + r (cos(angle) x + sin(angle) y)`` for ``angle`` from ``start`` over ``sweep``."""

    def __init__(self, centre, x, y, r, start, sweep):
        self.centre, self.x, self.y, self.r, self.start, self.sweep = centre, x, y, r, start, sweep

    def at(self, t):
        return self.on(self.start + self.sweep * np.asarray(t, dtype=float))

    def on(self, angle):
        angle = np.asarray(angle, dtype=float)
        return self.centre + self.r * (np.cos(angle)[:, None] * self.x + np.sin(angle)[:, None] * self.y)

    def hull(self, low, high):
        a, b = self.start + self.sweep * low, self.start + self.sweep * high
        middle = 0.5 * (a + b)
        tip = self.centre + (self.on(middle) - self.centre) / np.cos(0.5 * (b - a))[:, None]
        return np.stack((self.on(a), tip, self.on(b)), axis=1)

    def cuts(self):
        return np.linspace(0.0, 1.0, _CUTS + 1)

    def station(self, angle):
        """The parameter of an angle, or ``None`` where the arc does not reach it."""

        turn = ((float(angle) - self.start) * math.copysign(1.0, self.sweep)) % math.tau
        return turn / abs(self.sweep) if turn <= abs(self.sweep) else None


def exact_curve(geometry, edge_id, e):
    """The edge as a :class:`Segment` or an :class:`Arc`, to ``e``."""

    from .arrangement_geometry import LinePath, freeze_edge
    from .exact_curves import EllipticArc
    from .line_ranges import LineRange

    kind = type(geometry.edges[edge_id].curve).__name__
    try:
        curve = freeze_edge(geometry, edge_id)
    except GeometryError:
        raise NotExact(f"edge {edge_id} is a {kind}, not a straight line or a circular arc") from None
    if type(curve) in (LinePath, LineRange):
        return Segment(*np.asarray(curve.evaluate(np.asarray((0.0, 1.0))), dtype=float))
    if type(curve) is EllipticArc:
        centre, u, v = (np.asarray(item, dtype=float) for item in (curve.center, curve.u_vector, curve.v_vector))
        r = float(np.linalg.norm(u))
        x = u / r
        y = v - float(_dot(v, x)) * x
        y = y / np.linalg.norm(y)
        start, sweep = float(curve.start_angle), float(curve.sweep_angle)
        size = float(np.max(np.abs(centre))) + r * (1.0 + abs(start) + abs(sweep))
        if not 4.0 * _EPS * size <= e:
            raise NotExact(f"the radius or the angles of edge {edge_id} are too large for its coordinates")
        if not float(np.linalg.norm(v - r * y)) <= min(256.0 * _EPS * r, e):    # the most a point is off it
            raise NotExact(f"edge {edge_id} is an ellipse")
        return Arc(centre, x, y, r, start, sweep)
    raise NotExact(f"edge {edge_id} is a {kind}, not a straight line or a circular arc")


# ------------------------------------------------------------------ nearest points of curves


class _Best:
    """The nearest pair found: ``distance``, and a point on each of the two entities."""

    def __init__(self):
        self.distance, self.first, self.second = math.inf, None, None

    def offer(self, distance, first, second, swapped=False):
        if distance < self.distance:
            self.distance = float(distance)
            self.first, self.second = (second, first) if swapped else (first, second)


def _onto(x, start, step):
    """The parameter in [0, 1] of the point of a segment nearest to ``x``."""

    length = _dot(step, step)
    return np.clip(_dot(x - start, step) / np.where(length > 0.0, length, 1.0), 0.0, 1.0)


def _segments(p0, p1, q0, q1):
    """``(s, t, distance)`` of the nearest points of the segments ``p0 p1`` and ``q0 q1``, each ``(n, 3)``."""

    u, v, w = p1 - p0, q1 - q0, q0 - p0
    normal = np.cross(u, v)
    length = _dot(normal, normal)
    safe = np.where(length > 0.0, length, 1.0)
    s, t = _dot(np.cross(w, v), normal) / safe, _dot(np.cross(w, u), normal) / safe
    zero, one = np.zeros(len(p0)), np.ones(len(p0))
    # Near-parallel lines leave both parameters uncertain: each is kept with the point nearest to it on the other line.
    s, t = np.clip(s, 0.0, 1.0), np.clip(t, 0.0, 1.0)
    s = np.stack((zero, one, _onto(q0, p0, u), _onto(q1, p0, u), s, _onto(q0 + t[:, None] * v, p0, u)))
    t = np.stack((_onto(p0, q0, v), _onto(p1, q0, v), zero, one, _onto(p0 + s[4][:, None] * u, q0, v), t))
    away = np.linalg.norm(p0 + s[..., None] * u - q0 - t[..., None] * v, axis=2)
    k = np.argmin(away, axis=0)
    column = np.arange(len(p0))
    return s[k, column], t[k, column], away[k, column]


def _point_arc(point, arc, best, swapped=False):
    offset = point - arc.centre
    station = arc.station(math.atan2(float(_dot(offset, arc.y)), float(_dot(offset, arc.x))))
    for on in arc.at([0.0, 1.0] if station is None else [0.0, 1.0, station]):
        best.offer(np.linalg.norm(point - on), point, on, swapped)


def _on_axis(arc, points, e) -> bool:
    offsets = points - arc.centre
    return bool(np.all(np.hypot(offsets @ arc.x, offsets @ arc.y) <= e))


def _arc_pair(arc, other, best, e, pad, swapped=False):
    """Offer the nearest pair of an arc and a segment or another arc."""

    if isinstance(other, Segment):
        ends = other.at((0.0, 1.0))
        if _on_axis(arc, ends, e):                  # every point of the arc is as near
            start = arc.at((0.0,))
            _s, t, distance = _segments(start, start, ends[:1], ends[1:])
            best.offer(distance[0], start[0], other.at(t)[0], swapped)
            return
    else:
        turned = np.linalg.norm(np.cross(np.cross(arc.x, arc.y), np.cross(other.x, other.y)))
        centred = _on_axis(arc, other.centre[None], e) or _on_axis(other, arc.centre[None], e)
        if centred and turned * max(arc.r, other.r) <= e:
            # The distance grows with the angle between two points alone: one of the four ends is nearest.
            for end in arc.at((0.0, 1.0)):
                _point_arc(end, other, best, swapped)
            for end in other.at((0.0, 1.0)):
                _point_arc(end, arc, best, not swapped)
            return
    cuts, others = arc.cuts(), other.cuts()
    count = len(others) - 1
    a0, a1 = np.repeat(cuts[:-1], count), np.repeat(cuts[1:], count)
    b0, b1 = np.tile(others[:-1], len(cuts) - 1), np.tile(others[1:], len(cuts) - 1)
    spent = 0
    while len(a0) and best.distance > e:
        spent += len(a0)
        if spent > _BUDGET:
            _unsettled()
        first, second = arc.hull(a0, a1), other.hull(b0, b1)
        s, t, chord = _segments(first[:, 0], first[:, -1], second[:, 0], second[:, -1])
        on_a, on_b = arc.at(a0 + s * (a1 - a0)), other.at(b0 + t * (b1 - b0))
        found = np.linalg.norm(on_a - on_b, axis=1)
        if not np.all(np.isfinite(found)):
            _unsettled()
        k = int(np.argmin(found))
        best.offer(found[k], on_a[k], on_b[k], swapped)
        off_a, off_b = _off_chord(first), _off_chord(second)
        # Along the direction between the chords' nearest points: exact for curves in parallel planes.
        away = (first[:, 0] + s[:, None] * (first[:, -1] - first[:, 0])
                - second[:, 0] - t[:, None] * (second[:, -1] - second[:, 0]))
        length = np.linalg.norm(away, axis=1)
        away = away / np.where(length > 0.0, length, 1.0)[:, None]
        apart = (np.sum(first * away[:, None, :], axis=2).min(axis=1)
                 - np.sum(second * away[:, None, :], axis=2).max(axis=1))
        keep = np.maximum(chord - off_a - off_b, apart) - pad < best.distance - e
        size_a = np.linalg.norm(first[:, -1] - first[:, 0], axis=1) + off_a
        size_b = np.linalg.norm(second[:, -1] - second[:, 0], axis=1) + off_b
        left = (size_a >= size_b)[keep]
        a0, a1, b0, b1 = a0[keep], a1[keep], b0[keep], b1[keep]
        am, bm = 0.5 * (a0 + a1), 0.5 * (b0 + b1)
        if np.any(np.where(left, (am <= a0) | (am >= a1), (bm <= b0) | (bm >= b1))):
            _unsettled()
        a0, a1, b0, b1 = (np.concatenate((a0, np.where(left, am, a0))), np.concatenate((np.where(left, am, a1), a1)),
                          np.concatenate((b0, np.where(left, b0, bm))), np.concatenate((np.where(left, b1, bm), b1)))


def _off_chord(hull):
    """How far the hull's points lie off the segment between its ends."""

    start, step = hull[:, :1], hull[:, -1:] - hull[:, :1]
    return np.linalg.norm(hull - start - _onto(hull, start, step)[..., None] * step, axis=2).max(axis=1)


class _Curves:
    """A set of curves, its segments as arrays."""

    def __init__(self, curves):
        lines = [item for item in curves if isinstance(item, Segment)]
        self.arcs = [item for item in curves if isinstance(item, Arc)]
        self.a = np.asarray([item.a for item in lines]).reshape(-1, 3)
        self.b = np.asarray([item.b for item in lines]).reshape(-1, 3)

    def segments(self):
        return [Segment(a, b) for a, b in zip(self.a, self.b)]


def _from_point(point, curves, best):
    if len(curves.a):
        step = curves.b - curves.a
        on = curves.a + _onto(point, curves.a, step)[:, None] * step
        away = np.linalg.norm(on - point, axis=1)
        k = int(np.argmin(away))
        best.offer(away[k], point, on[k])
    for arc in curves.arcs:
        _point_arc(point, arc, best)


def _between(first, second, best, e, pad):
    n, m = len(first.a), len(second.a)
    if n and m:
        i, j = np.repeat(np.arange(n), m), np.tile(np.arange(m), n)
        p0, p1, q0, q1 = first.a[i], first.b[i], second.a[j], second.b[j]
        s, t, away = _segments(p0, p1, q0, q1)
        k = int(np.argmin(away))
        best.offer(away[k], p0[k] + s[k] * (p1[k] - p0[k]), q0[k] + t[k] * (q1[k] - q0[k]))
    for arc in first.arcs:
        for other in second.arcs + second.segments():
            _arc_pair(arc, other, best, e, pad)
    for arc in second.arcs:
        for other in first.segments():
            _arc_pair(arc, other, best, e, pad, True)


# ------------------------------------------------------------------ faces


class _Region:
    """A trimmed face: its boundary curves, one per edge use (a seam edge twice)."""

    def __init__(self, uses, e, pad):
        self.uses, self.e, self.pad = uses, e, pad
        self.curves = _Curves(list({id(curve): curve for curve in uses}.values()))
        self.margin = 4.0 * (e + pad)       # nearer the boundary than this, a point's side is not asked for

    def clearance(self, point) -> float:
        nearest = _Best()
        _from_point(point, self.curves, nearest)
        return nearest.distance

    def inside(self, point) -> bool:
        """Whether a point of the support is proved to be inside the trim, off the boundary."""

        clear = self.clearance(point)
        return clear > self.margin and self.holds(point, clear)


class FlatRegion(_Region):
    def __init__(self, uses, e, pad, origin, normal, first):
        super().__init__(uses, e, pad)
        self.origin, self.normal = origin, normal
        self.tilt = 0.0         # how far, in radians, the normal of the edges or the stored plane may be off this one
        self.slack = 0.0        # how far a face that is its edges alone may leave the plane between them
        self.mapped = False     # on a stored map near a plane: its slope can be anything between its data points
        self.e1, self.e2 = first, np.cross(normal, first)

    def off(self) -> float:
        """How far the boundary lies off the plane, at most."""

        ends = [*self.curves.a, *self.curves.b, self.origin]
        for arc in self.curves.arcs:
            ends.extend(arc.at(_turning(arc, self.normal)))
        return float(np.max(np.abs((np.asarray(ends) - self.origin) @ self.normal)))

    def foot(self, point):
        height = float(_dot(point - self.origin, self.normal))
        return point - height * self.normal, abs(height)

    def holds(self, point, _clear) -> bool:
        guard = 16.0 * (self.e + self.pad) / 8.0        # corners are closed to e: both ends lie on one side
        for k in range(24):
            angle = 0.7 + 2.399963229728653 * k         # the golden angle
            along = math.cos(angle) * self.e1 + math.sin(angle) * self.e2
            crossings = self._crossings(point, along, np.cross(self.normal, along), guard)
            if crossings is not None:
                return crossings % 2 == 1
        raise NotExact("no ray that keeps clear of the corners was found")

    def _crossings(self, point, along, across, guard):
        count = 0
        for curve in self.uses:
            if isinstance(curve, Segment):
                a, b = curve.a - point, curve.b - point
                p, q = float(_dot(a, across)), float(_dot(b, across))
                if abs(p) <= guard or abs(q) <= guard:
                    return None
                if (p > 0.0) != (q > 0.0):
                    t = p / (p - q)
                    count += (1.0 - t) * float(_dot(a, along)) + t * float(_dot(b, along)) > 0.0
                continue
            ends = (curve.at((0.0, 1.0)) - point) @ across
            if np.any(np.abs(ends) <= guard):
                return None
            middle = float(_dot(curve.centre - point, across))
            a, b = curve.r * float(_dot(curve.x, across)), curve.r * float(_dot(curve.y, across))
            size = math.hypot(a, b)
            if abs(size - abs(middle)) <= guard:
                return None
            if size < abs(middle):
                continue
            turn, phase = math.acos(-middle / size), math.atan2(b, a)
            for angle in (phase + turn, phase - turn):
                if curve.station(angle) is not None:
                    count += float(_dot(curve.on((angle,))[0] - point, along)) > 0.0
        return count


def _square(support, near) -> bool:
    """Whether the stored directions of a cylinder or cone are square, so that it is one to ``near``."""

    frame = np.stack([np.asarray(item, dtype=float) for item in
                      (support.axis, support.radial_direction, support.circumferential_direction)])
    skew = float(np.max(np.abs(frame @ frame.T - np.eye(3))))
    radii = (support.radius_start, support.radius_end) if isinstance(support, Cone) else (support.radius,)
    reach = float(np.max(np.abs(support.origin))) + float(max(radii)) + abs(float(support.height))
    return skew <= 64.0 * _EPS and skew * reach <= near


class RoundRegion(_Region):
    """A cylinder or cone, read along the generator at each azimuth.

    ``rings`` are ``(station, radius, first azimuth, sweep)``, ``sides`` the
    azimuths of the straight edges.
    """

    def __init__(self, uses, e, pad, support):
        super().__init__(uses, e, pad)
        cone = isinstance(support, Cone)
        self.kind = type(support).__name__
        self.r0 = float(support.radius_start if cone else support.radius)
        self.rise = float(support.radius_end) - self.r0 if cone else 0.0
        self.height = float(support.height)
        self.origin = np.asarray(support.origin, dtype=float)
        self.blur = pad + 16.0 * _EPS * float(np.max(np.abs(self.origin)))      # of a point read from the origin
        numbers = (self.r0, self.r0 + self.rise, self.height, *self.origin)
        # Along the axis nothing below compares the edges with the stored surface: a far origin rounds every height.
        if (not max(map(abs, numbers)) <= _LARGEST
                or not 4.0 * _EPS * (float(np.max(np.abs(self.origin))) + self.r0 + abs(self.rise)) <= e):
            raise NotExact("its origin or radius is too large for the coordinates of its edges")
        # A height read a little wrong moves a point along the surface by so much more, the shallower the cone.
        if not self.blur * math.hypot(self.rise, self.height) <= 0.25 * e * abs(self.height):
            raise NotExact("it is too shallow for its height to be read")
        self.axis = np.asarray(support.axis, dtype=float)
        self.radial = np.asarray(support.radial_direction, dtype=float)
        self.around = np.asarray(support.circumferential_direction, dtype=float)
        if not _square(support, 0.5 * e):
            raise NotExact("its stored directions are not square to each other")
        # Read in a square frame: far along the axis from the origin a skew of some eps is an error beside the axis.
        self.radial = self.radial - float(_dot(self.radial, self.axis)) / float(_dot(self.axis, self.axis)) * self.axis
        self.radial = self.radial / np.linalg.norm(self.radial)
        self.around = math.copysign(1.0, float(_dot(np.cross(self.axis, self.radial), self.around))) * np.cross(self.axis, self.radial)
        # Towards the growing radius: the way a ray leaves every face (it cannot run into an apex).
        self.up = math.copysign(1.0, self.rise * self.height) if self.rise else 1.0
        self.rings, self.sides = [], []
        for curve in uses:
            self._ring(curve) if isinstance(curve, Arc) else self._side(curve)

    def out(self, azimuth):
        return math.cos(azimuth) * self.radial + math.sin(azimuth) * self.around

    def read(self, point):
        """``(distance from the axis, height, azimuth)``."""

        offset = point - self.origin
        x, y = float(_dot(offset, self.radial)), float(_dot(offset, self.around))
        return math.hypot(x, y), float(_dot(offset, self.axis)), math.atan2(y, x)

    def surface(self, station, azimuth):
        return (self.origin + station * self.height * self.axis
                + (self.r0 + self.rise * station) * self.out(azimuth))

    def _ring(self, arc):
        rho, z, _azimuth = self.read(arc.centre)
        station = z / self.height
        radius = self.r0 + self.rise * station
        tilt = arc.r * math.hypot(float(_dot(arc.x, self.axis)), float(_dot(arc.y, self.axis)))
        if not (rho <= self.e and tilt <= self.e and abs(arc.r - radius) <= self.e):
            raise NotExact("a curved edge does not run round the axis")
        turned = float(_dot(np.cross(arc.x, arc.y), self.axis))
        first = self.read(arc.at((0.0,))[0])[2]
        self.rings.append((station, arc.r, first, math.copysign(1.0, turned) * arc.sweep))

    def _side(self, line):
        far = max((line.a, line.b), key=lambda end: self.read(end)[0])
        rho, _z, azimuth = self.read(far)
        for end in (line.a, line.b):
            station = float(_dot(end - self.origin, self.axis)) / self.height
            if (self.r0 + self.rise * station < -self.e
                    or not float(np.linalg.norm(end - self.surface(station, azimuth))) <= self.e):
                raise NotExact("a straight edge does not run along the surface")
        self.sides.append((azimuth, rho))

    def foot(self, point):
        rho, z, azimuth = self.read(point)
        station = ((rho - self.r0) * self.rise + z * self.height) / (self.rise ** 2 + self.height ** 2)
        if self.r0 + self.rise * station < 0.0:
            station = -self.r0 / self.rise          # the apex
        on = self.surface(station, azimuth)
        return on, float(np.linalg.norm(point - on))

    def _free(self, azimuth) -> bool:
        """Whether a generator keeps clear of every end of a ring and every straight edge."""

        ends = list(self.sides)
        for _station, radius, first, sweep in self.rings:
            if abs(sweep) < math.tau:
                ends += [(first, radius), (first + sweep, radius)]
        for angle, radius in ends:
            if not abs(math.remainder(azimuth - angle, math.tau)) * radius > 2.0 * (self.e + self.pad):
                return False
        return True

    def stations(self, azimuth):
        """Where the generator at this azimuth crosses the rings."""

        return sorted(station for station, _r, first, sweep in self.rings
                      if ((azimuth - first) * math.copysign(1.0, sweep)) % math.tau <= abs(sweep))

    def holds(self, point, clear) -> bool:
        rho, z, azimuth = self.read(point)
        reach = min(0.5 * clear / rho, 1.0) if rho > 0.0 else 1.0
        for k in range(65):
            turned = azimuth + reach * ((k + 1) // 2) * (-1.0) ** k / 33.0
            if self._free(turned):
                crossed = self.stations(turned)
                if not self.rise and len(crossed) % 2:
                    raise NotExact("the edges do not enclose a part of the cylinder")
                return sum((station * self.height - z) * self.up > 0.0 for station in crossed) % 2 == 1
        raise NotExact("no generator that keeps clear of the corners was found")

    def outward(self, point):
        normal = self.height * self.out(self.read(point)[2]) - self.rise * self.axis
        return normal / np.linalg.norm(normal)


def _turning(arc, direction):
    """Parameters of an arc's ends and of its extremes along ``direction``."""

    phase = math.atan2(float(_dot(arc.y, direction)), float(_dot(arc.x, direction)))
    return [0.0, 1.0] + [t for t in (arc.station(phase), arc.station(phase + math.pi)) if t is not None]


def stored_shape(face):
    """The stored surface of a face, or ``None`` where its edges are all there is.

    A display map is not one: it says how the face is shown, not where it is. Only a declared exact sweep keeps its
    surface there.
    """

    shape = face.parameterization if has_sweep_chart(face) else face.surface
    return None if isinstance(shape, CoonsSurface) and not shape.has_boundaries else shape


def _shape_points(face_id, shape):
    """Points whose convex hull holds the stored surface."""

    from .nurbs import NurbsSurface

    if isinstance(shape, CoonsSurface):         # three times as far off a plane as its sides, at most
        sides = np.vstack([np.asarray(item, dtype=float) for item in (shape.bottom, shape.right, shape.top, shape.left)])
        return sides, 3.0
    if isinstance(shape, RuledSurface):
        return np.vstack((shape.first_boundary, shape.second_boundary)), 1.0
    if isinstance(shape, NurbsSurface):
        return np.asarray(shape.controls, dtype=float).reshape(-1, 3), 1.0
    raise NotExact(f"face {face_id} is on a {type(shape).__name__}")


def exact_region(geometry, face_id, curves, e, pad):
    """The face as a :class:`FlatRegion` or a :class:`RoundRegion`. ``curves`` keeps the edges read, by id."""

    face = geometry.faces[face_id]
    require_not_curve_trimmed(geometry, face, "a measurement")
    uses, points = [], []
    for loop in (face.loop, *face.holes):
        ends = []
        for use in loop:
            if use.edge not in curves:
                curves[use.edge] = exact_curve(geometry, use.edge, e)
            curve = curves[use.edge]
            uses.append(curve)
            first, middle, last = curve.at((0.0, 0.5, 1.0))
            points += [first, middle, last]
            ends.append((first, last) if use.forward else (last, first))
        for (_start, end), (start, _end) in zip(ends, ends[1:] + ends[:1]):
            if not float(np.linalg.norm(end - start)) <= e:
                raise NotExact(f"two edges of face {face_id} do not meet")
    if isinstance(face.surface, (Cylinder, Cone)):
        try:
            return RoundRegion(uses, e, pad, face.surface)
        except NotExact as reason:
            raise NotExact(f"face {face_id} is on a {type(face.surface).__name__} and {reason}") from None
    points = np.asarray(points)
    shape = stored_shape(face)
    if isinstance(shape, Plane):
        first, second = (np.asarray(item, dtype=float) for item in (shape.u_vector, shape.v_vector))
        first, second = first / np.linalg.norm(first), second / np.linalg.norm(second)
        normal = np.cross(first, second)
        slant = float(np.linalg.norm(normal))       # two nearly parallel directions leave their normal uncertain
        normal = normal / slant
        # The plane through a point of the face: a far stored origin would round every height.
        lift = float(_dot(points[0] - np.asarray(shape.origin, dtype=float), normal))
        origin = points[0] - lift * normal
    else:
        origin = points.mean(axis=0)
        _u, spread, axes = np.linalg.svd(points - origin, full_matrices=False)
        if not spread[1] > 64.0 * e:
            raise NotExact(f"face {face_id} is as thin as the tolerance")
        first, normal = axes[0], axes[2]
    region = FlatRegion(uses, e, pad, origin, normal, first)
    off = region.off()
    region.tilt = (8.0 * _EPS / slant if isinstance(shape, Plane)
                   else 2.0 * math.sqrt(len(points)) * off / float(spread[1]) + 8.0 * _EPS)
    if shape is None:
        region.slack = off + pad
    if shape is not None and not isinstance(shape, Plane):
        hull, factor = _shape_points(face_id, shape)
        off = max(off, factor * float(np.max(np.abs((hull - origin) @ normal))))
        region.mapped = True
    if not off <= e:
        if shape is not None and not isinstance(shape, Plane):
            raise NotExact(f"face {face_id} is on a {type(shape).__name__} that is not flat")
        raise NotExact(f"face {face_id} is not flat: its edges lie up to {off:.2g} off their plane")
    return region


# ------------------------------------------------------------------ distance


def _over_face(curves, region, best, swapped=False):
    """Offer the points of the curves that are nearest to the face's inside."""

    normal = region.normal
    candidates = []
    if len(curves.a):
        p, q = (curves.a - region.origin) @ normal, (curves.b - region.origin) @ normal
        candidates += [curves.a, curves.b]
        cross = (p > 0.0) != (q > 0.0)
        t = (p[cross] / (p[cross] - q[cross]))[:, None]
        candidates.append((1.0 - t) * curves.a[cross] + t * curves.b[cross])
    for arc in curves.arcs:
        candidates.append(arc.at(_turning(arc, normal)))
        middle = float(_dot(arc.centre - region.origin, normal))
        a, b = arc.r * float(_dot(arc.x, normal)), arc.r * float(_dot(arc.y, normal))
        size = math.hypot(a, b)
        if size > 0.0 and abs(middle) <= size:
            turn, phase = math.acos(-middle / size), math.atan2(b, a)
            on = [t for t in (arc.station(phase + turn), arc.station(phase - turn)) if t is not None]
            if on:
                candidates.append(arc.at(on))
    points = np.vstack(candidates)
    heights = (points - region.origin) @ normal
    for k in np.argsort(np.abs(heights), kind="stable"):
        if abs(heights[k]) >= best.distance:
            return
        foot = points[k] - heights[k] * normal
        if region.inside(foot):         # nearer the boundary than the margin, the boundary is as near
            best.offer(abs(heights[k]), points[k], foot, swapped)
            return


def tolerance(geometry, references) -> tuple[float, float]:
    """``(tol, pad)``: the accepted error, and the rounding of one evaluation."""

    vertices = []
    for reference in references:
        if reference.kind == "vertex":
            vertices.append(reference.id)
            continue
        edges = [reference.id]
        if reference.kind == "face":
            face = geometry.faces[reference.id]
            require_not_curve_trimmed(geometry, face, "a measurement")
            edges = [use.edge for loop in (face.loop, *face.holes) for use in loop]
        for edge in edges:
            vertices += [geometry.edges[edge].start, geometry.edges[edge].end]
    scale = max(float(np.max(np.abs(geometry.vertex_position(item)))) for item in set(vertices))
    if not scale <= _LARGEST:
        raise NotExact("the coordinates are too large to compute with")
    if not geometry.tolerance.length >= _SMALLEST:
        raise NotExact("the length tolerance is too small to compute with")
    return max(geometry.tolerance.length, 1e-12 * scale), 16.0 * _EPS * scale


def exact_distance(geometry, first, second):
    """``((point on first, point on second), doubt)``, the nearest pair, or :class:`NotExact`.

    ``doubt`` is empty, or says why the pair is calculated but not claimed to be exact.
    """

    if first.kind == second.kind == "vertex":
        return tuple(np.asarray(geometry.vertex_position(item.id), dtype=float) for item in (first, second)), ""
    tol, pad = tolerance(geometry, (first, second))
    e = 0.125 * tol
    curves: dict = {}

    def entity(reference):
        if reference.kind == "vertex":
            return np.asarray(geometry.vertex_position(reference.id), dtype=float)
        if reference.kind == "edge":
            curves[reference.id] = exact_curve(geometry, reference.id, e)
            return _Curves([curves[reference.id]])
        return exact_region(geometry, reference.id, curves, e, pad)

    a, b = entity(first), entity(second)
    best = _Best()
    swapped = isinstance(b, np.ndarray) or (isinstance(a, _Region) and isinstance(b, _Curves))
    if swapped:
        a, b = b, a
    if isinstance(a, np.ndarray) and isinstance(b, _Curves):
        _from_point(a, b, best)
    elif isinstance(a, np.ndarray):
        _from_point(a, b.curves, best)
        foot, height = b.foot(a)
        # Otherwise the foot is off the boundary by more than the margin.
        if best.distance > height + b.margin and b.holds(foot, best.distance - height):
            best = _Best()
            best.offer(height, a, foot)
    elif isinstance(a, _Curves) and isinstance(b, _Curves):
        _between(a, b, best, e, pad)
    else:
        for region in (a, b):
            if isinstance(region, RoundRegion):
                raise NotExact(f"a face on a {region.kind} is calculated from a point only")
        _between(a if isinstance(a, _Curves) else a.curves, b.curves, best, e, pad)
        _over_face(a if isinstance(a, _Curves) else a.curves, b, best)
        if isinstance(a, _Region):
            _over_face(b.curves, a, best, True)
    if best.first is None or not (np.all(np.isfinite(best.first)) and np.all(np.isfinite(best.second))):
        _unsettled()
    doubt = _on_round(second if first.kind == "vertex" else first, b) if isinstance(b, RoundRegion) else ""
    return ((best.second, best.first) if swapped else (best.first, best.second)), doubt


def _on_round(reference, region):
    return f"face {reference.id} is on a {region.kind}: the number is calculated on that surface, but not proved"


# ------------------------------------------------------------------ normal


def _between_crossings(region):
    """Points likely to be inside a flat face, the widest gap between two edges first."""

    lines = [curve.at((0.0, 1.0) if isinstance(curve, Segment) else np.linspace(0.0, 1.0, 33))
             for curve in region.uses]
    found = []
    for along, across in ((region.e1, region.e2), (region.e2, region.e1)):
        sides = [(line - region.origin) @ across for line in lines]
        places = [(line - region.origin) @ along for line in lines]
        levels = np.unique(np.concatenate(sides))
        middles = 0.5 * (levels[:-1] + levels[1:])
        for level in middles[np.argsort(levels[:-1] - levels[1:], kind="stable")][:12]:
            crossed = []
            for side, place in zip(sides, places):
                for k in np.flatnonzero((side[:-1] >= level) != (side[1:] >= level)):
                    t = (level - side[k]) / (side[k + 1] - side[k])
                    crossed.append(place[k] + t * (place[k + 1] - place[k]))
            crossed.sort()
            for low, high in zip(crossed[::2], crossed[1::2]):
                found.append((high - low, region.origin + level * across + 0.5 * (low + high) * along))
    found.sort(key=lambda item: -item[0])
    return [point for _width, point in found[:24]]


def _between_rings(region):
    """The same on a cylinder or cone."""

    ends = [angle for angle, _r in region.sides]
    for _station, _r, first, sweep in region.rings:
        ends += [first, first + sweep]
    ends = np.unique(np.mod(ends, math.tau))
    found = []
    for k, start in enumerate(ends):
        width = (ends[(k + 1) % len(ends)] - start) % math.tau or math.tau
        azimuth = start + 0.5 * width
        crossed = region.stations(azimuth)
        if len(crossed) % 2:                        # a cone's face that holds the apex
            crossed.append(-region.r0 / region.rise if region.rise else crossed[-1])
            crossed.sort()
        for low, high in zip(crossed[::2], crossed[1::2]):
            station = 0.5 * (low + high)
            area = width * (high - low) * abs(region.height) * (region.r0 + region.rise * station)
            found.append((area, region.surface(station, azimuth)))
    found.sort(key=lambda item: -item[0])
    return [point for _width, point in found[:24]]


def _smooth(face, curves) -> bool:
    """Whether each side of the face is one straight edge.

    Only then its own map, built from its edges, has no crease: one can run across the face from every joint
    between two edges of a side, with another slope beyond it, or the other side of the face up.
    """

    return all(len(side) == 1 and isinstance(curves[side[0].edge], Segment) for side in face.sides())


def _on_own_map(geometry, face_id, region):
    """Points inside a flat face without a stored surface at which its own map, built from its edges, has its normal.

    The edges lie in the plane to rounding only. Where the map is squeezed together the rounding shows as a slope, which can be
    anywhere: so the map is asked at each point itself, the ``(u, v)`` middle first and then the points farthest from the edges.
    It must have the side there that it has at the middle.
    """

    def read(u, v):
        point, du, dv = geometry._topology_face_point_and_derivatives(face_id, u, v)  # noqa: SLF001
        own = np.cross(du, dv)
        length = float(np.linalg.norm(own))
        return point, own / length if length > 0.0 else np.zeros(3)

    normal = math.copysign(1.0, float(read(0.5, 0.5)[1] @ region.normal)) * region.normal

    def points(stations):
        found = []
        for u, v in stations:
            point, own = read(u, v)
            if float(np.linalg.norm(own - normal)) <= _DIRECTION:
                point = np.asarray(point, dtype=float)
                foot, _height = region.foot(point)
                if region.inside(foot):
                    found.append((region.clearance(foot), foot, point))
        found.sort(key=lambda item: -item[0])
        return [item[1:] for item in found]

    yield from points(((0.5, 0.5),))
    steps = (np.arange(_OWN) + 0.5) / _OWN
    yield from points((float(u), float(v)) for u in steps for v in steps)


def _same_surface(stored, shown, near) -> bool:
    """Whether a plane, cylinder or cone for display runs along the stored one: to ``near``, and to 1e-6 in direction.

    Read from what defines the two, so that it holds everywhere and not only at some points.
    """

    if shown is stored:
        return True
    if type(shown) is not type(stored):
        return False
    origin, base = (np.asarray(item.origin, dtype=float) for item in (shown, stored))
    if isinstance(shown, Plane):
        u, v = (np.asarray(item, dtype=float) for item in (shown.u_vector, shown.v_vector))
        normals = []
        for first, second in ((u, v), (np.asarray(stored.u_vector, dtype=float), np.asarray(stored.v_vector, dtype=float))):
            normal = np.cross(first / np.linalg.norm(first), second / np.linalg.norm(second))
            slant = float(np.linalg.norm(normal))
            if not 16.0 * _EPS <= _DIRECTION * slant:
                return False
            normals.append(normal / slant)
        heights = (np.asarray((origin, origin + u, origin + v, origin + u + v)) - base) @ normals[1]
        return (float(np.linalg.norm(np.cross(*normals))) <= 0.5 * _DIRECTION
                and float(np.max(np.abs(heights))) <= near)

    def radii(item):
        return ((float(item.radius_start), float(item.radius_end)) if isinstance(item, Cone)
                else (float(item.radius), float(item.radius)))

    if not _square(shown, near):
        return False
    axis, along = (np.asarray(item.axis, dtype=float) for item in (stored, shown))
    height, length = float(stored.height), float(shown.height)
    (r0, r1), rim = radii(stored), radii(shown)
    if np.array_equal(origin, base) and np.array_equal(axis, along) and height == length and rim == (r0, r1):
        return True                         # the same one, whatever part of the turn is shown
    slope = (r1 - r0) / height
    ends = origin - base + np.asarray((0.0, length))[:, None] * along
    station = ends @ axis
    beside = float(np.max(np.linalg.norm(ends - station[:, None] * axis, axis=1)))
    other = float(np.max(np.abs(np.asarray(rim) - (r0 + slope * station))))
    facing = math.copysign(1.0, float(along @ axis))
    tilt = float(np.linalg.norm(along - facing * axis))
    # Beside the axis a direction turns by the offset over the radius: at the tip of a cone nothing may be off.
    turned = tilt + abs(facing * (rim[1] - rim[0]) / length - slope)
    if beside > 0.0:
        turned += beside / min(rim) if min(rim) > 0.0 else np.inf
    return beside + other + tilt * max(rim) <= near and turned <= 0.25 * _DIRECTION


def exact_normal(geometry, face_id):
    """``((unit normal, point inside the face), doubt)``, or :class:`NotExact`.

    ``doubt`` is empty, or says why the normal is calculated but not claimed to be
    exact: on a cylinder or cone, for a face with a display map, and for a flat face
    without a stored surface unless each of its four sides is one straight edge.

    For a face without a stored surface or on a plane, cylinder or cone, not for
    one with a ruled, Coons or NURBS map that is as good as flat, nor for one whose
    display map is not its stored surface. Where no surface is stored the normal
    is checked against the face's own map at the point returned. The sign is that of ``du x dv`` at the
    face's ``(u, v)`` middle, and so is the value where the middle is on the face.
    The direction is right to 1e-6.
    """

    tol, pad = tolerance(geometry, (geometry.entity_ref("face", face_id),))
    curves: dict = {}
    region = exact_region(geometry, face_id, curves, 0.125 * tol, pad)
    flat = isinstance(region, FlatRegion)
    if flat and region.mapped:
        raise NotExact(f"face {face_id} is on a stored map that is only as good as flat: its normal can vary")
    if flat and not region.tilt <= _DIRECTION:
        raise NotExact(f"the normal of face {face_id} is uncertain: it is not flat enough for its size, "
                       "or the two directions of its plane are nearly parallel")
    display = geometry.faces[face_id].parameterization
    if display is not None and not isinstance(display, (Plane, Cylinder, Cone)):
        raise NotExact(f"face {face_id} has a display map with a normal that can vary")
    bare = flat and region.slack > 0.0          # no stored surface: the plane of its edges
    if bare and not region.slack <= 4.0 * pad:
        raise NotExact(f"the edges of face {face_id} lie in one plane to the tolerance, but not to rounding: "
                       "the slope between them can vary")
    if display is not None and not _same_surface(
            Plane(tuple(region.origin), tuple(region.e1), tuple(region.e2)) if bare else geometry.faces[face_id].surface,
            display, 0.125 * tol):
        raise NotExact(f"the display map of face {face_id} does not follow its surface")
    doubt = ("" if flat and display is None else f"face {face_id} has a display map: its normal is calculated, but not proved" if flat
             else _on_round(geometry.entity_ref("face", face_id), region))
    middle = np.asarray(geometry.face_point(face_id, 0.5, 0.5), dtype=float)
    foot, height = region.foot(middle)

    def regular(point):         # the direction from the axis is known well: never so at the apex of a cone
        return flat or region.read(point)[0] > max(region.margin, region.blur / _DIRECTION)

    if not regular(middle):
        raise NotExact(f"the (u, v) middle of face {face_id} is too near the axis")
    outward = region.normal if flat else region.outward(middle)
    # From the derivatives of the face's map: the differences the model reads its normal by are lost far off.
    turned = float(outward @ np.asarray(geometry.face_normal_many(face_id, ((0.5, 0.5),)), dtype=float)[0])
    if not abs(turned) >= 0.5:
        raise NotExact(f"the (u, v) map of face {face_id} does not follow its surface")
    sign = math.copysign(1.0, turned)
    true = sign * outward
    try:                        # the model's own normal is kept, bit for bit, where it is right
        shown = np.asarray(geometry.face_normal(face_id, 0.5, 0.5), dtype=float)
    except GeometryError:
        shown = true
    if float(np.linalg.norm(true - shown)) <= 1e-9:
        true = shown
    if bare:
        if not doubt and not _smooth(geometry.faces[face_id], curves):
            doubt = (f"face {face_id} has no stored surface and a side that is not one straight edge: "
                     "its normal is calculated, but not proved")
        # Between two edges, or along one, that lie so far off it the surface has this slope.
        shortest = min(curve.r * abs(curve.sweep) if isinstance(curve, Arc) else float(np.linalg.norm(curve.b - curve.a))
                       for curve in region.uses)

        try:
            for foot, point in _on_own_map(geometry, face_id, region):
                if 8.0 * region.slack <= _DIRECTION * min(region.clearance(foot), shortest):
                    return (true, point), doubt
        except GeometryError as reason:
            raise NotExact(f"face {face_id} has no map of its own to read a slope from ({reason})") from None
        raise NotExact(f"no point of face {face_id} could be proved to be inside it and level with its edges")
    if height <= 0.125 * tol and region.inside(foot):
        return (true, (middle if height <= pad else foot)), doubt
    for point in _between_crossings(region) if flat else _between_rings(region):
        if regular(point) and region.inside(point):
            return ((true if flat else sign * region.outward(point)), point), doubt
    raise NotExact(f"no point of face {face_id} could be proved to be inside it")


__all__ = ["NotExact", "exact_curve", "exact_distance", "exact_normal", "exact_region"]
