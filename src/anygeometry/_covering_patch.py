"""The surface a cylinder or cone face is decided on when its outline goes past the stored patch.

A ``Cylinder`` or ``Cone`` stores a height and a sweep, but a face is the part of the endless surface inside its
outline: nothing requires the outline to keep within the stored patch, and importers store patches that do not
cover it. Code that takes the patch for the face then stops in the middle of the material. ``covering`` gives the
same surface with a patch that ends with the outline, or ``None`` for the ordinary face, whose outline keeps within
the stored patch: that face is decided on its own surface, bit for bit as before.

How far the outline goes is bounded from outside, not sampled: lines and arcs by their ends and turning points, the
other curves by the enclosures they give of their own pieces. Its turns round the axis are followed over pieces that keep clear
of the axis, so no turn is lost. An outline that no patch can hold, or whose reach is not decided, is refused.
"""

from __future__ import annotations

import heapq
import math
from collections import ChainMap
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np

from .arrangement_geometry import BezierPath, LinePath, freeze_edge
from .curves import Arc, Straight
from .errors import GeometryError
from .exact_curves import CylinderIntersectionCurve, EllipticArc
from .line_ranges import LineRange
from .surfaces import Cone, Cylinder

_SAMPLES = 65
_PIECES = 4000              # of one curve; most need fewer than 10, an extreme between the ends some 100
PAST_WITH_OTHER_CHART = "the outline goes past the stored surface, and the face has another chart"
_MORE = 64          # halvings after the bounds stop telling anything
_ROUNDING = 16 * float(np.finfo(float).eps)     # of a coordinate in the frame of the wall, per metre of the world coordinates
_WHOLE = 2 * math.pi
_SMALLEST = 1e-9            # part of the outline that the stored patch must span, for its coordinates to be of use


def _wrapped(angle):
    """The angle in -pi..pi."""
    return angle - _WHOLE * round(angle / _WHOLE)


def _refuse(face_id, reason):
    from .r4_trim_membership import TrimMembershipRefusal
    raise TrimMembershipRefusal(face_id, "outline_past_patch", reason)


@dataclass(frozen=True, slots=True)
class Covering:
    """The covering surface, and where the stored patch lies in it: ``first`` turn and ``base`` height of its corner."""

    stored: Cylinder | Cone
    surface: Cylinder | Cone
    first: float
    base: float

    def to_stored(self, uv):
        """Coordinates on the stored surface (outside 0..1 past its patch) of rows of coordinates on the cover."""
        uv = np.asarray(uv, dtype=float)
        u, v = uv[..., 0], uv[..., 1]
        sweep, height = self.stored.sweep_angle, self.stored.height
        if self.surface.sweep_angle != sweep or self.first:
            u = (self.first + u * self.surface.sweep_angle) / sweep
        return np.stack((u, (self.base + v * self.surface.height) / height), axis=-1)

    def to_cover(self, uv):
        uv = np.asarray(uv, dtype=float)
        u, v = uv[..., 0], uv[..., 1]
        sweep, height = self.stored.sweep_angle, self.stored.height
        if self.surface.sweep_angle != sweep or self.first:
            u = (u * sweep - self.first) / self.surface.sweep_angle
        return np.stack((u, (v * height - self.base) / self.surface.height), axis=-1)


def _spread(a, b):
    """The cross product of two vectors of magnitudes, with every term added."""
    return np.array((a[1] * b[2] + a[2] * b[1], a[2] * b[0] + a[0] * b[2], a[0] * b[1] + a[1] * b[0]))


class _Course:
    """Whether the azimuth or the height goes one way along a piece of a curve in which two surfaces meet.

    The tangent is along the cross product of the two gradients. That of a quadric is linear in the point: over a box it is
    bounded by its value in the middle and its coefficients. That of an extrusion is the ruling times the tangent of the
    directrix, a polynomial in the parameter ``t`` of the curve: the hull of its controls on the piece bounds it.
    """

    def __init__(self, curve, frame, origin):
        from .exact_curves import _CylinderSupport
        from .quadric_algebra import QuadricSupport, RuledSupport
        self.gradients, self.plain, self.ruling = [], curve, None
        supports = (curve.first, curve.second)
        if type(curve).__name__ == "BezierQuadricCurve":
            supports, first = supports[1:], supports[0]
            rows = getattr(first, "controls", None)             # none for a plane, whose directrix is a line
            rows = (first.directrix_vector,) if rows is None else (len(rows) - 1) * np.diff(np.asarray(rows, dtype=float), axis=0)
            self.ruling = np.asarray(first.ruling if hasattr(first, "ruling") else first.direction, dtype=float)
            self.tangents = np.asarray(rows, dtype=float)
            sizes = np.abs(np.asarray(getattr(first, "controls", rows), dtype=float))
            self.loss = 64 * len(self.tangents) ** 2 * float(np.finfo(float).eps) * np.max(sizes, axis=0)
        for support in supports:
            if type(support) is _CylinderSupport:
                support = QuadricSupport("cylinder", support.origin, support.axis, support.radius)
            elif type(support) is RuledSupport:
                support = QuadricSupport("cone" if support.slope else "cylinder", support.origin, support.axis, support.radius, support.slope)
            elif type(support) is not QuadricSupport:
                support = support.quadric()
            start = np.asarray(support.origin, dtype=float)
            rows = support.gradient(start + np.vstack((np.zeros(3), np.eye(3))))
            self.gradients.append((start, rows[0], rows[1:] - rows[0]))
        image = np.asarray(curve.transform, dtype=float)
        if not np.array_equal(image, np.eye(4)):
            back = tuple(map(tuple, np.eye(4)))
            self.plain = (replace(curve, transform=back, reversal_of=None) if type(curve) is CylinderIntersectionCurve
                          else curve._reference_copy())
        self.turn, self.shift, self.origin = frame @ image[:3, :3], frame @ (image[:3, 3] - origin), origin

    def _extrusion(self, a, b):
        """The normal of the extrusion over the piece from ``a`` to ``b``: its middle and how far it goes from it."""
        ends = np.sort(self.plain._chart(np.array((a, b), dtype=float))[0])     # ``t`` grows or falls along the curve
        ends = np.clip(ends + np.array((-4e-16, 4e-16)), 0., 1.)
        rows = self.tangents
        for t, keep in ((ends[1], 0), (ends[0] / ends[1] if ends[1] else 0., -1)):
            made = [rows]
            while len(made[-1]) > 1:
                made.append((1. - t) * made[-1][:-1] + t * made[-1][1:])
            rows = np.array([row[keep] for row in (made if keep == 0 else made[::-1])])
        low, high = np.min(rows, axis=0), np.max(rows, axis=0)
        middle, half = .5 * (low + high), .5 * (high - low) + self.loss
        size = np.abs(self.ruling)
        return np.cross(self.ruling, middle), _spread(size, half) + 1e-14 * _spread(size, np.abs(middle))

    def one_way(self, a, b):
        """``(azimuth, height)``: whether each is shown to go one way from parameter ``a`` to ``b``."""
        low, high = map(np.asarray, self.plain.bounds(a, b))
        if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
            return False, False
        middle, half = .5 * (low + high), .5 * (high - low)
        known = []
        for start, first, rows in self.gradients:
            away = middle - start
            known.append((first + away @ rows, half @ np.abs(rows) + 1e-14 * (np.abs(first) + np.abs(away) @ np.abs(rows))))
        if self.ruling is not None:
            known.insert(0, self._extrusion(a, b))
        (g, dg), (h, dh) = known
        size = np.abs(self.turn)
        tangent = self.turn @ np.cross(g, h)
        wide = size @ (_spread(np.abs(g), dh) + _spread(dg, np.abs(h) + dh) + 1e-14 * _spread(np.abs(g), np.abs(h)))
        point, reach = self.turn @ middle + self.shift, size @ half + 1e-14 * (size @ np.abs(middle) + np.abs(self.shift))
        around = abs(point[0] * tangent[1] - point[1] * tangent[0])
        spare = (abs(point[0]) * wide[1] + reach[0] * (abs(tangent[1]) + wide[1])
                 + abs(point[1]) * wide[0] + reach[1] * (abs(tangent[0]) + wide[0]))
        return bool(around > 1.000001 * spare), bool(abs(tangent[2]) > 1.000001 * wide[2])


def _named(curve):
    """The line or the elliptic arc that the span of one is; any other curve as it is."""
    from .algebraic_trim_span import AlgebraicTrimSpan
    from .rational_conic_span import RationalConicSpan
    ends = (0., 1.)
    if type(curve) is AlgebraicTrimSpan:
        first, last = (.5 * float(station.lower + station.upper) for station in curve.stations)
        ends = tuple(first + float(part) * (last - first) for part in curve.domain)
        carrier = curve.carrier
        if type(carrier) is LineRange:
            return LinePath(*(tuple(map(float, row)) for row in carrier.evaluate(np.array(ends))))
        curve = carrier
    if type(curve) is not RationalConicSpan:
        return curve
    begin, end = map(float, curve.domain)
    begin, end = (2 * math.atan(begin + part * (end - begin)) for part in ends)
    return EllipticArc(*(tuple(map(float, vector)) for vector in (curve.center, curve.radial, curve.tangent)), begin, end - begin)


class _Outline:
    """The loops of a face in the frame of its cylinder or cone: radial, circumferential and axial direction."""

    def __init__(self, model, face):
        surface = self.surface = face.surface
        self.face_id = face.id
        self.frame = np.array((surface.radial_direction, surface.circumferential_direction, surface.axis))
        self.loops = [[(_named(freeze_edge(model, use.edge)), use.forward) for use in loop] for loop in (face.loop, *face.holes)]
        self._made = {}
        world = max(self.made_of(curve)[2] for loop in self.loops for curve, _ in loop)
        self.world, self.rounding = world, _ROUNDING * 3 * world    # of an enclosure of a piece of a curve
        self.heights = [self._height(curve) for loop in self.loops for curve, _ in loop]
        self.tolerance = float(model.tolerance.length)              # not more for a taller wall
        # Along the axis: a step there is longer on the slope of a cone.
        slope = 0. if type(surface) is Cylinder else (surface.radius_end - surface.radius_start) / surface.height
        self.along = self.tolerance / math.hypot(1., slope)
        if not math.isfinite(self.rounding + self.along) or self.along <= 0.:
            self.refuse("its coordinates or its slope are beyond what can be decided")

    def refuse(self, reason):
        _refuse(self.face_id, reason)

    def local(self, points):
        return (np.asarray(points, dtype=float).reshape(-1, 3) - self.surface.origin) @ self.frame.T

    def radius(self, height):
        surface = self.surface
        if type(surface) is Cylinder:
            return surface.radius
        return surface.radius_start + (surface.radius_end - surface.radius_start) * (height / surface.height)

    def made_of(self, curve):
        """``(sizes, steps, greatest)``: how large the numbers are that make up a coordinate of the curve along the frame, how
        well the stored ones tell it, and the greatest of them all.

        Along the axis and across it by themselves, and for each curve: that a wall stands far away says nothing about its
        heights, and its far end nothing about the near one. The steps are the last one of each stored coordinate and the
        rounding of the differences.
        """
        found = self._made.get(id(curve))
        if found is None:
            origin = self.surface.origin
            ends = np.asarray(curve.bounds(0., 1.), dtype=float)
            greatest, offset = np.max(np.abs(ends), axis=0), np.max(np.abs(ends - origin), axis=0)
            sizes = greatest + np.abs(origin)
            steps = np.spacing(np.maximum(greatest, np.abs(origin))) + 2 * float(np.finfo(float).eps) * offset
            across = [np.abs(self.frame) @ row for row in (sizes, steps)]
            found = self._made[id(curve)] = (*(np.array((math.hypot(x, y),) * 2 + (z,)) for x, y, z in across), float(np.max(sizes)))
        return found

    def spread(self, curve):
        """The rounding of an enclosure of a piece of the curve, of what is worked out of it, for each coordinate of the frame."""
        sizes, _steps, greatest = self.made_of(curve)
        if type(curve) is BezierPath or type(curve).__name__ == "NurbsCurve":
            return _ROUNDING * 3 * sizes                            # a mean of controls, each coordinate by itself
        return np.full(3, _ROUNDING * 3 * greatest)

    def boxes(self, curve):
        """``(lower, upper)`` of a piece ``(a, b)`` of the curve, in the frame: the curve's own proved enclosure,
        widened by the rounding of the coordinates."""
        moved, spread = getattr(curve, "transformed", None), self.spread(curve)
        if moved is not None:
            matrix = np.eye(4)
            matrix[:3, :3], matrix[:3, 3] = self.frame, -self.frame @ self.surface.origin
            enclosed = moved(matrix).bounds

            def widened(a, b):
                low, high = map(np.asarray, enclosed(a, b))
                return low - spread, high + spread
            return widened
        reach = np.abs(self.frame)

        def turned(a, b):
            low, high = map(np.asarray, curve.bounds(a, b))
            middle, half = self.local(.5 * (low + high))[0], reach @ (.5 * (high - low)) + spread
            return middle - half, middle + half
        return turned

    def outer(self, piece, value, found, limit, slack, rounding, pieces=((0., 1.),)):
        """``(bound, seen)``: a number no less than the greatest value on the curve, and the greatest value seen on it.

        ``piece(a, b)``: no less than the values on that piece; ``value(t)``: the value at a station; ``found``: the greatest
        one seen so far. Pieces are halved until the bound is below ``limit`` or within ``slack`` of the greatest value seen;
        while the limit lies between the two, until they are as close as the ``rounding`` of the enclosures allows, and
        some steps on, so that the greatest value is seen where that rounding is large.
        """
        close, more = slack / 16 + 2 * rounding, _MORE
        heap = [(-piece(a, b), a, b) for a, b in pieces]
        heapq.heapify(heap)
        for _ in range(_PIECES):
            top, a, b = heap[0]
            if -top <= max(limit, found + (slack if found > limit else min(slack, close))):
                if -top <= limit or found > limit or not more:
                    return max(-top, found), found
                more -= 1
            heapq.heappop(heap)
            middle = .5 * (a + b)
            found = max(found, value(middle))
            for part in ((a, middle), (middle, b)):
                heapq.heappush(heap, (-piece(*part), *part))
        self.refuse("how far a curve of the outline reaches is not decided")

    def course(self, curve):
        """``one_way`` of a curve in which a quadric meets another one, a plane or the extrusion of a spline, else None."""
        if type(curve) is CylinderIntersectionCurve or type(curve).__name__ in ("QuadricIntersectionCurve", "BezierQuadricCurve"):
            return _Course(curve, self.frame, self.surface.origin).one_way
        return None

    def controls(self, curve, a, b):
        """Points, in the frame, whose hull holds the piece of a polynomial or rational curve, else None."""
        if type(curve) is BezierPath:
            return self.local(curve.subcurve(a, b).controls if a < b else curve.evaluate(np.array((a,))))
        if type(curve).__name__ == "NurbsCurve" and curve.dimension == 3 and a < b:
            return self.local([tuple(map(float, point)) for point in curve._active_controls(a, b)])
        return None

    # ------------------------------------------------------------------ height
    def _height(self, curve):
        """``(least, greatest, curve, whether they are exact)``: for lines and arcs; else sampled, to be bounded by ``reach``."""
        if type(curve) in (LinePath, LineRange):
            ends = self.local(curve.evaluate(np.array((0., 1.))))[:, 2]
            return float(min(ends)), float(max(ends)), curve, True
        if type(curve) is EllipticArc:
            axis = self.frame[2]
            middle = float((np.asarray(curve.center, dtype=float) - self.surface.origin) @ axis)
            a, b = float(np.asarray(curve.u_vector) @ axis), float(np.asarray(curve.v_vector) @ axis)
            first, last = curve.start_angle, curve.start_angle + curve.sweep_angle
            angles, top = [first, last], math.atan2(b, a)
            for turn in range(math.ceil((min(first, last) - top) / math.pi),
                              math.floor((max(first, last) - top) / math.pi) + 1):
                angles.append(top + turn * math.pi)
            found = [middle + a * math.cos(angle) + b * math.sin(angle) for angle in angles]
            return min(found), max(found), curve, True
        row = self.local(curve.evaluate(np.linspace(0., 1., _SAMPLES)))[:, 2]
        return float(np.min(row)), float(np.max(row)), curve, False

    def reach(self, ends):
        """``(least, greatest, past)``: the heights of the outline, bounded from outside where it matters, and whether it
        goes past ``ends`` (``_past``)."""
        low, high = min(row[0] for row in self.heights), max(row[1] for row in self.heights)
        past = False
        for least, most, curve, exact in self.heights:
            spare = self.along + float(self.made_of(curve)[1][2])
            past = past or least < ends[0] - spare or most > ends[1] + spare
            if not exact:
                hull = self.controls(curve, 0., 1.)
                if hull is not None and ends[0] - spare <= np.min(hull[:, 2]) and np.max(hull[:, 2]) <= ends[1] + spare:
                    # It ends with the patch, to the last step of its own numbers.
                    low, high = min(low, float(np.min(hull[:, 2]))), max(high, float(np.max(hull[:, 2])))
                    continue
                rounding = float(self.spread(curve)[2])
                slack = self.along / 4 + 2 * rounding
                top, seen = self._highest(curve, 1., most, max(high, ends[1] + spare), slack)
                high, past = max(high, top), past or self._past(top - ends[1], seen - ends[1], spare, rounding)
                top, seen = self._highest(curve, -1., -least, max(-low, spare - ends[0]), slack)
                low, past = min(low, -top), past or self._past(top + ends[0], seen + ends[0], spare, rounding)
        return low, high, past

    def _past(self, bound, seen, spare, rounding):
        """Whether an outline goes past an end, of which its ``bound`` and the greatest value ``seen`` lie this far past.

        Between the two lies next to nothing but the rounding of the enclosures. It is not material: where it is all that
        reaches past the allowance ``spare``, the outline ends at the end. Seen in the outer half of the allowance and
        with that rounding too large to tell, it is refused.

        So an outline taken as ending at the end goes past it by less than the tolerance and 2.2 ``rounding``, 48 eps times
        the largest coordinate each (round the axis up to four times that): 5e-9 at 200 km from the origin. To refuse there would refuse the ordinary faces of a
        model in such coordinates, whose curved edges end with the patch.
        """
        if seen > spare or bound <= spare:
            return seen > spare
        if rounding <= spare / 8:
            return True
        if seen > spare / 2:
            self.refuse("the coordinates are too large to decide whether the outline goes past the stored patch")
        return False

    def _highest(self, curve, way, found, limit, slack):
        """``outer`` for ``way`` (1 or -1) times the height."""
        box, course = self.boxes(curve), self.course(curve)

        def height(t):
            return way * float(self.local(curve.evaluate(np.array((t,))))[0, 2])

        def piece(a, b):
            low, high = box(a, b)
            top = float(high[2] if way > 0 else -low[2])
            if top > limit and course is not None and course(a, b)[1]:
                return max(height(a), height(b))
            return top
        return self.outer(piece, height, found, limit, slack, float(self.spread(curve)[2]))

    # ------------------------------------------------------------------ azimuth
    def _turns_one_way(self, curve, greatest, least):
        """Whether the azimuth only grows or only falls along the curve, whose points lie ``least`` to ``greatest`` from the
        axis, so that its ends are its extremes, within a quarter tolerance."""
        if type(curve) in (LinePath, LineRange):
            return True
        if type(curve) is EllipticArc:
            # Seen along the axis an ellipse; round a point inside it the azimuth goes one way.
            centre = self.local(curve.center)[0, :2]
            u, v = self.frame[:2] @ np.asarray(curve.u_vector), self.frame[:2] @ np.asarray(curve.v_vector)
            area = float(u[0] * v[1] - u[1] * v[0])
            if abs(area) <= 1e-9 * float(np.linalg.norm(u)) * float(np.linalg.norm(v)):
                return False
            a, b = (centre[0] * v[1] - centre[1] * v[0]) / area, (u[0] * centre[1] - u[1] * centre[0]) / area
            return a * a + b * b < 1 - 1e-9
        if type(curve) is CylinderIntersectionCurve or type(curve).__name__ == "QuadricIntersectionCurve":
            # Such a branch runs along the azimuth of its first surface. Seen from an axis that lies ``off`` from the axis of
            # that surface, a point at the distance r has its azimuth shifted by no more than about off / r.
            first = curve.first
            if not np.array_equal(np.asarray(curve.transform), np.eye(4)):
                return False
            origin, axis = self.local(first.origin)[0], self.frame @ np.asarray(first.axis)
            if not abs(axis[2]) > .5:
                return False
            low, high = self.boxes(curve)(0., 1.)
            tilt = axis[:2] / axis[2]
            off = max(math.hypot(*(origin[:2] + tilt * (height - origin[2]))) for height in (low[2], high[2]))
            return 16 * (off + math.hypot(*tilt) * greatest) * greatest <= self.tolerance * least
        return False

    def lift(self, curve):
        """``(stations, azimuths without a jump, (greatest, least) distance from the axis)`` over pieces of the curve that keep
        clear of the axis; no distances for a piece at the tip of a cone.

        On such a piece the azimuth differs less than half a turn from that of its start, so none is lost between two
        stations. ``None`` for the azimuth of an end at the tip of a cone, which has none.
        """
        if type(curve) in (LinePath, LineRange):
            ends = self.local(curve.evaluate(np.array((0., 1.))))[:, :2]
            radii = np.hypot(ends[:, 0], ends[:, 1])
            tips = radii * math.pi <= self.tolerance
            if np.all(tips):
                return (0., 1.), (None, None), (None,)
            if np.any(tips):
                found = math.atan2(*ends[int(np.argmin(tips))][::-1])
                return (0., 1.), tuple(None if tip else found for tip in tips), ((float(np.max(radii)),) * 2,)
            stations, lifted, reach, todo = [0.], [math.atan2(ends[0][1], ends[0][0])], [], [(0., 1., *ends)]
            while todo:
                a, b, begin, end = todo.pop()
                step = end - begin
                length = float(step @ step)
                near = begin + (min(max(-float(begin @ step) / length, 0.), 1.) * step if length else 0.)
                near, far = math.hypot(*near), max(math.hypot(*begin), math.hypot(*end))
                if near <= 4 * float(self.made_of(curve)[1][0]):
                    self.refuse("an edge crosses the axis")
                if 4 * near < far:
                    half = .5 * (begin + end)
                    todo += (.5 * (a + b), b, half, end), (a, .5 * (a + b), begin, half)
                    continue
                stations.append(b)
                lifted.append(lifted[-1] + math.atan2(begin[0] * end[1] - begin[1] * end[0], float(begin @ end)))
                reach.append((far, near))
            return tuple(stations), tuple(lifted), tuple(reach)
        box, todo, cuts = self.boxes(curve), [(0., 1.)], []
        while todo:
            a, b = todo.pop()
            low, high = box(a, b)
            far = math.hypot(max(abs(low[0]), abs(high[0])), max(abs(low[1]), abs(high[1])))
            tip = far * math.pi <= self.tolerance
            clear = math.hypot(max(low[0], -high[0], 0.), max(low[1], -high[1], 0.))
            # Not a loose bound: what is allowed of the azimuth is a length over this distance.
            if tip or 4 * clear >= far:
                cuts.append((a, b, tip, (far, clear)))
                continue
            if len(cuts) + len(todo) >= _PIECES:
                self.refuse("the turn of a curve of the outline round the axis is not decided")
            middle = .5 * (a + b)
            todo += (middle, b), (a, middle)
        kept = [row for row in cuts if not row[2]]
        if not kept or any(left[1] != right[0] for left, right in zip(kept, kept[1:])):
            self.refuse("a curve of the outline passes the axis")
        stations = [kept[0][0], *(row[1] for row in kept)]
        points = self.local(curve.evaluate(np.array(stations)))
        angles = np.arctan2(points[:, 1], points[:, 0]).tolist()
        lifted = angles[:1]
        for before, after in zip(angles, angles[1:]):
            lifted.append(lifted[-1] + _wrapped(after - before))
        reach = [row[3] for row in kept]
        if cuts[0][2]:
            stations, lifted, reach = [0., *stations], [None, *lifted], [None, *reach]
        if cuts[-1][2]:
            stations, lifted, reach = [*stations, 1.], [*lifted, None], [*reach, None]
        return tuple(stations), tuple(lifted), tuple(reach)

    def turns(self, loop):
        """``(net, [(curve, stations, azimuths, greatest radius, least radius)])`` of a loop, followed round it from curve to curve.

        A curve that comes nearer to the axis is taken in parts, on each of which its distance changes by a factor of 4 at
        most: what is allowed of an azimuth is a length over that distance.
        A loop through the tip of a cone starts there; it has no turn round the axis.
        """
        rows = []
        for curve, forward in loop:
            stations, lifted, reach = self.lift(curve)
            if any(value is not None for value in lifted):
                rows.append((curve, stations, lifted, reach, forward))
        if not rows:
            self.refuse("the outline lies on the axis")
        starts = [index for index, row in enumerate(rows) if row[2][0 if row[4] else -1] is None]
        stops = sum(row[2][-1 if row[4] else 0] is None for row in rows)
        if len(starts) > 1 or len(starts) != stops:
            self.refuse("the outline passes the axis more than once")
        begin = starts[0] if starts else 0
        found, last, first = [], None, None
        for curve, stations, lifted, reach, forward in rows[begin:] + rows[:begin]:
            known = [value for value in lifted if value is not None]
            start, end = (known[0], known[-1]) if forward else (known[-1], known[0])
            shift = 0. if last is None else _WHOLE * round((last - start) / _WHOLE)
            if last is not None and abs(start + shift - last) > math.pi / 2:
                self.refuse("the outline is not connected round the axis")
            first = start if first is None else first
            last = end + shift
            lifted = tuple(None if value is None else value + shift for value in lifted)
            begun, far, near = None, 0., math.inf
            for index, known in enumerate((*reach, None)):
                if begun is not None and (known is None or max(far, known[0]) > 4 * min(near, known[1])):
                    found.append((curve, stations[begun:index + 1], lifted[begun:index + 1], far, near))
                    begun, far, near = None, 0., math.inf
                if known is not None:
                    begun, far, near = index if begun is None else begun, max(far, known[0]), min(near, known[1])
        return 0. if starts else last - first, found

    def greatest(self, row, way, limit):
        """``(bound, seen)`` for the greatest of ``way`` (1 or -1) times the azimuth on a curve of ``turns``; see ``outer``."""
        curve, stations, lifted, radius, least = row
        known = [way * value for value in lifted if value is not None]
        if self._turns_one_way(curve, radius, least):
            return max(known), max(known)
        hull = self.controls(curve, stations[0], stations[-1])
        if hull is not None:
            # Its controls within the limit, to the last step of their own numbers, and in less than half a turn.
            centre = .5 * (min(known) + max(known))
            turns = [centre + _wrapped(way * math.atan2(y, x) - centre) for x, y, _z in hull.tolist()]
            if max(turns) <= limit and max(turns) - min(turns) < 3.:
                return max(*turns, *known), max(known)
        box, course = self.boxes(curve), self.course(curve)
        if not least > 0.:
            self.refuse("a curve of the outline comes too close to the axis")
        rounding = float(self.spread(curve)[0]) / least
        slack = self.tolerance / 4 / radius + 2 * rounding

        def local(a, b):
            index = min(max(int(np.searchsorted(stations, .5 * (a + b), side="right")) - 1, 0), len(stations) - 2)
            left = index if lifted[index] is not None else index + 1
            return lifted[left], stations[left]

        def angle(t):
            x, y, _z = self.local(curve.evaluate(np.array((t,))))[0]
            return math.atan2(y, x)

        def value(t):
            base, at = local(t, t)
            return way * (base + _wrapped(angle(t) - angle(at)))

        def piece(a, b):
            low, high = box(a, b)
            if low[0] <= 0. <= high[0] and low[1] <= 0. <= high[1]:
                return math.inf
            base, at = local(a, b)
            middle = .5 * (a + b)
            centre = base + _wrapped(angle(middle) - angle(at))
            around = math.atan2(.5 * (low[1] + high[1]), .5 * (low[0] + high[0]))
            around = centre + _wrapped(around - centre)
            top = max(way * (around + _wrapped(math.atan2(y, x) - around))
                      for x in (low[0], high[0]) for y in (low[1], high[1]))
            if top > limit:
                if course is not None and course(a, b)[0]:
                    return max(value(a), value(b))
                hull = self.controls(curve, a, b)
                if hull is not None and np.all(hull[:, 0] * math.cos(centre) + hull[:, 1] * math.sin(centre) > 0.):
                    turns = [way * (centre + _wrapped(math.atan2(y, x) - centre)) for x, y, _z in hull.tolist()]
                    return min(top, max(turns) + rounding)
            return top
        pieces = [(a, b) for a, b, *ends in zip(stations, stations[1:], lifted, lifted[1:]) if None not in ends]
        return self.outer(piece, value, max(known), limit, slack, rounding, pieces)

    def sweep(self):
        """``(first, last, past)``: the turns of the outline from the start of a partial sweep, whether it leaves it."""
        surface = self.surface
        sign, stored = math.copysign(1., surface.sweep_angle), abs(surface.sweep_angle)
        found, past = None, False
        for loop in self.loops:
            net, rows = self.turns(loop)
            if abs(net) > math.pi:
                self.refuse("the outline goes round the axis, on a partial sweep")
            # Turns from the start of the patch: sign * (azimuth - start), then the lift nearest the patch or the outline.
            known = [sign * (value - surface.start_angle) for row in rows for value in row[2] if value is not None]
            home = (0., stored) if found is None else found
            lift = _WHOLE * round((sum(home) - min(known) - max(known)) / (2 * _WHOLE))
            low, high = math.inf, -math.inf
            for row in rows:
                allowed = self.tolerance / row[3] + float(self.made_of(row[0])[1][0]) / row[4]
                shift = lift - sign * surface.start_angle
                (last, most), (first, least) = (self.greatest(row, sign, home[1] + allowed - shift),
                                                self.greatest(row, -sign, allowed - home[0] + shift))
                last, first = last + shift, shift - first
                rounding = float(self.spread(row[0])[0]) / row[4]
                leaves = (self._past(last - home[1], most + shift - home[1], allowed, rounding)
                          or self._past(home[0] - first, home[0] - shift + least, allowed, rounding))
                past = past or leaves
                if found is not None and leaves:
                    self.refuse("a hole reaches past the outline round the axis")
                low, high = min(low, first), max(high, last)
            if found is None:
                found = low, high
                if high - low > _WHOLE + self.tolerance / max(row[3] for row in rows):
                    self.refuse("the outline goes more than once round the axis, on a partial sweep")
        return (*found, past)


def _keeps_within(model, face):
    """Whether lines, arcs and the controls of splines show, in plain arithmetic, that the face is an ordinary one. False: not shown."""
    surface, tolerance = face.surface, float(model.tolerance.length)
    if type(surface) is Cone:
        tolerance /= math.hypot(1., (surface.radius_end - surface.radius_start) / surface.height)
    ox, oy, oz = surface.origin.tolist()
    rx, ry, rz = surface.radial_direction.tolist()
    cx, cy, cz = surface.circumferential_direction.tolist()
    ax, ay, az = surface.axis.tolist()
    low, high = (0., surface.height) if surface.height > 0 else (surface.height, 0.)
    low, high = low - tolerance, high + tolerance
    radius = getattr(surface, "radius", None)
    if radius is None:
        radius = max(surface.radius_start, surface.radius_end)
    whole = abs(surface.sweep_angle) >= _WHOLE
    sign, stored, spare = math.copysign(1., surface.sweep_angle), abs(surface.sweep_angle), tolerance / radius
    start = surface.start_angle

    def turn(x, y):
        """Turns from the start of the patch, or None outside the sweep."""
        if x * x + y * y <= tolerance * tolerance:
            return 0.
        found = sign * (math.atan2(y, x) - start) % _WHOLE
        if found >= _WHOLE - spare:
            found -= _WHOLE
        return found if found <= stored + spare else None

    for loop in (face.loop, *face.holes):
        for use in loop:
            edge = model.edges[use.edge]
            curve = edge.curve
            if type(curve) is Straight:
                ends = []
                for vertex in (edge.start, edge.end):
                    x, y, z = model.vertex_position(vertex).tolist()
                    x, y, z = x - ox, y - oy, z - oz
                    if not low <= x * ax + y * ay + z * az <= high:
                        return False
                    ends.append((x * rx + y * ry + z * rz, x * cx + y * cy + z * cz))
                if whole:
                    continue
                (a, b), (c, d) = ends
                if a * c + b * d <= 0.:                     # a chord of a quarter turn or more, or an end at the tip
                    if min(a * a + b * b, c * c + d * d) > tolerance * tolerance:
                        return False
                first, last = turn(a, b), turn(c, d)
                # Within the sweep all along: a short chord can lie across the part that the sweep leaves out.
                if first is None or last is None or abs(last - first) > math.pi and a * c + b * d > 0.:
                    return False
                continue
            if type(curve) is BezierPath or type(curve).__name__ == "NurbsCurve":
                turns, controls = [], curve.controls
                if getattr(curve, "domain", None) is not None and tuple(curve.domain) != (curve.knots[0], curve.knots[-1]):
                    controls = curve._active_controls(0., 1.)       # of a part of a spline, those of that part
                for x, y, z in controls:
                    x, y, z = float(x), float(y), float(z)
                    x, y, z = x - ox, y - oy, z - oz
                    if not low <= x * ax + y * ay + z * az <= high:
                        return False
                    turns.append(turn(x * rx + y * ry + z * rz, x * cx + y * cy + z * cz))
                # Each span lies in the hull of ``degree + 1`` controls, and so in their part of the sweep, if that is convex.
                count = len(turns) if type(curve) is BezierPath else curve.degree + 1
                if not whole and (None in turns or any(max(turns[k:k + count]) - min(turns[k:k + count]) > 3.
                                                       for k in range(len(turns) - count + 1))):
                    return False
                continue
            if type(curve) is Arc:
                curve = freeze_edge(model, use.edge)
            if type(curve) is not EllipticArc:
                return False
            x, y, z = curve.center
            x, y, z = x - ox, y - oy, z - oz
            ux, uy, uz = curve.u_vector
            vx, vy, vz = curve.v_vector
            middle = x * ax + y * ay + z * az
            reach = math.hypot(ux * ax + uy * ay + uz * az, vx * ax + vy * ay + vz * az)
            if not (low <= middle - reach and middle + reach <= high):
                return False
            if whole:
                continue
            across, along = x * rx + y * ry + z * rz, x * cx + y * cy + z * cz
            ua, va = ux * rx + uy * ry + uz * rz, vx * rx + vy * ry + vz * rz
            ub, vb = ux * cx + uy * cy + uz * cz, vx * cx + vy * cy + vz * cz
            area = ua * vb - ub * va
            size = math.hypot(ua, ub) * math.hypot(va, vb)
            if (abs(area) <= 1e-9 * size
                    or (across * vb - along * va) ** 2 + (ua * along - ub * across) ** 2 >= (1 - 1e-9) * area * area):
                return False
            # Seen from a point inside it an ellipse turns one way, less than a whole turn per half of its angle.
            way = math.copysign(1., area * curve.sweep_angle)
            steps = math.ceil(abs(curve.sweep_angle) / 1.6)
            total, before, begin = 0., None, None
            for step in range(steps + 1):
                angle = curve.start_angle + curve.sweep_angle * (step / steps)
                cosine, sine = math.cos(angle), math.sin(angle)
                a, b = across + cosine * ua + sine * va, along + cosine * ub + sine * vb
                azimuth = math.atan2(b, a)
                if before is None:
                    begin = turn(a, b)
                else:
                    total += way * (azimuth - before) % _WHOLE
                before = azimuth
            if begin is None or not -spare <= begin + sign * way * total <= stored + spare:
                return False
    return True


def covering(model, face):
    """The ``Covering`` of a face whose outline goes past its stored patch; ``None`` for the ordinary face.

    Raises ``TrimMembershipRefusal`` (``outline_past_patch``) when no patch can hold the outline: past the tip of a
    cone, or more than once round the axis on a partial sweep.
    """
    from .nurbs_intersection_faces import require_not_curve_trimmed
    require_not_curve_trimmed(model, face, "the reach of its outline")
    surface = face.surface
    if type(surface) not in (Cylinder, Cone) or not face.loop or _keeps_within(model, face):
        return None
    outline = _Outline(model, face)
    along, ends = outline.along, sorted((0., surface.height))
    low, high, higher = outline.reach(ends)
    if type(surface) is Cone and surface.radius_start != surface.radius_end:
        tip = -surface.radius_start * surface.height / (surface.radius_end - surface.radius_start)
        if min(outline.radius(low), outline.radius(high)) < 0. and min(abs(low - tip), abs(high - tip)) > along + outline.rounding:
            outline.refuse("the outline goes past the tip of the cone")
    partial = abs(surface.sweep_angle) < _WHOLE
    first, last, past = outline.sweep() if partial else (0., 0., False)
    if not past and not higher:
        return None
    if not partial and sum(round(outline.turns(loop)[0] / _WHOLE) % 2 for loop in outline.loops) % 2:
        # One rim: the face goes from it to an end of the stored patch, and the rim lies past both.
        outline.refuse("its edges go round the axis once in all, past the stored patch, and do not say on which side of them the face is")
    from .r4_trim_membership import require_supported_input
    require_supported_input(model, face.id, face)                   # what is refused as stored stays refused
    lines = all(row[3] for row in outline.heights)         # lines and arcs, known to the last bits
    if (2 * float(np.finfo(float).eps) * outline.world if lines else outline.rounding) > along / 4:
        outline.refuse("the coordinates are too large to place the ends of the patch within the tolerance")
    if any(face.id in record.face_ids for record in getattr(model, "interior_edges", {}).values()):
        outline.refuse("a saved contact inside the face is bound to its stored surface")
    # The patch is fitted to the outline, as for the child of a cut: some routes take only a patch that ends with it.
    # An end within the tolerance of the stored one stays the stored number.
    base, top = (next((end for end in ends if abs(value - end) <= along), value) for value in (low, high))
    if abs(top - base) <= along:
        outline.refuse("the outline lies at one height, so the edges do not enclose a face")
    if surface.height < 0:
        base, top = top, base
    changes = {"height": top - base}
    if base != 0.:
        changes["origin"] = np.array([float(Fraction(float(a)) + Fraction(float(base)) * Fraction(float(b)))
                                      for a, b in zip(surface.origin, surface.axis, strict=True)])
    if type(surface) is Cone:
        start, end = Fraction(surface.radius_start), Fraction(surface.radius_end)
        slope = (end - start) / Fraction(surface.height)
        for name, height, stored in (("radius_start", base, 0.), ("radius_end", top, surface.height)):
            if height != stored:
                radius = float(start + slope * Fraction(float(height)))
                # The tip, to the rounding of the radii; never where the surface would move by more than a quarter tolerance.
                nothing = min(8 * np.finfo(float).eps * max(surface.radius_start, surface.radius_end), outline.tolerance / 4)
                changes[name] = 0. if radius <= nothing else radius
    turned = 0.
    if partial:
        radius, whole = max(outline.radius(low), outline.radius(high)), abs(surface.sweep_angle)
        tolerance = outline.tolerance
        first = 0. if abs(first) * radius <= tolerance else first
        last = whole if abs(last - whole) * radius <= tolerance else last
        sweep = last - first
        turned = math.copysign(1., surface.sweep_angle) * first
        changes.update(start_angle=surface.start_angle + turned,
                       sweep_angle=math.copysign(_WHOLE if abs(sweep - _WHOLE) * radius <= tolerance else sweep,
                                                 surface.sweep_angle))
    made = replace(surface, **changes)
    if not (_SMALLEST < abs(surface.height / made.height) and _SMALLEST < abs(surface.sweep_angle / made.sweep_angle)):
        outline.refuse("the stored patch is too small for coordinates on it to name the points of the face")
    if type(surface) is Cone and (4 * float(np.finfo(float).eps) * max(surface.radius_start, surface.radius_end)
                                  * max(abs(base), abs(top)) / abs(surface.height) > along / 4):
        # ``evaluate`` takes the difference of two radii times ``v``, large where the stored patch is a small part.
        outline.refuse("the stored patch is too small for coordinates on it to name the points of the face")
    return Covering(surface, made, turned, base)


def goes_past_sides(model, face, plane):
    """Whether the outline of a flat face goes past a side of the parallelogram of its ``Plane``: as for the height of a wall,
    with the axis across the side. What is not decided counts as not past, as on the sampled outline."""
    for side, other in ((plane.u_vector, plane.v_vector), (plane.v_vector, plane.u_vector)):
        across = np.cross(plane.normal, other) / np.linalg.norm(other)
        across = across if float(across @ side) > 0. else -across
        width = float(across @ side)
        try:
            outline = _Outline(model, replace(face, surface=Cylinder(plane.origin, across, plane.normal, width, width),
                                              parameterization=None))
            if outline.reach((0., width))[2]:
                return True
        except GeometryError:
            continue
    return False


def covered_face(model, face):
    """``(face on its covering surface, Covering)``, or ``None`` for the ordinary face.

    A parameterization that is the stored surface goes with it. With any other chart it is not shown which of the two the
    coordinates of an answer belong to, so such a face is refused.
    """
    found = covering(model, face)
    if found is None:
        return None
    chart = face.parameterization
    if chart is not None:
        if chart is face.surface or type(chart) is type(face.surface) and all(
                np.array_equal(getattr(chart, name), getattr(face.surface, name)) for name in chart.__dataclass_fields__):
            chart = found.surface
        else:
            _refuse(face.id, PAST_WITH_OTHER_CHART)
    return replace(face, surface=found.surface, parameterization=chart), found


class CoveringView:
    """The model as read, with one face on its covering surface. Nothing can be changed through it."""

    def __init__(self, model, face):
        self._raw = model
        self.faces = ChainMap({face.id: face}, model.faces)

    def __getattr__(self, name):
        return getattr(self._raw, name)

    def _put_entity(self, *args, **kwargs):
        raise GeometryError("the covering view of a face cannot change the model")


def owner_of(model, domain):
    """The model in which the face of ``domain`` lies on ``domain.support``: ``model``, or its view with the covering surface."""
    face = model.faces.get(domain.face_id)
    if face is None or domain.support is face.surface or type(face.surface) not in (Cylinder, Cone):
        return model
    view = covering_view(model, domain.face_id)
    if view is None:
        return model
    made = view.faces[domain.face_id].surface
    same = type(made) is type(domain.support) and all(
        np.array_equal(getattr(made, name), getattr(domain.support, name)) for name in made.__dataclass_fields__)
    if same and made is not domain.support:
        view.faces[domain.face_id] = replace(view.faces[domain.face_id], surface=domain.support)
    return view if same else model


def covering_view(model, face_id, keep=False):
    """A view of ``model`` with the face on its covering surface; ``None`` for the ordinary face. ``keep``: the model may keep it."""
    face = model.faces[face_id]
    if type(face.surface) not in (Cylinder, Cone):
        return None
    held = kept(model, face)
    if held is not None:
        return None if held[3] is None else CoveringView(model, held[3][0].faces[face_id])
    ask = getattr(model, "_past_patch", None) if keep else None
    if ask is not None:
        made = ask(face_id, keep=True)
        return None if made is None else CoveringView(model, made[0].faces[face_id])
    made = covered_face(model, face)
    return None if made is None else CoveringView(model, made[0])


def kept(model, face):
    """What ``GeometryModel._past_patch`` keeps for this face of the committed document, if it still holds."""
    look = getattr(model, "_kept_past_patch", None)
    return None if look is None else look(face)


# ---------------------------------------------------------------------- whole questions, on the covering surfaces
def covered_model(model, face_ids, handles=()):
    """``(model of these entities alone, {face id: Covering})``, or ``None`` when every face is an ordinary one.

    The copy keeps the ids, the model id and the revision, and shares the immutable records. Its faces that go past
    their stored patch are on their covering surfaces. It is only read.
    """
    from .entities import EntityRef
    from .model import GeometryModel
    from .nurbs_intersection_faces import require_not_curve_trimmed
    faces, covers = {}, {}
    for face_id in face_ids:
        face = model.faces[face_id]
        require_not_curve_trimmed(model, face, "a question on a covering surface")
        made = covered_face(model, face) if type(face.surface) in (Cylinder, Cone) else None
        faces[face_id] = face if made is None else made[0]
        if made is not None:
            covers[face_id] = made[1]
    if not covers:
        return None
    edges = {use.edge for face in faces.values() for loop in (face.loop, *face.holes) for use in loop}
    structural = []
    for handle in handles:
        if handle.kind == "edge":
            edges.add(handle.id)
        elif handle.kind == "member":
            uses = [model.member_edge_uses[identifier] for identifier in model.members[handle.id].edge_use_ids]
            edges.update(use.edge_id for use in uses)
            structural += [("member", model.members[handle.id]), *(("member_edge_use", use) for use in uses)]
        elif handle.kind == "sheet":
            sheet = model.sheets[handle.id]
            structural += [("sheet", sheet), *(("face_use", model.face_uses[use]) for use in sheet.face_use_ids)]
    for edge_id, record in model.interior_edges.items():
        if edge_id in edges or not faces.keys().isdisjoint(record.face_ids):
            # Its proof names other faces, on their stored surfaces.
            _refuse(next(iter(covers)), "the outline goes past the stored patch, and the other operand holds a saved contact")
    made = GeometryModel(model_id=model.model_id, tolerance=model.tolerance)
    vertices = set()
    for edge_id in edges:
        edge = model.edges[edge_id]
        vertices.update(vertex for vertex in (edge.start, edge.end, getattr(edge.curve, "via_vertex", None),
                                              *getattr(edge.curve, "control_vertices", ())) if vertex is not None)
    for kind, store, chosen in (("vertex", model.vertices, vertices), ("edge", model.edges, edges), ("face", faces, faces)):
        for identifier in sorted(chosen):
            made._set_entity_unjournalled(kind, identifier, store[identifier])
    for kind, record in structural:
        made._put_structural(kind, record)
    for edge_id in edges:
        tags = model.tags_for(EntityRef("edge", edge_id))
        if tags:
            made._tags[EntityRef("edge", edge_id)] = set(tags)
    made._revision = model.revision
    return made, covers


def covered_query(model, first, second):
    """``(model, stored)`` for a query of operands of which a face goes past its patch.

    The model has the operand faces on their covering surfaces; ``stored(result)`` is the result with the parameters of such
    a face given on its stored surface, so they can lie outside 0..1.
    """
    face_ids = []
    for handle in (first, second):
        if handle.kind == "face":
            face_ids.append(handle.id)
        elif handle.kind == "sheet":
            face_ids += sorted(model.face_uses[use].face_id for use in model.sheets[handle.id].face_use_ids)
    made, covers = covered_model(model, face_ids, (first, second))

    def owner(parent, subparent):
        handle = parent if subparent is None else subparent         # an edge of the face has its own parameter
        return covers.get(handle.id) if handle.kind == "face" else None

    def rows(cover, path):
        if cover is None or not path or any(len(row) != 2 for row in path):
            return path
        return tuple(tuple(map(float, cover.to_stored(row))) for row in path)

    def one(cover, value):
        return value if cover is None or value is None or len(value) != 2 else rows(cover, (value,))[0]

    def region(cover, value):
        if cover is None or value is None:
            return value
        return replace(value, outer=replace(value.outer, points=rows(cover, value.outer.points)),
                       holes=tuple(replace(hole, points=rows(cover, hole.points)) for hole in value.holes))

    def stored(result):
        components = []
        for item in result.components:
            a, b = owner(first, item.first_subparent), owner(second, item.second_subparent)
            components.append(replace(
                item, first_parameter=one(a, item.first_parameter), second_parameter=one(b, item.second_parameter),
                first_parameter_path=rows(a, item.first_parameter_path),
                second_parameter_path=rows(b, item.second_parameter_path),
                first_region=region(a, item.first_region), second_region=region(b, item.second_region),
                curve_traces=tuple(replace(trace, first_parameter_path=rows(a, trace.first_parameter_path),
                                           second_parameter_path=rows(b, trace.second_parameter_path))
                                   for trace in item.curve_traces)))
        return replace(result, components=tuple(components))
    return made, stored
