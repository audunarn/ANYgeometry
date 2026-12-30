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

from .arrangement_geometry import LinePath, freeze_edge
from .curves import Arc, Straight
from .errors import GeometryError
from .exact_curves import CylinderIntersectionCurve, EllipticArc
from .line_ranges import LineRange
from .surfaces import Cone, Cylinder

_SAMPLES = 65
_PIECES = 600               # of one curve; an extreme at an end or between the ends needs 20 to 40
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


class _Outline:
    """The loops of a face in the frame of its cylinder or cone: radial, circumferential and axial direction."""

    def __init__(self, model, face):
        surface = self.surface = face.surface
        self.face_id = face.id
        self.frame = np.array((surface.radial_direction, surface.circumferential_direction, surface.axis))
        self.loops = [[(freeze_edge(model, use.edge), use.forward) for use in loop] for loop in (face.loop, *face.holes)]
        world = max(float(np.max(np.abs(np.asarray(end, dtype=float)))) for loop in self.loops
                    for curve, _ in loop for end in curve.bounds(0., 1.))
        self.rounding = _ROUNDING * 3 * (world + float(np.max(np.abs(surface.origin))))
        self.heights = [self._height(curve) for loop in self.loops for curve, _ in loop]
        low, high = min(row[0] for row in self.heights), max(row[1] for row in self.heights)
        self.tolerance = float(model.tolerance.effective_length(high - low))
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

    def boxes(self, curve):
        """``(lower, upper)`` of a piece ``(a, b)`` of the curve, in the frame: the curve's own proved enclosure,
        widened by the rounding of the coordinates."""
        moved = getattr(curve, "transformed", None)
        if moved is not None:
            matrix = np.eye(4)
            matrix[:3, :3], matrix[:3, 3] = self.frame, -self.frame @ self.surface.origin
            enclosed = moved(matrix).bounds

            def widened(a, b):
                low, high = map(np.asarray, enclosed(a, b))
                return low - self.rounding, high + self.rounding
            return widened
        reach = np.abs(self.frame)

        def turned(a, b):
            low, high = map(np.asarray, curve.bounds(a, b))
            middle, half = self.local(.5 * (low + high))[0], reach @ (.5 * (high - low)) + self.rounding
            return middle - half, middle + half
        return turned

    def outer(self, piece, value, found, limit, slack, pieces=((0., 1.),)):
        """A number no less than the greatest value on the curve, from ``piece(a, b)``, no less than it on that piece.

        ``value(t)``: the value at a station; ``found``: the greatest one seen. Pieces are halved until the bound is
        below ``limit`` or within ``slack`` of the greatest value seen.
        """
        heap = [(-piece(a, b), a, b) for a, b in pieces]
        heapq.heapify(heap)
        for _ in range(_PIECES):
            top, a, b = heap[0]
            if -top <= max(limit, found + slack):
                return max(-top, found)
            heapq.heappop(heap)
            middle = .5 * (a + b)
            found = max(found, value(middle))
            for part in ((a, middle), (middle, b)):
                heapq.heappush(heap, (-piece(*part), *part))
        self.refuse("how far a curve of the outline reaches is not decided")

    # ------------------------------------------------------------------ height
    def _height(self, curve):
        """``(least, greatest, curve or None)``: exact for lines and arcs, else sampled, to be bounded by ``reach``."""
        if type(curve) in (LinePath, LineRange):
            ends = self.local(curve.evaluate(np.array((0., 1.))))[:, 2]
            return float(min(ends)), float(max(ends)), None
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
            return min(found), max(found), None
        row = self.local(curve.evaluate(np.linspace(0., 1., _SAMPLES)))[:, 2]
        return float(np.min(row)), float(np.max(row)), curve

    def reach(self, ends):
        """``(least, greatest)`` height of the outline, bounded from outside where it matters: past ``ends``."""
        low, high = min(row[0] for row in self.heights), max(row[1] for row in self.heights)
        slack, spare = self.along / 4 + 2 * self.rounding, self.along + self.rounding
        for least, most, curve in self.heights:
            if curve is not None:
                box = self.boxes(curve)
                height = lambda t: float(self.local(curve.evaluate(np.array((t,))))[0, 2])      # noqa: E731
                high = max(high, self.outer(lambda a, b: float(box(a, b)[1][2]), height, most,
                                            max(high, ends[1] + spare), slack))
                low = min(low, -self.outer(lambda a, b: -float(box(a, b)[0][2]), lambda t: -height(t), -least,
                                           max(-low, spare - ends[0]), slack))
        return low, high

    # ------------------------------------------------------------------ azimuth
    def _turns_one_way(self, curve):
        """Whether the azimuth only grows or only falls along the curve, so that its ends are its extremes."""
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
            # Such a branch runs along the azimuth of its first surface.
            first = curve.first
            if not np.array_equal(np.asarray(curve.transform), np.eye(4)):
                return False
            off = self.local(first.origin)[0, :2]
            across = self.frame[:2] @ np.asarray(first.axis)
            return (float(np.linalg.norm(off)) <= self.tolerance / 4 and float(np.linalg.norm(across)) <= 1e-12)
        return False

    def lift(self, curve):
        """``(stations, azimuths without a jump, greatest radius)`` over pieces of the curve that keep clear of the axis.

        On such a piece the azimuth differs less than half a turn from that of its start, so none is lost between two
        stations. ``None`` for the azimuth of an end at the tip of a cone, which has none.
        """
        if type(curve) in (LinePath, LineRange):
            ends = self.local(curve.evaluate(np.array((0., 1.))))[:, :2]
            radii = np.hypot(ends[:, 0], ends[:, 1])
            tips = radii * math.pi <= self.tolerance
            if np.all(tips):
                return (0., 1.), (None, None), 0.
            if np.any(tips):
                found = math.atan2(*ends[int(np.argmin(tips))][::-1])
                return (0., 1.), tuple(None if tip else found for tip in tips), float(np.max(radii))
            step = ends[1] - ends[0]
            length = float(step @ step)
            near = ends[0] + (min(max(-float(ends[0] @ step) / length, 0.), 1.) * step if length else 0.)
            if math.hypot(*near) <= 4 * self.rounding:
                self.refuse("an edge crosses the axis")
            first = math.atan2(ends[0][1], ends[0][0])
            turn = math.atan2(ends[0][0] * ends[1][1] - ends[0][1] * ends[1][0], float(ends[0] @ ends[1]))
            return (0., 1.), (first, first + turn), float(np.max(radii))
        box, todo, cuts, radius = self.boxes(curve), [(0., 1.)], [], 0.
        while todo:
            a, b = todo.pop()
            low, high = box(a, b)
            far = math.hypot(max(abs(low[0]), abs(high[0])), max(abs(low[1]), abs(high[1])))
            tip = far * math.pi <= self.tolerance
            if tip or not (low[0] <= 0. <= high[0] and low[1] <= 0. <= high[1]):
                cuts.append((a, b, tip))
                radius = max(radius, far)
                continue
            if len(cuts) + len(todo) >= _PIECES:
                self.refuse("the turn of a curve of the outline round the axis is not decided")
            middle = .5 * (a + b)
            todo += (middle, b), (a, middle)
        kept = [row[:2] for row in cuts if not row[2]]
        if not kept or any(left[1] != right[0] for left, right in zip(kept, kept[1:])):
            self.refuse("a curve of the outline passes the axis")
        stations = [kept[0][0], *(row[1] for row in kept)]
        points = self.local(curve.evaluate(np.array(stations)))
        angles = np.arctan2(points[:, 1], points[:, 0]).tolist()
        lifted = angles[:1]
        for before, after in zip(angles, angles[1:]):
            lifted.append(lifted[-1] + _wrapped(after - before))
        if cuts[0][2]:
            stations, lifted = [0., *stations], [None, *lifted]
        if cuts[-1][2]:
            stations, lifted = [*stations, 1.], [*lifted, None]
        return tuple(stations), tuple(lifted), radius

    def turns(self, loop):
        """``(net, [(curve, stations, azimuths, radius)])`` of a loop, followed round it from curve to curve.

        A loop through the tip of a cone starts there; it has no turn round the axis.
        """
        rows = []
        for curve, forward in loop:
            stations, lifted, radius = self.lift(curve)
            if any(value is not None for value in lifted):
                rows.append([curve, stations, lifted, radius, forward])
        if not rows:
            self.refuse("the outline lies on the axis")
        starts = [index for index, row in enumerate(rows) if row[2][0 if row[4] else -1] is None]
        stops = sum(row[2][-1 if row[4] else 0] is None for row in rows)
        if len(starts) > 1 or len(starts) != stops:
            self.refuse("the outline passes the axis more than once")
        begin = starts[0] if starts else 0
        found, last, first = [], None, None
        for curve, stations, lifted, radius, forward in rows[begin:] + rows[:begin]:
            known = [value for value in lifted if value is not None]
            start, end = (known[0], known[-1]) if forward else (known[-1], known[0])
            shift = 0. if last is None else _WHOLE * round((last - start) / _WHOLE)
            if last is not None and abs(start + shift - last) > math.pi / 2:
                self.refuse("the outline is not connected round the axis")
            first = start if first is None else first
            last = end + shift
            found.append((curve, stations, tuple(None if value is None else value + shift for value in lifted), radius))
        return 0. if starts else last - first, found

    def greatest(self, row, way, limit):
        """The greatest of ``way`` (1 or -1) times the azimuth on a curve of ``turns``, bounded from outside past ``limit``."""
        curve, stations, lifted, radius = row
        known = [way * value for value in lifted if value is not None]
        if self._turns_one_way(curve):
            return max(known)
        box = self.boxes(curve)
        near = math.hypot(*np.maximum(0., np.maximum(*(sign * np.asarray(end)[:2] for sign, end in
                                                       zip((1., -1.), box(0., 1.))))))
        slack = self.tolerance / 4 / radius + (2 * self.rounding / near if near else 0.)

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
            return max(way * (around + _wrapped(math.atan2(y, x) - around))
                       for x in (low[0], high[0]) for y in (low[1], high[1]))
        pieces = [(a, b) for a, b, *ends in zip(stations, stations[1:], lifted, lifted[1:]) if None not in ends]
        return self.outer(piece, value, max(known), limit, slack, pieces)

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
                allowed = (self.tolerance + self.rounding) / row[3]
                shift = lift - sign * surface.start_angle
                last = self.greatest(row, sign, home[1] + allowed - shift) + shift
                first = -(self.greatest(row, -sign, allowed - home[0] + shift) - shift)
                past = past or first < home[0] - allowed or last > home[1] + allowed
                if found is not None and (first < home[0] - allowed or last > home[1] + allowed):
                    self.refuse("a hole reaches past the outline round the axis")
                low, high = min(low, first), max(high, last)
            if found is None:
                found = low, high
                if high - low > _WHOLE + self.tolerance / max(row[3] for row in rows):
                    self.refuse("the outline goes more than once round the axis, on a partial sweep")
        return (*found, past)


def _keeps_within(model, face):
    """Whether lines and arcs alone show, in plain arithmetic, that the face is an ordinary one. False: not shown."""
    surface, tolerance = face.surface, float(model.tolerance.length)
    if type(surface) is Cone:
        tolerance /= math.hypot(1., (surface.radius_end - surface.radius_start) / surface.height)
    ox, oy, oz = surface.origin.tolist()
    rx, ry, rz = surface.radial_direction.tolist()
    cx, cy, cz = surface.circumferential_direction.tolist()
    ax, ay, az = surface.axis.tolist()
    low, high = (0., surface.height) if surface.height > 0 else (surface.height, 0.)
    low, high = low - tolerance, high + tolerance
    radius, tapered = getattr(surface, "radius", None), False
    if radius is None:
        first, last = surface.radius_start, surface.radius_end
        radius = max(first, last)
        tapered = min(first, last) > 0. and first != last          # its tip lies past the stored patch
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
        return found if whole or found <= stored + spare else None

    around = 0.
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
                if whole and not tapered:
                    continue
                (a, b), (c, d) = ends
                if a * c + b * d <= 0.:                     # a chord of a quarter turn or more, or an end at the tip
                    if whole or min(a * a + b * b, c * c + d * d) > tolerance * tolerance:
                        return False
                step = math.atan2(a * d - b * c, a * c + b * d)
                around += step if use.forward else -step
                if not whole:
                    first, last = turn(a, b), turn(c, d)
                    # Within the sweep all along: a short chord can lie across the part that the sweep leaves out.
                    if first is None or last is None or abs(last - first) > math.pi and a * c + b * d > 0.:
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
            if whole and not tapered:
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
            if not whole:
                if begin is None:
                    return False
                end = begin + sign * way * total
                if not -spare <= end <= stored + spare:
                    return False
            around += way * total if use.forward else -way * total
    return not tapered or not whole or round(around / _WHOLE) % 2 == 0


def covering(model, face):
    """The ``Covering`` of a face whose outline goes past its stored patch; ``None`` for the ordinary face.

    Raises ``TrimMembershipRefusal`` (``outline_past_patch``) when no patch can hold the outline: past the tip of a
    cone, or more than once round the axis on a partial sweep.
    """
    surface = face.surface
    if type(surface) not in (Cylinder, Cone) or not face.loop or _keeps_within(model, face):
        return None
    outline = _Outline(model, face)
    along, spare, ends = outline.along, outline.along + outline.rounding, sorted((0., surface.height))
    low, high = outline.reach(ends)
    if type(surface) is Cone and surface.radius_start != surface.radius_end:
        tip = -surface.radius_start * surface.height / (surface.radius_end - surface.radius_start)
        if min(outline.radius(low), outline.radius(high)) < 0. and min(abs(low - tip), abs(high - tip)) > spare:
            outline.refuse("the outline goes past the tip of the cone")
        if abs(surface.sweep_angle) >= _WHOLE:
            # Edges that go round the axis once in all do not enclose the face: it goes on to the tip.
            if sum(round(outline.turns(loop)[0] / _WHOLE) % 2 for loop in outline.loops) % 2:
                low, high = min(low, tip), max(high, tip)
    partial = abs(surface.sweep_angle) < _WHOLE
    first, last, past = outline.sweep() if partial else (0., 0., False)
    if not past and low >= ends[0] - spare and high <= ends[1] + spare:
        return None
    from .r4_trim_membership import require_supported_input
    require_supported_input(model, face.id, face)                   # what is refused as stored stays refused
    if outline.rounding > along / 4:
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
                changes[name] = 0. if radius <= 8 * np.finfo(float).eps * max(surface.radius_start, surface.radius_end) else radius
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
    return Covering(surface, made, turned, base)


def tip_inside(model, face):
    """The tip of a full-turn cone when the face holds it outside its stored patch, or may; else ``None``."""
    surface = face.surface
    if (min(surface.radius_start, surface.radius_end) <= 0. or surface.radius_start == surface.radius_end
            or not all(use.edge in model.edges for loop in (face.loop, *face.holes) for use in loop)
            or _keeps_within(model, face)):
        return None
    try:
        outline = _Outline(model, face)
        if not sum(round(outline.turns(loop)[0] / _WHOLE) % 2 for loop in outline.loops) % 2:
            return None
    except GeometryError:
        pass
    tip = -surface.radius_start * surface.height / (surface.radius_end - surface.radius_start)
    return surface.origin + tip * surface.axis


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
            _refuse(face.id, "the outline goes past the stored surface, and the face has another chart")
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


def covering_view(model, face_id):
    """A view of ``model`` with the face on its covering surface; ``None`` for the ordinary face."""
    face = model.faces[face_id]
    if type(face.surface) not in (Cylinder, Cone):
        return None
    held = kept(model, face)
    if held is not None:
        return None if held[3] is None else CoveringView(model, held[3][0].faces[face_id])
    made = covered_face(model, face)
    return None if made is None else CoveringView(model, made[0])


def kept(model, face):
    """What ``GeometryModel._past_patch`` keeps for this face of the committed document, if it still holds."""
    held = getattr(model, "_material_domain_cache", {}).get(("patch", face.id))
    if (held is not None and held[2] is face and held[0] == model._revision and held[1] is model._tolerance
            and model._transaction_journal is None):
        return held
    return None


# ---------------------------------------------------------------------- whole questions, on the covering surfaces
def covered_model(model, face_ids, handles=()):
    """``(model of these entities alone, {face id: Covering})``, or ``None`` when every face is an ordinary one.

    The copy keeps the ids, the model id and the revision, and shares the immutable records. Its faces that go past
    their stored patch are on their covering surfaces. It is only read.
    """
    from .entities import EntityRef
    from .model import GeometryModel
    faces, covers = {}, {}
    for face_id in face_ids:
        face = model.faces[face_id]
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
