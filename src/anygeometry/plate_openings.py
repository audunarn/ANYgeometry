"""Rectangles round the rectangular openings of plate fields.

:func:`round_openings` divides the flat rectangular fields of :func:`~anygeometry.plate_fields.plate_fields` that have openings
further, into rectangles without one, and says what lies on their sides. Like the fields it is read-only, and gives facts: what
the parts are good for is for the caller to say. The contract of the fields holds here too, with these additions:

* **The rule.** The two edges of each opening that run in the main direction are extended both ways, until the outline of the
  field or another opening. The parts are the rectangles between these lines, the outline and the openings. The main direction is
  that of two opposite sides of the field with members on them, when all of the other two has other plates at an angle and no
  member; else that of the longer sides (of the first side, when they agree to 1e-6).
* **Straight.** A line of the planner as straight, or a curve along the field that is nowhere further than the tolerance from the
  box round its two ends, when that box is no wider than the tolerance and longer. That is certain, or the curve is no straight line.
* **Openings.** Every opening of the field is a rectangle along its sides: straight lines on all four sides, which meet in sharp
  corners or are joined by curved lines. Such a curve, of any kind, lies in the triangle between the two ends of the corner and the
  corner of the rectangle, and the rectangles round two corners do not overlap. That is decided with the bounds of the curve,
  never with points on it. What lines of the field enclose is an opening also when another plate fills it. A seam within one
  surface is no line of the field: where only that is round a plate, the field goes on over it, and there is no opening.
* **Tolerance.** Places are equal within ``DIRECTION_TOLERANCE`` times the length of the field, by which the sides of a rectangle can
  be out of line, or the smallest place tolerance of its plates if that is more; never the larger one of a plate beside another. A
  piece of a line within this is left out. Openings this close to each other or to the outline touch: each two are compared by
  themselves. Edges of openings that do not touch, but are this close to one line, are extended as one, half-way between them.
* **How exact.** Every answer is right for places and lines that are moved by up to three times this tolerance, which by default is 4
  micrometres for a field of 12 m. Of what is closer together than that, but not at one place, a line can be on a side or inside, on
  two sides, of the plate beyond a seam, or left out when it is this short. So where a seam crosses an open line at a very small
  angle, the plate can change as far along it as the two are this close. Whatever is further apart is told apart.
* **Sides.** What lies on a side of a part is a line of the model, cut off at the ends of the side, or nothing: an open line, along
  which the plate goes on in the part beside it. A line that ends inside the field can lie along a side as well. The whole side of
  an opening counts as its edge, rounded corners included: the curves of a corner are on both sides that meet there, whole and
  where they are, on whichever plate that is.
* **Outline.** The plate itself, for drawing: like the sides, but the plate between a rounded corner and the corner of the rectangle
  is added to the part that has the opening along its main direction. So the outlines cover the field without its openings, once.
* **Plates.** The cells of a part are those that go into it by more than the tolerance, or that this is not certain of; and of a
  plate that has no more there than a straight line on a side, those with that line. Parts can share them. The regions are what of each
  plate is in the part, as polygons: together they are the inside of the outline, once, but for strips far within the tolerance.
* **Which plate** a line is on is decided by the cell that borders it from within the part. An open line is cut where the next plate
  begins. A line of the model along a seam is there for both plates: a side has it of the plate that borders the part there, and
  of the other one as well if that is a plate of the part too. The outline has it once.
* **What ends inside** is in every part that it goes into by more than the tolerance, or that this is not certain of. A line along the
  side of a part is on that side, and does not end inside the part. A line that is shorter than the tolerance is in the parts that
  it touches, and so are the contacts: in both when they are on a line between two. What seems to touch none is in all of them.
* **Doubts** of the field, and whether it is proven, hold for every part, whichever plate they concern: what is not known about a plate
  could change the division.

A field that is not divided has no parts, and a reason. ``loops`` are the numbers of the loops of the field that it concerns:

====================  ===================================================================================================
``curved_field``      the field is not flat; its loops need not be openings
``undecided_field``   plates of the field are not all in one plane, or could not be joined along a seam
``not_a_rectangle``   the outline is no rectangle, or not to within the tolerance
``other_opening``     an opening is no rectangle along the sides of the field, or that is not certain
``openings_touch``    the rectangle of an opening touches or overlaps the outline (loop 0) or that of another opening
``edges_too_close``   edges of openings are within the tolerance of each other one by one, but not all of them
``line_at_opening``   a line that ends inside the field reaches the rectangle of an opening, or that is not certain; not one that goes on
                      from an edge that is extended, in line with it
``curved_seam``       plates of the field meet along a curve, and which of them borders an open line is not certain
====================  ===================================================================================================
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from .errors import GeometryError
from .plate_fields import DIRECTION_TOLERANCE, FieldContact, FieldDoubt, FieldLine, PlateFields, _cross, _outline, _passes, _step, _unit

__all__ = ("FieldDivision", "FieldPart", "PartLine", "PartSide", "round_openings")

_AXES = (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)
_EPS = 2. ** -52
_PIECES = 2000                          # of a curve, before a question about it is given up


@dataclass(frozen=True, slots=True)
class PartLine:
    face: int                           # the plate that it lies on
    line: FieldLine | None              # as in the field; None: an open line, on which no line of the model lies
    points: tuple                       # along the outline of the part, and only what belongs to it


@dataclass(frozen=True, slots=True)
class PartSide:
    lines: tuple[PartLine, ...]
    length: float
    start: tuple
    end: tuple


@dataclass(frozen=True, slots=True)
class FieldPart:
    """A rectangle beside an opening."""
    cells: tuple[tuple[int, int], ...]
    sides: tuple[PartSide, ...]         # four, in order
    length: float                       # the longer side
    width: float
    outline: tuple[PartLine, ...]
    inside: tuple[FieldLine, ...]
    contacts: tuple[FieldContact, ...]
    undecided: tuple[FieldDoubt, ...]
    proven: bool
    #: ``(plate, polygons)``, one or more for each plate: an outline and the openings in it, as points, a curve by those of its line.
    #: Where an outline falls in pieces, a line along the side of the part joins them, there and back.
    regions: tuple


@dataclass(frozen=True, slots=True)
class FieldDivision:
    field: int                          # its number in ``PlateFields.fields``
    parts: tuple[FieldPart, ...]
    reason: str | None                  # why there are no parts; the codes are in the text of the module
    loops: tuple[int, ...] = ()


class _Undivided(Exception):
    """``(reason, loops)``"""


def round_openings(fields, *, least_angle=0.) -> tuple[FieldDivision, ...]:
    """A :class:`FieldDivision` for each field with more than one loop, in their order. The contract is that of the module.

    The others have no opening, or no loops because their outline does not close.

    ``least_angle``, in radians up to a right angle: other plates count for the main direction from this angle on.
    """
    if not isinstance(fields, PlateFields):
        raise GeometryError("rectangles round openings need plate fields")
    if isinstance(least_angle, bool) or not isinstance(least_angle, (int, float)) or not 0. <= least_angle <= math.pi / 2:
        raise GeometryError("the least angle must be a number from 0 to a right angle")
    plates, found = None, []
    for number, field in enumerate(fields.fields):
        if len(field.loops) > 1:
            plates = plates or {plate.face: plate for plate in fields.plates}
            try:
                found.append(FieldDivision(number, _Division(field, plates, least_angle).parts(), None))
            except _Undivided as error:
                found.append(FieldDivision(number, (), *error.args))
    return tuple(found)


def _undecided(curve, lost, state, near):
    """Middles of the boxes round a curve, as small as ``near / 16``, for which ``state(low, high)`` is None: neither yes nor no.

    The boxes are made wider by what is ``lost`` in rounding. None when it is False for one of them, or when there are too many. So
    nothing is left only if the answer is yes for all of the curve.
    """
    left, small, count = [(0., 1.)], [], 0
    if curve is None:
        return None
    try:
        while left:
            lower, upper = left.pop()
            low, high = curve.bounds(lower, upper)
            low, high = tuple(float(value) - lost for value in low[:2]), tuple(float(value) + lost for value in high[:2])
            answer, middle = state(low, high), (lower + upper) / 2
            count += 1
            if answer is False or count > _PIECES or not lower < middle < upper:
                return None
            if answer is None and max(high[0] - low[0], high[1] - low[1]) <= near / 16:
                small.append(tuple((a + b) / 2 for a, b in zip(low, high)))
            elif answer is None:
                left += [(lower, middle), (middle, upper)]
    except (GeometryError, ArithmeticError, ValueError):
        return None
    return small


def _clear(box, margin):
    """Whether boxes lie outside a box that is made wider by the margin."""
    (a0, a1), (b0, b1) = ((low - margin, high + margin) for low, high in box)

    def state(low, high):
        if high[0] <= a0 or low[0] >= a1 or high[1] <= b0 or low[1] >= b1:
            return True
        return False if low[0] > a0 and high[0] < a1 and low[1] > b0 and high[1] < b1 else None
    return state


def _tiles(items, low, high, near):
    """Whether pieces lie end to end from ``low`` to ``high``."""
    for start, end, *_what in sorted(items, key=lambda item: item[:2]):
        if abs(start - low) > near:
            return False
        low = end
    return abs(high - low) <= near


def _cut(ring, box):
    """What of a polygon lies in a box. Its points can have more numbers than the two of the box."""
    for axis, ends in enumerate(box):
        for level, sign in zip(ends, (1, -1)):
            points = []
            for a, b in zip(ring[-1:] + ring[:-1], ring):
                one, two = sign * (a[axis] - level), sign * (b[axis] - level)
                if one * two < 0:
                    points.append(tuple(x + one / (one - two) * (y - x) for x, y in zip(a, b)))
                if two >= 0:
                    points.append(b)
            ring = points
    return ring


def _area(ring):
    return sum((a[0] - ring[0][0]) * (b[1] - ring[0][1]) - (b[0] - ring[0][0]) * (a[1] - ring[0][1]) for a, b in zip(ring, ring[1:])) / 2


def _within(low, high, near):
    """Whether boxes lie in a box, to within ``near``."""
    def state(least, most):
        if all(a >= b - near for a, b in zip(least, low)) and all(a <= b + near for a, b in zip(most, high)):
            return True
        return False if any(a > b + near for a, b in zip(least, high)) or any(a < b - near for a, b in zip(most, low)) else None
    return state


@dataclass(frozen=True, slots=True)
class _InPlane:
    """A curve without its height above the field, by which the plates of one field can differ."""
    curve: object
    lost: float

    def bounds(self, lower, upper):
        low, high = self.curve.bounds(lower, upper)
        return np.asarray(low[:2], dtype=float) - self.lost, np.asarray(high[:2], dtype=float) + self.lost

    def evaluate(self, stations):
        return np.asarray(self.curve.evaluate(stations), dtype=float)[:, :2]


class _Division:
    """One field in its own directions: along its main direction and across it."""

    def __init__(self, field, plates, least_angle):
        if field.curved:
            raise _Undivided("curved_field")
        if any(doubt.code in ("not_one_plane", "seam_mismatch") for doubt in field.undecided):
            raise _Undivided("undecided_field")
        if field.shape != "rectangle":
            raise _Undivided("not_a_rectangle", (0,))
        self.field, self.plates, self.faces, self.known = field, plates, sorted({face for face, _number in field.cells}), {}
        self.flat = {}                          # of the curves: whether they are straight
        self.near = max(min(plates[face].tolerance for face in self.faces), DIRECTION_TOLERANCE * field.length)
        sides = field.sides
        beams = [any(line.members for line in side.lines) for side in sides]
        least = least_angle - DIRECTION_TOLERANCE
        plain = [all(not line.members and any(item.relation == "angle" and least <= item.angle <= math.pi - least
                                              for item in line.plates) for line in side.lines) for side in sides]
        main = next((number for number in (0, 1) if beams[number] and beams[number + 2] and plain[1 - number] and plain[3 - number]),
                    0 if sides[0].length + sides[2].length >= (sides[1].length + sides[3].length) * (1 - 1e-6) else 1)
        # Not the length of the side: that leaves out what is within one place, as a little gap where two plates meet.
        self.origin, self.size = sides[main].start, tuple(math.dist(side.start, side.end) for side in sides[main:main + 2])
        self.axes = [_unit(_step(side.start, side.end)) for side in sides[main:main + 2]]
        self._levels([self._opening(number) for number in range(1, len(field.loops))])

        # Per cell its loops, where there are several, and the lines of the cells that are none of the field.
        self.borders = {cell: _outline(plates[cell[0]], cell[1]) for cell in field.cells} if len(field.cells) > 1 else {}
        rim = {(line.face, line.number) for loop in field.loops for line in loop}
        self.within = {(line.face, line.number): line for loops in self.borders.values() for loop in loops for line in loop
                       if (line.face, line.number) not in rim}

    def at(self, point):
        """Along and across, from differences of coordinates: these keep their digits far from the origin of the model."""
        return self.turned(_step(self.origin, point))

    def turned(self, step):
        (x, y, z), (one, two) = step, self.axes
        return x * one[0] + y * one[1] + z * one[2], x * two[0] + y * two[1] + z * two[2]

    def place(self, along, across):
        (x, y, z), (one, two) = self.origin, self.axes
        return x + along * one[0] + across * two[0], y + along * one[1] + across * two[1], z + along * one[2] + across * two[2]

    def level(self, axis, values):
        """Each value, or the edge of the field or of an opening that it is on."""
        nearest = (min(self.levels[axis], key=lambda level: abs(level - value)) for value in values)
        return tuple(level if abs(level - value) <= self.near else value for level, value in zip(nearest, values))

    def curve(self, line):
        """The curve of a line in the directions of the field, or None; moved to its origin first, for the digits."""
        key = line.face, line.number
        if key not in self.known:
            curve, rows = self.plates[line.face]._curves[line.number], [*self.axes, _cross(*self.axes)]
            try:
                for turn, step in ((_AXES, _step(self.origin, (0., 0., 0.))), (rows, (0., 0., 0.))):
                    curve = curve.transformed([*((*row, value) for row, value in zip(turn, step)), (0., 0., 0., 1.)])
            except (GeometryError, ArithmeticError, ValueError, AttributeError):
                curve = None
            # A curve that keeps a transformation of its own is evaluated where it was, and loses digits when it is moved.
            lost = 64 * _EPS * max(map(abs, self.origin)) if hasattr(curve, "transform") else 0.
            self.known[key] = curve, lost
        return self.known[key]

    def straight(self, line):
        """Whether a line is straight; of curves only those along the field or across it can be."""
        if len(line.points) == 2:
            return True
        key = line.face, line.number
        if key not in self.flat:
            low, high = zip(*(sorted(pair) for pair in zip(self.at(line.points[0]), self.at(line.points[-1]))))
            thin, long = sorted(b - a for a, b in zip(low, high))
            self.flat[key] = thin <= self.near < long and _undecided(*self.curve(line), _within(low, high, self.near), self.near) == []
        return self.flat[key]

    def reaches(self, line, boxes, margin):
        """Whether a line, or a point, passes through one of the boxes, each made wider by the margin; also when that is not certain."""
        points = line.points if isinstance(line, FieldLine) else (line,)
        if len(points) > 2:
            return any(_undecided(*self.curve(line), _clear(box, margin), self.near) != [] for box in boxes)
        a, b = self.at(points[0]), self.at(points[-1])
        for box in boxes:
            first, last = 0., 1.
            for start, end, (low, high) in zip(a, b, box):
                low, high, step = low - margin - start, high + margin - start, end - start
                if step:
                    first, last = max(first, min(low / step, high / step)), min(last, max(low / step, high / step))
                elif not low < 0 < high:
                    last = -1.
            if first < last:
                return True
        return False

    def inner(self, box, part=1):
        """A box without a border as wide as the tolerance, or a part of it: what is in it goes into the box."""
        return tuple((low + margin, high - margin) for low, high in box for margin in (min(self.near / part, (high - low) / 4),))

    def _opening(self, number):
        """The box of an opening, and what lies on its sides.

        A side is ``(axis that it runs along, end of the box on the other axis)``. On it lie ``(low, high, lines, None)``, and at a
        rounded corner ``(low, high, curved lines, far)`` up to the corner of the box, with ``far`` where the curves end on the side
        round the corner.
        """
        loop, near, other_opening = self.field.loops[number], self.near, _Undivided("other_opening", (number,))
        flat = [(self.at(line.points[0]), self.at(line.points[-1])) for line in loop]
        straight = [point for line, ends in zip(loop, flat) if self.straight(line) for point in ends]      # not of the other curves
        if not straight:
            raise other_opening
        box = tuple((min(values), max(values)) for values in zip(*straight))
        on = []
        for line, (a, b) in zip(loop, flat):
            axis = int(abs(b[1] - a[1]) > abs(b[0] - a[0]))
            on.append(None if not self.straight(line) else next(((axis, end) for end in (0, 1) if all(
                abs(point[1 - axis] - box[1 - axis][end]) <= near for point in (a, b))), "oblique"))
        if "oblique" in on or len({*on} - {None}) < 4:
            raise other_opening
        held, corner, corners = {side: [] for side in on if side}, [], []
        first = next(index for index, side in enumerate(on) if side)
        before = on[first]
        for index in (*range(first, len(loop)), *range(first + 1)):
            if not on[index]:
                corner.append(index)
                continue
            if corner:
                begin, end, lines = flat[corner[0]][0], flat[corner[-1]][1], tuple(loop[item] for item in corner)
                if before[0] == on[index][0] or not all(self._rounds(line, before, on[index], box, begin, end) for line in lines):
                    raise other_opening
                corners.append((begin, end))
                for side, (_axis, end_there), mine, far in ((before, on[index], begin, end), (on[index], before, end, begin)):
                    axis = side[0]
                    held[side].append((*sorted((mine[axis], box[axis][end_there])), lines, far[1 - axis]))
                corner = []
            before = on[index]
            if index != first or not held[before]:
                held[before].append((*sorted(point[before[0]] for point in flat[index]), (loop[index],), None))
        if not all(_tiles(items, *box[axis], near) for (axis, _end), items in held.items()):
            raise other_opening
        for (a, b), (c, d) in combinations(corners, 2):                             # two large ones, across from each other
            if all(min(max(a[axis], b[axis]), max(c[axis], d[axis])) - max(min(a[axis], b[axis]), min(c[axis], d[axis])) > near for axis in (0, 1)):
                raise other_opening
        return box, held

    def _rounds(self, line, one, two, box, begin, end):
        """Whether a curve lies in the triangle between the ends of a rounded corner, on the sides one and two, and the corner."""
        axis, near, (curve, lost) = one[0], self.near, self.curve(line)
        corner = [0., 0.]
        corner[axis], corner[1 - axis] = box[axis][two[1]], box[1 - axis][one[1]]
        ends = [tuple(sorted(pair)) for pair in zip(corner, (begin[0] if axis == 0 else end[0], begin[1] if axis else end[1]))]
        if curve is None or _undecided(curve, lost, _within(*zip(*ends), near), near) != []:
            return False
        # The third side as an axis, the corner above it: bounds in that direction are close also for a curve that hardly leaves it.
        x, y = end[0] - begin[0], end[1] - begin[1]
        size = math.hypot(x, y)
        if size <= near:
            return True
        x, y = (x / size, y / size) if x * (corner[1] - begin[1]) >= y * (corner[0] - begin[0]) else (-x / size, -y / size)
        try:
            curve = curve.transformed([(x, y, 0., 0.), (-y, x, 0., y * begin[0] - x * begin[1]), (0., 0., 1., 0.), (0., 0., 0., 1.)])
        except (GeometryError, ArithmeticError, ValueError):
            return False
        return _undecided(curve, lost, _within((-math.inf, 0.), (math.inf, math.inf), near), near) == []

    def _levels(self, openings):
        """The lines along and across the field, and what lies on them."""
        self.levels, near, loops, boxes = ([], []), self.near, self.field.loops, [box for box, _held in openings]
        for number, box in enumerate(boxes, 1):
            if any(low <= near or size - high <= near for size, (low, high) in zip(self.size, box)):
                raise _Undivided("openings_touch", (0, number))
        for (one, a), (two, b) in combinations(enumerate(boxes, 1), 2):
            if all(p[0] - q[1] <= near and q[0] - p[1] <= near for p, q in zip(a, b)):
                raise _Undivided("openings_touch", (one, two))
        for axis, size in enumerate(self.size):
            group = []
            for value, number in [*sorted((value, number) for number, box in enumerate(boxes, 1) for value in box[axis]), (math.inf, 0)]:
                if group and value - group[-1][0] > near:
                    low, high = group[0][0], group[-1][0]
                    if high - low > near:
                        raise _Undivided("edges_too_close", tuple(sorted({number for _value, number in group})))
                    self.levels[axis].append(low if low == high else (low + high) / 2)
                    group = []
                group.append((value, number))
            self.levels[axis][:] = 0., *self.levels[axis], size
        self.boxes = [tuple(self.level(axis, box[axis]) for axis in (0, 1)) for box in boxes]
        self.ends = [self.level(axis, (0., self.size[axis])) for axis in (0, 1)]
        self.held = defaultdict(list)           # (axis, place on the other axis) -> what lies there

        def lay(axis, place, items):
            """Pieces that lie end to end; when one of two ends that meet is moved to a level, the other one goes with it."""
            made, before = [], None
            for low, high, *what in sorted(items, key=lambda item: item[:2]):
                start, end = self.level(axis, (low, high))
                if made and (start != low or before != made[-1][1]):
                    start = made[-1][1]
                made.append((start, end, *what))
                before = high
            self.held[axis, place] += made

        rim = defaultdict(list)
        for line in loops[0]:
            a, b = self.at(line.points[0]), self.at(line.points[-1])
            axis = int(abs(b[1] - a[1]) > abs(b[0] - a[0]))
            place, other = self.level(1 - axis, (a[1 - axis], b[1 - axis]))
            if place != other:
                raise _Undivided("not_a_rectangle", (0,))
            rim[axis, place].append((*sorted((a[axis], b[axis])), (line,), None))
        if len(rim) != 4 or not all(_tiles(rim.get((axis, place), ()), *self.ends[axis], near)
                                    for axis in (0, 1) for place in self.ends[1 - axis]):
            raise _Undivided("not_a_rectangle", (0,))
        for side, items in rim.items():
            lay(*side, items)
        reached = tuple(number for number, box in enumerate(boxes, 1)               # its own box: another opening decides nothing
                        if any(self.reaches(line, (box,), near) and not self._beside(line, box) for line in self.field.inside))
        if reached:
            raise _Undivided("line_at_opening", reached)
        for box, (_box, held) in zip(self.boxes, openings):
            for (axis, end), items in held.items():
                lay(axis, box[1 - axis][end], items)
        for items in self.held.values():
            items.sort(key=lambda item: item[:2])

    def _beside(self, line, box):
        """Whether a line lies along an edge of an opening that is extended, and begins where that edge ends."""
        (a, p), (b, q) = self.at(line.points[0]), self.at(line.points[-1])
        return (min(a, b) >= box[0][1] - self.near or max(a, b) <= box[0][0] + self.near) and any(
            max(abs(p - edge), abs(q - edge)) <= self.near for edge in box[1]) and self.straight(line)

    def _rectangles(self):
        """From one line across the field to the next, the free lengths between openings; one that stays the same goes on."""
        found, begun, (first, last) = [], {}, self.ends[0]
        for low, high in zip(self.levels[1], [*self.levels[1][1:], None]):
            free, cursor = {}, first
            if high is not None:
                for start, end in [*sorted(along for along, across in self.boxes if across[0] <= low and across[1] >= high), (last, None)]:
                    free[cursor, start] = begun.get((cursor, start), low)
                    cursor = end
            found += [(along, (start, low)) for along, start in begun.items() if along not in free]
            begun = free
        return found

    def holds(self, cell, axis, level, run, ahead, near):
        """Whether a cell holds the place ``run`` along a line across the field, on the side of the line that is ``ahead``, however near
        the next cell is. The ends of straight lines within ``near`` of the line are on it. None when a curve is too close."""
        inside, place = False, np.array((run, level) if axis == 0 else (level, run), dtype=float)
        for loop in self.borders[cell]:
            points = []
            for line in loop:
                there = line.points
                if self.straight(line):
                    there = there[0], there[-1]
                if len(there) > 2:
                    curve, lost = self.curve(line)
                    flat = replace(line, points=tuple(map(self.at, there)))
                    on, there = (None, ()) if curve is None else _passes(
                        flat, {line.face: {line.number: _InPlane(curve, lost)}}, place, self.near / 16)
                    if on or on is None:
                        return None
                    points += [(at[axis], at[1 - axis]) for at in there]
                else:
                    points += [(at[axis], level if abs(at[1 - axis] - level) <= near else at[1 - axis]) for at in map(self.at, there)]
            for (a, high), (b, low) in zip(points, points[1:] + points[:1]):        # closed, also where two lines meet with a little gap
                if (a > run) != (b > run):
                    beyond = high if high == low else high + (run - a) * (low - high) / (b - a)
                    inside ^= beyond > level if ahead else beyond >= level
        return inside

    def owners(self, axis, level, low, high, ahead):
        """The plates along a line across the field, on the side that is ``ahead`` or on the other one: ``[(low, high, face)]``."""
        if len(self.faces) == 1:
            return [(low, high, self.faces[0])]
        near, cuts, found = self.near, [], []
        for line in self.within.values():
            if not self.straight(line):
                strip = ((low, high), (level, level))[::-1 if axis else 1]
                there = _undecided(*self.curve(line), _clear(strip, 0.), near)
                if there is None:
                    raise _Undivided("curved_seam")
                cuts += [middle[axis] for middle in there]
                continue
            ends = map(self.at, (line.points[0], line.points[-1]))
            (a, p), (b, q) = ((at[axis], level if abs(at[1 - axis] - level) <= near else at[1 - axis]) for at in ends)
            if min(p, q) <= level <= max(p, q):
                cuts += [a, b] if p == q else [a + (level - p) * (b - a) / (q - p)]
        spots = [low]
        for cut in sorted(cuts):
            if cut - spots[-1] > near and high - cut > near:
                spots.append(cut)
        for start, end in zip(spots, [*spots[1:], high]):
            for part in (.5, .3, .7, .1, .9):
                there = {cell: self.holds(cell, axis, level, start + part * (end - start), ahead, near) for cell in self.borders}
                if None not in there.values():
                    break
            else:
                raise _Undivided("curved_seam")
            found.append((start, end, {face for (face, _number), inside in there.items() if inside}))
        # The two copies of a seam can differ by as much as the plates were joined with: none or both of them are there then.
        made, known = [], next((min(there) for *_ends, there in found if there), self.faces[0])
        for start, end, there in found:
            known = known if known in there or not there else min(there)
            if made and made[-1][2] == known:
                start = made.pop()[0]
            made.append((start, end, known))
        return made

    def between(self, axis, level, low, high, ahead, own):
        """What lies on a line between two parts, as the one on this side of it has it: lines that end inside the field, and open lines.

        First once, end to end; then the same lines of the model again, for other plates of the part."""
        def cut(item):
            return tuple(self.place(*((run, level) if axis == 0 else (level, run))) for run in item[:2])

        near, there, made, more = self.near, [], [], []
        for line in self.field.inside:
            (a, p), (b, q) = ((at[axis], at[1 - axis]) for at in (self.at(line.points[0]), self.at(line.points[-1])))
            start, end = max(min(a, b), low), min(max(a, b), high)
            if max(abs(p - level), abs(q - level)) <= near and end > start and (end - start > near or abs(b - a) <= near) and self.straight(line):
                there.append((start, end, line))
        # Little lines count when they are longer together, end to end.
        runs = []
        for item in sorted(there, key=lambda item: item[:2]):
            if runs and item[0] - runs[-1][0] <= near:
                runs[-1][0] = max(runs[-1][0], item[1])
                runs[-1][1].append(item)
            else:
                runs.append([item[1], [item]])
        there = [(low if start - low <= near else start, high if high - end <= near else end, line) for last, items in runs
                 for start, end, line in items if last - items[0][0] > near]
        for first, last, face in self.owners(axis, level, low, high, ahead):
            spots = [first]
            for spot in sorted(run for item in there for run in item[:2] if first < run < last):
                if spot - spots[-1] > near and last - spot > near:
                    spots.append(spot)
            for start, end in zip(spots, [*spots[1:], last]):
                lines = [line for a, b, line in there if a <= (start + end) / 2 <= b]
                mine = min(lines, key=lambda line: (line.face != face, line.face not in own, line.face, line.number), default=None)
                others = {(line.face, line.number): line for line in lines if line.face in own}         # a line can be in two cells
                more += [(start, end, key[0], line) for key, line in sorted(others.items()) if key != (mine.face, mine.number)]
                item = start, end, face if mine is None else mine.face, mine
                if made and made[-1][2] == item[2] and (made[-1][3] is mine or None not in (mine, made[-1][3]) and made[-1][3].number == mine.number):
                    item = made.pop()[0], *item[1:]
                made.append(item)
        listed = {(item[3].face, item[3].number) for item in (*made, *more) if item[3]}
        more += [(start, end, line.face, line) for start, end, line in there if line.face in own and (line.face, line.number) not in listed]
        return tuple([PartLine(item[2], item[3], cut(item)) for item in items] for items in (made, more))

    def _boxes(self, box):
        """The boxes of a rectangle: its own and those of the rounded corners that are drawn with it."""
        across, found = box[1], [box]
        for place in across:
            for start, end, _what, far in self.held.get((0, place), ()):
                start, end = max(start, box[0][0]), min(end, box[0][1])
                if far is not None and end - start > self.near:
                    found.append(((start, end), tuple(sorted((place, far)))))
        return found

    def _sides(self, box, own):
        """Sides and outline of a rectangle with these plates."""
        (a0, a1), (b0, b1) = box
        sides, outline, near = [], [], self.near
        for axis, place, low, high, back in ((0, b0, a0, a1, False), (1, a1, b0, b1, False), (0, b1, a0, a1, True), (1, a0, b0, b1, True)):
            def spot(run):
                return self.place(*((place, run) if axis else (run, place)))                        # noqa: B023 - used in this round only

            ahead = place == box[1 - axis][0]
            lines, drawn, cursor, short = [], [], low, []
            there = [(max(start, low), min(end, high), *what) for start, end, *what in self.held.get((axis, place), ())]
            for start, end, what, far in (*(item for item in there if item[1] > item[0]), (high, high, (), None)):
                if start - cursor <= near and end - start <= near and far is None and what:
                    short += [PartLine(line.face, line, (spot(start), spot(end))) for line in what]     # is left out, but not very many
                    if end - cursor > near:
                        lines, drawn, cursor, short = lines + short, drawn + short, end, []
                    continue
                short = []
                if end - start <= near and what:
                    continue
                if start - cursor > near:
                    made, more = self.between(axis, place, cursor, start, ahead, own)
                    lines += made + more
                    drawn += made
                cursor = end
                if far is None:
                    made = [PartLine(line.face, line, (spot(start), spot(end))) for line in what]
                    lines += made
                    drawn += made
                    continue
                first, last = self.at(what[0].points[0]), self.at(what[-1].points[-1])
                curves = ([PartLine(line.face, line, line.points) for line in what] if first[axis] <= last[axis] else
                          [PartLine(line.face, line, line.points[::-1]) for line in what[::-1]])
                lines += curves
                if axis:
                    drawn += self.between(axis, place, start, end, ahead, own)[0]
                    continue
                left = abs(self.at(curves[0].points[0])[1] - place) > near                          # the end of the box that is open
                made = self.between(1, start if left else end, *sorted((place, far)), left, own)[0]
                if (far < place) == left:
                    made = [replace(item, points=item.points[::-1]) for item in made[::-1]]
                drawn += [*made, *curves] if left else [*curves, *made]
            if back:
                lines, drawn = ([replace(item, points=item.points[::-1]) for item in items[::-1]] for items in (lines, drawn))
            sides.append(PartSide(tuple(lines), high - low, *map(spot, (high, low) if back else (low, high))))
            outline += drawn
        return tuple(sides), tuple(outline)

    def _regions(self, cells, boxes, outline):
        """What of each plate is in the boxes; the openings are in none of its cells."""
        if len(self.faces) == 1:
            return (self.faces[0], (tuple(point for line in outline for point in line.points[:-1]),)),
        found, least = [], 64 * _EPS * max(self.size) ** 2                                  # what rounding makes of nothing
        for cell in cells:
            rings = [[(*self.at(point), *point) for line in loop for point in line.points[:-1]] for loop in self.borders[cell]]
            for box in boxes:
                cut = [_cut(ring, box) for ring in rings]
                within = [_area(_cut(ring, self.inner(box, 16))) for ring in cut]                   # nothing of a strip along the border
                if abs(within[0]) - sum(map(abs, within[1:])) > least:
                    found.append((cell[0], tuple(tuple(item[2:] for item in ring) for ring in cut if _area(ring))))
        return tuple(found)

    def parts(self):
        field, near, made, on = self.field, self.near, [], []
        for box in self._rectangles():
            boxes = self._boxes(box)
            inner = [self.inner(item) for item in boxes]
            cells = tuple(cell for cell in field.cells if len(field.cells) == 1 or any(
                self.reaches(line, inner, 0.) for loop in self.borders[cell] for line in loop) or self.holds(
                    cell, 0, sum(box[1]) / 2, sum(box[0]) / 2, True, 0.) is not False)
            sides, outline = self._sides(box, {face for face, _number in cells})
            thin = {(item.face, item.line.number) for side in sides for item in side.lines if item.line and self.straight(item.line)}
            thin = {key for key in thin if all(face != key[0] for face, _number in cells)}
            if thin:                                # of a plate that has no more here than this line
                cells = tuple(cell for cell in field.cells if cell in cells or any(
                    (line.face, line.number) in thin for loop in self.borders[cell] for line in loop))
            on.append({(line.line.face, line.line.number) for side in sides for line in side.lines if line.line})
            made.append((box, boxes, inner, cells, sides, outline))

        along = set().union(*on)
        inside, contacts, found = [[] for _box in made], [[] for _box in made], []
        for items, kept in ((field.inside, inside), (field.contacts, contacts)):
            for item in items:
                line = isinstance(item, FieldLine)
                there = [index for index, (_box, _boxes, inner, *_rest) in enumerate(made) if line and self.reaches(item, inner, 0.)]
                if not there and not (line and (item.face, item.number) in along):
                    place = item if line else item.position
                    there = [index for index, (_box, boxes, *_rest) in enumerate(made) if self.reaches(place, boxes, near)] or range(len(made))
                for index in there:
                    if not (line and (item.face, item.number) in on[index]):
                        kept[index].append(item)
        for index, (box, boxes, _inner, cells, sides, outline) in enumerate(made):
            size = [high - low for low, high in box]
            found.append(FieldPart(cells, sides, max(size), min(size), outline, tuple(inside[index]), tuple(contacts[index]),
                                   field.undecided, field.proven, self._regions(cells, boxes, outline)))
        return tuple(found)
