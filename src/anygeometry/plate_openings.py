"""Rectangles round the rectangular openings of plate fields.

:func:`round_openings` divides the flat rectangular fields of :func:`~anygeometry.plate_fields.plate_fields` that have openings
further, into rectangles without one, and says what lies on their sides. Like the fields it is read-only, and gives facts: what
the parts are good for is for the caller to say. The contract of the fields holds here too, with these additions:

* **The rule.** The two edges of each opening that run in the main direction are extended both ways, until the outline of the
  field or another opening. The parts are the rectangles between these lines, the outline and the openings. The main direction is
  that of two opposite sides of the field with members on them, when all of the other two has other plates at an angle and no
  member; else that of the longer side (of the first side, when they agree to 1e-6).
* **Openings.** Every opening of the field is a rectangle along its sides: straight lines on all four sides, which meet in sharp
  corners or are joined by curved lines. Such a curve lies in the triangle between its two ends and the corner of the rectangle.
  That is decided with the curve itself or its bounds, never with points on it. What a line encloses is an opening of the field
  round it also when another plate fills it.
* **Tolerance.** Places are equal within ``DIRECTION_TOLERANCE`` times the length of the field, by which the sides of a rectangle can
  be out of line, or the smallest place tolerance of its plates if that is more; never the larger one of a plate beside another. A
  piece of a line within this is left out, and openings this close to each other or to the outline touch.
* **Sides.** What lies on a side of a part is a line of the model, cut off at the ends of the side, or nothing: an open line, along
  which the plate goes on in the part beside it. A line that ends inside the field can lie along a side as well. The whole side of an opening counts as its edge, rounded corners included: the
  curves of a corner are on both sides that meet there, whole and where they are.
* **Outline.** The plate itself, for drawing: like the sides, but the plate between a rounded corner and the corner of the rectangle
  is added to the part that has the opening along its main direction. So the outlines cover the field without its openings, once.
* **Plates.** A line that goes from one plate of the field to the next is cut there if it is open. Of an open line along a seam one
  of the two plates is named. The cells of a part are those that it reaches; parts can share them.
* **What ends inside** is in every part that it reaches, or that this is not certain of, and in all when it seems to reach none.
* **Doubts** of the field, and whether it is proven, hold for every part, whichever plate they concern: what is not known about a plate
  could change the division.

A field that is not divided has no parts, and a reason. ``loops`` are the numbers of the loops of the field that it concerns:

====================  ===================================================================================================
``curved_field``      the field is not flat; its loops need not be openings
``undecided_field``   plates of the field are not all in one plane, or could not be joined along a seam
``not_a_rectangle``   the outline is no rectangle, or not to within the tolerance
``other_opening``     an opening is no rectangle along the sides of the field, or that is not certain
``openings_touch``    the rectangle of an opening touches or overlaps the outline (loop 0) or that of another opening
``line_at_opening``   a line that ends inside the field reaches the rectangle of an opening, or that is not certain
``curved_seam``       plates of the field meet along a curve, and where an open line passes from one to the other is not certain
====================  ===================================================================================================
"""
from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations

from .errors import GeometryError
from .exact_curves import EllipticArc
from .plate_fields import (DIRECTION_TOLERANCE, FieldContact, FieldDoubt, FieldLine, PlateFields, _cross, _dot, _holds, _onto,
                           _outline, _step, _unit)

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
        self.near = max(min(plates[face].tolerance for face in self.faces), DIRECTION_TOLERANCE * field.length)
        sides = field.sides
        beams = [any(line.members for line in side.lines) for side in sides]
        plain = [all(not line.members and any(item.relation == "angle" and least_angle <= item.angle <= math.pi - least_angle
                                              for item in line.plates) for line in side.lines) for side in sides]
        main = next((number for number in (0, 1) if beams[number] and beams[number + 2] and plain[1 - number] and plain[3 - number]),
                    0 if sides[0].length >= sides[1].length * (1 - 1e-6) else 1)
        self.origin, self.size = sides[main].start, (sides[main].length, sides[main + 1].length)
        self.axes = [_unit(_step(side.start, side.end)) for side in sides[main:main + 2]]
        self._levels([self._opening(number) for number in range(1, len(field.loops))])

        # Per cell its loops, where there are several, and the lines of the cells that are none of the field.
        self.borders = {cell: _outline(plates[cell[0]], cell[1]) for cell in field.cells} if len(field.cells) > 1 else {}
        rim = {(line.face, line.number) for loop in field.loops for line in loop}
        self.within = {(line.face, line.number): line for loops in self.borders.values() for loop in loops for line in loop
                       if (line.face, line.number) not in rim} if len(self.faces) > 1 else {}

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
        found = []
        for value in values:
            index = bisect_left(self.levels[axis], value - self.near)
            on = index < len(self.levels[axis]) and self.levels[axis][index] - value <= self.near
            found.append(self.levels[axis][index] if on else value)
        return tuple(found)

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

    def _opening(self, number):
        """The box of an opening, and what lies on its sides.

        A side is ``(axis that it runs along, end of the box on the other axis)``. On it lie ``(low, high, lines, None)``, and at a
        rounded corner ``(low, high, curved lines, far)`` up to the corner of the box, with ``far`` where the curves end on the side
        round the corner.
        """
        loop, near, other_opening = self.field.loops[number], self.near, _Undivided("other_opening", (number,))
        flat = [(self.at(line.points[0]), self.at(line.points[-1])) for line in loop]
        straight = [point for line, ends in zip(loop, flat) if len(line.points) == 2 for point in ends]    # their ends are not calculated
        if not straight:
            raise other_opening
        box = tuple((min(values), max(values)) for values in zip(*straight))
        on = []
        for line, (a, b) in zip(loop, flat):
            axis = int(abs(b[1] - a[1]) > abs(b[0] - a[0]))
            on.append(None if len(line.points) > 2 else next(((axis, end) for end in (0, 1) if all(
                abs(point[1 - axis] - box[1 - axis][end]) <= near for point in (a, b))), "oblique"))
        if "oblique" in on or len({*on} - {None}) < 4:
            raise other_opening
        held, corner = {side: [] for side in on if side}, []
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
                for side, (_axis, end_there), mine, far in ((before, on[index], begin, end), (on[index], before, end, begin)):
                    axis = side[0]
                    held[side].append((*sorted((mine[axis], box[axis][end_there])), lines, far[1 - axis]))
                corner = []
            before = on[index]
            if index != first or not held[before]:
                held[before].append((*sorted(point[before[0]] for point in flat[index]), (loop[index],), None))
        if not all(_tiles(items, *box[axis], near) for (axis, _end), items in held.items()):
            raise other_opening
        return box, held

    def _rounds(self, line, one, two, box, begin, end):
        """Whether a curve lies in the triangle between the ends of a rounded corner, on the sides one and two, and the corner."""
        axis, near = one[0], self.near
        corner = box[axis][two[1]], box[1 - axis][one[1]]
        way = 1 - 2 * two[1], 1 - 2 * one[1]    # from the corner into the box
        wide, high = max(0., way[0] * (begin[axis] - corner[0])), max(0., way[1] * (end[1 - axis] - corner[1]))
        most = wide * high + near * math.hypot(wide, high)

        def state(low, top):
            (a0, a1), (b0, b1) = (sorted((sign * (low[k] - c), sign * (top[k] - c))) for sign, k, c in zip(way, (axis, 1 - axis), corner))
            if a0 >= -near and b0 >= -near and a1 <= wide + near and b1 <= high + near and a1 * high + b1 * wide <= most:
                return True
            return False if a1 < -near or b1 < -near or a0 > wide + near or b0 > high + near or a0 * high + b0 * wide > most else None

        curve = self.plates[line.face]._curves[line.number]
        if type(curve) is EllipticArc and abs(curve.sweep_angle) < 3.:      # it lies between its ends and where their tangents meet
            middle, scale = curve.start_angle + curve.sweep_angle / 2, math.cos(curve.sweep_angle / 2)
            tip = self.turned([c + (math.cos(middle) * u + math.sin(middle) * v) / scale
                               for c, u, v in zip(_step(self.origin, curve.center), curve.u_vector, curve.v_vector)])
            if all(state(point, point) for point in (self.at(line.points[0]), self.at(line.points[-1]), tip)):
                return True
        return _undecided(*self.curve(line), state, near) == []

    def _levels(self, openings):
        """The lines along and across the field, and what lies on them."""
        self.levels, near, loops = ([], []), self.near, self.field.loops
        for axis, size in enumerate(self.size):
            for value in sorted((0., size, *(value for box, _held in openings for value in box[axis]))):
                if not self.levels[axis] or value - self.levels[axis][-1] > near:
                    self.levels[axis].append(value)
        self.boxes = [tuple(self.level(axis, box[axis]) for axis in (0, 1)) for box, _held in openings]
        self.ends = [self.level(axis, (0., self.size[axis])) for axis in (0, 1)]
        self.held = defaultdict(list)           # (axis, place on the other axis) -> what lies there
        for line in loops[0]:
            a, b = self.at(line.points[0]), self.at(line.points[-1])
            axis = int(abs(b[1] - a[1]) > abs(b[0] - a[0]))
            place, other = self.level(1 - axis, (a[1 - axis], b[1 - axis]))
            if place != other:
                raise _Undivided("not_a_rectangle", (0,))
            self.held[axis, place].append((*self.level(axis, sorted((a[axis], b[axis]))), (line,), None))
        if len(self.held) != 4 or not all(_tiles(self.held.get((axis, place), ()), *self.ends[axis], near)
                                          for axis in (0, 1) for place in self.ends[1 - axis]):
            raise _Undivided("not_a_rectangle", (0,))
        for number, box in enumerate(self.boxes, 1):
            if any(not low < side[0] < side[1] < high for side, (low, high) in zip(box, self.ends)):
                raise _Undivided("openings_touch", (0, number))
        for (one, a), (two, b) in combinations(enumerate(self.boxes, 1), 2):
            if all(p[0] <= q[1] and q[0] <= p[1] for p, q in zip(a, b)):
                raise _Undivided("openings_touch", (one, two))
        reached = tuple(number for number, box in enumerate(self.boxes, 1)
                        if any(self.reaches(line, (box,), near) for line in self.field.inside))
        if reached:
            raise _Undivided("line_at_opening", reached)
        for box, (_box, held) in zip(self.boxes, openings):
            for (axis, end), items in held.items():
                self.held[axis, box[1 - axis][end]] += [(*self.level(axis, item[:2]), *item[2:]) for item in items]
        for items in self.held.values():
            items.sort(key=lambda item: item[:2])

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

    def between(self, a, b):
        """What lies on a line between two parts: lines that end inside the field, and open lines."""
        one, two = self.at(a), self.at(b)
        axis = int(abs(two[1] - one[1]) > abs(two[0] - one[0]))
        level, start, length, there, small = one[1 - axis], one[axis], two[axis] - one[axis], [], self.near / math.dist(one, two)
        for line in self.field.inside:
            p, q = self.at(line.points[0]), self.at(line.points[-1])
            if len(line.points) == 2 and max(abs(p[1 - axis] - level), abs(q[1 - axis] - level)) <= self.near:
                low, high = sorted((point[axis] - start) / length for point in (p, q))
                if min(high, 1.) - max(low, 0.) > small:
                    there.append((max(low, 0.), min(high, 1.), line))

        def spot(part):
            return a if part == 0. else b if part == 1. else tuple(x + part * (y - x) for x, y in zip(a, b))

        made, cursor = [], 0.
        for low, high, line in (*sorted(there, key=lambda item: item[:2]), (1., 1., None)):
            if low - cursor > small:
                made += self.open(spot(cursor), spot(low))
                cursor = low
            if high - cursor > small:           # the two copies of a line, one for each side of it, lie on each other
                made.append(PartLine(line.face, line, (spot(cursor), spot(high))))
                cursor = high
        return made

    def open(self, a, b):
        """An open line, in pieces that lie on one plate each."""
        if len(self.faces) == 1:
            return [PartLine(self.faces[0], None, (a, b))]
        one, two, near = self.at(a), self.at(b), self.near
        axis = int(abs(two[1] - one[1]) > abs(two[0] - one[0]))
        across, level, length, cuts = 1 - axis, one[1 - axis], two[axis] - one[axis], []
        for line in self.within.values():
            if len(line.points) > 2:
                strip = (sorted((one[axis], two[axis])), (level, level))[::-1 if axis else 1]
                found = _undecided(*self.curve(line), _clear(strip, 0.), near)
                if found is None:
                    raise _Undivided("curved_seam")
                cuts += [middle[axis] for middle in found]
                continue
            p, q = map(self.at, line.points)
            if min(p[across], q[across]) - near <= level <= max(p[across], q[across]) + near and abs(p[across] - q[across]) > near:
                cuts.append(p[axis] + (level - p[across]) * (q[axis] - p[axis]) / (q[across] - p[across]))
        spots, small = [0.], near / abs(length)
        for part in sorted((cut - one[axis]) / length for cut in cuts):
            if part - spots[-1] > small and 1 - part > small:
                spots.append(part)
        spots, made = [tuple(x + part * (y - x) for x, y in zip(a, b)) for part in (*spots, 1.)], []
        for start, end in zip(spots, spots[1:]):
            middle = tuple((x + y) / 2 for x, y in zip(start, end))
            made.append(PartLine(next((cell[0] for cell in self.field.cells if self.holds(cell, middle)), self.faces[0]), None, (start, end)))
        return made

    def holds(self, cell, point):
        """Whether a cell holds a point; also when the point is on its border."""
        plate = self.plates[cell[0]]
        return _holds(self.borders[cell], _onto(plate, point), plate.normal(None), {plate.face: plate._curves}, plate.tolerance)

    def _sides(self, box):
        """Sides and outline of a rectangle, and its boxes: its own and those of the rounded corners that are drawn with it."""
        (a0, a1), (b0, b1) = box
        sides, outline, boxes, near = [], [], [box], self.near
        for axis, place, low, high, back in ((0, b0, a0, a1, False), (1, a1, b0, b1, False), (0, b1, a0, a1, True), (1, a0, b0, b1, True)):
            def spot(run, across=place, turned=axis):
                return self.place(*((across, run) if turned else (run, across)))

            lines, drawn, cursor = [], [], low
            there = [(max(start, low), min(end, high), *what) for start, end, *what in self.held.get((axis, place), ())]
            for start, end, what, far in (*(item for item in there if item[1] - item[0] > near), (high, high, (), None)):
                if start - cursor > near:
                    made = self.between(spot(cursor), spot(start))
                    lines += made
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
                    drawn += self.open(spot(start), spot(end))
                    continue
                boxes.append(((start, end), tuple(sorted((place, far)))))
                drawn += ([*curves, *self.open(spot(end, far), spot(end))] if abs(self.at(curves[0].points[0])[1] - place) <= near else
                          [*self.open(spot(start), spot(start, far)), *curves])
            if back:
                lines, drawn = ([replace(item, points=item.points[::-1]) for item in items[::-1]] for items in (lines, drawn))
            sides.append(PartSide(tuple(lines), high - low, *map(spot, (high, low) if back else (low, high))))
            outline += drawn
        return tuple(sides), tuple(outline), boxes

    def parts(self):
        field, near = self.field, self.near
        rectangles = self._rectangles()
        made = [self._sides(box) for box in rectangles]

        def spread(items, place):
            """Per rectangle the items that reach it."""
            found = [[] for _box in made]
            for item in items:
                there = [index for index, (_sides, _outline, own) in enumerate(made) if self.reaches(place(item), own, near)]
                for index in there or range(len(made)):
                    found[index].append(item)
            return found

        inside, contacts, found = spread(field.inside, lambda line: line), spread(field.contacts, lambda contact: contact.position), []
        for index, (box, (sides, outline, own)) in enumerate(zip(rectangles, made)):
            middle, size = self.place(*(sum(ends) / 2 for ends in box)), [high - low for low, high in box]
            cells = [cell for cell in field.cells if len(field.cells) == 1 or any(
                self.reaches(line, own, -near / 2) for loop in self.borders[cell] for line in loop) or self.holds(cell, middle)]
            found.append(FieldPart(tuple(cells), sides, max(size), min(size), outline, tuple(inside[index]), tuple(contacts[index]),
                                   field.undecided, field.proven))
        return tuple(found)
