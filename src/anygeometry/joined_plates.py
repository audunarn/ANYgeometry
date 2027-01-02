"""Flat plates with thickness, joined into the one body that they form in a box. Read-only.

:func:`join_plates` takes plates as outlines on their middle planes. It thickens them, takes a plate that ends on the middle plane
of another one on to the far side of that plate, cuts everything by the box, and gives the body as
:class:`JoinedPlates`: convex cells that do not overlap, and the outer surfaces, each with the plate it comes from.
It is a result of its own, not stored in a model. See ``docs/JOINED_PLATES.md``.

The rules in :class:`JoinRules` say what the plates mean (which edge ends on which plate). After them everything is
decided exactly on the given numbers (:mod:`anygeometry._exact_bodies`); only areas and volumes are bounds. What the rules
do not cover is refused with :class:`JoinRefused` and a fixed ``code``; nothing is repaired or guessed.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, fields
from fractions import Fraction
import hashlib
import json
import math

import numpy as np

from ._exact_bodies import Bodies, Numbers, cross, dot, float_bounds, primitive, times
from .errors import GeometryError

__all__ = ["SIDES", "JoinBox", "JoinRefused", "JoinRules", "JoinedPlate", "JoinedPlates", "PlateCell", "PlateEdge",
           "PlateSurface", "ThickPlate", "join_plates"]

SIDES = ("xm", "xp", "ym", "yp", "zm", "zp")
SIGNATURE_VERSION = "anygeometry.joined_plates/1"
MAX_CELLS = 2000                   # of the joint before it is refused as too complex
LARGEST = 1.0e6                    # m: coordinates and sizes


class JoinRefused(GeometryError):
    """The plates are not joined; ``code`` says why, ``details`` where."""

    def __init__(self, code, message, details=None):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.details = code, message, dict(details or {})

    def __reduce__(self):
        return type(self), (self.code, self.message, self.details)


def _refuse(code, message, **details):
    raise JoinRefused(code, message, details)


@dataclass(frozen=True, slots=True)
class JoinRules:
    """The tolerances, each for its own purpose, in metres unless stated. Only ``box_clearance`` can be chosen, and only larger."""

    box_clearance: float = 5.0e-3  # of the half size: no surface of the joint along a box side closer to it than this
    flat: float = field(default=1.0e-7, init=False)              # a face is flat (and 1e-9 of its size more)
    one_plane: float = field(default=1.0e-7, init=False)         # two faces lie in one plane
    on_plane: float = field(default=1.0e-6, init=False)          # an edge lies on another plate's middle plane
    uncovered: float = field(default=4.0e-6, init=False)         # length of an attached edge that may miss the other plate
    short_edge: float = field(default=1.0e-5, init=False)        # an edge at a joint this short is refused
    least_sine: float = field(default=0.25, init=False)          # of the angle between an attached plate and the other one
    along_side: float = field(default=0.9, init=False)           # cosine: a surface facing a box side runs along it
    same_coordinate: float = field(default=1.0e-10, init=False)  # coordinates this close are taken as equal
    straight: float = field(default=1.0e-8, init=False)          # m: a corner this close to the line past it is none

    def __post_init__(self):
        value = self.box_clearance
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 5.0e-3 <= value < 1.0:
            _refuse("INVALID_BOX", "the clearance to the box sides is a fraction of the half size from 0.005 up to 1")
        object.__setattr__(self, "box_clearance", float(value))


@dataclass(frozen=True, slots=True)
class ThickPlate:
    """One flat face: ``outline`` is an (N, 3) loop of corners in metres on the middle plane, with straight sides."""

    key: str
    group: str
    outline: object
    thickness: float


@dataclass(frozen=True, slots=True)
class JoinBox:
    """A box along the global axes: its centre and its three half sizes, in metres."""

    center: tuple[float, float, float]
    half_sizes: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class JoinedPlate:
    """A plate of the body. ``moved``: no corner of its outlines was moved farther than this (m), all steps together: onto its plane, to
    equal coordinates and levels, by leaving out corners in straight sides, and by making corners of the body one."""

    name: str
    keys: tuple[str, ...]
    group: str
    thickness: float
    normal: tuple[float, float, float]
    moved: float


@dataclass(frozen=True, slots=True)
class PlateCell:
    """A convex part of a plate: flat faces as loops of point numbers, counter-clockwise seen from outside."""

    plate: str
    faces: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class PlateSurface:
    """A connected flat piece of the outside of the body. ``kind`` is top, bottom, edge or cut; a cut has its box side.
    The first loop is the outer one, counter-clockwise seen from outside, the others are holes."""

    plate: str
    kind: str
    side: str | None
    normal: tuple[float, float, float]
    loops: tuple[tuple[int, ...], ...]
    area: tuple[float, float]


@dataclass(frozen=True, slots=True)
class PlateEdge:
    """The part of one side of an outline in the box and how it was understood: free or attached (to ``receiver``)."""

    key: str
    kind: str
    receiver: str | None
    start: tuple[float, float, float]
    end: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class JoinedPlates:
    """The body. ``points`` are the corners (rounded once to the nearest floats) that cells and surfaces refer to.
    ``volume`` and the areas are a lower and an upper bound for this body, that is after the moves that ``plates`` give as ``moved``,
    and not for the outlines as they were written. ``receives`` are pairs (plate that goes through, plate that ends on
    it), also through a chain of plates. ``signature`` does not depend on the order of the plates or how outlines are written."""

    box: JoinBox
    rules: JoinRules
    plates: tuple[JoinedPlate, ...]
    points: np.ndarray
    cells: tuple[PlateCell, ...]
    surfaces: tuple[PlateSurface, ...]
    volume: tuple[float, float]
    edges: tuple[PlateEdge, ...]
    receives: tuple[tuple[str, str], ...]
    parts: int
    signature: str


def join_plates(plates, box, *, rules=JoinRules()):
    """Join flat plates into the body that they form in a box: a :class:`JoinedPlates`.

    ``plates`` must hold every plate that comes within the clearance of the rules of the box, also those outside it.
    """
    if not isinstance(rules, JoinRules):
        raise TypeError("rules must be JoinRules")
    low, high = _box(box)
    outlines = _outlines(plates, rules)
    reach = [Fraction(rules.box_clearance) * (b - a) / 2 for a, b in zip(low, high)]
    wide = [a - r for a, r in zip(low, reach)], [b + r for b, r in zip(high, reach)]
    moved = _equal_coordinates(outlines, [(*low_high, *wide_ends) for low_high, wide_ends in
                                          zip(zip(low, high), zip(*wide))], rules)
    faces = [_Face(outline, rules) for outline in outlines]
    _common_directions(faces, Fraction(rules.same_coordinate))
    for face in faces:
        face.lay_out()
        face.moved += moved[face.key]
    joint = _Joint(faces, low, high, rules)
    try:
        # A surface along a side is seen in a box that is larger by the clearance, where it is not taken for a cut.
        larger = _Joint(faces, *wide, rules, look_only=True)
    except JoinRefused as error:
        _refuse(error.code, "found just outside the box, where no plate may end or run along a side: " + error.message,
                **error.details)
    larger.refuse_surfaces_along(low, high, reach)
    return joint.result(box)


# -- input
def _numbers(value, shape, code, what):
    """Plain finite floats of a shape (None: any length), as fractions."""
    try:
        if np.ma.isMaskedArray(value):
            raise ValueError
        array = np.asarray(value)
        if array.dtype == bool or array.dtype.kind not in "iuf":
            raise ValueError
        array = array.astype(np.float64)
        if array.ndim != len(shape) or any(n is not None and n != m for n, m in zip(shape, array.shape)):
            raise ValueError
        if not np.isfinite(array).all() or (array.size and np.abs(array).max() > LARGEST):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        _refuse(code, f"{what} must be plain finite numbers up to {LARGEST:.0e}")
    return array


def _box(box):
    if not isinstance(box, JoinBox):
        raise TypeError("box must be a JoinBox")
    center = [Fraction(float(v)) for v in _numbers(box.center, (3,), "INVALID_BOX", "the centre of the box")]
    half = [Fraction(float(v)) for v in _numbers(box.half_sizes, (3,), "INVALID_BOX", "the half sizes of the box")]
    if min(half) < Fraction(1, 10**6):
        _refuse("INVALID_BOX", "each half size of the box must be at least 1e-6 m")
    return [c - h for c, h in zip(center, half)], [c + h for c, h in zip(center, half)]


class _Outline:
    def __init__(self, plate):
        self.key, self.group = plate.key, plate.group
        if not isinstance(self.key, str) or not self.key or not isinstance(self.group, str):
            raise TypeError("a plate needs a name (key) and a group, both text")
        thickness = _numbers(plate.thickness, (), "SECTION_INVALID", f"the thickness of plate {self.key}")
        self.thickness = Fraction(float(thickness))
        if thickness < 1e-6:
            _refuse("SECTION_INVALID", f"plate {self.key} is thinner than 1e-6 m", key=self.key)
        try:
            deep = np.ndim(plate.outline) > 2
        except ValueError:                                            # loops of different lengths
            deep = True
        if deep or getattr(np.asarray(plate.outline), "dtype", None) == object:
            _refuse("UNSUPPORTED_OUTLINE", f"the outline of plate {self.key} is not one loop of corners; holes and curved "
                    "sides are not supported", key=self.key)
        array = _numbers(plate.outline, (None, 3), "DEGENERATE_FACE", f"the corners of plate {self.key}")
        if len(array) < 3:
            _refuse("DEGENERATE_FACE", f"plate {self.key} has fewer than three corners", key=self.key)
        self.points = [tuple(Fraction(float(v)) if abs(v) > 1e-30 else Fraction(0) for v in row) for row in array]
        tiny = np.where(np.abs(array) > 1e-30, 0.0, array)
        self.moved = float(np.abs(tiny).sum(axis=1).max())            # not less than the length that a corner was moved


def _outlines(plates, rules):
    outlines = []
    for plate in plates:
        if not isinstance(plate, ThickPlate):
            raise TypeError("plates must be ThickPlate")
        outlines.append(_Outline(plate))
    outlines.sort(key=lambda outline: outline.key)
    for one, two in zip(outlines, outlines[1:]):
        if one.key == two.key:
            _refuse("DUPLICATE_KEY", f"two plates are named {one.key}", key=one.key)
    thickness = {}
    for outline in outlines:
        outline.points, off = _without_straight_corners(outline.points, Fraction(rules.straight))
        outline.moved += off
        if thickness.setdefault(outline.group, outline.thickness) != outline.thickness:
            _refuse("SECTION_INVALID", f"group {outline.group} has plates of different thickness", key=outline.key)
    return outlines


def _without_straight_corners(points, near):
    """An outline without the corners in its straight sides, so that it does not matter how a side is written; and how far the
    farthest of them was from its side. The corner nearest to the line past it goes first, as long as all that are gone stay ``near``."""
    count, limit = len(points), near * near

    def off(a, i, b):
        """The largest squared distance of the corners from ``a`` to ``b``, past ``i``, from that side; None if one is not near or not between."""
        start, end, most = points[a], points[b], Fraction(0)
        line = _minus(end, start)
        size = dot(line, line)
        for k in [i, *gone[a], *gone[i]]:
            turned = cross(_minus(points[k], start), line)
            if dot(_minus(start, points[k]), _minus(end, points[k])) >= 0 or dot(turned, turned) > limit * size:
                return None
            most = max(most, dot(turned, turned) / size)
        return most

    after, before = [(i + 1) % count for i in range(count)], [(i - 1) % count for i in range(count)]
    gone = [[] for _ in points]                                       # the corners taken out after each one
    offs = {i: off(before[i], i, after[i]) for i in range(count)}
    most, left = Fraction(0), count
    while left > 3 and any(value is not None for value in offs.values()):
        i = min((value, points[i], i) for i, value in offs.items() if value is not None)[2]
        a, b = before[i], after[i]
        most = max(most, offs.pop(i))
        gone[a] += [i, *gone[i]]
        after[a], before[b] = b, a
        left -= 1
        for k in (a, b):
            offs[k] = off(before[k], k, after[k])
    return [points[i] for i in sorted(offs)], math.sqrt(float(most))


def _groups(values, near):
    """Rising values in groups whose neighbours are at most ``near`` apart. A group as a whole must not be wider: a value may not drift
    along a chain, and no end of such a chain is the right one."""
    groups = []
    for value in values:
        if groups and value - groups[-1][-1] <= near:
            groups[-1].append(value)
        else:
            groups.append([value])
    for group in groups:
        if group[-1] - group[0] > near:
            _refuse("UNDECIDED", f"{len(group)} places between {float(group[0])!r} and {float(group[-1])!r} are each within "
                    "1e-10 m of the next one but not all of them of each other: equal or not?")
    return groups


def _equal_coordinates(outlines, sides, rules):
    """Coordinates that differ by rounding only become equal, and equal to a box side; gives the most each plate was moved."""
    near = Fraction(rules.same_coordinate)
    taken = []
    for axis in range(3):
        values = {}
        for group in _groups(sorted({p[axis] for outline in outlines for p in outline.points} | set(sides[axis])), near):
            level = next((value for value in group if value in sides[axis]), group[0])
            values.update(dict.fromkeys(group, level))
        taken.append(values)
    moved = {}
    for outline in outlines:
        new = [tuple(taken[axis][p[axis]] for axis in range(3)) for p in outline.points]
        moved[outline.key] = outline.moved + max(_length(_minus(p, q)) for p, q in zip(new, outline.points))
        outline.points = new
    return moved


def _minus(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _squared(interval):
    """Upper bound of the square of a number of which ``interval`` holds the value, in the same unit."""
    return times((0, max(map(abs, interval))), (0, max(map(abs, interval))))[1]


def _length(vector):
    return math.sqrt(float(dot(vector, vector)))


class _Face:
    """An outline on its plane, exactly: ``normal . x = level``. It runs counter-clockwise about the normal, whose largest
    component is positive, from its smallest corner."""

    def __init__(self, outline, rules):
        self.key, self.group, self.thickness = outline.key, outline.group, outline.thickness
        given = outline.points
        count = len(given)
        start = given[0]
        turned = (Fraction(0),) * 3
        for a, b in zip(given, [*given[1:], start]):
            turned = tuple(t + c for t, c in zip(turned, cross(_minus(a, start), _minus(b, start))))
        size = max(dot(_minus(p, q), _minus(p, q)) for p in given for q in given)
        # Twice the area, against a strip of 1 nm along the whole face.
        if dot(turned, turned) <= size * Fraction(1, 10**18):
            _refuse("DEGENERATE_FACE", f"plate {self.key} has no area, or its outline crosses itself", key=self.key)
        normal = primitive(turned)
        largest = max(range(3), key=lambda i: (abs(normal[i]), -i))
        order = list(range(count))
        if normal[largest] < 0:
            normal = tuple(-v for v in normal)
            order.reverse()
        self.normal, self.square, self.drop = normal, dot(normal, normal), largest
        self.level = sum(dot(normal, p) for p in given) / count
        off = [dot(normal, p) - self.level for p in given]
        limit = Fraction(rules.flat) + Fraction(1, 10**9) * Fraction(math.sqrt(float(size)))
        worst = max(off, key=abs)
        if worst * worst > limit * limit * self.square:
            _refuse("NONPLANAR_FACE", f"plate {self.key} is not flat ({abs(float(worst)) / math.sqrt(self.square):.3e} m out "
                    "of plane)", key=self.key)
        points = [tuple(c - o * n / self.square for c, n in zip(p, normal)) for p, o in zip(given, off)]
        self.moved = abs(float(worst)) / math.sqrt(self.square) if worst else 0.0
        self.points = [points[i] for i in order]

    def lay_out(self):
        first = self.points.index(min(self.points))
        self.points = self.points[first:] + self.points[:first]
        u, v = (self.drop + 1) % 3, (self.drop + 2) % 3
        self.flat = [(p[u], p[v]) for p in self.points]               # counter-clockwise, the normal has a positive component
        if not _simple(self.flat):
            _refuse("DEGENERATE_FACE", f"the outline of plate {self.key} crosses or touches itself", key=self.key)
        self.parts = _convex_parts(self.flat)

    def outward(self, a, b):
        """Out of the plate over the side from ``a`` to ``b``, in its plane."""
        return cross(_minus(b, a), self.normal)


def _common_directions(faces, near):
    """Plates of a joint run along common directions: a global axis, or the line in which two of them meet. In a joint that is turned to
    no axis the coordinates hold that only up to rounding. Here the plates are made exactly parallel to such a direction, and sides
    that are square to it and level exactly level, as long as no corner moves farther than ``near``."""
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    fixed = {face.key: [] for face in faces}                          # the directions that a plate is exactly parallel to
    directions = []

    def take(direction):
        size, along = dot(direction, direction), []
        for face in faces:
            known = fixed[face.key]
            across = dot(face.normal, direction)
            if across:
                if len(known) > 1 or across * across * 100 > face.square * size:
                    continue
                if known:
                    normal = cross(known[0], direction)
                else:
                    normal = cross(direction, _short(cross(face.normal, direction)))
                if not any(normal) or not _turned_to(face, normal, near):
                    continue
            if not any(not any(cross(direction, other)) for other in known):
                known.append(direction)
            along.append(face)
        # Levels along the direction of the sides that are square to it.
        ends = []
        for face in along:
            for i, b in enumerate(face.points):
                a = face.points[i - 1]
                levels = dot(direction, a), dot(direction, b)
                if (levels[1] - levels[0]) ** 2 <= near * near * size:
                    ends += [(levels[0], face, (i - 1) % len(face.points)), (levels[1], face, i)]
        length = Fraction(math.sqrt(size))                            # of the direction; the levels are in metres times this
        level = {value: group[0] * length for group in _groups(sorted({end[0] / length for end in ends}), near) for value in group}
        for value, face, i in ends:
            face.levels.setdefault(i, {})[direction] = level[value / length]
        directions.append(direction)

    for face in faces:
        face.levels = {}
    for axis in axes:
        take(axis)
    for i, one in enumerate(faces):
        for two in faces[i + 1:]:
            line = cross(one.normal, two.normal)
            size = dot(line, line)
            if size * 100 < one.square * two.square:                  # nearly parallel: no line to speak of
                continue
            line = _short(line)
            if not any(dot(line, d) ** 2 >= (1 - Fraction(1, 10**12)) ** 2 * dot(line, line) * dot(d, d) for d in directions):
                take(line)
    for face in faces:
        for i, levels in face.levels.items():
            new = _at_levels(face, face.points[i], list(levels.items()))
            step = _minus(new, face.points[i])
            if any(step) and dot(step, step) <= 16 * near * near:
                face.moved += _length(step)
                face.points[i] = new


def _short(vector):
    """A direction rounded to 60 binary digits, so that the numbers that come from it stay short."""
    largest = max(map(abs, vector))
    return primitive([round(Fraction(v) * 2**60 / largest) for v in vector])


def _turned_to(face, normal, near):
    """Put a plate on the plane with another normal, if no corner moves farther than ``near``."""
    normal = primitive(normal)
    if dot(normal, face.normal) < 0:
        normal = tuple(-v for v in normal)
    square = dot(normal, normal)
    level = sum(dot(normal, p) for p in face.points) / len(face.points)
    off = [dot(normal, p) - level for p in face.points]
    most = max(o * o for o in off)
    if most > near * near * square or abs(normal[face.drop]) != max(map(abs, normal)):
        return False
    face.points = [tuple(c - o * n / square for c, n in zip(p, normal)) for p, o in zip(face.points, off)]
    face.normal, face.square, face.level = normal, square, level
    face.moved += math.sqrt(float(most / square))
    return True


def _at_levels(face, point, levels):
    """A corner moved in its plane to the levels ``direction . x = level`` of up to two directions in that plane."""
    one, level = levels[0]
    for two, other in levels[1:]:
        across = cross(one, two)
        if any(across):                                               # the point where both levels meet the plane
            size = dot(face.normal, across)
            a, b = cross(two, face.normal), cross(face.normal, one)
            return tuple(Fraction(face.level * k + level * p + other * q) / size for k, p, q in zip(across, a, b))
    share = (level - dot(one, point)) / dot(one, one)
    return tuple(c + share * d for c, d in zip(point, one))


def _turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _simple(points):
    """Whether a closed flat outline neither crosses nor touches itself."""
    count = len(points)

    def on(a, b, p):
        return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])

    if len(set(points)) != count:
        return False
    sides = [(points[i], points[(i + 1) % count]) for i in range(count)]
    for i, (a, b) in enumerate(sides):
        c = points[(i + 2) % count]
        if not _turn(a, b, c) and (c[0] - b[0]) * (a[0] - b[0]) + (c[1] - b[1]) * (a[1] - b[1]) > 0:
            return False                                              # straight back
        for j in range(i + 2, count - (i == 0)):
            p, q = sides[j]
            one, two, three, four = _turn(a, b, p), _turn(a, b, q), _turn(p, q, a), _turn(p, q, b)
            if one * two < 0 and three * four < 0:
                return False
            if (not one and on(a, b, p)) or (not two and on(a, b, q)) or (not three and on(p, q, a)) or (
                    not four and on(p, q, b)):
                return False
    return True


def _convex(points, loop):
    return all(_turn(points[loop[i - 2]], points[loop[i - 1]], points[loop[i]]) >= 0 for i in range(len(loop)))


def _convex_parts(points):
    """A simple counter-clockwise outline as convex parts, each a loop of corner numbers."""
    rest, parts = list(range(len(points))), []
    while not _convex(points, rest):
        for i, tip in enumerate(rest):
            a, b = rest[i - 1], rest[(i + 1) % len(rest)]
            if _turn(points[a], points[tip], points[b]) > 0 and not any(
                    min(_turn(points[a], points[tip], points[v]), _turn(points[tip], points[b], points[v]),
                        _turn(points[b], points[a], points[v])) >= 0 for v in rest if v not in (a, tip, b)):
                parts.append([a, tip, b])
                del rest[i]
                break
        else:
            raise ArithmeticError("an outline without an ear")
    parts.append(rest)
    # Put neighbours together again while they stay convex.
    done = False
    while not done:
        done = True
        for i, one in enumerate(parts):
            for j in range(i + 1, len(parts)):
                both = _over_shared_side(one, parts[j])
                if both is not None and _convex(points, both):
                    parts[i] = both
                    del parts[j]
                    done = False
                    break
            if not done:
                break
    return [tuple(part[(k := part.index(min(part))):] + part[:k]) for part in parts]


def _over_shared_side(one, two):
    for i, a in enumerate(one):
        b = one[(i + 1) % len(one)]
        if a in two and b in two and two[(two.index(b) + 1) % len(two)] == a:
            k = two.index(a)
            inner = (two[k:] + two[:k])[1:-1]                         # from a round to b, without them
            return one[:i + 1] + inner + one[i + 1:]
    return None


# -- the body in one box
class _Plate:
    def __init__(self, face):
        self.name, self.faces = face.key, [face]
        self.group, self.thickness, self.normal = face.group, face.thickness, face.normal
        self.square, self.level = face.square, face.level
        self.middle = []                                              # its middle plane in the box, as facets


class _Joint:
    """The body in one box. With ``look_only`` (just outside the real box) an edge that the rules do not cover is not
    refused: it has been understood in the real box, and the rest of it is no part of the joint. It is then attached to
    the plate that covers most of it, or free."""

    def __init__(self, faces, low, high, rules, look_only=False):
        self.rules, self.look_only, self.low, self.high = rules, look_only, low, high
        self.numbers = Numbers([face.square for face in faces])
        self.space = Bodies(self.numbers)
        self.block = self.space.block(low, high)
        self.sides = {}
        for axis in range(3):
            for end, level in ((-1, low[axis]), (1, high[axis])):
                out = tuple(end * int(i == axis) for i in range(3))
                self.sides[self.space.half_space(out, self.numbers.plain(end * level))] = SIDES[2 * axis + (end > 0)]
        self.half = min(b - a for a, b in zip(low, high)) / 2
        self.plates = [_Plate(face) for face in self._reaching(faces)]
        if not self.plates:
            _refuse("EMPTY_CUBE", "no plate reaches the box")
        self._one_plane_each()
        self.kinds = {}                                               # (plate, half space) -> kind of surface
        self.edges, self.receives = [], {plate.name: set() for plate in self.plates}
        self.pieces = [(plate, body) for plate in self.plates for body in self._bodies(plate)]
        self._no_plate_in_a_side()
        self._chains()
        self._cells()
        self._surfaces()

    # the planes of a face
    def _thick(self, face):
        """The half spaces below its top and above its bottom."""
        half = self.numbers.root(face.square, face.thickness / 2)
        out = []
        for turn in (1, -1):
            level = tuple(h + m for h, m in zip(half, self.numbers.plain(turn * face.level)))
            out.append(self.space.half_space(tuple(turn * v for v in face.normal), level))
        return out

    def _beside(self, out, point):
        """The half space that ends at a point, with the outward direction ``out``."""
        return self.space.half_space(out, self.numbers.plain(dot(out, point)))

    def _part_sides(self, face, part):
        points = [face.points[i] for i in part]
        return [self._beside(face.outward(a, b), a) for a, b in zip(points, [*points[1:], points[0]])]

    def _reaching(self, faces):
        reaching = []
        for face in faces:
            plane, side = self.space.half_space(face.normal, self.numbers.plain(face.level))
            # In a box side only one of the two half spaces of the middle plane has a part of the box.
            middle = next(((plane, turn) for turn in (side, -side) if self.space.cut(self.block, (plane, turn)) is not None),
                          (plane, side))
            face.middle, area = [], (0, 0)
            for part in face.parts:
                body = self.space.common(self.block, [middle, *self._part_sides(face, part)])
                if body is not None and middle in body:
                    face.middle.append(body[middle])
                    one = self.space.area(middle, [body[middle]])
                    area = area[0] + one[0], area[1] + one[1]
            bounds, least = float_bounds(area), 1.0e-12 * float(self.half) ** 2
            if bounds[1] <= least:
                if any(self.space.common(self.block, [*self._thick(face), *self._part_sides(face, part)]) is not None
                       for part in face.parts):
                    _refuse("PLATE_GRAZES_CUBE", f"the middle plane of plate {face.key} misses the box but its thickness "
                            "reaches it", key=face.key)
            elif bounds[0] <= least:
                _refuse("UNDECIDED", f"whether plate {face.key} reaches the box is not decided", key=face.key)
            else:
                reaching.append(face)
        return reaching

    def _one_plane_each(self):
        near = Fraction(self.rules.one_plane)
        for i, one in enumerate(self.plates):
            for two in self.plates[i + 1:]:
                along = dot(one.normal, two.normal)
                if along * along < (1 - Fraction(1, 10**12)) ** 2 * one.square * two.square:
                    continue
                face = two.faces[0]
                off = sum(dot(one.normal, p) for p in face.points) / len(face.points) - one.level
                if off * off <= near * near * one.square:
                    _refuse("UNSUPPORTED_JOINT", f"plates {one.name} and {two.name} lie in one plane; such joints are not "
                            "supported yet", keys=(one.name, two.name))

    # edges
    def _in_box(self, a, b):
        """The part of a side in the box, as two points; None when it is outside or only touches the box."""
        first, last, step = Fraction(0), Fraction(1), _minus(b, a)
        for axis in range(3):
            if not step[axis]:
                if not self.low[axis] <= a[axis] <= self.high[axis]:
                    return None
                continue
            ends = sorted(((self.low[axis] - a[axis]) / step[axis], (self.high[axis] - a[axis]) / step[axis]))
            first, last = max(first, ends[0]), min(last, ends[1])
        if first >= last:
            return None
        return tuple(tuple(p + t * s for p, s in zip(a, step)) for t in (first, last))

    def _uncovered(self, plate, start, end, grown):
        """The fraction of a segment near the middle plane of a plate that is outside its outlines, each grown by a length."""
        step, inside = _minus(end, start), []
        for face in plate.faces:
            for part in face.parts:
                first, last = Fraction(0), Fraction(1)
                points = [face.points[i] for i in part]
                for a, b in zip(points, [*points[1:], points[0]]):
                    out = face.outward(a, b)
                    room = dot(out, _minus(a, start)) + grown * Fraction(math.sqrt(float(dot(out, out))))
                    rate = dot(out, step)
                    if rate > 0:
                        last = min(last, room / rate)
                    elif rate < 0:
                        first = max(first, room / rate)
                    elif room < 0:
                        last = first
                if first < last:
                    inside.append((first, last))
        free, at = Fraction(0), Fraction(0)
        for first, last in sorted(inside):
            free += max(first - at, 0)
            at = max(at, last)
        return free + 1 - at

    def _receiver(self, plate, face, a, b):
        """The plate that the side from ``a`` to ``b`` ends on, or None; the side is then written in ``edges``."""
        seen = self._in_box(a, b)
        if seen is None:
            return None
        start, end = seen
        step = _minus(end, start)
        found = []
        for other in self.plates:
            along = dot(other.normal, face.normal)
            if other is plate or along * along > (1 - Fraction(1, 10**9)) ** 2 * other.square * face.square:
                continue
            if not self._on(other, seen):
                continue
            free = self._uncovered(other, start, end, Fraction(self.rules.on_plane))
            if free == 1:                                             # level with that plate, but beside it
                continue
            if dot(step, step) <= Fraction(self.rules.short_edge) ** 2:
                if self.look_only:
                    continue
                _refuse("SHORT_JUNCTION_EDGE", f"a side of plate {face.key} lies on the middle plane of plate {other.name} "
                        f"but only {_length(step):.3e} m of it is in the box, too short to understand", key=face.key)
            level = dot(other.normal, step)
            length = dot(step, step) - level * level / other.square   # squared, in the middle plane
            if self.look_only:
                if 2 * free > 1:
                    continue
            elif free * free * length > Fraction(self.rules.uncovered) ** 2:
                _refuse("PARTIAL_JUNCTION", f"a side of plate {face.key} lies on the middle plane of plate {other.name} but "
                        f"{float(free) * math.sqrt(float(length)):.3e} m of its {math.sqrt(float(length)):.3e} m is not on "
                        "that plate", key=face.key)
            found.append((free, other))
        if len(found) > 1:
            if not self.look_only:
                _refuse("AMBIGUOUS_JUNCTION", f"a side of plate {face.key} lies on the middle planes of plates "
                        f"{', '.join(other.name for _free, other in found)}", key=face.key)
            found.sort(key=lambda item: item[0])
        receiver = found[0][1] if found else None
        if receiver is not None:
            out = face.outward(a, b)
            across = dot(out, receiver.normal)
            if across * across < Fraction(self.rules.least_sine) ** 2 * dot(out, out) * receiver.square:
                sine = abs(float(across)) / math.sqrt(float(dot(out, out)) * receiver.square)
                _refuse("SHALLOW_JUNCTION", f"plate {face.key} meets plate {receiver.name} at "
                        f"{math.degrees(math.asin(min(sine, 1.0))):.1f} degrees", key=face.key)
            self.receives[receiver.name].add(plate.name)
        ends = sorted((start, end))
        self.edges.append((face.key, "free" if receiver is None else "attached", receiver and receiver.name, *ends))
        return receiver

    # bodies
    def _far(self, face, a, b, receiver):
        """The half space that ends at the far side of a receiving plate, for a side that ends on it."""
        top, bottom = self._thick(receiver)
        return top if dot(face.outward(a, b), receiver.normal) > 0 else bottom

    def _kind(self, plate, half_space, kind):
        """Top and bottom go before edge, where a plate has both in one plane."""
        if kind != "edge" or (plate.name, half_space) not in self.kinds:
            self.kinds[plate.name, half_space] = kind

    def _bodies(self, plate):
        out = []
        for face in plate.faces:
            thick = self._thick(face)
            for half_space, kind in zip(thick, ("top", "bottom")):
                self._kind(plate, half_space, kind)
            count, points = len(face.points), face.points
            sides = [(points[i], points[(i + 1) % count]) for i in range(count)]
            line = [self._beside(face.outward(a, b), a) for a, b in sides]
            receiver = [self._receiver(plate, face, a, b) for a, b in sides]
            # The rest of a welded side that goes on outside the box, after a corner in it.
            for way in (1, -1):
                for i in range(0, way * 2 * count, way):
                    at, j = receiver[i % count], (i + way) % count
                    if at is not None and receiver[j] is None and self._in_box(*sides[j]) is None and self._on(at, sides[j]):
                        receiver[j] = at
            far = [None if r is None else self._far(face, a, b, r) for (a, b), r in zip(sides, receiver)]
            for half_space in (*line, *(h for h in far if h is not None)):
                self._kind(plate, half_space, "edge")
            attached = [i for i in range(count) if far[i] is not None]
            ends = {}
            for i in attached:
                if (far[i], receiver[i]) not in ends:
                    same = [j for j in attached if (far[j], receiver[j]) == (far[i], receiver[i])]
                    ends[far[i], receiver[i]] = self._past(receiver[i], [(sides[j], line[j]) for j in same], face)
            for part in face.parts:
                body = self.space.common(self.block, [*thick, *self._part_sides(face, part)])
                if body is not None:
                    out += self._ended(plate, body, ends)
            for i in attached:
                a, b = sides[i]
                beyond = (line[i][0], -line[i][1])
                ends = [half_space for way in (-1, 1)
                        for half_space in self._ends_of_strip(face, i, way, receiver, far, line, sides)]
                for half_space in ends:
                    self._kind(plate, half_space, "edge")
                body = self.space.common(self.block, [*thick, beyond, far[i], *ends])
                if body is not None:
                    out.append(body)
        for i, one in enumerate(out):
            for two in out[i + 1:]:
                if self.space.common(one, two) is not None:
                    _refuse("OVERLAPPING_PLATE_PIECES", f"parts of plate {plate.name} overlap where it is taken on into "
                            "another plate", key=plate.name)
        return out

    def _ended(self, plate, body, ends):
        """A part of a plate, as convex bodies, without what lies under the plates that it ends on.

        A thick slanted plate can reach through such a plate also before its middle plane does. There it ends on the far side, like
        the strips. Nothing is taken away beside that plate, or where the middle plane goes on through it. ``ends`` has for each
        far side and plate the half space before the middle plane, and what :meth:`_past` gives."""
        bodies = [body]
        for (far, receiver), (through, before) in ends.items():
            whole, bodies = bodies, []
            for body in whole:
                ending, kept, edges = [body], [], []
                for start, end in through:
                    pieces, ending = ending, []
                    for piece in pieces:
                        ending += [self.space.cut(piece, (plane, -side)) for plane, side in (start, end)]
                        kept.append(self.space.common(piece, (start, end)))
                    ending = [piece for piece in ending if piece is not None]
                    edges += [(plane, -side) for plane, side in (start, end)]
                if through:                                           # between these stretches: only what is before the middle plane ends
                    pieces, ending = ending, []
                    for piece in pieces:
                        line = next((line for line, ends_of in before if self.space.common(piece, ends_of) is not None), before[0][0])
                        ending.append(self.space.cut(piece, line))
                        kept.append(self.space.cut(piece, (line[0], -line[1])))
                        edges.append(line)
                left = [(piece, self._not_under(piece, far, receiver)) for piece in ending if piece is not None]
                if all(rest is None for _piece, rest in left):
                    bodies.append(body)
                    continue
                for piece, rest in left:
                    bodies += [piece] if rest is None else rest
                bodies += [piece for piece in kept if piece is not None]
                # New outer faces: along the sides of that plate, and where the part that ends meets the part that goes on.
                for face in receiver.faces:
                    edges += [self._beside(face.outward(a, b), a) for a, b in zip(face.points, [*face.points[1:], face.points[0]])]
                for plane, side in edges:
                    self._kind(plate, (plane, -side), "edge")
        return bodies

    def _not_under(self, body, far, receiver):
        """What is left of a body without the part under a plate, past its far side; None if nothing is there."""
        beyond = far[0], -far[1]
        under = self.space.cut(body, beyond)
        if under is None:
            return None
        rest, found = [under], False
        for face in receiver.faces:
            for part in face.parts:
                over = self.space.common(self.block, [*self._part_sides(face, part), beyond])
                if over is None:
                    continue
                found = found or self.space.common(under, over.keys()) is not None
                rest = [piece for one in rest for piece in self.space.without(one, over)]
        if not found:
            return None
        near = self.space.cut(body, far)
        return rest if near is None else [near, *rest]

    def _past(self, receiver, ending, face):
        """The stretches along the middle plane of a plate where an outline goes on behind it, beside its sides ``ending`` on that plate,
        each as two half spaces; and for each of these sides the half space before it and the two that hold it between its ends. ``ending``
        has the sides with their half spaces. All planes are those of the sides and the ends of the strips, so nothing is left between them."""
        turn = 1 if dot(face.outward(*ending[0][0]), receiver.normal) > 0 else -1
        along, limit = cross(receiver.normal, face.normal), Fraction(self.rules.on_plane) ** 2 * receiver.square
        found = []
        for part in face.parts:
            points = [face.points[i] for i in part]
            over = [turn * (dot(receiver.normal, p) - receiver.level) for p in points]
            over = [Fraction(0) if value * value <= limit else value for value in over]
            if max(over) <= 0:
                continue
            at = [p for p, value in zip(points, over) if value == 0]
            for p, q, one, two in zip(points, [*points[1:], points[0]], over, [*over[1:], over[0]]):
                if one * two < 0:
                    at.append(tuple(a + one / (one - two) * (b - a) for a, b in zip(p, q)))
            places = [dot(along, p) for p in at]
            if at and min(places) < max(places):
                found.append([(min(places), min(at, key=lambda p: dot(along, p))), (max(places), max(at, key=lambda p: dot(along, p)))])
        through = []
        for start, end in sorted(found, key=lambda pair: (pair[0][0], pair[1][0])):
            if through and start[0] <= through[-1][1][0]:
                through[-1][1] = max(through[-1][1], end, key=lambda place: place[0])
            else:
                through.append([start, end])

        def square(corner, way):
            side = next((side for side, _line in ending if corner in side), ending[0][0])
            return self._square_end(side, corner, way if dot(_minus(side[1], side[0]), along) > 0 else -way)

        return ([(square(a, -1), square(b, 1)) for (_start, a), (_end, b) in through],
                [(line, (self._square_end(side, side[0], -1), self._square_end(side, side[1], 1))) for side, line in ending])

    def _ends_of_strip(self, face, i, way, receiver, far, line, sides):
        """What bounds, at one end, the strip that takes side ``i`` on to the far side of its receiving plate.

        Neighbouring sides on one plate are one straight side with corners in it (here corners that are off the line by more than
        ``straight``). Their strips part at the corners, across the line in which the plates meet, and each stays between the two ends
        of the whole side."""
        ends, last = [], i
        while receiver[j := (last + way) % len(sides)] is receiver[i] and far[j] == far[i] and j != i:
            if last == i:
                along = cross(receiver[i].normal, face.normal)
                if way * dot(along, _minus(sides[i][1], sides[i][0])) < 0:
                    along = tuple(-v for v in along)
                ends.append(self._beside(along, sides[i][0 if way < 0 else 1]))
            last = j
        corner, j = sides[last][0 if way < 0 else 1], (last + way) % len(sides)
        if far[j] is None and self._turn_of(face, last, way, sides) < 0:   # an inner corner: not past it, beside the receiving plate
            ends.append(self._square_end(sides[last], corner, way))
        return [*ends, self._side_of_strip(face, last, corner, way, far, line, sides)]

    def _turn_of(self, face, i, way, sides):
        """Positive if the outline has an outer corner between side ``i`` and the next one, negative if an inner one."""
        j = (i + way) % len(sides)
        one, two = (sides[j], sides[i]) if way < 0 else (sides[i], sides[j])
        return dot(cross(_minus(one[1], one[0]), _minus(two[1], two[0])), face.normal)

    def _square_end(self, side, corner, way):
        """The half space that ends at a corner of a side, square to the side."""
        return self._beside(tuple(way * v for v in _minus(side[1], side[0])), corner)

    def _on(self, plate, points):
        """Whether points lie on the middle plane of a plate."""
        limit = Fraction(self.rules.on_plane) ** 2 * plate.square
        return all((dot(plate.normal, p) - plate.level) ** 2 <= limit for p in points)

    def _side_of_strip(self, face, i, corner, way, far, line, sides):
        """What the next side, or the end of side ``i``, bounds at one end."""
        count = len(sides)
        j = (i + way) % count
        turn = self._turn_of(face, i, way, sides)
        if turn == 0:                                                 # straight on
            return self._square_end(sides[i], corner, way)
        if turn < 0:                                                  # an inner corner: up to the next side, or its strip
            return (line[j][0], -line[j][1]) if far[j] is None or j > i else (far[j][0], -far[j][1])
        if far[j] is not None and j > i:                              # both sides go on: this strip takes the corner
            return far[j]
        return line[j]

    def _no_plate_in_a_side(self):
        cosine = Fraction(self.rules.along_side)
        for plate in self.plates:
            for axis in range(3):
                across = plate.normal[axis]
                if across * across < cosine * cosine * plate.square:
                    continue
                for side, level in zip(SIDES[2 * axis:], (self.low[axis], self.high[axis])):
                    # The middle plane in the box has fractions for corners: no thickness in them.
                    off = min(abs(self.space.points[v][axis][0] - level)
                              for face in plate.faces for loop in face.middle for v in loop)
                    if off * off * plate.square <= (plate.thickness / 2 * across) ** 2:
                        _refuse("PLATE_IN_CUBE_WALL", f"plate {plate.name} lies in the box side {side}, which would cut it "
                                "along its own plane; move the box or change its size", key=plate.name, side=side)

    def _chains(self):
        changed = True
        while changed:
            changed = False
            for got in self.receives.values():
                more = set().union(*(self.receives[name] for name in got)) - got
                if more:
                    got |= more
                    changed = True
        for name, got in self.receives.items():
            if name in got:
                _refuse("JUNCTION_CYCLE", f"plate {name} ends, through other plates or directly, on itself", key=name)

    def _cells(self):
        self.cells = []
        for plate, body in self.pieces:
            parts = [body]
            for other, taken in self.pieces:
                if plate.name in self.receives[other.name]:
                    parts = [cell for part in parts for cell in self.space.without(part, taken)]
            self.cells += [(plate, part) for part in parts]
            if len(self.cells) > MAX_CELLS:
                _refuse("UNION_TOO_COMPLEX", f"the joint has more than {MAX_CELLS} convex parts")
        for i, (one, body) in enumerate(self.cells):
            for two, other in self.cells[i + 1:]:
                if one is not two and self.space.common(body, other) is not None:
                    _refuse("AMBIGUOUS_OVERLAP", f"plates {one.name} and {two.name} overlap, but neither ends on the other",
                            keys=(one.name, two.name))

    # the outside
    def _surfaces(self):
        space = self.space
        on_plane = {}
        for index, (_plate, body) in enumerate(self.cells):
            for (plane, side), facet in space.facets(body):
                on_plane.setdefault(plane, {1: [], -1: []})[side].append((index, facet))
        leader = list(range(len(self.cells)))

        def find(i):
            while leader[i] != i:
                i = leader[i]
            return i

        groups = {}
        for plane, both in sorted(on_plane.items()):
            for side in (1, -1):
                for index, facet in both[side]:
                    rest = [facet]
                    for other, hidden in both[-side]:
                        new = []
                        for piece in rest:
                            left = space.facet_without(plane, piece, hidden)
                            if left is None:
                                new.append(piece)
                            else:
                                leader[find(index)] = find(other)
                                new += left
                        rest = new
                    if rest:
                        plate = self.cells[index][0]
                        side_name = self.sides.get((plane, side))
                        kind = "cut" if side_name else self.kinds.get((plate.name, (plane, side)))
                        if kind is None:
                            _refuse("UNION_INCONSISTENT", f"an outer face of plate {plate.name} is none of its surfaces")
                        groups.setdefault(((plane, side), plate.name, kind, side_name), []).extend(rest)
        self.parts = len({find(i) for i in range(len(self.cells))})

        regions = []
        for (half_space, plate, kind, side), facets in groups.items():
            for loops in space.outlines(half_space, facets):
                # Corners are where the direction changes; the others come from the division into convex parts.
                regions.append((half_space, plate, kind, side, [
                    [step for before, step in zip([loop[-1], *loop], loop) if before[2] != step[2]] for loop in loops]))
        corners = sorted({step[0] for region in regions for loop in region[4] for step in loop})
        self.surfaces = []
        for half_space, plate, kind, side, loops in regions:
            full = []
            for loop in loops:
                ring = []
                for (a, edge, _way), (b, _edge, _next) in zip(loop, [*loop[1:], loop[0]]):
                    ring += [a, *space.between(corners, half_space[0], edge, a, b)[0]]
                full.append(ring)
            normal = space.outward(half_space)
            outer = [ring for ring in full if self._runs_outside(normal, ring)]
            if len(outer) != 1:
                _refuse("UNION_INCONSISTENT", f"a surface of plate {plate} has {len(outer)} outer loops")
            self.surfaces.append((half_space, plate, kind, side, outer + [ring for ring in full if ring is not outer[0]]))
        _closed(self.surfaces)
        cells = [space.volume(body) for _plate, body in self.cells]
        self.volume = sum(v[0] for v in cells), sum(v[1] for v in cells)
        around = space.enclosed((surface[0], surface[4]) for surface in self.surfaces)
        if around[0] > self.volume[1] or around[1] < self.volume[0] or self.volume[0] <= 0:
            _refuse("UNION_INCONSISTENT", "the surfaces hold another volume than the cells")

    def _runs_outside(self, normal, ring):
        low, high = self.space.turned_area(normal, [ring])
        if low <= 0 <= high:
            _refuse("UNDECIDED", "which loop of a surface is the outer one is not decided")
        return low > 0

    def refuse_surfaces_along(self, low, high, reach):
        """No surface of the plates themselves along a side of the real box, just inside it or outside."""
        cosine = Fraction(self.rules.along_side)
        for half_space, plate, kind, _side, loops in self.surfaces:
            if kind == "cut":
                continue
            normal = self.space.outward(half_space)
            for axis in range(3):
                if normal[axis] ** 2 < cosine * cosine * dot(normal, normal):
                    continue
                end = 1 if normal[axis] > 0 else -1
                level = (high if end > 0 else low)[axis]
                limit = self.numbers.plain(reach[axis] - end * level)
                if any(self.numbers.sign(tuple(end * c + m for c, m in zip(self.space.points[v][axis], limit))) >= 0
                       for v in loops[0]):
                    side = SIDES[2 * axis + (end > 0)]
                    _refuse("SURFACE_ALONG_CUBE_WALL", f"plate {plate} ends or has its face along the box side {side}, within "
                            f"{float(reach[axis]):.1e} m of it: it would be taken for a cut; move the box or change its size",
                            key=plate, side=side)

    def _corner_to_corner(self, surfaces, place):
        corners = sorted({v for *_rest, loops in surfaces for loop in loops for v in loop})
        points = np.array([place[v] for v in corners])
        for _half_space, plate, _kind, _side, loops in surfaces:
            for loop in loops:
                for a, b in zip(loop, [*loop[1:], loop[0]]):
                    start, step = np.array(place[a]), np.subtract(place[b], place[a])
                    at = (points - start) @ step / (step @ step)
                    off = np.linalg.norm(points - start - at[:, None] * step, axis=1)
                    if np.any((off <= self.rules.same_coordinate) & (at > 0) & (at < 1) & ~np.isin(corners, (a, b))):
                        _refuse("UNDECIDED", f"a corner lies on a side of a surface of plate {plate}, but only up to rounding")

    # the answer
    def _without_slivers(self, order, place):
        """Corners closer than the rule for equal coordinates become one. Plates that are flush but turned to no axis have ends
        that differ by rounding; this takes out the strips, far narrower than the rule, that are left between them. ``slack`` is
        the most that a corner of a plate was moved by it. As for coordinates, all corners of a group must be that close to each other."""
        space = self.space
        near, one, groups = self.rules.same_coordinate, {v: v for v in order}, {v: [v] for v in order}
        for i, v in enumerate(order):
            for w in order[i + 1:]:                                   # in order of their first coordinate
                if place[w][0] - place[v][0] > near:
                    break
                if math.dist(place[v], place[w]) <= near and one[v] != one[w]:
                    first, second = sorted((one[v], one[w]), key=lambda u: (place[u], space.points[u]))
                    for u in groups[second]:
                        one[u] = first
                    groups[first] += groups.pop(second)
        for group in groups.values():
            if any(math.dist(place[v], place[w]) > near for i, v in enumerate(group) for w in group[i + 1:]):
                _refuse("UNDECIDED", f"{len(group)} corners of the body at {place[group[0]]} are each within 1e-10 m of the next one "
                        "but not all of them of each other: one corner or several?")
        kept = [v for v in order if one[v] == v]
        self.slack, self.met = defaultdict(float), set()              # and the corners that others became
        for plate, loops in [*((s[1], s[4]) for s in self.surfaces), *((c.name, b.values()) for c, b in self.cells)]:
            for v in {v for loop in loops for v in loop if one[v] != v}:
                # From the exact corners, upward; the places are rounded.
                steps = [_squared(self.numbers.interval(tuple(a - b for a, b in zip(p, q))))
                         for p, q in zip(space.points[v], space.points[one[v]])]
                self.slack[plate] = max(self.slack[plate], math.nextafter(math.sqrt(float_bounds((0, sum(steps)))[1]), math.inf))
                self.met.add(one[v])
        if len(kept) == len(order):
            return self.surfaces, [(plate, list(body.values())) for plate, body in self.cells], order
        surfaces = []
        for half_space, plate, kind, side, loops in self.surfaces:
            loops = [_reduced([one[v] for v in loop]) for loop in loops]
            if loops[0]:
                surfaces.append((half_space, plate, kind, side, [loop for loop in loops if loop]))
            elif any(loops):
                _refuse("UNDECIDED", f"a surface of plate {plate} has corners too close together")
        cells = []
        for plate, body in self.cells:
            loops = [loop for loop in (_reduced([one[v] for v in loop]) for loop in body.values()) if loop]
            if len(loops) >= 4:                                       # else it is flat now
                cells.append((plate, loops))
        _closed(surfaces)
        self._corner_to_corner(surfaces, place)
        left = {v for *_rest, loops in surfaces for loop in loops for v in loop}
        left |= {v for _plate, loops in cells for loop in loops for v in loop}
        return surfaces, cells, [v for v in kept if v in left]

    def _volume_bounds(self, surfaces, points):
        """Bounds that hold for the body before and after corners were made one: a closed surface whose corners move by
        ``off`` encloses at most ``off`` times its area more or less, and that area grows by less than what is added here."""
        low, high = float_bounds(self.volume)
        off = max(self.slack.values(), default=0.0)
        if off:
            loops = [points[list(loop)] for s in surfaces for loop in s.loops]
            around = sum(float(np.linalg.norm(loop - np.roll(loop, 1, axis=0), axis=1).sum()) for loop in loops)
            wide = 1.01 * off * (sum(s.area[1] for s in surfaces) + 4 * off * around + 16 * off * off * sum(map(len, loops)))
            low, high = math.nextafter(low - wide, -math.inf), math.nextafter(high + wide, math.inf)
        return low, high

    def result(self, box):
        space, nearest = self.space, self.numbers.nearest
        used = {v for *_rest, loops in self.surfaces for ring in loops for v in ring}
        used |= {v for _plate, body in self.cells for loop in body.values() for v in loop}
        place = {v: tuple(nearest(c) for c in space.points[v]) for v in used}
        order = sorted(used, key=lambda v: (place[v], space.points[v]))
        surfaces, cells, order = self._without_slivers(order, place)
        number = {v: i for i, v in enumerate(order)}
        points = np.array([place[v] for v in order], dtype=np.float64)
        points = np.frombuffer(points.tobytes(), dtype=np.float64).reshape(-1, 3)

        def ring(loop):
            loop = [number[v] for v in loop]
            first = loop.index(min(loop))
            return tuple(loop[first:] + loop[:first])

        def unit(vector):
            largest = max(map(abs, vector))
            short = [float(Fraction(v, largest)) for v in vector]
            return tuple(v / math.hypot(*short) + 0.0 for v in short)

        found, surfaces = surfaces, []
        for half_space, plate, kind, side, loops in found:
            area = float_bounds(space.area(half_space, loops))
            if any(v in self.met for loop in loops for v in loop):
                # For the surface before and after: with corners moved by ``off`` it changes by less than ``off`` times its outline.
                off = max(self.slack.values())
                around = sum(math.dist(place[a], place[b]) for loop in loops for a, b in zip(loop, [*loop[1:], loop[0]]))
                wide = 1.01 * off * (around + 4 * off * sum(map(len, loops)))
                area = math.nextafter(area[0] - wide, -math.inf), math.nextafter(area[1] + wide, math.inf)
            loops = [ring(loop) for loop in loops]
            surfaces.append(PlateSurface(plate, kind, side, unit(space.outward(half_space)),
                                         (loops[0], *sorted(loops[1:])), area))
        surfaces.sort(key=lambda s: (s.plate, ("top", "bottom", "edge", "cut").index(s.kind), s.side or "", s.loops))
        cells = sorted((PlateCell(plate.name, tuple(sorted(ring(loop) for loop in loops)))
                        for plate, loops in cells), key=lambda c: (c.plate, c.faces))
        plates = tuple(JoinedPlate(p.name, tuple(f.key for f in p.faces), p.group, float(p.thickness), unit(p.normal),
                                   # A little more than the sum, so that its rounding cannot make it less than the real move.
                                   (max(f.moved for f in p.faces) + self.slack[p.name]) * (1 + 4e-15)) for p in self.plates)
        edges = tuple(PlateEdge(key, kind, receiver, *(tuple(float(c) + 0.0 for c in p) for p in ends))
                      for key, kind, receiver, *ends in sorted(self.edges, key=lambda e: (e[0], e[3], e[4])))
        receives = tuple(sorted((name, other) for name, got in self.receives.items() for other in got))
        box = JoinBox(*(tuple(float(v) + 0.0 for v in part) for part in (box.center, box.half_sizes)))
        facts = [SIGNATURE_VERSION, _exactly([box.center, box.half_sizes, *(getattr(self.rules, rule.name) for rule in fields(self.rules))]),
                 [[p.name, p.keys, p.group, _exactly(p.thickness)] for p in plates],
                 [[s.plate, s.kind, s.side, [_exactly(points[list(loop)].tolist()) for loop in s.loops]] for s in surfaces],
                 [[e.key, e.kind, e.receiver, _exactly([e.start, e.end])] for e in edges], receives, self.parts]
        signature = hashlib.sha256(json.dumps(facts, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
        return JoinedPlates(box, self.rules, plates, points, tuple(cells), tuple(surfaces), self._volume_bounds(surfaces, points),
                            edges, receives, self.parts, signature)


def _closed(surfaces):
    steps = Counter((a, b) for *_rest, loops in surfaces for ring in loops for a, b in zip(ring, [*ring[1:], ring[0]]))
    if any(steps[b, a] != count for (a, b), count in steps.items()):
        _refuse("UNION_INCONSISTENT", "the surfaces do not close the body")


def _reduced(loop):
    """A loop without repeated corners and without steps straight back; empty when nothing is left."""
    out = list(loop)
    i = 0
    while len(out) >= 3 and i < len(out):
        if out[i] == out[i - 1]:
            del out[i]
            i = 0
        elif out[i - 1] == out[(i + 1) % len(out)]:
            del out[i]
            i = 0
        else:
            i += 1
    return out if len(out) >= 3 else []


def _exactly(value):
    return float(value).hex() if isinstance(value, (int, float)) else [_exactly(v) for v in value]
