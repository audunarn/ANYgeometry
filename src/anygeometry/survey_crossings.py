"""Crossings that only :func:`~anygeometry.survey_intersections` shows; no planner uses this.

* a warped four-point plate and a flat plate, in closed form;
* a warped four-point plate and a straight beam, in closed form;
* a NURBS face and a flat plate, by the section of the whole patch (``plane_nurbs``).

A plate counts only if the surface that the model states for it is the one of its outline, up to rounding (``stated_elsewhere``);
the survey names the others without a calculation.

They are approximate: calculated in floating point, for display, without a proof that nothing is missing. The survey names
every such pair in ``approximate``. Only :func:`certainly_apart` and :func:`only_joined` leave a pair unnamed, by the signs
of a few distances with a generous margin, and a beam that is an edge of a warped plate in the model is not named (:func:`leaves_its_side`). The rule for what
is shown: every place is within ``CERTAIN`` of the size of the warped or NURBS face of both parts, plus two length tolerances and the rounding of
the coordinates. What is found is checked at some points, and proved between them (:func:`_stays`): a line that is not on both surfaces and
inside both outlines is dropped, and the pair is refused. An overflow, a division by zero or a NaN is a refusal as well.
``poll`` ends a calculation by an error of its own.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from functools import wraps
import math
from typing import NamedTuple

import numpy as np

from .errors import GeometryError

APPROXIMATE = "calculated for display only; a short line or a contact may be missing"
#: The margin of "certainly apart", and how far a line or point may be off, as a part of the size of the pair.
MARGIN = 1e-6
#: What is drawn is checked to this part of the margin, plus two tolerances. The rounding errors are far below it, and it finds a
#: line over a small hole.
CLOSE = .01
UNSURE = "almost parallel: rounding decides where they cross"
_KNOTS = (0., 0., 0., 1., 1., 1.)
_PIECES = 4096
_TABLE = 200_000
#: What the rounding of coordinates, and of a plane through such points, makes of a height: a part of the largest coordinate.
ROUNDING = 2. ** -50
#: The rule for what is shown: this close to both parts, as a part of the size of the face; no eye sees that. Half of it is for the chords
#: that stand for a curved side of a NURBS face (samples between its knots make it ``MARGIN``). ``_stays`` proves it for each line, from end to
#: end. As a precaution, a line that moves farther when the plates are moved by the rounding of their coordinates is refused; that does not
#: find every such line.
CERTAIN = 1e-4


def _guarded(function):
    """Overflow and invalid operations raise an ArithmeticError, which the survey takes as a refusal."""
    @wraps(function)
    def wrapped(*given, **named):
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            return function(*given, **named)
    return wrapped


# --- pairs that need no name -----------------------------------------------------------------------------------

def pair_margin(box, other, tolerance):
    """The margin for two boxes, or for a box and arrays of them: far above the rounding errors of their coordinates."""
    with np.errstate(over="ignore", invalid="ignore"):
        size = sum(np.linalg.norm(np.subtract(high, low), axis=-1) for low, high in (box, other))
        return MARGIN * size + tolerance + 1e-12 * np.maximum(np.max(np.abs(box)), np.max(np.abs(other), axis=(0, -1)))


def boxes_apart(box, other, margin):
    """NaN is never apart, and a box without a finite size has no finite margin."""
    margin = np.asarray(margin)[..., None]
    with np.errstate(over="ignore", invalid="ignore"):
        return np.any((np.subtract(box[0], other[1]) > margin) | (np.subtract(other[0], box[1]) > margin), axis=-1)


# In floating point a small distance can be lost: beside a shared edge, or for a warped plate that is almost parallel to a flat one, the
# last digit of a coordinate decides. So the planes that a model states, and distances that are compared with rounding, are exact here.

def _whole(values):
    """Floating-point numbers as whole numbers times one power of two: an array of Python integers, and the exponent."""
    parts, powers = np.frexp(np.asarray(values, dtype=float))
    least = int(np.min(powers))
    whole = [int(part) << power - least for part, power in zip(np.ldexp(parts, 53).ravel().tolist(), powers.ravel().tolist())]
    return np.array(whole, dtype=object).reshape(powers.shape), least - 53


def _rounded(value, power=0):
    """An exact number times a power of two, rounded once; infinite if it is too large."""
    try:
        return float(value * Fraction(2) ** power)
    except OverflowError:
        return math.copysign(math.inf, value)


class _ExactPlane(NamedTuple):
    """A plane through a point; the ``normal`` are whole numbers of any length."""
    origin: np.ndarray
    normal: np.ndarray

    @classmethod
    def of(cls, plane):
        """The plane that a ``Plane`` is by its origin and vectors: its normal is rounded."""
        (one, two), _ = _whole((plane.u_vector, plane.v_vector))
        return cls(plane.origin, np.array([one[k - 2] * two[k - 1] - one[k - 1] * two[k - 2] for k in range(3)], dtype=object))

    def heights(self, points):
        """The heights of points in whole numbers, in a unit of their own, and ``unit`` for :meth:`distance`."""
        points, unit = _whole(np.vstack((self.origin, np.asarray(points, dtype=float).reshape(-1, 3))))
        return (points[1:] - points[0]) @ self.normal, unit

    def distance(self, height, unit):
        size = max(map(abs, self.normal))        # the squares could be too large for floating point
        return _rounded(Fraction(height, size), unit) / math.sqrt(sum((along / size) ** 2 for along in self.normal))

    def off(self, points):
        """How far the farthest of some points is from the plane."""
        heights, unit = self.heights(points)
        return self.distance(max(map(abs, heights)), unit)

    def beside(self, points):
        """The nearest points of the plane."""
        heights, unit = self.heights(points)
        square = sum(along * along for along in self.normal)
        return np.array([[_rounded(Fraction(value) - Fraction(height * along, square) * Fraction(2) ** unit)
                          for value, along in zip(point, self.normal)] for point, height in zip(points.tolist(), heights)])


def _firm(plane, exact, coordinate):
    """The plane, or if its vectors are so close to parallel that rounding could turn it by more than 1e-10, the same one with vectors
    at right angles: by the normal of the ``exact`` one. ``coordinate`` is the largest one that the vectors are differences of."""
    across = float(np.linalg.norm(np.cross(plane.u_vector, plane.v_vector)) / np.linalg.norm(plane.u_vector))
    if 2. ** -52 * coordinate <= 1e-10 * across:
        return plane
    size = max(map(abs, exact.normal))
    return replace(plane, v_vector=np.cross([float(Fraction(along, size)) for along in exact.normal], plane.u_vector))


@_guarded
def fitted_plane(domain, stated=False):
    """The plane of a flat plate by three points of its outline that are far apart, and how far the outline is from it. The vectors
    of ``domain.support`` can be short or almost parallel, and tell little of the plane then. If it is the ``stated`` surface of the
    plate, the plane is that one: by the points of it that are nearest to those three."""
    from .surfaces import Plane
    points = np.concatenate([path.curve.evaluate(np.linspace(0., 1., 9)) for loop in domain.boundaries for path in loop])
    offsets = points - points[0]
    scale = 2. ** -math.frexp(float(np.max(np.abs(offsets))))[1]                             # exact, and no overflow
    offsets, coordinate = offsets * scale, float(np.max(np.abs(points))) * scale
    first = offsets[np.argmax(np.sum(offsets ** 2, axis=1))]
    second = offsets[np.argmax(np.sum(np.cross(first, offsets) ** 2, axis=1))]
    if not stated:
        plane = Plane(points[0], first, second)
        plane = _firm(plane, _ExactPlane.of(plane), coordinate)
        return plane, _farthest(domain, plane)
    exact = _ExactPlane.of(domain.support)
    three = points[[0, *(int(np.argmax(np.all(offsets == offset, axis=1))) for offset in (first, second))]]
    three = exact.beside(three)
    plane = _firm(Plane(three[0], (three[1] - three[0]) * scale, (three[2] - three[0]) * scale), exact, coordinate)
    return plane, _farthest(domain, exact)


def _straight_corners(domain):
    """The corners of a plate with straight sides, or None."""
    from .arrangement_geometry import LinePath
    curves = [path.curve for loop in domain.boundaries for path in loop]
    return [curve.start for curve in curves] if all(type(curve) is LinePath for curve in curves) else None


def _farthest(domain, plane):
    """How far the outline of a flat plate is from a plane, or more: also between samples no part of it is farther. The plane can be
    an exact one."""
    from .arrangement_geometry import EllipticArc, LinePath
    points, most = [], 0.
    for curve in (path.curve for loop in domain.boundaries for path in loop):
        if isinstance(curve, LinePath):
            points += [curve.start, curve.end]
        elif isinstance(curve, EllipticArc):             # its height is a + b cos + c sin: farthest at an end or at two angles
            level, (across, up) = _heights((curve.center,), plane)[0], _heights((curve.u_vector, curve.v_vector), plane, True)
            top, sweep = math.atan2(up, across) - curve.start_angle, curve.sweep_angle
            places = [(math.copysign(1., sweep) * top % math.pi + k * math.pi) / abs(sweep) for k in range(3)]
            angles = curve.start_angle + sweep * np.array([0., 1., *(min(1., place) for place in places)])
            most = max(most, float(np.max(np.abs(level + across * np.cos(angles) + up * np.sin(angles))))
                       + 2. ** -50 * float(abs(level) + abs(across) + abs(up)))                  # large ones can cancel
        elif getattr(curve, "controls", None) is not None:                                   # the curve is in their hull
            points += curve.controls
        else:
            points += _around(curve)
    return max(most, float(np.max(np.abs(_heights(points, plane))))) if points else most


def _around(curve):
    """Points with the curve in their hull."""
    from .surfaces import Plane
    boxes = [np.array(curve.bounds(k / 16, (k + 1) / 16)) for k in range(16)]
    corners = np.array([[box[i, 0], box[j, 1], box[k, 2]] for box in boxes for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    if getattr(curve, "plane_record", None) is not None:                                     # it is in this plane
        plane = Plane(*curve.plane_record)
        corners = _ExactPlane.of(plane).beside(corners)
    return corners.tolist()


def _offset(function):
    """A distance that is never too small: what cannot be calculated is far."""
    @wraps(function)
    def wrapped(*given):
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                off = function(*given)
        except (GeometryError, ValueError, ArithmeticError):
            return 1e300
        return off if off < 1e300 else 1e300                 # also for a nan
    return wrapped


@_offset
def plane_offset(domain):
    """How far the outline of a flat plate is from the plane that the model states for it: they need not agree exactly."""
    return _farthest(domain, _ExactPlane.of(domain.support))


@_offset
def trim_rounding(domain, box):
    """How far the rounding of a place in the parameters of a stated plane can move it in space: far, if the vectors are long and almost
    parallel. The model takes such a place for inside the outline. (Its slack of 1e-10 of the vectors is no part of the plate.)"""
    plane, lengths = domain.support, [float(np.linalg.norm(vector)) for vector in (domain.support.u_vector, domain.support.v_vector)]
    across = float(np.linalg.norm(np.cross(plane.u_vector / lengths[0], plane.v_vector / lengths[1])))
    return 2. ** -50 * float(np.linalg.norm(np.abs(box).max(axis=0) + np.abs(plane.origin))) / across


def _coons(surface):
    """The corners of a Coons surface with sides of its own, and how far it can be from the plain (bilinear) surface through them in each
    coordinate: no farther than a side of one pair and a side of the other are from their chords, together. The sides need not meet
    exactly; the corners are those of the bottom and the top."""
    (a, b), (d, c) = surface.bottom[[0, -1]], surface.top[[0, -1]]
    bent = [_bent(side, *ends) for side, ends in (
        (surface.bottom, (a, b)), (surface.top, (d, c)), (surface.left, (a, d)), (surface.right, (b, c)))]
    return np.array((a, b, c, d)), np.maximum(*bent[:2]) + np.maximum(*bent[2:])


def _bent(side, start, end):
    """How far points are from even places on a chord, in each coordinate. A rounded place can have the same rounding as the point,
    which hides the distance."""
    points, unit = _whole(np.vstack((start, end, side)))
    last = len(side) - 1
    along = np.arange(last + 1).astype(object)[:, None]
    off = np.abs(points[2:] * last - points[0] * (last - along) - points[1] * along)
    return np.array([_rounded(Fraction(most, last), unit) for most in np.max(off, axis=0)])


@_offset
def sides_offset(domain, surface):
    """The same for a flat plate with a Coons surface that has sides of its own. Such a surface fills its outline and no more only if it
    is a plain one with four corners that are convex: uneven points on a side, or a corner that points inwards, fold it over the
    outline. This is zero up to rounding only then, and if the four sides are the outline."""
    from .arrangement_geometry import LinePath
    if any(type(path.curve) is not LinePath for path in domain.boundaries[0]):
        return 1e300                             # the sides of the surface are straight between their points
    (corners, room), outline = _coons(surface), np.array([path.curve.start for path in domain.boundaries[0]])
    corners, outline = corners - corners[0], outline - corners[0]            # places between them are rounded less then
    side = int(np.argmin(_distance(corners[0], outline, np.roll(outline, -1, axis=0))))
    outline = np.roll(outline, -side, axis=0)
    first = _nearest(corners[0], *outline[:2])   # both go around from here
    ways = [_around_from(first, points) for points in (np.roll(outline, -1, axis=0), np.roll(outline[::-1], 1, axis=0))]
    normal, chords = np.cross(corners[2] - corners[0], corners[3] - corners[1]), np.roll(corners, -1, axis=0) - np.roll(corners, 1, axis=0)
    outwards = np.cross(chords, normal / np.linalg.norm(normal))
    out = np.sum((corners - np.roll(corners, 1, axis=0)) * outwards, axis=1) / np.linalg.norm(outwards, axis=1)
    return (min(_way_offset(_around_from(corners[0], corners[1:]), way) for way in ways) + fitted_plane(domain)[1]
            + 2. ** -51 * float(np.max(np.abs(outline)))                     # the differences from the corner are rounded
            + float(np.linalg.norm(room)) + max(0., -float(np.min(out))))


def _around_from(first, points):
    """The points of a closed way from ``first``, and the length to each of them."""
    points = np.concatenate((first[None], points, first[None]))
    return points, np.concatenate(((0.,), np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))


def _way_offset(way, other):
    """How far two ways are from each other after the same length: farthest at a point of one of them."""
    lengths = np.concatenate((way[1], other[1]))
    one, two = (np.stack([np.interp(lengths, along, points[:, axis]) for axis in range(3)], axis=1) for points, along in (way, other))
    return float(np.max(np.linalg.norm(one - two, axis=1))) + abs(way[1][-1] - other[1][-1])


@_offset
def warped_offset(ring, surface):
    """How far the corners ``ring`` of a warped plate are from those of the surface that the model states: between two such surfaces,
    corners are farthest from each other. The corners of ``surface`` may have another order."""
    own, room = _coons(surface)
    return float(np.linalg.norm(room)) + min(
        float(np.max(np.linalg.norm(np.roll(some, k, axis=0) - ring, axis=1))) for some in (own, own[::-1]) for k in range(4))


def stated_elsewhere(box, off, tolerance, own=False):
    """Whether a stated surface that is ``off`` from the outline of its plate is another one: more than the rounding of coordinates, or
    than a tenth of the tolerance, which is less than that far from the origin. Lines are those of a stated plane itself, but of the
    outline if the surface has sides of its ``own``: for them it is no more than the rounding of a few dozen moves."""
    return not off <= min((2. ** -46 if own else 1e-12) * float(np.max(np.abs(box))), .1 * tolerance)


def coons_box(surface):
    """A box around a Coons surface with sides of its own, also where it is evaluated in floating point."""
    with np.errstate(over="ignore", invalid="ignore"):
        corners, room = _coons(surface)
        room = room + 2. ** -48 * (room + np.max(np.abs(corners), axis=0))
        return np.min(corners, axis=0) - room, np.max(corners, axis=0) + room


def _heights(points, plane, vectors=False):
    """The heights of points above a plane, or those of the ends of ``vectors`` above their starts."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if isinstance(plane, _ExactPlane):
        heights, unit = (plane._replace(origin=np.zeros(3)) if vectors else plane).heights(points)
        return np.array([plane.distance(height, unit) for height in heights])
    with np.errstate(over="ignore", invalid="ignore"):
        return (points if vectors else points - plane.origin) @ plane.normal


def shown_within(margin, tolerance):
    """How far a point of a line that is drawn may be from the two plates."""
    return margin * CLOSE + 2 * tolerance


def _one_side(heights, margin):
    return bool(np.all(heights > margin) or np.all(heights < -margin))


def certainly_apart(points, plane, box, other, tolerance, off=0.):
    """Whether a surface in the hull of ``points`` and a flat plate have boxes that do not meet, or all of the surface is on one side
    of the plate. ``off`` is how far they can be from the ``points`` and the ``plane``, together."""
    margin = pair_margin(box, other, tolerance)
    return bool(boxes_apart(box, other, margin)) or _one_side(
        _heights(points, plane), margin + off + 1e-12 * float(np.max(np.abs(plane.origin))))


def _nearest(points, start, end, seen=1.):
    """The places of a segment that are nearest to points, or are so where only the coordinates in ``seen`` count."""
    along = end - start
    at = np.sum((points - start) * along * seen, axis=-1) / np.maximum(np.sum(along * along * seen, axis=-1), 1e-300)
    return start + np.clip(at, 0., 1.)[..., None] * along


def _distance(points, start, end):
    """The distances of points from a segment."""
    return np.linalg.norm(points - _nearest(points, start, end), axis=-1)


def _gaps(first, last, start, end, ends):
    """The distances of segments, in rows, from others, in columns; 0 where they cross. ``ends`` are those of the ends of the rows."""
    sides = np.minimum(*(_distance(corner[:, None], first, last).T for corner in (start, end)))
    left = lambda a, b, c: (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]) > 0
    first, last = first[:, None], last[:, None]
    crossed = (left(first, last, start) != left(first, last, end)) & (left(start, end, first) != left(start, end, last))
    return np.where(crossed, 0., np.minimum(np.minimum(*ends), sides))


def patch_joints(domain, loop):
    """The corners and sides of a NURBS face that are exactly a corner or a side of its net of control points, by their parameters:
    ``("vertex" or "edge", id)`` -> index in the net. ``loop`` are the edges of its outline, each with its first and last vertex."""
    from .nurbs import CurveOnSurface
    surface, joints = domain.support, {}
    index = [{float(at): k for at, value in enumerate(span) for k in (0, -1) if value == knots[k]}
             for span, knots in ((surface.u_range, surface.knots_u), (surface.v_range, surface.knots_v))]
    for (edge, *vertices), path in zip(loop, domain.boundaries[0]):
        pcurve = getattr(path.curve, "pcurve", None)
        if path.source_edge != edge or pcurve is None or path.curve != CurveOnSurface(surface, pcurve):
            continue
        ends = {pcurve.knots[k]: tuple(axis.get(at) for axis, at in zip(index, pcurve.controls[k])) for k in (0, -1)}
        places = [ends.get(at, (None,)) for at in pcurve.domain]
        joints.update({("vertex", vertex): place for vertex, place in zip(vertices, places) if None not in place})
        for axis in (0, 1):
            if None not in places[0] + places[1] and len({control[axis] for control in pcurve.controls}) == 1:
                joints["edge", edge] = (places[0][0], slice(None)) if axis == 0 else (slice(None), places[0][1])
    return joints


def exact_plate(domain, plane, stated, surface):
    """The plane of a flat plate for :func:`only_joined`, and how far the plate can be from it: ``stated`` by the model, or else ``plane``,
    which has rounding errors; they are in the distance. ``surface`` is what the model states, if anything."""
    from .surfaces import CoonsSurface
    if stated:
        return _ExactPlane.of(domain.support), 0.
    plate, points, room = _ExactPlane.of(plane), _straight_corners(domain), 0.
    if points is None:
        return plate, _farthest(domain, plane) + 1e-14 * max(
            float(np.max(np.abs(path.curve.bounds()))) for loop in domain.boundaries for path in loop)
    if isinstance(surface, CoonsSurface) and surface.has_boundaries:
        corners, room = _coons(surface)
        points, room = [*points, *corners], float(np.linalg.norm(room))
    return plate, plate.off(points) + room


def only_joined(net, outlines, margin, tolerance, plate, beside):
    """Whether two plates have one corner, or one edge with its ends, in common in the model, and meet nowhere else: that is a corner
    or a side of the ``net`` of control points of the first, and all the rest of the net is on one side of the plane. ``outlines``
    are ``(edge -> its vertices, vertex -> position, joints)``, with the joints of ``patch_joints``.

    A point of the surface is between one of the joint and one of the rest. It is beyond the plane only if it is no farther than a
    part ``below / rest`` of the way from the joint, and that must be less than a tenth of the tolerance. ``plate()`` is
    :func:`exact_plate`, and the surface can be ``beside`` its net."""
    (edges, corners, joints), (others, more, _) = outlines
    shared, common = edges.keys() & others.keys(), corners.keys() & more.keys()
    if not (len(common) == 1 and not shared or len(shared) == 1 and set(edges[min(shared)]) == common):
        return False
    place = joints.get(("edge", min(shared)) if shared else ("vertex", min(common)))
    if place is None:
        return False
    net = np.asarray(net, dtype=float)
    joint = np.zeros(net.shape[:2], dtype=bool)
    joint[place] = True
    plane, off = plate()
    off += beside
    heights, unit = plane.heights(net[~joint])
    least, most = min(heights), max(heights)
    if least <= 0 <= most:
        return False
    rest = plane.distance(min(abs(least), abs(most)), unit) - off
    below = plane.off(net[joint]) + off
    return rest > margin and below * float(np.linalg.norm(np.ptp(net, axis=(0, 1)))) <= .1 * tolerance * rest


def on_joint(curve, outlines, tolerance):
    """Whether a line runs along an edge that both have in the model."""
    (edges, corners, _), (others, *_) = outlines
    points = curve.evaluate(np.linspace(0., 1., 5))
    return any(np.max(_distance(points, *np.array([corners[vertex] for vertex in edges[edge]]))) <= tolerance
               for edge in edges.keys() & others.keys())


# --- the outline of a plate ------------------------------------------------------------------------------------

_IMAGES = np.array(((1, 1), (1, -1), (-1, 1), (-1, -1)))[:, None]


class _Arc(NamedTuple):
    """A round side: ``inverse`` makes a circle of radius 1 of its ellipse, whose box is ``centre`` -+ ``reach`` and whose half axes
    are the rows of ``axes`` with the ``sizes``, the long one first. On the circle the side is ``half`` to both sides of the angle
    ``middle``."""
    centre: np.ndarray
    inverse: np.ndarray
    sense: float
    reach: np.ndarray
    axes: np.ndarray
    sizes: tuple
    middle: float
    half: float

    @classmethod
    def of(cls, centre, vectors, sense, first, last):
        """``vectors`` are the columns that the cosine and the sine of an angle belong to."""
        inverse = np.linalg.inv(vectors)
        _, sizes, axes = np.linalg.svd(inverse)
        return cls(centre, inverse, sense, np.linalg.norm(vectors, axis=1), axes[::-1], tuple((1 / sizes[::-1]).tolist()),
                   (first + last) / 2, abs(last - first) / 2)


class _Outline:
    """Closed loops in a plane, the first around the others: ``sides`` are ``(loop, start, end, arc)`` with ``arc`` None for a
    straight side. What is within ``slack`` of a side is on it."""

    def __init__(self, sides, slack):
        straight, self.arcs = ([side for side in sides if (side[3] is None) == plain] for plain in (True, False))
        self.slack = slack
        (self.start, self.end), self.ends = ([np.array([side[k] for side in some]).reshape(-1, 2) for k in (1, 2)]
                                             for some in (straight, self.arcs))
        self.loops, self.round = (np.array([[side[0] == loop for side in some] for loop in range(1 + max(side[0] for side in sides))],
                                           dtype=float) for some in (straight, self.arcs))
        self.boxes = [np.array([arc.centre + sign * arc.reach for *_, arc in self.arcs]).reshape(-1, 2) for sign in (-1, 1)]
        self.along = (self.end - self.start) / np.linalg.norm(self.end - self.start, axis=1)[:, None]
        self.sides, self.straightened = sides, {}

    @staticmethod
    def _chain(side, count):
        """The ends of ``count`` chords of a round side, in its direction."""
        _, start, _, arc = side
        angles = arc.middle + arc.half * np.linspace(-1., 1., count + 1)
        points = arc.centre + np.stack((np.cos(angles), np.sin(angles)), axis=1) @ np.linalg.inv(arc.inverse).T
        return points if np.linalg.norm(points[0] - start) <= np.linalg.norm(points[-1] - start) else points[::-1]

    def _straight(self, off):
        """This outline with chords instead of the round sides, not farther than ``off`` from them; and how far they are."""
        if not self.arcs:
            return self, 0.
        if off not in self.straightened:
            sides = []
            for loop, start, end, arc in self.sides:
                chain = [start, end]
                if arc is not None:
                    count = math.ceil(arc.half / math.sqrt(2 * off / arc.sizes[0]))
                    if count > _PIECES:
                        raise GeometryError("a round side has too many chords")
                    chain = [start, *self._chain((loop, start, end, arc), count)[1:-1], end]
                sides += [(loop, one, two, None) for one, two in zip(chain, chain[1:])]
            self.straightened[off] = _Outline(sides, self.slack)
        return self.straightened[off], off

    @staticmethod
    def _from_arc(points, side):
        """How far points are from a round side: from an end of it, or the nearest place of its ellipse if the side has that."""
        _, start, end, arc = side
        places = points - arc.centre
        nearest = _nearest_of_ellipse(places @ arc.axes.T, *arc.sizes) * _IMAGES @ arc.axes
        x, y = np.moveaxis(nearest @ arc.inverse.T, -1, 0)
        there = np.abs(np.remainder(np.arctan2(y, x) - arc.middle + math.pi, math.tau) - math.pi) <= arc.half
        return np.min([*np.where(there, np.linalg.norm(places - nearest, axis=-1), np.inf),
                       *(np.linalg.norm(points - item, axis=1) for item in (start, end))], axis=0)

    def stays(self, points, bent, room):
        """Whether pieces of a curve are nowhere farther than ``room`` from what is inside: 1 if that is certain, -1 if not even at the
        ``points`` of the piece, else 0. The points of each piece are in a row. Between two of them it is not farther than ``4 t (1 - t) bent`` from
        their chord, at the part t of it: this comes from a bound of its second derivative. It is as near as ``room`` if both ends of the
        chord are near the same side; if they are near and it is short; or if the middle of the chord is inside, and no side is as close to
        the chord as the piece can be there, but for so little at its ends."""
        outline, off = self._straight(room / 8)
        size = max(1, _TABLE // (points.shape[1] * len(outline.start)))                # a table of all points and all sides can be too large
        if len(points) > size:
            return np.concatenate([self.stays(points[k:k + size], bent[k:k + size], room) for k in range(0, len(points), size)])
        count, steps = len(points), points.shape[1] - 1
        bent = np.repeat(bent, steps)
        flat, spare = points.reshape(-1, 2), room - off - bent
        sides = _distance(flat[:, None], outline.start, outline.end)
        away = np.where(outline.holds(flat, 0.), 0., np.min(sides, axis=1))
        lost = np.any(away.reshape(count, -1) > room + off, axis=1)
        number = (np.arange(count)[:, None] * (steps + 1) + np.arange(steps)).ravel()
        first, last = flat[number], flat[number + 1]
        length = np.linalg.norm(last - first, axis=1)
        sure = (np.min(np.maximum(sides[number], sides[number + 1]), axis=1) <= spare) | ((away[number] + away[number + 1] + length) / 2 <= spare)
        some = np.flatnonzero(~sure & np.isfinite(bent) & ~np.repeat(lost, steps))
        if len(some):                            # most are clear of all sides as a whole
            some = some[outline.holds((first[some] + last[some]) / 2, 0.)]
            gaps = _gaps(first[some], last[some], outline.start, outline.end, (sides[number[some]], sides[number[some] + 1]))
            clear = np.min(gaps, axis=1) > bent[some] + self.slack
            sure[some[clear]], some = True, some[~clear]
        for one, other in ((first, last), (last, first)):                    # from the middle of the chord to both ends, in halves
            if len(some):
                least = np.minimum((room - off) / (length[some] + 4 * bent[some]), .5)
                shares = np.maximum(.5 ** np.arange(1, 14), least[:, None])
                shares[:, -1] = least
                places = one[some, None] + shares[..., None] * (other - one)[some, None]
                ends = _distance(places[:, :, None], outline.start, outline.end)
                gaps = _gaps(*(places[:, part].reshape(-1, 2) for part in (slice(1, None), slice(-1))), outline.start, outline.end,
                             [ends[:, part].reshape(-1, ends.shape[2]) for part in (slice(1, None), slice(-1))])
                clear = np.min(gaps, axis=1).reshape(len(some), -1) > np.minimum(4 * shares[:, :-1], 1.) * bent[some, None] + self.slack
                some = some[np.all(clear, axis=1)]
        sure[some] = True
        some = np.flatnonzero(~sure & (spare > 0) & ~np.repeat(lost, steps))
        if len(some):                            # along a round side: an angle on it is not more than 1.2 of its chord over the short half axis
            for side, low, high in zip(self.arcs, *self.boxes):
                if np.any(np.all((first[some] >= low - room) & (first[some] <= high + room), axis=1)):
                    long, short = side[3].sizes
                    ends = np.maximum(self._from_arc(first[some], side), self._from_arc(last[some], side))
                    bow = long * (1.2 * (length[some] + 2 * ends) / short) ** 2 / 8
                    sure[some] |= ends + bow <= spare[some]
        return np.where(lost, -1, np.all(sure.reshape(count, -1), axis=1).astype(int))

    @staticmethod
    def _near_arc(points, side, slack):
        """Which points are inside the ellipse of a round side, between the angles of its ends, and which are within ``slack`` of the
        side: of the nearest point of the ellipse or its image on the other side of an axis, if that is one of the side, or of an end
        of the side. All by angles: the chord of a shallow side tells little of its ends."""
        _, start, end, arc = side
        def between(places):
            x, y = np.moveaxis(places @ arc.inverse.T, -1, 0)
            return np.abs(np.remainder(np.arctan2(y, x) - arc.middle + math.pi, math.tau) - math.pi) <= arc.half
        places = points - arc.centre
        away = np.linalg.norm(places @ arc.inverse.T, axis=1)
        near = np.abs(away - 1) * arc.sizes[1] <= slack * (1 + 1e-9)          # no point that is near is farther than that
        if np.any(near):
            some = places[near]
            nearest = _nearest_of_ellipse(some @ arc.axes.T, *arc.sizes) * _IMAGES @ arc.axes
            there = np.any(between(nearest) & (np.linalg.norm(some - nearest, axis=-1) <= slack), axis=0)
            ends = np.minimum(*(np.linalg.norm(points[near] - item, axis=1) for item in (start, end)))
            near[near] = there | (ends <= slack)
        return (away < 1) & between(places), near

    def under(self, points):
        """Which straight sides, and which round ones, all of some points are on."""
        return (np.all(_distance(points[:, None], self.start, self.end) <= self.slack, axis=0),
                np.array([np.all(self._near_arc(points, side, self.slack)[1]) for side in self.arcs], dtype=bool))

    def clear(self, points, away, but=None):
        """Whether points are farther than ``away`` from every side, ``but`` for some, as ``under`` gives them."""
        near = _distance(points[:, None], self.start, self.end) <= away
        near = np.any(near if but is None else near & ~but[0], axis=1)
        for k, side in enumerate(self.arcs):
            if but is None or not but[1][k]:
                near |= self._near_arc(points, side, away)[1]
        return ~near

    def passes(self, points, away, piece=False, was_cut=False):
        """Whether a curve through some points is farther than ``away`` from every side also between them. Both ends of a line that
        ``was_cut`` are close to a side: that one does not count there, if the next point is farther from it than the curve is from its chord.
        For a ``piece`` of a line a side that all the points are on does not count, as in ``cuts``."""
        starts, ends, rooms = [self.start], [self.end], [np.zeros(len(self.start))]
        for side in self.arcs:                   # 16 chords, and how far they are from it
            arc = side[-1]
            places = self._chain(side, 16)
            starts, ends = [*starts, places[:-1]], [*ends, places[1:]]
            rooms.append(np.full(16, arc.sizes[0] * (arc.half / 16) ** 2 / 2))
        start, end, room = map(np.concatenate, (starts, ends, rooms))
        turns = np.linalg.norm(points[2:] + points[:-2] - 2 * points[1:-1], axis=1)
        bow = np.maximum(np.append(turns, 0.), np.append(0., turns))[:, None] / 3 + room + away              # an eighth of it is usual
        places = _distance(points[:, None], start, end)
        clear = _gaps(points[:-1], points[1:], start, end, (places[:-1], places[1:])) > bow
        if was_cut:
            clear[0] |= (places[0] <= 20 * away + room) & (places[1] > bow[0])
            clear[-1] |= (places[-1] <= 20 * away + room) & (places[-2] > bow[-1])
        if piece:
            straight, arcs = self.under(points)
            clear |= np.concatenate((straight, np.repeat(arcs, 16)))
        return bool(np.all(clear))

    def follows(self, points):
        """Whether all of some points are on a side, or on its line: ``cuts`` leaves it out."""
        off = self.along[:, :1] * (points[:, 1] - self.start[:, 1:]) - self.along[:, 1:] * (points[:, 0] - self.start[:, :1])
        return bool(np.any(np.max(np.abs(off), axis=1) <= self.slack)) or any(
            np.all(self._near_arc(points, side, self.slack)[1]) for side in self.arcs)

    def cuts(self, net, points):
        """Where a curve with the homogeneous controls ``net`` can enter or leave: parameters in 0..1. A side that is not near, or on
        which all the ``points`` of the curve are, is none of these."""
        hull = net[:, :2] / net[:, 2:]
        low, high = hull.min(axis=0), hull.max(axis=0)
        room = self.slack + .05 * np.linalg.norm(high - low)
        near = lambda first, last: np.all((np.minimum(first, last) <= high + room) & (np.maximum(first, last) >= low - room), axis=-1)
        off = self.along[:, :1] * (points[:, 1] - self.start[:, 1:]) - self.along[:, 1:] * (points[:, 0] - self.start[:, :1])
        some = (np.max(np.abs(off), axis=1) > self.slack) & near(self.start, self.end)
        (x, y), (dx, dy) = self.start[some].T[..., None], self.along[some].T[..., None]
        a, b, c = (dx * (net[:, 1] - y * net[:, 2]) - dy * (net[:, 0] - x * net[:, 2])).T
        roots = _real_roots(c, 2 * b, a)
        roots = roots[np.abs(1 + roots) > 1e-6]
        found = [roots / (1 + roots), np.ones(int(np.any(c == 0)))]                 # the root of a curve that ends on a side is infinite
        for k in np.flatnonzero(near(*self.boxes)):
            centre, inverse = self.arcs[k][3][:2]
            if not np.all(self._near_arc(points, self.arcs[k], self.slack)[1]):
                found.append(_circle_cuts(np.hstack(((net[:, :2] - centre * net[:, 2:]) @ inverse.T, net[:, 2:]))))
        found = np.concatenate(found)
        return np.clip(found[(found >= -1e-9) & (found <= 1 + 1e-9)], 0., 1.)

    def sees(self, points):
        """Whether points are inside or on a side, and whether they are on one."""
        return self.holds(points), ~self.clear(points, self.slack)

    def holds(self, points, slack=None):
        """Whether points are inside or on a side. Inside is decided by the angle under which a loop goes
        round the point, so it does not matter that the ends of two sides differ by rounding."""
        slack = self.slack if slack is None else slack
        def seen(start, end):
            (ax, ay), (bx, by) = np.moveaxis(start - points[:, None], -1, 0), np.moveaxis(end - points[:, None], -1, 0)
            left = ax * by - ay * bx + 0.
            return left, np.arctan2(left, ax * bx + ay * by) / math.tau
        turns = self.loops @ seen(self.start, self.end)[1].T
        on = np.any(_distance(points[:, None], self.start, self.end) <= slack, axis=1)
        if self.arcs:                            # an arc and its chord go round what is between them
            left, turn = seen(*self.ends)
            turns += self.round @ turn.T
            low, high = self.boxes
            close = np.all((points[:, None] >= low - slack) & (points[:, None] <= high + slack), axis=2)
            for k in np.flatnonzero(np.any(close, axis=0)):
                side, some = self.arcs[k], np.flatnonzero(close[:, k])
                within, near = self._near_arc(points[some], side, slack)
                sense, beside = side[3].sense, left[some, k]
                turns[side[0], some] += sense * ((beside < 0 if sense > 0 else beside >= 0) & within)
                on[some] |= near
        inside = np.rint(turns) != 0
        return on | inside[0] & ~np.any(inside[1:], axis=0)


def _nearest_of_ellipse(points, long, short):
    """The nearest points of an ellipse around the origin with these half axes along x and y. They are on the ellipse whatever the
    rounding does, so no distance from them is too small."""
    if long <= short * (1 + 1e-9):                                  # a circle
        found = points + (np.linalg.norm(points, axis=1) == 0)[:, None]
        return found / np.linalg.norm(found, axis=1)[:, None] * (long, short)
    (x, y), square = np.maximum(np.abs(points).T, 1e-90 * long), (long / short) ** 2
    x, y = x / long, y / short                                      # the nearest is square x / (at + square - 1), y / at
    low, high = y, np.hypot(square * x, y)
    for _ in range(64):                                             # at grows over many powers of ten: halve its logarithm
        at = np.sqrt(low) * np.sqrt(high)
        more = (square * x / (at + (square - 1))) ** 2 + (y / at) ** 2 > 1
        low, high = np.where(more, at, low), np.where(more, high, at)
    at = np.sqrt(low) * np.sqrt(high)
    found = np.stack((square * x / (at + (square - 1)), y / at), axis=1)
    return np.copysign(found / np.linalg.norm(found, axis=1)[:, None] * (long, short), points)


def _flat_outline(domain, plane, tolerance):
    """The outline of a flat plate, and the function that gives points in a frame of its ``plane``."""
    from .arrangement_geometry import EllipticArc, LinePath
    normal, first = (np.asarray(item, dtype=float) for item in (plane.normal, domain.support.u_vector))
    first = first / np.max(np.abs(first))
    first = first - (first @ normal) * normal
    first /= np.linalg.norm(first)
    origin, frame = plane.origin, np.stack((first, np.cross(normal, first), normal))
    sides = []
    for loop, paths in enumerate(domain.boundaries):
        for curve in (path.curve for path in paths):
            if not isinstance(curve, (LinePath, EllipticArc)):
                raise GeometryError("a side of the flat plate is neither straight nor round")
            count, arc, angles = 1, None, (0., 0.)
            if isinstance(curve, EllipticArc):
                count, axes = math.ceil(abs(curve.sweep_angle) / 2), np.array((curve.u_vector, curve.v_vector)) @ frame[:2].T
                turning = float(axes[0, 0] * axes[1, 1] - axes[0, 1] * axes[1, 0]) * curve.sweep_angle
                angles = curve.start_angle + curve.sweep_angle * np.linspace(0., 1., count + 1)
                arc = _Arc.of((np.asarray(curve.center) - origin) @ frame[:2].T, axes.T, math.copysign(1., turning), *angles[:2])
            points = (curve.evaluate(np.linspace(0., 1., count + 1)) - origin) @ frame[:2].T
            sides += [(loop, start, end, arc and arc._replace(middle=float(first + last) / 2))
                      for start, end, first, last in zip(points, points[1:], angles, angles[1:])]
    return _Outline(sides, tolerance), lambda points: (np.asarray(points, dtype=float) - origin) @ frame.T


def _real_roots(a, b, c):
    """The real roots of quadratics ``a x^2 + b x + c`` in one array, without cancellation."""
    a, b, c = np.atleast_1d(a, b, c)
    real = b * b >= 4 * a * c
    a, b, c = a[real], b[real], c[real]
    q = -(b + np.copysign(np.sqrt(b * b - 4 * a * c), b)) / 2
    over, under = np.concatenate((q, c)), np.concatenate((a, q))
    some = np.abs(under) > 1e-200 + 1e-100 * np.abs(over)
    return over[some] / under[some]


def _circle_cuts(net):
    """Where a conic meets the circle of radius 1 around the origin. It is halved until its pieces are straight or clear of the
    circle, so a small circle loses no digits on a long line."""
    nets, low, width, found = net[None], np.zeros(1), 1., []
    slack = 1e-13 * float(np.max(np.abs(net[:, :2] / net[:, 2:])))
    while len(nets):
        if len(nets) > _PIECES:
            raise GeometryError("the line runs along a round side")
        points = nets[..., :2] / nets[..., 2:]
        (p, q, s), signs = np.moveaxis(nets, 1, 0), np.array((1., 1., -1.))                  # x^2 + y^2 - w^2 has one sign: clear
        sizes = np.stack((p * p, p * q, (p * s + 2 * q * q) / 3, q * s, s * s)) @ signs
        rough = 4 * slack * (1 + slack + np.max(np.abs(points), axis=(1, 2))) * np.max(nets[..., 2], axis=1) ** 2
        near = (np.min(sizes, axis=0) <= rough) & (np.max(sizes, axis=0) >= -rough)
        straight = np.linalg.norm(points[:, 1] - (points[:, 0] + points[:, 2]) / 2, axis=1) <= slack
        for k in np.flatnonzero(near & straight):
            start, along = points[k, 0], points[k, 2] - points[k, 0]
            square = float(along @ along)
            if square == 0:
                continue
            foot = -float(start @ along) / square
            half = 1 - float(np.sum((start + foot * along) ** 2))
            if half < -1e-9 - 4 * slack:         # a line that only just misses has a cut where it is nearest: a tangent
                continue
            half = math.sqrt(max(0., half) / square)
            for at in (foot - half, foot + half):
                if -1e-9 <= at <= 1 + 1e-9:                 # along the chord; the weights give the parameter
                    first, last = nets[k, 0, 2], nets[k, 2, 2]
                    found.append(float(low[k] + width * at * first / (last + at * (first - last))))
        nets, low, width = nets[near & ~straight], low[near & ~straight], width / 2
        a, b, c = nets[:, 0], nets[:, 1], nets[:, 2]
        ab, bc = (a + b) / 2, (b + c) / 2
        nets = np.concatenate((np.stack((a, ab, (ab + bc) / 2), axis=1), np.stack(((ab + bc) / 2, bc, c), axis=1)))
        low = np.concatenate((low, low + width))
    return found


# --- a warped plate and a flat plate ---------------------------------------------------------------------------

def _bilinear(ring, u, v):
    return (1 - u) * (1 - v) * ring[0] + u * (1 - v) * ring[1] + u * v * ring[2] + (1 - u) * v * ring[3]


def _exact_heights(ring, plane):
    """The heights of four points above a plane, times one common factor, as exact numbers: which way the branches of a
    hyperbola go, and whether they meet, may depend on the last bit."""
    exact = lambda point: [Fraction(float(value)) for value in point]
    origin, (a, b, c), (d, e, f) = map(exact, (plane.origin, plane.u_vector, plane.v_vector))
    normal = b * f - c * e, c * d - a * f, a * e - b * d
    return [sum((x - o) * n for x, o, n in zip(exact(point), origin, normal)) for point in ring]


def _level_arcs(h):
    """The zeros of a bilinear height in the unit square: ``((u, v), (u, v), ratio)``, exact. The height is ``d`` times
    ``(u - u0) (v - v0) - q``: a line, two lines that cross, or two branches of a hyperbola, each in one piece. ``ratio`` is that of
    the distances of the two ends from ``u0``; it is 1 on a line."""
    a, b, c, d = h[0], h[1] - h[0], h[3] - h[0], h[0] - h[1] + h[2] - h[3]
    if not d:
        ends = {(u, -(a + b * u) / c) for u in (0, 1)} if c else set()
        ends |= {(-(a + c * v) / b, v) for v in (0, 1)} if b else set()
        ends = sorted(end for end in ends if 0 <= min(end) and max(end) <= 1)
        return [(ends[0], ends[-1], 1)] if len(ends) > 1 else []
    u0, v0, q = -c / d, -b / d, (b * c / d - a) / d
    if not q:
        return ([((u0, 0), (u0, 1), 1)] if 0 <= u0 <= 1 else []) + ([((0, v0), (1, v0), 1)] if 0 <= v0 <= 1 else [])
    found = []
    for side in (1, -1):
        other = side if q > 0 else -side
        (near, far), (low, high) = (sorted((max(0, sign * (0 - at)), max(0, sign * (1 - at)))) for sign, at in ((side, u0), (other, v0)))
        if not far or not high:
            continue
        near, far = max(near, abs(q) / high), min(far, abs(q) / low) if low else far
        if near >= far:
            continue
        place = lambda away: (u0 + side * away, v0 + other * abs(q) / away)
        ratio = far / near
        if ratio > 10 ** 24:                     # within 1e-12 of the size of the plate it is a corner
            start, end = place(near), place(far)
            found += [(start, (start[0], end[1]), 1), ((start[0], end[1]), end, 1)]
            continue
        count = max(1, math.ceil(math.log(ratio, 4) - 1e-9))                 # even pieces, so that a viewer can sample them
        aways = [near, *(near * Fraction(float(ratio) ** (k / count)) for k in range(1, count)), far]
        found += [(place(one), place(two), two / one) for one, two in zip(aways, aways[1:])]
    return found


def _can_move(h, ring, unsure):
    """How far the zeros of a bilinear height can move if the height is wrong by ``unsure``, or more: by that over the least slope, or by its
    root where two branches of a hyperbola meet. ``h`` are the heights of the corners ``ring``."""
    length = lambda i, j: float(np.linalg.norm(ring[i] - ring[j]))
    along, across = max(length(0, 1), length(3, 2)), max(length(0, 3), length(1, 2))
    (a, b, c, d), least = (h[0], h[1] - h[0], h[3] - h[0], h[0] - h[1] + h[2] - h[3]), lambda one, two: 0. if (
        one <= 0) != (two <= 0) else float(min(abs(one), abs(two)))
    bend = abs(float(d)) / along / across
    steep = max(math.hypot(least(b, h[2] - h[3]) / along, least(c, h[2] - h[1]) / across),
                math.sqrt(2 * bend * abs(float(a - b * c / d))) if d else 0.)
    return min(2.1 * unsure / steep if steep else math.inf, 3.5 * math.sqrt(unsure / bend) if bend else math.inf)


# Rounding can move a line far where the two are almost parallel, or where a fold only just reaches the plate: by the slopes beside it, a
# line that can move by more than ``CERTAIN`` of the size is refused. It can also end somewhere else, where it meets a side at a
# small angle or passes close to one. The proof that it does not is the calculation with the flat plate moved by the rounding, up
# and down and in its own plane: the lines must have the same ends, as nearly. Most lines need no proof: they can move by less than a
# tenth of that (the heights beside them are ``DOUBT`` times more than needed), are farther than that from every side, and go through the
# sides at their ends at more than a tenth.
DOUBT = 100.


def _moves(unsure, sideways):
    """How the plate is moved: up or down, and in its plane. Together they have both signs across a side of any direction."""
    return [(up, (one, two)) for up in (unsure, -unsure) for one, two in (
        ((unsure, unsure), (unsure, -unsure), (-unsure, unsure), (-unsure, -unsure)) if sideways else ((0., 0.),))]


def _before_and_behind(places, part):
    """Two places inside the ends of a line, and those as far outside; ``places`` gives those at its parameters."""
    first, one, two, last = places(np.array((0., part, 1. - part, 1.)))
    return np.array((one, two, 2 * first - one, 2 * last - two))


def _part(points, limit):
    """The part of the parameters of a line through some points that is about ``limit`` long."""
    return min(.25, limit / max(float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1))), limit))


def _ends(curves, tolerance):
    """Where some lines end, without the places where one of them goes on as another, or as itself."""
    ends = np.array([curve.evaluate(np.array((0., 1.))) for curve in curves]).reshape(-1, 3)
    same = np.linalg.norm(ends[:, None] - ends, axis=2) <= tolerance
    return ends[np.sum(same, axis=1) % 2 == 1]


def _is_steady(curves, moved, limit, tolerance):
    """Whether lines end where they do also after a move, if any are left. A closed line has no end that could tell."""
    one, two = _ends(curves, tolerance), _ends(moved, tolerance)
    if len(one) != len(two) or not moved:
        return False
    away = np.linalg.norm(one[:, None] - two, axis=2)
    return not len(one) or bool(max(np.max(np.min(away, axis=0)), np.max(np.min(away, axis=1))) <= limit)


def _split(curve, cuts, inside, tolerance):
    """The parts of a curve between ``cuts`` whose middles are ``inside``, neighbours joined. ``inside`` tells also which places are on a
    side. There a part that is outside can touch it, in its middle if the model is symmetric: two more places decide. Each part comes with its
    parameters: ``_stays`` proves it."""
    cuts = np.unique(np.concatenate(((0., 1.), cuts)))
    held, on = inside((cuts[1:] + cuts[:-1]) / 2)
    for share in (.25, .75):                     # a piece along a side has them already
        some = np.flatnonzero(held & on)
        if len(some):
            held[some] = inside(cuts[some] + share * (cuts[some + 1] - cuts[some]))[0]
    changes = np.flatnonzero(np.diff(np.concatenate(((False,), held, (False,))).astype(int)))
    parts = [(start, end, curve.evaluate(np.linspace(start, end, 3))) for start, end in cuts[changes].reshape(-1, 2).tolist()]
    return [(curve if (start, end) == (0., 1.) else curve.subcurve(start, end), start, end)
            for start, end, points in parts if np.max(np.linalg.norm(points - points[0], axis=1)) > tolerance]


def _stays(places, bends, count, first, last, rooms, poll):
    """Whether a curve is nowhere between two parameters farther than its ``rooms`` from what is inside each outline: the rule for all that is
    shown. The cuts and the places that decided about a part do not matter here. ``places`` and ``bends`` are as in ``_sampled_cuts``; a piece that is
    not certain is halved."""
    ends = np.linspace(0., 1., count + 1)
    some = (ends[1:] > first) & (ends[:-1] < last)
    at = np.linspace(ends[:-1][some], ends[1:][some], 5, axis=1)
    while len(at):
        poll()
        if len(at) > 200 + count or np.any(at[:, 4] - at[:, 0] < 1e-12):
            return False
        again = np.zeros(len(at), dtype=bool)
        for (points, outline), bent, room in zip(places(np.clip(at, first, last).ravel()), bends(at), rooms):
            stays = outline.stays(points.reshape(-1, 5, 2), bent, room)
            if np.any(stays < 0):
                return False
            again |= stays == 0
        middle = at[again, 2]
        at = np.concatenate((np.linspace(at[again, 0], middle, 5, axis=1), np.linspace(middle, at[again, 4], 5, axis=1)))
        at = at[(at[:, 4] > first) & (at[:, 0] < last)]
    return True


def _checked(curves, outline, local, limit, on_other, poll):
    """The curves that are inside a flat plate and ``on_other``, and why others are not, or None. They are looked at in nine points:
    ``_stays`` looks between them."""
    at, kept = np.linspace(0., 1., 9), []
    for curve in curves:
        poll()
        points = curve.evaluate(at)
        places = local(points)
        if np.max(np.abs(places[:, 2])) <= limit and np.all(outline.holds(places[:, :2], limit)) and on_other(curve, points):
            kept.append(curve)
    return kept, None if len(kept) == len(curves) else "a line that was found is not accurate enough to be shown"


def _conic_bends(net, at):
    """How far pieces of a conic with the homogeneous controls ``net``, given by rows of parameters, can be from the chords between those: an
    eighth of the square of a step, times a bound of the second derivative, as in ``_Bends``."""
    first, last = at[:, 0, None], at[:, -1, None]
    value = lambda s, t: ((1 - s) * (1 - t) * net[0] + ((1 - s) * t + s * (1 - t)) * net[1] + s * t * net[2])
    parts = np.stack([value(first, first), value(first, last), value(last, last)], axis=1)
    middle = np.mean(parts[..., :2] / parts[..., 2:], axis=1)[:, None]
    points, weights = parts[..., :2] - middle * parts[..., 2:], parts[..., 2]
    most = lambda values: np.max(np.linalg.norm(values, axis=-1), axis=1)
    light, size = np.min(weights, axis=1), most(points / weights[..., None])
    turn = 2 * np.max(np.abs(np.diff(weights, axis=1)), axis=1)
    speed = (2 * most(np.diff(points, axis=1)) + turn * size) / light
    bend = (2 * most(np.diff(points, 2, axis=1)) + 2 * turn * speed + 2 * np.abs(np.diff(weights, 2, axis=1))[:, 0] * size) / light
    return bend * (1 / (at.shape[1] - 1)) ** 2 / 8


@_guarded
def warped_plate_lines(ring, domain, plane, margin, tolerance, poll, unsure=0., known=lambda curve: False):
    """The curves in which a warped plate and a flat one cross, and None, or the reason why the pair is refused all the same.
    ``unsure`` is how far the two can be from ``ring`` and ``plane``, with the rounding of their coordinates. Curves that are
    ``known`` are left out.
    One of ``_level_arcs`` is a conic in space: with the ratio r its middle control point is
    ``(S(u1, v0) + r S(u0, v1)) / (1 + r)``."""
    from .arrangement_geometry import LinePath
    from .nurbs import NurbsCurve
    ring, wrong, limit = np.asarray(ring, dtype=float), set(), shown_within(margin, tolerance)
    if np.max(np.abs(_heights(ring, plane))) <= MARGIN * np.linalg.norm(np.ptp(ring, axis=0)) + tolerance:
        raise GeometryError("they almost lie in one plane")
    outline, local = _flat_outline(domain, plane, tolerance)
    near = CERTAIN * float(np.linalg.norm(np.ptp(ring, axis=0)))
    scale = Fraction(float(np.linalg.norm(np.cross(plane.u_vector, plane.v_vector))))
    heights = [height / scale for height in _exact_heights(ring, plane)]

    def lines(move=0., aside=(0., 0.), shown=False):
        found, move = [], Fraction(move)
        flat = lambda points: local(points)[:, :2] + aside
        for (u0, v0), (u1, v1), ratio in _level_arcs([height + move for height in heights]):
            poll()
            u0, v0, u1, v1, ratio = map(float, (u0, v0, u1, v1, ratio))
            start, end = _bilinear(ring, u0, v0), _bilinear(ring, u1, v1)
            middle, weight = (_bilinear(ring, u1, v0) + ratio * _bilinear(ring, u0, v1)) / (1 + ratio), (1 + ratio) / (2 * math.sqrt(ratio))
            length = np.linalg.norm(end - start)
            if length <= tolerance:
                continue
            if np.linalg.norm(np.cross(middle - start, (end - start) / length)) <= 1e-3 * tolerance:
                curve, middle, weight = LinePath(tuple(start.tolist()), tuple(end.tolist())), (start + end) / 2, 1.
            else:
                curve = NurbsCurve(2, _KNOTS, tuple(tuple(point.tolist()) for point in (start, middle, end)), (1., weight, 1.))
            weights, at = np.array(((1.,), (weight,), (1.,))), np.linspace(0., 1., 9)[:, None]
            points = curve.evaluate(at[:, 0])
            net = np.hstack((flat((start, middle, end)) * weights, weights))
            parts = _split(curve, outline.cuts(net, flat(points)), lambda at: outline.sees(flat(curve.evaluate(at))), tolerance)
            if shown:
                places = lambda at: ((flat(curve.evaluate(at)), outline),)
                wrong.update(id(part) for part, first, last in parts if not _stays(
                    places, lambda at: (_conic_bends(net, at),), 1, first, last, (near + tolerance,), poll))
            parts = [part for part, *_ in parts]
            along, across = at / (at + (1 - at) * math.sqrt(ratio)), at / (at + (1 - at) / math.sqrt(ratio))
            place = _bilinear(ring, u0 + (u1 - u0) * along, v0 + (v1 - v0) * across)
            if np.max(_distance(place, start, end) if isinstance(curve, LinePath) else np.linalg.norm(place - points, axis=1)) > limit:
                wrong.update(map(id, parts))
            found += parts
        return [curve for curve in found if not known(curve)]
    found = lines(shown=True)

    def through(curve):
        """Whether a line goes straight through the sides of the flat plate, and of this one: there it has no other place than its ends
        that is close to a side."""
        points = curve.evaluate(np.linspace(0., 1., 17))
        part = _part(points, near)
        ends = _before_and_behind(curve.evaluate, part)
        inner = local(curve.evaluate(np.linspace(part, 1. - part, 17)))[:, :2]
        return (bool(np.all(outline.clear(local(ends)[:, :2], near / 10))) and outline.passes(inner, near / 10, was_cut=True),
                np.min(_distance(ends[:, None], ring, np.roll(ring, -1, axis=0))) > near / 10)
    if found:
        (flat, own), move = map(all, zip(*map(through, found))), _can_move(heights, ring, unsure)
        if move > near or not (flat and own and move <= near / 10) and not all(
                _is_steady(found, lines(*moved), near, tolerance) for moved in _moves(unsure, not flat)):
            raise GeometryError(UNSURE)
    return _checked(found, outline, local, limit, lambda curve, _: id(curve) not in wrong, poll)


# --- a warped plate and a straight beam ------------------------------------------------------------------------

def leaves_its_side(ring, side, margin):
    """Whether a warped plate has only its own side with this number on the line of that side. Seen along the line, the plate is made of
    rays from it to the opposite side."""
    ring = np.roll(np.asarray(ring, dtype=float), -side, axis=0)
    along = ring[1] - ring[0]
    far = ring[2:] - ring[0]
    far = far - np.outer(far @ along / max(float(along @ along), 1e-300), along)
    return bool(_distance(np.zeros(3), far[0], far[1]) > margin)


def _beside(ring, place, at):
    """How far the place ``(0, 0, at)`` is from a warped plate, or a little more, from the place ``(u, v)`` of the plate that is near it."""
    ring = ring - (0., 0., at)
    u, v = (min(1., max(0., share)) for share in place)

    def share(start, end):                       # where a segment is nearest to the origin
        along = end - start
        return min(1., max(0., -float(start @ along) / max(float(along @ along), 1e-300)))
    for _ in range(8):
        u = share(_bilinear(ring, 0., v), _bilinear(ring, 1., v))
        v = share(_bilinear(ring, u, 0.), _bilinear(ring, u, 1.))
    return float(np.linalg.norm(_bilinear(ring, u, v)))


@_guarded
def warped_plate_hits(ring, curve, margin, tolerance, unsure=0.):
    """The contacts ``(parameter, position)`` of a straight axis with a warped plate, or a refusal. ``unsure`` is how far the plate can be
    from ``ring``, with the rounding of the coordinates."""
    from .arrangement_geometry import LinePath
    if type(curve) is not LinePath:
        raise GeometryError("a warped plate has no qualified predicate for curved beams")
    ring, start, end = (np.asarray(item, dtype=float) for item in (ring, curve.start, curve.end))
    length = float(np.linalg.norm(end - start))
    if length <= tolerance:
        raise GeometryError("the beam has no length")
    along = (end - start) / length
    side = np.cross(along, np.eye(3)[int(np.argmin(np.abs(along)))])
    side /= np.linalg.norm(side)
    ring = (ring - start) @ np.stack((side, np.cross(along, side), along)).T                # the beam goes from 0 to (0, 0, length)
    size, places, hits = float(np.linalg.norm(np.ptp(ring, axis=0))), ([], []), []
    cross = lambda x, y: float(x[0] * y[1] - x[1] * y[0])
    for order in ((0, 1, 2, 3), (0, 3, 2, 1)):
        # p + u a + v b + u v c = 0 in the plane across the beam; without u, or without v, it is quadratic
        corners = ring[list(order), :2]
        p, a, b, c = corners[0], corners[1] - corners[0], corners[3] - corners[0], corners[0] - corners[1] + corners[2] - corners[3]
        second, first, zeroth = cross(b, c), cross(p, c) + cross(b, a), cross(p, a)
        roots = _real_roots(second, first, zeroth).tolist()
        touches = not roots and abs(first) < 4 * abs(second)
        if touches:
            roots.append(-first / (2 * second))                                   # where it only touches, or almost
        for v in roots:
            row, off = a + v * c, p + v * b
            square = float(row @ row)
            if square > (1e-7 * size) ** 2:                    # the roots are not exact enough for less: one can be almost double
                places[touches].append((-float(off @ row) / square, v)[::1 if order[1] == 1 else -1])
            elif -MARGIN <= v <= 1 + MARGIN and np.linalg.norm(off) <= margin:              # on a line of the plate
                ends = [(1 - v) * ring[order[k], 2] + v * ring[order[3 - k], 2] for k in (0, 1)]
                low, high = max(0., min(ends)), min(length, max(ends))
                if high - low > margin:
                    raise GeometryError("the beam lies along a line of the plate")
                far = int((ends[1] > ends[0]) == (low == 0))                  # the line and the beam only meet at their ends
                place = (float(far), v) if order[1] == 1 else (v, float(far))
                if high - low >= -tolerance and _beside(ring, place, min(length, low)) <= 2 * tolerance:
                    hits = [min(length, low)]
    for touches, (u, v) in [(kind, place) for kind in (False, True) for place in places[kind]]:
        if touches and hits:                     # rounding: without u it crosses twice, and without v it touches in between
            break
        for _ in range(6):
            du, dv = _bilinear(ring, 1., v) - _bilinear(ring, 0., v), _bilinear(ring, u, 1.) - _bilinear(ring, u, 0.)
            scale, off = cross(du, dv), _bilinear(ring, u, v)
            if abs(scale) <= 1e-9 * np.linalg.norm(du) * np.linalg.norm(dv) or not max(abs(u), abs(v)) < 2:
                break
            u, v = u - cross(off, dv) / scale, v - cross(du, off) / scale
        inside, normal = [min(1., max(0., at)) for at in (u, v)], np.cross(du, dv)
        x, y, z = _bilinear(ring, *inside).tolist()
        at = min(length, max(0., z))
        steep = abs(normal[2]) / max(float(np.linalg.norm(normal)), 1e-300)
        if (abs(u - inside[0]) * np.linalg.norm(du) <= tolerance and abs(v - inside[1]) * np.linalg.norm(dv) <= tolerance
                and math.hypot(x, y) <= 2 * tolerance and abs(z - at) * steep <= tolerance and abs(z - at) <= margin
                and all(abs(at - other) > margin for other in hits)):
            # the beam goes through the plate near this place, or away from it to both sides, also if the plate is moved by the
            # rounding: a beam along the plate is within the tolerance in many places, and none of them is the contact
            away = np.array([(0., 0., at + move) for move in (-CERTAIN * size, 0., CERTAIN * size)]) - (x, y, z)
            shift = np.linalg.lstsq(np.stack((du, dv), axis=1), away.T, rcond=None)[0].T         # the nearest places, about
            nearest = np.array([_bilinear(ring, *(inside + step)) for step in shift]) - (x, y, z)
            before, here, after = ((away - nearest) @ normal).tolist()
            least = 2 * unsure * float(np.linalg.norm(normal))
            if not (min(before, -after) > least or min(-before, after) > least
                    or min(before - here, after - here) > least and here > -least or min(here - before, here - after) > least and here < least):
                raise GeometryError(UNSURE)
            if _beside(ring, inside, at) <= 2 * tolerance:       # near an edge it can be farther from the plate than from its plane
                hits.append(at)
    return tuple((at / length, tuple(map(float, curve.evaluate(at / length)))) for at in sorted(hits))


# --- a NURBS face and a flat plate -----------------------------------------------------------------------------

class _Polled:
    """Asks for cancellation at each box of a section (``plane_nurbs.CURRENT_WORK``), and limits nothing."""
    max_depth, subdivisions = 2 ** 31, 0

    def __init__(self, poll):
        self.poll = poll

    def take(self):
        from .plane_nurbs import CURRENT_WORK
        token = CURRENT_WORK.set(None)           # the caller's code must not see it
        try:
            self.poll()
        finally:
            CURRENT_WORK.reset(token)
        return True


def _section(plane, surface, poll):
    from .plane_nurbs import CURRENT_WORK, plane_nurbs_section
    poll()
    token = CURRENT_WORK.set(_Polled(poll))
    try:
        return plane_nurbs_section(plane, surface)
    finally:
        CURRENT_WORK.reset(token)


def _at_zero(surface):
    """The same surface with its parameters from 0 to 1, if they are so far from zero that points of it would lose digits."""
    changes = {}
    for name, ends in (("u", surface.u_range), ("v", surface.v_range)):
        low, high = min(ends), max(ends)
        if max(abs(low), abs(high)) > 2 * (high - low):
            changes["knots_" + name] = tuple(((np.array(getattr(surface, "knots_" + name)) - low) / (high - low)).tolist())
            changes[name + "_range"] = tuple((end - low) / (high - low) for end in ends)
    return replace(surface, **changes) if changes else surface


def _sides(domain):
    """The sides of a NURBS face with the numbers of their loops, or a refusal."""
    from .nurbs import CurveOnSurface
    sides = [(loop, path.curve) for loop, paths in enumerate(domain.boundaries) for path in paths]
    if not all(isinstance(curve, CurveOnSurface) and curve.support == domain.support for _, curve in sides):
        raise GeometryError("a side of the NURBS face is no curve in its parameters")
    return sides


def _along(values, breaks, places):
    """``np.interp``, but from the nearer end of each interval: near the end of a very long one the difference of two large numbers has no digits."""
    breaks, places = np.asarray(breaks), np.asarray(places)
    values = np.clip(values, breaks[0], breaks[-1])
    k = np.clip(np.searchsorted(breaks, values, "right") - 1, 0, len(breaks) - 2)
    before, after, width = values - breaks[k], breaks[k + 1] - values, breaks[k + 1] - breaks[k]
    rise = places[k + 1] - places[k]
    return np.where(before <= after, places[k] + rise * (before / width), places[k + 1] - rise * (after / width))


#: The most that sizes in a NURBS patch may differ, see ``_spread``: 1e10 leaves six of sixteen digits, and ``CERTAIN`` needs four. In
#: patches of drawings they differ by much less.
SPREAD = 1e10


def _spread(surface, size):
    """How much the sizes in a patch differ: its coordinates from a face of this ``size`` times the weights from each other, or the knots
    from the shortest interval. The part of the patch that the face does not use counts too: all of it is in the sums."""
    points, weights = np.array(surface.controls), np.ones(1) if surface.weights is None else np.array(surface.weights)
    found = [float(np.max(np.linalg.norm(points, axis=2))) / size * (float(np.max(weights)) / float(np.min(weights)))]
    for knots, (first, last) in ((surface.knots_u, surface.u_range), (surface.knots_v, surface.v_range)):
        steps = np.diff(np.array(knots))
        found.append(float(np.max(np.abs(knots))) / min(float(np.min(steps[steps > 0])), abs(last - first)))
    return max(found)


class _Lengths:
    """The parameters of a NURBS surface as lengths. Each interval between two knots is stretched by a bound of the speed of the
    surface there, so two places are not farther apart in space than here, however uneven the knots are. They are counted from the knot
    before the face: a huge interval beside it takes no digits. ``size`` is that of the face: of places on its outline, which can be a small
    part of the patch."""

    def __init__(self, domain):
        surface = domain.support
        points, outline = np.array(surface.controls), [curve.chart(np.linspace(0., 1., 9)) for loop, curve in _sides(domain) if not loop]
        weights = np.ones(points.shape[:2]) if surface.weights is None else np.array(surface.weights)
        weights = weights / np.max(weights)
        self.surface, self.scales = _at_zero(surface), []
        self.size = float(min(np.linalg.norm(np.ptp(points, axis=(0, 1))),
                              np.linalg.norm(np.ptp(self.surface.evaluate_many(np.clip(np.concatenate(outline), 0., 1.)), axis=0))))
        for axis, (degree, knots, (first, last)) in enumerate((
                (surface.degree_u, surface.knots_u, surface.u_range), (surface.degree_v, surface.knots_v, surface.v_range))):
            net, weight, knots, longest = np.moveaxis(points, axis, 0), np.moveaxis(weights, axis, 0), np.array(knots), []
            moves, turns = np.linalg.norm(np.diff(net, axis=0), axis=2) * weight[1:], np.abs(np.diff(weight, axis=0))
            spans = [k for k in range(degree, len(net)) if knots[k] < knots[k + 1]]
            for k in spans:                      # the derivative is a mean of these steps, over one of the weights
                steps, rows = slice(k - degree, k), slice(k - degree, k + 1)
                part = (knots[k + 1] - knots[k]) / (knots[k + 1:k + degree + 1] - knots[k - degree + 1:k + 1])
                step = (moves[steps] + turns[steps] * np.linalg.norm(np.ptp(net[rows], axis=(0, 1)))) * part[:, None]
                longest.append(2 ** .5 * degree * np.max(np.max(step, axis=0) / np.min(weight[rows], axis=0))
                               + MARGIN * self.size)
            breaks = (knots[[*spans, spans[-1] + 1]] - first) / (last - first)
            start = np.min(np.concatenate(outline)[:, axis]) if first < last else np.max(np.concatenate(outline)[:, axis])
            start = max(int(np.sum(breaks <= start if first < last else breaks >= start)) - 1, 0)
            places = [*-np.cumsum(longest[:start][::-1])[::-1], 0., *np.cumsum(longest[start:])]            # a difference of sums has fewer digits
            self.scales.append((breaks, places) if first < last else (breaks[::-1], places[::-1]))

    def __call__(self, chart):
        return np.stack([_along(chart[..., axis], *scale) for axis, scale in enumerate(self.scales)], axis=-1)

    def back(self, places):
        """The parameters that belong to places in the lengths, or the nearest."""
        places = [_along(places[..., axis], *(np.array(item)[::1 if scale[1][0] < scale[1][-1] else -1] for item in scale[::-1]))
                  for axis, scale in enumerate(self.scales)]
        return np.clip(np.stack(places, axis=-1), 0., 1.)            # the knots can go on beyond the part of them that is used

    def off(self, parts, degree, halved):
        """A bound of how far parts of a side are from their chords, and which parts reach no knot. Each part has its control points
        in the parameters, in a row: it is in their hull, so it is no farther away than they are, stretched as much as anywhere
        that the hull reaches. Refused where the stretch makes the rounding of a parameter visible: each of the
        ``degree`` steps that made a point rounds it, and so does each time that its part was ``halved``."""
        rounding = 2. ** -53 * (6 * degree + 2 * degree * halved + 14)
        away = np.max(np.abs(parts - _nearest(parts, parts[:, :1], parts[:, -1:])), axis=1)
        low, high, total, smooth = np.min(parts, axis=1) - rounding[:, None], np.max(parts, axis=1) + rounding[:, None], 0., True
        for axis, (breaks, places) in enumerate(self.scales):
            reached = (low[:, None, axis] <= breaks[1:]) & (high[:, None, axis] >= breaks[:-1])
            stretch = np.max(reached * np.abs(np.diff(places) / np.diff(breaks)), axis=1)
            if np.any(stretch * rounding > MARGIN * self.size):
                raise GeometryError("knots of the NURBS face are too close together at a side")
            total = total + (away[:, axis] * stretch) ** 2
            smooth = smooth & (np.sum(reached, axis=1) == 1)
        return np.sqrt(total), smooth

    def apart(self, points, start, end):
        """How far places in the parameters are in space, at most, from a segment there: from its nearest place, or that with their u or v."""
        places = np.stack([points, *(_nearest(points, start, end, np.array(seen)) for seen in ((1, 1), (1, 0), (0, 1)))])
        places = self.surface.evaluate_many(np.clip(places, 0., 1.))
        return np.min(np.linalg.norm(places[1:] - places[0], axis=-1), axis=0)

    def bent(self, points):
        """A chain of places in the parameters, with a corner where it passes a knot, as it has one here."""
        steps, found = np.diff(points, axis=0), []
        for axis, (breaks, _) in enumerate(self.scales):
            low, high = np.minimum(points[:-1, axis], points[1:, axis]), np.maximum(points[:-1, axis], points[1:, axis])
            first = np.searchsorted(breaks, low, "right")
            count = np.maximum(np.searchsorted(breaks, high, "left") - first, 0)
            chord = np.repeat(np.arange(len(steps)), count)
            knot = breaks[np.arange(len(chord)) + np.repeat(first - np.cumsum(count) + count, count)]
            share = (knot - points[chord, axis]) / steps[chord, axis]      # each from the ends of its chord, so errors do not add up
            new = points[chord] + share[:, None] * steps[chord]
            new[:, axis] = knot
            found.append((chord, share, new))
        chord, share, new = map(np.concatenate, zip(*found))
        order = np.lexsort((share, chord))
        points = self(np.insert(points, chord[order] + 1, new[order], axis=0))
        return points[np.concatenate(((True,), np.any(np.diff(points, axis=0) != 0, axis=1)))]


def _bezier_parts(curve):
    """The homogeneous Bezier control points of a plane curve between its knots, in the direction of its domain."""
    from .nurbs import _scaled_weights
    degree, knots, (low, high) = curve.degree, np.array(curve.knots), sorted(curve.domain)
    weights = np.ones(len(curve.controls)) if curve.weights is None else np.array(_scaled_weights(curve.weights))
    points = np.column_stack((np.array(curve.controls) * weights[:, None], weights))
    spans = np.arange(degree, len(points))
    spans = spans[(knots[spans] < knots[spans + 1]) & (knots[spans] < high) & (knots[spans + 1] > low)]
    ends, parts = (np.maximum(knots[spans], low), np.minimum(knots[spans + 1], high)), []
    for number in range(degree + 1):             # de Boor's steps, but the last ``number`` ones to the end of the span
        work = points[spans[:, None] + np.arange(-degree, 1)]
        for step in range(1, degree + 1):
            at = spans[:, None] + np.arange(step - degree, 1)
            before, after = knots[at], knots[at + degree - step + 1]
            place = ends[step > degree - number][:, None]         # both shares from differences: 1 - share would lose digits
            one, two = (((a - b) / (after - before))[..., None] for a, b in ((after, place), (place, before)))
            work = one * work[:, :-1] + two * work[:, 1:]
        parts.append(work[:, 0])
    parts = np.stack(parts, axis=1)
    return parts if curve.domain[0] < curve.domain[1] else parts[::-1, ::-1]


def _halves(parts):
    """The control points of both halves of Bezier curves."""
    first, second = [], []
    while parts.shape[1]:
        first.append(parts[:, 0])
        second.append(parts[:, -1])
        parts = (parts[:, :-1] + parts[:, 1:]) / 2
    return np.stack(first, axis=1), np.stack(second[::-1], axis=1)


def _chords(curve, lengths):
    """A side of a NURBS face as chords in its parameters: its parts from knot to knot, halved until all are close to their chords.
    A bound (``off``) tells that, but it can be far too large. Once it is below half of ``CERTAIN``, samples tell it of a part that reaches no
    knot of the surface, which is smooth there. One side of a knot can be much steeper than the other, unseen by samples.
    Returns also how far the side is from them in the ``lengths``, or more: as far as the control points of eighths of its parts,
    which have the side in their hull. Samples can miss that, with uneven weights."""
    parts = _bezier_parts(curve.pcurve)
    net = parts[..., :2] / parts[..., 2:]
    rounding = 1e-12 * lengths.size + 1e-15 * np.max(np.abs(curve.support.controls))
    degree, limit = parts.shape[1] - 1, MARGIN / 2 * lengths.size
    halved = np.zeros(len(parts))
    if lengths.off(net.reshape(1, -1, 2), degree, halved[:1])[0][0] <= rounding:
        return lengths.bent(curve.chart(np.array((0., 1.)))), rounding
    places = .5 - .5 * np.cos(np.pi * (np.arange(degree + 2) + .5) / (degree + 2))
    mean = np.array([[math.comb(degree, k) * t ** k * (1 - t) ** (degree - k) for k in range(degree + 1)] for t in places])
    while True:
        bound, smooth = lengths.off(net, degree, halved)
        far, smooth = bound > limit, smooth & (bound <= CERTAIN / 2 * lengths.size)
        inner = mean @ parts[far & smooth]
        far[far & smooth] = np.max(lengths.apart(np.moveaxis(inner[..., :2] / inner[..., 2:], 1, 0), net[far & smooth, 0],
                                                 net[far & smooth, -1]), axis=0, initial=0.) > limit
        if not np.any(far):
            break
        if len(parts) + np.sum(far) > _PIECES:
            raise GeometryError("a side of the NURBS face bends too much to be sampled")
        first, second = _halves(parts[far])
        at = np.arange(len(parts)) + np.cumsum(far) - far
        parts, halved = np.repeat(parts, 1 + far, axis=0), np.repeat(halved + far, 1 + far)
        parts[at[far]], parts[at[far] + 1] = first, second
        net = parts[..., :2] / parts[..., 2:]
    fine = parts
    for _ in range(3):
        fine = np.concatenate(_halves(fine), axis=1).reshape(-1, degree + 1, 3)          # the two halves of a part follow each other
    fine = lengths(fine[..., :2] / fine[..., 2:]).reshape(len(parts), -1, 2)
    away = np.max(_distance(fine, lengths(net[:, :1]), lengths(net[:, -1:])), axis=1)
    away = float(np.max(np.where(smooth, np.minimum(away, bound), bound)))
    points, fixed = np.clip(np.concatenate((net[:, 0], net[-1:, -1])), 0., 1.), curve._iso_fixed()
    points[[0, -1]] = curve.chart(np.array((0., 1.)))
    if fixed is not None:
        points[:, fixed[0]] = points[0, fixed[0]]
    return lengths.bent(points), away + rounding


def _trim(domain, lengths, tolerance, poll):
    """The outline of a NURBS face in the ``lengths`` of its parameters, and how far its curved sides are from it there."""
    sides, away = [], 0.
    for loop, curve in _sides(domain):
        poll()
        points, off = _chords(curve, lengths)
        away = max(away, off)
        sides += [(loop, start, end, None) for start, end in zip(points, points[1:])]
    if 2. ** -48 * max(float(np.max(np.abs(start))) for _, start, *_ in sides) > MARGIN * lengths.size:
        raise GeometryError("a part of the NURBS face is stretched too much to be compared with its sides")
    return _Outline(sides, tolerance), away


def _restriction(degree, first, last):
    """The matrices that give the Bezier control points of the parts from ``first`` to ``last`` of polynomials."""
    rows = []
    for number in range(degree + 1):
        work = np.broadcast_to(np.eye(degree + 1), (len(first), degree + 1, degree + 1))
        for step in range(degree):
            at = (first if step < degree - number else last)[:, None, None]
            work = (1 - at) * work[:, :-1] + at * work[:, 1:]
        rows.append(work[:, 0])
    return np.stack(rows, axis=1)


#: The rounding of a control point of ``_restriction``: every step is a mean, so it is less than this part of the largest one.
_RESTRICTED = 2. ** -47


def _derivatives(net, widths, scale):
    """Bounds of the derivatives s, x, ss, sx, xx of polynomials with vector values over rectangles with these ``widths``. ``scale`` is the size
    of the control points before their ``_restriction``, which can cancel."""
    degrees, (s, x) = (net.shape[1] - 1, net.shape[2] - 1), widths
    size = lambda values: np.max(np.linalg.norm(values, axis=-1), axis=(1, 2), initial=0.)
    error, one, two = _RESTRICTED * scale, np.diff(net, axis=1), np.diff(net, axis=2)
    return (degrees[0] * (size(one) + 2 * error) / s, degrees[1] * (size(two) + 2 * error) / x,
            degrees[0] * (degrees[0] - 1) * (size(np.diff(one, axis=1)) + 4 * error) / s ** 2,
            degrees[0] * degrees[1] * (size(np.diff(one, axis=2)) + 4 * error) / s / x,
            degrees[1] * (degrees[1] - 1) * (size(np.diff(two, axis=2)) + 4 * error) / x ** 2)


def _share_of(rows, size):
    """Exact numbers as parts of a ``size``: each may be too large or too small for a floating-point number."""
    return np.array([[float(value / size) for value in row] for row in rows])


#: The least width of a rectangle for ``_Bends``, as a part of the box of the arc.
SLIVER = 1e-9


class _Bends:
    """How far a section of a patch can be from the chords between its samples, at most. Samples alone do not tell: a dip can be much
    narrower than their distance. A section is a chain of arcs, each in a box of the parameters where the height G above the plane rises
    in one of them, x, everywhere: there x = f(s), with f' = -Gs / Gx and f'' = -(Gss + 2 Gsx f' + Gxx f'^2) / Gx. The control points of
    G and of the patch, for the rectangle around a piece of the arc, bound these and the second derivative of the place in space;
    a curve is no farther from a chord than an eighth of that times the square of its step."""

    def __init__(self, lengths, surface):
        self.lengths, self.surface, self.nets = lengths, surface, None

    def _net(self, arc):
        """The homogeneous control points of the patch where the box of an arc is, around its middle, and the ranges of that part."""
        from .plane_nurbs import sub_patches_of
        if self.nets is None:                    # exact, so that nothing is lost far from the origin
            middle = [Fraction(float(value)) for value in np.mean(np.array(self.surface.controls), axis=(0, 1))]
            parts = [sub_patches_of([Fraction(int(axis == k)) for k in range(3)], middle[axis] if axis < 3 else Fraction(-1), self.surface)
                     for axis in range(4)]
            size = max(value for part in parts[3] for row in part.coefficients for value in row)             # of the weights
            self.nets = [(np.stack([_share_of(part.coefficients, size) for part in same], axis=-1), same[0]) for same in zip(*parts)]
        net, part = self.nets[arc.box.patch]
        return net, part.u_range, part.v_range

    def __call__(self, arc, first, last, places, blur=2. ** -52):
        """For pieces of an ``arc`` from ``first`` to ``last`` (0..1, wrong by ``blur`` at most), with their ``places`` in the parameters 0..1 of
        the patch, five each at even steps: the bounds in space and in the ``lengths``, or infinity."""
        turned, box, count = arc.slicing, arc.box, len(first)
        (net, *whole), ranges = self._net(arc), [box.u_range, box.v_range]
        height = _share_of(box.coefficients, max(abs(value) for row in box.coefficients for value in row))[..., None]
        if turned:
            net, height, whole, ranges = np.swapaxes(net, 0, 1), np.swapaxes(height, 0, 1), whole[::-1], ranges[::-1]
        ends = [np.clip([float((at - ranges[0][0]) / (ranges[0][1] - ranges[0][0])) for at in (arc.s0, arc.s1)], 0., 1.)]
        s = np.stack([ends[0][0] + at * (ends[0][1] - ends[0][0]) for at in (first, last)])        # all in 0..1 of the box
        around = [Fraction(float(end)) for end in (self.surface.u_range, self.surface.v_range)[1 - turned]]
        low, width = ((value - start) / (around[1] - around[0]) for value, start in (
            (ranges[1][0], around[0]), (ranges[1][1] - ranges[1][0], 0)))                   # exact: the knots can be far from zero, and close
        x = np.clip((places[..., 1 - turned] - float(low)) / float(width), 0., 1.)
        lost = 2. ** -51 / abs(float(width))     # by the rounding of a place, in this box
        least, most, step = np.min(x, axis=1), np.max(x, axis=1), np.abs(s[1] - s[0]) / 4 + blur
        # a rectangle is never narrower than ``SLIVER``, or the differences of its control points would be rounding
        spare = np.maximum(SLIVER - 4 * step, 0.) + blur
        s = np.maximum(np.minimum(*s) - spare, 0.), np.minimum(np.maximum(*s) + spare, 1.)
        room, held = .75 * np.max(np.abs(np.diff(x, axis=1)), axis=1) + SLIVER + 2 * lost, np.zeros(count, dtype=bool)
        parts = lambda net, s, x: np.einsum("nik,njl,klc->nijc", _restriction(net.shape[0] - 1, *s), _restriction(net.shape[1] - 1, *x), net)
        for _ in range(5):                       # a rectangle that the curve cannot leave between two samples, by its slope there
            x = np.clip(least - room, 0., 1.), np.clip(most + room, 0., 1.)
            widths = s[1] - s[0], x[1] - x[0]
            local = parts(height, s, x)
            rises = np.diff(local, axis=2)
            rise = np.maximum(np.min(rises, axis=(1, 2, 3)), np.min(-rises, axis=(1, 2, 3))) - 2 * _RESTRICTED
            rise = rise * (local.shape[2] - 1) / widths[1]
            slopes = _derivatives(local, widths, 1.)              # the largest height is 1
            slope = np.divide(slopes[0], rise, out=np.full(count, np.inf), where=rise > 0)
            held = (slope * step / 2 + lost <= room) | (x[0] <= 0) & (x[1] >= 1) & (rise > 0)
            if np.all(held):
                break
            room = np.where(held, room, np.minimum(np.maximum(2 * room, .6 * slope * step + 2 * lost), 1.))
        slope, rise = np.where(held, slope, 0.), np.where(held, rise, 1.)
        turn = (slopes[2] + 2 * slopes[3] * slope + slopes[4] * slope ** 2) / rise
        # the same rectangle in the part of the patch, whose parameters are longer
        share = [[float((end - all_[0]) / (all_[1] - all_[0])) for end in own] for own, all_ in zip(ranges, whole)]
        inner = [[start + at * (end - start) for at in places] for (start, end), places in zip(share, (s, x))]
        local = parts(net, *(np.clip(item, 0., 1.) for item in inner))
        middle = np.mean(local[..., :3] / local[..., 3:], axis=(1, 2))[:, None, None]
        local[..., :3] -= middle * local[..., 3:]
        scale = 2 * float(np.max(np.linalg.norm(net[..., :3], axis=-1)))
        light, size = np.min(local[..., 3], axis=(1, 2)), np.max(np.linalg.norm(local[..., :3] / local[..., 3:], axis=-1), axis=(1, 2))
        (one, two), (three, four) = ((values[0] + values[1] * slope, values[2] + 2 * values[3] * slope + values[4] * slope ** 2 + values[1] * turn)
                                     for values in (_derivatives(local[..., :3], widths, scale), _derivatives(local[..., 3:], widths, 1.)))
        speed = (one + three * size) / light
        space = (two + 2 * three * speed + four * size) / light
        chart = np.zeros((2, 2))                 # one box is between two knots: the lengths are straight there
        chart[:, 1 - turned] = float(low), float(low + width)
        chart = self.lengths(chart)
        stretch = float(np.max(np.abs(np.diff(chart, axis=0)))) + 2. ** -50 * float(np.max(np.abs(chart)))
        return [np.where(held, step ** 2 / 8 * bound, np.inf) for bound in (space, turn * stretch)]

    def of(self, curve, at, chart):
        """The bounds for pieces of a whole section, five parameters ``at`` each and their places in the parameters 0..1 of the patch."""
        arcs, bounds = curve._arcs(), np.zeros((2, len(at)))
        scaled = at * len(arcs)
        number = np.clip(np.floor(scaled[:, 2]).astype(int), 0, len(arcs) - 1)
        for k in np.unique(number):
            some = number == k
            bounds[:, some] = self(arcs[k], *(np.clip(scaled[some, end] - k, 0., 1.) for end in (0, 4)), chart[some], 2. ** -51 * len(arcs))
        return bounds


def _sampled_cuts(places, bends, count, fine, rough, poll):
    """The cuts of a curve that is known by its points: ``places(parameters)`` gives them for each outline. Its pieces, five
    points each, are taken for parabolas. One without a cut is halved while it can be closer to a side than to its parabola. One with
    a cut is halved until it is a parabola to the slack, and the curve is farther from every side than that ``fine`` before and
    after the cut: where it meets a side at a small angle, the place depends on much less than the slack. Pieces that are not
    longer than ``fine`` are not halved. One that is on a side has a cut at both ends: it can come from inside and go on outside.
    ``bends(parameters)`` tells for each outline how far the pieces can be from the chords between
    their points: more than ``rough`` is only accepted if no side is as close as that."""
    ends, cuts = np.linspace(0., 1., count + 1), []
    at = np.linspace(ends[:-1], ends[1:], 5, axis=1)
    both = [(points.reshape(-1, 5, 2), outline) for points, outline in places(at.ravel())]
    while len(at):
        poll()
        if len(at) > 200 + count:
            raise GeometryError("the line has too many parts")
        again = np.zeros(len(at), dtype=bool)
        for (points, outline), bent in zip(both, bends(at)):
            for k, five in enumerate(points):
                start, one, middle, two, end = five
                bow = 2 * middle - start - end
                off = one + two - 2 * middle + bow / 4, two - one - (end - start) / 2                         # from the parabola
                found = outline.cuts(np.hstack((np.stack((start, middle + bow / 2, end)), np.ones((3, 1)))), five)
                width, off = at[k, 4] - at[k, 0], np.max(np.linalg.norm(off, axis=1))
                chord = float(np.linalg.norm(end - start))
                if outline.follows(five):
                    cuts += at[k, (0, 4)].tolist()
                hidden = not bent[k] <= rough and (len(found) > 0 or not outline.passes(five, bent[k]))
                if hidden and width < 1e-9:
                    raise GeometryError("the line bends too much beside a side")
                short = not hidden and (width < 1e-12 or max(chord, float(np.linalg.norm(bow))) <= fine)
                if len(found):
                    beside = (found + np.array(((-1.,), (1.,))) * fine / max(chord, fine)).reshape(-1, 1)
                    beside = start + beside * (end - start) + 2 * beside * (1 - beside) * bow
                    if short or not hidden and off <= outline.slack and np.all(outline.clear(beside, 2 * off, outline.under(five))):
                        cuts += (at[k, 0] + width * found).tolist()
                        continue
                again[k] |= hidden or not short and (len(found) > 0 or off > outline.slack and not outline.passes(five, 2 * off, True))
        old = np.concatenate((at[again, :3], at[again, 2:]))
        new = (old[:, 1:] + old[:, :-1]) / 2
        woven = lambda old, new: np.stack((old[:, 0], new[:, 0], old[:, 1], new[:, 1], old[:, 2]), axis=1)
        both = [(woven(np.concatenate((points[again, :3], points[again, 2:])), more.reshape(-1, 2, 2)), outline)
                for (points, outline), (more, _) in zip(both, places(new.ravel()))] if len(new) else []
        at = woven(old, new)
    return np.array(cuts)


def _joints(curve, count):
    """Where a part of a section with ``count`` arcs goes from one to the next: it passes no knot between those places."""
    first, last = curve.domain
    inner = np.arange(math.floor(min(first, last) * count) + 1, math.ceil(max(first, last) * count)) / count
    return (inner - first) / (last - first)


def _least_change(curve, at, chart, plane, lengths, measure):
    """The least of some measures of how the height of a patch above a plane changes from a line to eight places around it, ``CERTAIN``
    of the size away: four along the parameters, and four between those. They are looked at in the parameters ``at``, with the places
    ``chart``. Between them they are looked at beside the line, which takes much less time, and on it in up to three places where
    each is least there."""
    steps = CERTAIN * lengths.size * np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)])

    def around(places):
        places = lengths.back(places[:, None] + steps)
        heights = _heights(lengths.surface.evaluate_many(places.reshape(-1, 2)), plane).reshape(-1, len(steps))
        return measure(heights[:, 1:] - heights[:, :1])
    places = lengths(chart)
    least, share = np.min(around(places), axis=0), np.arange(1, 8) / 8
    between = np.sort(np.concatenate(at[:-1, None] + share * np.diff(at)[:, None]))
    beside = around(np.stack([np.interp(between, at, places[:, axis]) for axis in (0, 1)], axis=1))
    lows = set()
    for values, value in zip(beside.T, least):
        padded = np.concatenate(((np.inf,), values, (np.inf,)))
        low = np.flatnonzero((values <= padded[:-2]) & (values <= padded[2:]) & (values < value))
        lows.update(low[np.argsort(values[low])[:3]].tolist())
    if lows:
        least = np.minimum(least, np.min(around(lengths(curve.chart(between[sorted(lows)]))), axis=0))
    return least


def _up_and_down(heights):
    """How far a patch goes up around a place, and down; and up in one direction of a parameter and down in the opposite one. A knot is a
    line along a parameter: between two directions the patch can be steep on both sides of it and flat on it."""
    one, other = heights[:, (0, 2)], heights[:, (1, 3)]
    across = np.maximum(np.minimum(one, -other), np.minimum(-one, other))
    return np.stack((np.max(heights, axis=1), -np.min(heights, axis=1), np.max(across, axis=1)), axis=1)


@_guarded
def nurbs_face_lines(domains, plane, margin, tolerance, poll, unsure=0., known=lambda curve: False):
    """The curves in which a NURBS face and a flat plate cross, and None, or the reason why the pair is refused all the same.
    ``unsure`` is how far the plate can be from ``plane``, with the rounding of the coordinates. Curves that are ``known`` are left out."""
    from .support_curves import PlaneNurbsCurve
    patch, plate = domains
    surface, lengths, (outline, local) = patch.support, _Lengths(patch), _flat_outline(plate, plane, tolerance)
    if not _spread(surface, lengths.size) <= SPREAD:
        raise GeometryError("sizes in the NURBS face differ too much to be calculated")
    trim, away = _trim(patch, lengths, tolerance, poll)
    limit, near, counts, charts, still = shown_within(margin, tolerance), CERTAIN * lengths.size, {}, {}, np.zeros(2)
    wrong = set()
    bends = _Bends(lengths, surface)

    def crossed(plane):
        section = _section(plane, surface, poll)
        if section.coincident:
            raise GeometryError("they lie in one plane")
        return [(PlaneNurbsCurve.from_plane(plane, surface, number), len(path.arcs), {}) for number, path in enumerate(section.paths)]

    def lines(curves, aside=still, inside=still, own=True, rough=10 * near, shown=False):
        """The parts of some curves that are in both outlines, or in that of the flat plate only; ``aside`` and ``inside`` are how the curves
        are moved in their frames. A dip that is less than ``rough`` can be missed: the lines that are shown need much less than those
        they are compared with."""
        found = []
        for curve, count, seen in curves:
            poll()

            def bent(at):
                new = [k for k, key in enumerate(at[:, (0, 4)].tolist()) if tuple(key) not in seen]
                if new:
                    chart = charted(at[new].ravel()).reshape(-1, 5, 2)
                    seen.update(zip(map(tuple, at[new][:, (0, 4)].tolist()), bends.of(curve, at[new], chart).T))
                space, own_lengths = np.array([seen[tuple(key)] for key in at[:, (0, 4)].tolist()]).T
                return (own_lengths, space) if own else (space,)

            def charted(at):
                new = [place for place in dict.fromkeys(at.tolist()) if place not in seen]
                if new:                          # an exact place takes a millisecond, and most are the same after a move
                    seen.update(zip(new, curve.chart(np.array(new))))
                return np.array([seen[place] for place in at.tolist()]).reshape(-1, 2)

            def places(at):
                uv = charted(at)
                flat = local(lengths.surface.evaluate_many(uv))[:, :2] + aside, outline
                return ((lengths(uv) + inside, trim), flat) if own else (flat,)

            def seen_there(at):
                held, on = zip(*(side.sees(points) for points, side in places(at)))
                return np.all(held, axis=0), np.any(on, axis=0)
            parts = _split(curve, _sampled_cuts(places, bent, 2 * count, near / 100, rough, poll), seen_there, tolerance)
            if shown:
                wrong.update(id(part) for part, first, last in parts if not _stays(
                    places, bent, 2 * count, first, last, (near - away + tolerance, near + tolerance), poll))
            parts = [part for part, *_ in parts]
            counts.update((id(part), count) for part in parts)
            found += parts
        return [curve for curve in found if not known(curve)]
    whole = crossed(plane)
    found = lines(whole, rough=near / 4, shown=True)

    def on_patch(curve, points):
        uv = charts[id(curve)] = curve.chart(np.linspace(0., 1., len(points)))
        return id(curve) not in wrong and np.all(trim.holds(lengths(uv), limit)) and np.max(
            np.linalg.norm(points - lengths.surface.evaluate_many(uv), axis=1)) <= limit
    kept, failure = _checked(found, outline, local, limit, on_patch, poll)

    def through(curve):
        """Whether a line goes straight through the sides of the flat plate, and of the patch: there it has no other place than its ends
        that is close to a side."""
        both = lambda uv: np.hstack((local(lengths.surface.evaluate_many(uv))[:, :2], lengths(uv)))
        points = both(samples[id(curve)][1])
        part = _part(points[:, :2], near)
        ends = _before_and_behind(lambda at: both(curve.chart(at)), part)
        points[[0, -1]] = ends[:2]
        return [bool(np.all(side.clear(ends[:, axes], near / 10))) and side.passes(points[:, axes], near / 10, was_cut=True)
                for side, axes in ((outline, slice(2)), (trim, slice(2, 4)))]
    corners = np.array(((1., 1.), (1., -1.), (-1., 1.), (-1., -1.)))             # both signs across a side of any direction

    def sampled(curve, chart=None):
        """Parameters of a line with their places: nine, and each where it passes a knot."""
        joints = _joints(curve, counts[id(curve)])
        at = np.concatenate((np.linspace(0., 1., 9), joints))
        chart = curve.chart(at) if chart is None else np.concatenate((chart, curve.chart(joints))) if len(joints) else chart
        order = np.argsort(at, kind="stable")
        return at[order], chart[order]
    if not found and away > tolerance and not all(
            trim.passes(lengths(sampled(curve)[1]), 2 * away) for curve in lines(whole, own=False)) and any(
            np.linalg.norm(np.ptp(curve.evaluate(np.array((0., .5, 1.))), axis=0)) > near
            for corner in corners for curve in lines(whole, still, away * corner)):
        raise GeometryError(UNSURE)              # a curved side hides it, or its chords do
    if kept:
        samples = {id(curve): sampled(curve, charts[id(curve)]) for curve in kept}
        flat, own = map(all, zip(*map(through, kept)))
        up, down, across = np.min([_least_change(curve, *samples[id(curve)], plane, lengths, _up_and_down) for curve in kept], axis=0)
        steady = lambda *moved: _is_steady(found, lines(*moved), near, tolerance)
        # each place of the line has one of the moved lines near it
        if min(up, down) <= 2 * unsure or not own and not all(steady(whole, still, away * corner) for corner in corners):
            raise GeometryError(UNSURE)
        if not (flat and own and across > DOUBT * 2 * unsure):
            for move in (unsure, -unsure):
                moved = crossed(replace(plane, origin=plane.origin + move * plane.normal))
                if not all(steady(moved, unsure * corner) for corner in (still[None] if flat else corners)):
                    raise GeometryError(UNSURE)
                for curve in lines(moved):       # and the reverse: from there the patch comes back to the plane
                    back = _least_change(curve, *sampled(curve), plane, lengths, _up_and_down)[1 if move > 0 else 0]
                    if back <= abs(move):
                        raise GeometryError(UNSURE)
    return kept, failure
