"""Crossings that only :func:`~anygeometry.survey_intersections` shows; no planner uses this.

* a warped four-point plate and a flat plate, in closed form;
* a warped four-point plate and a straight beam, in closed form;
* a NURBS face and a flat plate, by the owner's query of the two faces alone.

A pair may leave the refused ones only when nothing about it can change within the tolerance. :func:`_transversal`
decides that for two plates. It halves the patch until each piece is either farther than the tolerance from the plate,
or crosses it cleanly: surface and surface, an edge of the one and the surface of the other at more than ``SLOPE``, and no
corner, and no two edges, near each other. A contact that only just happens or just fails (a grazing plate, an edge that
stands on the other plate, a corner that touches it) never passes, so it stays refused. The one exception is the
saddle of a warped plate, where the closed form gives all there is. All bounds come from control points, not from samples.

The bounds hold for finite coordinates up to ``1e14`` tolerances and sides, radii and beams of at least ``1e5``
tolerances (1e5 m and 1e-4 m with the usual 1e-9 m); :func:`_in_range` refuses the rest. Rounding is then
less than a tenth of the tolerance, and a number that underflows is far below it. A calculation that meets an overflow, a
division by zero or a NaN is a refusal as well.
"""
from __future__ import annotations

from fractions import Fraction
from functools import wraps
import math

import numpy as np

from .errors import GeometryError

#: Sine of the smallest angle that counts as a crossing. A line is then known within ``tolerance / SLOPE``.
SLOPE = 1e-4
_PIECES, _LEVELS, _CHUNK = 4096, 48, math.pi / 32
_KNOTS = (0., 0., 0., 1., 1., 1.)
UNDECIDED = "they meet at a corner or an edge, or almost touch"


def _in_range(tolerance, points, lengths):
    """Refuse input for which the bounds of this module do not hold (see above). NaN fails too."""
    if not (np.max(np.abs(points)) <= 1e14 * tolerance and np.min(lengths) >= 1e5 * tolerance):
        raise GeometryError("the sizes or coordinates are outside the range of this calculation")


def _guarded(function):
    """Overflow and invalid operations raise an ArithmeticError, which the survey takes as a refusal."""
    @wraps(function)
    def wrapped(*given, **named):
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            return function(*given, **named)
    return wrapped


class _FlatPlate:
    """A flat plate in the frame of its plane: its sides as straight chords ``p``-``q`` with a distance ``pad`` that
    holds the side, and ``turn``, the sine of the largest angle between the side and its chord. ``side`` is the number of
    the side of a chord, ``left`` says for each side whether the plate is on the left of it."""

    def __init__(self, domain, tolerance):
        from .arrangement_geometry import EllipticArc, LinePath
        from .surfaces import Plane
        if not isinstance(domain.support, Plane):
            raise GeometryError("the other face is no flat plate")
        normal = np.asarray(domain.support.normal, dtype=float)
        first = np.asarray(domain.support.u_vector, dtype=float)
        first = first / np.max(np.abs(first))
        first = first - (first @ normal) * normal
        first /= np.linalg.norm(first)
        self.origin = np.asarray(domain.support.origin, dtype=float)
        self.frame = np.stack((first, np.cross(normal, first), normal))
        self.sides, self.left, self.round = [], [], []
        chords, corners, hull, world, lengths = [], [], [], [self.origin], []
        for loop_number, loop in enumerate(domain.boundaries):
            begin, ends = len(chords), []
            for curve in (side.curve for side in loop):
                stations, pad, turn, arc = np.array((0., 1.)), 0., 0., None
                if isinstance(curve, EllipticArc):
                    axes = np.array((curve.u_vector, curve.v_vector), dtype=float)
                    radii = np.linalg.norm(axes, axis=1)
                    world += [curve.center, np.asarray(curve.center) + radii[0], np.asarray(curve.center) + radii[1]]
                    lengths += list(radii)
                    _in_range(tolerance, np.array(world), lengths)
                    count = math.ceil(abs(curve.sweep_angle) / _CHUNK)
                    step, bend = abs(curve.sweep_angle) / count, radii.sum()        # bend: of the second derivative
                    stations, pad = np.linspace(0., 1., count + 1), bend * step ** 2 / 8
                    plane = axes @ self.frame[:2].T
                    turning = plane[0, 0] * plane[1, 1] - plane[0, 1] * plane[1, 0]
                    if abs(turning) < 1e-3 * radii[0] * radii[1]:
                        raise GeometryError("the ellipse of a side is too flat for this calculation")
                    arc = self.local(curve.center)[:2], np.linalg.inv(plane.T), math.copysign(1., turning * curve.sweep_angle), radii.max()
                points = np.asarray(curve.evaluate(stations), dtype=float)
                world += list(points)
                points = self.local(points)
                if arc is not None:
                    turn = bend * step ** 2 / 2 / float(np.min(np.linalg.norm(np.diff(points, axis=0), axis=1)))
                elif not isinstance(curve, LinePath):
                    low, high = (np.asarray(side, dtype=float) for side in curve.bounds())
                    pad, turn = float(np.linalg.norm(high - low)), 2.                 # never crossed cleanly
                    world += [low, high]
                lengths.append(np.max(np.linalg.norm(points - points[0], axis=1)))
                chords += [(*p[:2], *q[:2], pad, turn, len(self.sides)) for p, q in zip(points, points[1:])]
                ends.append((points[0], points[-1]))
                hull += [points[0], points[-1]] if isinstance(curve, LinePath) else list(self.local(_box_corners(*curve.bounds())))
                self.sides.append(curve)
                self.round.append(arc)
            if any(np.linalg.norm(end - start) > tolerance for (_, end), (start, _) in zip(ends, ends[1:] + ends[:1])):
                raise GeometryError("the outline of the flat plate has a gap")
            corners += [end[:2] for pair in ends for end in pair]
            ring = np.array(chords[begin:])[:, :4] - np.tile(chords[begin][:2], 2)
            area = np.sum(ring[:, 0] * ring[:, 3] - ring[:, 1] * ring[:, 2]) / 2
            if not abs(area) > tolerance * np.sum(np.abs(ring[:, 2:] - ring[:, :2])):
                raise GeometryError("the outline of the flat plate has no area")
            self.left += [(area > 0) == (loop_number == 0)] * len(ends)
        self.world, self.lengths = np.array(world, dtype=float), lengths
        _in_range(tolerance, self.world, lengths)
        chords = np.array(chords, dtype=float)
        self.p, self.q, self.pad, self.turn = chords[:, :2], chords[:, 2:4], chords[:, 4], chords[:, 5]
        self.side = chords[:, 6].astype(int)
        self.half, self.middle = (self.q - self.p) / 2, (self.q + self.p) / 2
        self.long = np.linalg.norm(self.half, axis=1)
        self.along = self.half / self.long[:, None]
        self.corners, self.hull = np.array(corners), np.array(hull)

    def beside(self, side, x, y):
        """Positive on the left of a straight or round side, and its largest distance from the side."""
        if self.round[side] is None:
            chord = int(np.flatnonzero(self.side == side)[0])
            (px, py), (ax, ay) = self.p[chord].tolist(), self.along[chord].tolist()
            value = ax * (y - py) - ay * (x - px)
            return value, abs(value)
        (cx, cy), ((a, b), (c, d)), sense, radius = self.round[side]            # a circle of radius 1 around the origin
        value = 1. - math.hypot(a * (x - cx) + b * (y - cy), c * (x - cx) + d * (y - cy))
        return sense * value, abs(value) * radius

    def local(self, points):
        return (np.asarray(points, dtype=float) - self.origin) @ self.frame.T

    def near(self, centre, size):
        """Which sides can meet which boxes: (boxes, sides). A miss is certain."""
        away = centre[:, None] - self.middle[None]
        reach = size[:, None] + np.abs(self.half)[None] + self.pad[None, :, None]
        across = np.abs(self.half[:, 0] * away[..., 1] - self.half[:, 1] * away[..., 0])
        width = size[:, None, 0] * np.abs(self.half[:, 1]) + size[:, None, 1] * np.abs(self.half[:, 0]) + self.pad * self.long
        return np.all(np.abs(away) <= reach, axis=2) & (across <= width)

    def holds(self, points):
        """Whether points that are not near a side are plate."""
        x, y = points[:, None, 0], points[:, None, 1]
        above = (self.p[:, 1] > y) != (self.q[:, 1] > y)
        rise = np.where(self.q[:, 1] == self.p[:, 1], 1., self.q[:, 1] - self.p[:, 1])
        return np.sum(above & (x < self.p[:, 0] + (y - self.p[:, 1]) / rise * (self.q[:, 0] - self.p[:, 0])), axis=1) % 2 == 1

    def with_corner(self, centre, size):
        return np.any(np.all(np.abs(centre[:, None] - self.corners[None]) <= size[:, None], axis=2), axis=1)


def _box_corners(low, high):
    return np.array([[(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def _halved(nets, axis):
    """Both halves of Bezier nets (de Casteljau)."""
    row = np.moveaxis(nets, axis, 0)
    first, last = [row[0]], [row[-1]]
    while len(row) > 1:
        row = (row[:-1] + row[1:]) / 2
        first.append(row[0])
        last.append(row[-1])
    return np.moveaxis(np.array(first), 0, axis), np.moveaxis(np.array(last[::-1]), 0, axis)


def _quartered(nets, sides, places):
    for axis in (1, 2):
        first = 2 * (axis - 1)
        nets = np.concatenate(_halved(nets, axis))
        low, high, left, right = sides.copy(), sides.copy(), places.copy(), places.copy()
        low[:, first + 1] = high[:, first] = False
        left[:, first + 1] = right[:, first] = (places[:, first] + places[:, first + 1]) / 2
        sides, places = np.concatenate((low, high)), np.concatenate((left, right))
    return nets, sides, places


def _transversal(nets, sides, plate, tolerance, *, whole=True, saddle=None):
    """The number of pieces of a patch that cross ``plate`` cleanly (0: they are apart), or None if that is not certain.

    ``nets`` are Bezier nets ``(x w, y w, z w, w)`` in the frame of the plate, ``sides`` says which of u=0, u=1, v=0, v=1
    of each is an edge or a crease. Without ``whole`` the face is a part of the patch, and only 0 can be certain.
    ``saddle`` is a box of parameters in which the closed form is known to be all there is."""
    crossing, places = 0, np.tile((0., 1., 0., 1.), (len(nets), 1))
    pad = 2 * tolerance
    if not np.all(np.isfinite(nets)) or not np.all(nets[..., 3] > 1e-9):
        return None
    rounding = 1e-15 * np.max(np.abs(nets[..., :3] / nets[..., 3:]))
    for _ in range(_LEVELS):
        points = nets[..., :3] / nets[..., 3:]
        low, high = points.min(axis=(1, 2)) - pad, points.max(axis=(1, 2)) + pad
        if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
            return None
        keep = np.flatnonzero(~((low[:, 2] > 0) | (high[:, 2] < 0)))
        centre, size = (low[keep, :2] + high[keep, :2]) / 2, (high[keep, :2] - low[keep, :2]) / 2
        near = plate.near(centre, size)
        part = np.any(near, axis=1) | plate.holds(centre)
        keep, near, centre, size = keep[part], near[part], centre[part], size[part]
        if not len(keep):
            return crossing
        if len(keep) > (_PIECES if whole else _PIECES // 16):
            return None
        nets, sides, places, points = nets[keep], sides[keep], places[keep], points[keep]

        # w dS = dA - S dw with S from the middle of the piece: a ball for each derivative, one for the normal.
        middle = (low[keep] + high[keep]) / 2
        radius = np.linalg.norm(points - middle[:, None, None], axis=3).max(axis=(1, 2))
        moved = nets[..., :3] - middle[:, None, None] * nets[..., 3:]
        balls = []
        for axis in (1, 2):
            step = np.diff(moved, axis=axis).reshape(len(nets), -1, 3)
            weight = np.abs(np.diff(nets[..., 3], axis=axis)).reshape(len(nets), -1).max(axis=1)
            mean = (step.min(axis=1) + step.max(axis=1)) / 2
            balls.append((mean, np.linalg.norm(step - mean[:, None], axis=2).max(axis=1) + radius * weight + rounding))
        (du, ru), (dv, rv) = balls
        nu, nv = np.linalg.norm(du, axis=1), np.linalg.norm(dv, axis=1)
        normal, slack = np.cross(du, dv), nu * rv + nv * ru + ru * rv
        least = SLOPE * (np.linalg.norm(normal, axis=1) + slack) + slack
        level = np.hypot(normal[:, 0], normal[:, 1])
        clean = level > least
        clean &= ~(sides[:, 0] | sides[:, 1]) | (np.abs(dv[:, 2]) - rv > SLOPE * (nv + rv))
        clean &= ~(sides[:, 2] | sides[:, 3]) | (np.abs(du[:, 2]) - ru > SLOPE * (nu + ru))
        clean &= ~((sides[:, 0] | sides[:, 1]) & (sides[:, 2] | sides[:, 3]))
        across = np.abs(normal[:, :2] @ plate.along.T)
        steep = across > least[:, None] + (level + slack)[:, None] * plate.turn[None]         # a side turns in the plane
        clean &= np.all(~near | steep, axis=1)
        clean &= ~(np.any(near, axis=1) & np.any(sides, axis=1)) & ~plate.with_corner(centre, size)
        if saddle is not None:
            clean |= ((places[:, 0] >= saddle[0]) & (places[:, 1] <= saddle[1])
                      & (places[:, 2] >= saddle[2]) & (places[:, 3] <= saddle[3]))
        if whole:
            crossing += int(np.count_nonzero(clean))
            nets, sides, places = nets[~clean], sides[~clean], places[~clean]
        nets, sides, places = _quartered(nets, sides, places)
    return None


# --- faces and beams that meet only where they are joined ----------------------------------------------------

def _pushed_apart(vectors, margin):
    """A unit vector ``m`` with ``m . v >= margin`` for all ``vectors``, or None (Gilbert's algorithm)."""
    at = vectors.mean(axis=0)
    for _ in range(100):
        size = np.linalg.norm(at)
        if size <= margin:
            return None
        values = vectors @ (at / size)
        worst = int(np.argmin(values))
        if values[worst] >= margin:
            return at / size
        step = vectors[worst] - at
        at = at + min(1., -(at @ step) / max(step @ step, 1e-300)) * step
    return None


def _meet_only_at(joint, first, second, margin=SLOPE):
    """Whether the hulls of two sets of points, each with the one or two points ``joint``, meet at those alone: a plane
    through ``joint`` has the other points of the one on this side and those of the other on that side. If ``joint`` is
    only within ``gap`` of a set, they can meet up to ``gap / margin`` from it."""
    joint, vectors = np.asarray(joint, dtype=float), []
    for points, sign in ((first, 1.), (second, -1.)):
        away = np.asarray(points, dtype=float) - joint[0]
        reach = np.linalg.norm(away, axis=1).max()
        if len(joint) == 2:
            along = joint[1] - joint[0]
            along = along / np.linalg.norm(along)
            away = away - np.outer(away @ along, along)
        vectors.append(sign * away / max(reach, 1e-300))
    return _pushed_apart(np.concatenate(vectors), margin) is not None


def _others(points, joint, tolerance):
    """``points`` without those on the point or segment ``joint``."""
    points = np.asarray(points, dtype=float)
    return points[_distance(points, joint) > tolerance]


def _distance(points, joint):
    """The distances of points from a point or a segment."""
    start, along = np.asarray(joint[0]), np.asarray(joint[-1]) - joint[0]
    if not np.any(along):
        return np.linalg.norm(points - start, axis=-1)
    at = np.clip((points - start) @ along / (along @ along), 0., 1.)
    return np.linalg.norm(points - start - at[..., None] * along, axis=-1)


def _joined_only(outlines, patch, plate, tolerance):
    """Whether a patch and a plate that share one straight edge or one corner in the model meet nowhere else.

    ``patch`` holds its control points in the frame of the plate, ``outlines`` the edges and corners of both faces in the
    model: ``(edge -> its two vertices, vertex -> position)``."""
    (edges, corners), (others, more) = outlines
    shared, common = edges.keys() & others.keys(), corners.keys() & more.keys()
    if not (len(common) == 1 and not shared or len(shared) == 1 and set(edges[next(iter(shared))]) == common):
        return False
    joint = plate.local([corners[vertex] for vertex in sorted(common)])
    # A curved edge leaves points beside the joint; what is left out can only move the end of the joint by the tolerance.
    hulls = [_others(points, joint, SLOPE * tolerance) for points in (patch, plate.hull)]
    return all(len(points) for points in hulls) and _meet_only_at(joint, *hulls)


# --- a warped plate and a flat plate ---------------------------------------------------------------------------

def _bilinear(ring, u, v):
    return (1 - u) * (1 - v) * ring[0] + u * (1 - v) * ring[1] + u * v * ring[2] + (1 - u) * v * ring[3]


def _side_lengths(ring):
    return np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)


def _exact_heights(ring, support):
    """The heights of four points above a plane, times one common factor, as exact numbers: which way the branches of a
    hyperbola go, and whether they meet, may depend on the last bit."""
    exact = lambda point: [Fraction(float(value)) for value in point]
    origin, (a, b, c), (d, e, f) = map(exact, (support.origin, support.u_vector, support.v_vector))
    normal = b * f - c * e, c * d - a * f, a * e - b * d
    return [sum((x - o) * n for x, o, n in zip(exact(point), origin, normal)) for point in ring]


def _centre(h):
    """``(u, v, height)`` of the centre of the hyperbola ``height = 0``, or None: it has none."""
    twist = h[0] - h[1] + h[2] - h[3]
    return (-(h[3] - h[0]) / twist, -(h[1] - h[0]) / twist, h[0] - (h[1] - h[0]) * (h[3] - h[0]) / twist) if twist else None


def _level_lines(ring, h, tolerance):
    """The lines ``height = 0`` of a bilinear plate, as rational quadratic controls ``(points, middle weight)``.

    ``h``, exact, are the heights of the corners. The height is bilinear in (u, v): a hyperbola with axes parallel to u and v,
    whose arms are lines of the plate. One piece of it is a conic in space, with the end points ``S(u0, v0)``,
    ``S(u1, v1)`` and the middle control point ``(S(u1, v0) + r S(u0, v1)) / (1 + r)``, where r is the ratio of the
    distances to an arm. The arms take its place only if it is within the tolerance of them in space."""
    twist, centre = h[0] - h[1] + h[2] - h[3], _centre(h)
    if centre is not None:
        # on a branch (u - u') (v - v') is constant, so its nearest point is the square root of that from both arms
        apart = math.sqrt(abs(float(centre[2] / twist)))
        if apart * 4 * float(np.max(_side_lengths(ring))) <= tolerance:
            arms = [((at, 0), (at, 1)) if axis == 0 else ((0, at), (1, at)) for axis, at in enumerate(centre[:2]) if 0 <= at <= 1]
            ends = [[_bilinear(ring, *map(float, end)) for end in arm] for arm in arms]
            return [(np.array((a, (a + b) / 2, b)), 1.) for a, b in ends]
    positive, hits = [value >= 0 for value in h], {}
    for side, (start, along) in enumerate((((0, 0), (1, 0)), ((1, 0), (0, 1)), ((1, 1), (-1, 0)), ((0, 1), (0, -1)))):
        a, b = h[side], h[(side + 1) % 4]
        if positive[side] != positive[(side + 1) % 4]:
            hits[side] = tuple(s + a / (a - b) * d for s, d in zip(start, along))
    if len(hits) == 4:                      # the centre lies inside: it is joined to two corners, the others are cut off
        pairs = [(hits[(corner - 1) % 4], hits[corner]) for corner in range(4) if positive[corner] != (centre[2] >= 0)]
    else:
        pairs = [tuple(hits.values())] if hits else []
    found = []
    for (u0, v0), (u1, v1) in pairs:
        if (u0, v0) == (u1, v1):
            continue                        # a corner of height zero
        start, end = ((1 - u) * (h[3] - h[0]) + u * (h[2] - h[1]) for u in (u0, u1))
        if not start or not end:            # then u is constant, or it is an arm
            start, end = ((1 - v) * (h[1] - h[0]) + v * (h[2] - h[3]) for v in (v1, v0))
        ratio = end / start if start else 0
        if not Fraction(1, 10 ** 30) < ratio < 10 ** 30:
            raise GeometryError(UNDECIDED)
        ratio, u0, v0, u1, v1 = map(float, (ratio, u0, v0, u1, v1))
        count = max(1, math.ceil(abs(math.log(ratio, 4)) - 1e-9))              # even pieces, so that a viewer can sample them
        step = ratio ** (1 / count)
        share = lambda k, q: k / count if abs(q - 1) < 1e-9 else (q ** k - 1) / (q ** count - 1)
        uv = [(u0 + (u1 - u0) * share(k, step), v0 + (v1 - v0) * share(k, 1 / step)) for k in range(count + 1)]
        for (a, b), (c, d) in zip(uv, uv[1:]):
            middle = (_bilinear(ring, c, b) + step * _bilinear(ring, a, d)) / (1 + step)
            found.append((np.array((_bilinear(ring, a, b), middle, _bilinear(ring, c, d))), (1 + step) / (2 * math.sqrt(step))))
    return found


def _cut(net, plate, side):
    """Where a piece that crosses a side at most once does so, in 0..1, and whether it starts and ends in the plate."""
    p, q, r = net[:, [0, 1, 3]].tolist()

    def inside(t):
        x, y, w = ((1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c for a, b, c in zip(p, q, r))
        return (plate.beside(side, x / w, y / w)[0] >= 0) == plate.left[side]
    first, last, low, high = inside(0.), inside(1.), 0., 1.
    while first != last and low < (middle := (low + high) / 2) < high:
        low, high = (middle, high) if inside(middle) == first else (low, middle)
    return low, first, last


def _inside(pieces, plate, tolerance):
    """The parts in the plate of plane curves ``(points, middle weight)``, and whether they are certainly all of it.

    The curves are halved until a piece is clear of all sides, or crosses one of them once at an angle, away from the
    corners. A piece that stays near a side is left out, unless it runs along a straight one."""
    from .arrangement_geometry import LinePath
    from .nurbs import NurbsCurve
    curves, nets = [], []
    for points, weight in pieces:
        if not np.linalg.norm(points[2] - points[0]):
            return [], False
        rest = points[2] - points[0]
        rest = rest / np.linalg.norm(rest)
        if np.linalg.norm(np.cross(points[1] - points[0], rest)) <= 1e-3 * tolerance:
            points, weight = np.array((points[0], (points[0] + points[2]) / 2, points[2])), 1.
            curves.append(lambda a, b, line=LinePath(tuple(points[0].tolist()), tuple(points[2].tolist())): line.subcurve(a, b))
        else:
            curves.append(lambda a, b, data=(tuple(map(tuple, points.tolist())), (1., float(weight), 1.)):
                          NurbsCurve(2, _KNOTS, *data, (a, b)))
        weights = np.array((1., weight, 1.))[:, None]
        nets.append(np.hstack((plate.local(points) * weights, weights)))
    if not nets:
        return [], True
    nets, whose, low, width = np.array(nets), np.arange(len(nets)), np.zeros(len(nets)), 1.
    parts, cuts, certain, pad = [[] for _ in nets], [{} for _ in nets], True, 2 * tolerance
    rounding = 1e-15 * np.max(np.abs(nets))
    straight = np.array([curve is None for curve in plate.round])[plate.side] & (plate.pad == 0)
    for _ in range(_LEVELS):
        if not len(nets):
            break
        if len(nets) > _PIECES:
            return [], False
        points = nets[..., :2] / nets[..., 3:]
        least, most = points.min(axis=1) - pad, points.max(axis=1) + pad
        centre, size = (least + most) / 2, (most - least) / 2
        near, held = plate.near(centre, size), plate.holds(centre)
        moved = nets[..., :2] - centre[:, None] * nets[..., 3:]
        step, weight = np.diff(moved, axis=1), np.abs(np.diff(nets[..., 3], axis=1)).max(axis=1)
        mean = (step[:, 0] + step[:, 1]) / 2
        slack = np.linalg.norm(step - mean[:, None], axis=2).max(axis=1) + np.linalg.norm(size, axis=1) * weight + rounding
        speed = np.linalg.norm(mean, axis=1) + slack
        across = np.abs(mean[:, :1] * plate.along[None, :, 1] - mean[:, 1:] * plate.along[None, :, 0])
        steep = across - slack[:, None] > (SLOPE + plate.turn)[None] * speed[:, None]
        clean = np.all(~near | steep, axis=1) & ~plate.with_corner(centre, size)
        split = []
        for k in range(len(nets)):
            start, end, chords = low[k], low[k] + width, np.flatnonzero(near[k])
            if not len(chords):
                parts[whose[k]].append((start, end, bool(held[k])))
            elif clean[k] and len(set(plate.side[chords])) == 1:
                side = int(plate.side[chords[0]])
                at, first, last = _cut(nets[k], plate, side)
                at = start + at * width
                parts[whose[k]] += [(start, at, first), (at, end, last)]
                if first != last:
                    cuts[whose[k]][at] = side
            elif any(straight[c] and np.all(_distance(points[k], (plate.p[c], plate.q[c])) <= tolerance) for c in chords):
                parts[whose[k]].append((start, end, True))
                certain = False
            elif np.max(size[k]) <= 4 * pad:
                certain = False
            else:
                split.append(k)
        width /= 2
        nets, whose, low = np.concatenate(_halved(nets[split], 1)), np.tile(whose[split], 2), np.concatenate((low[split], low[split] + width))
    certain, found = certain and not len(nets), []
    for curve, own, at_side in zip(curves, parts, cuts):
        kept = []
        for start, end, held in sorted(own):
            if held and start < end:
                if kept and kept[-1][1] == start:
                    kept[-1][1] = end
                else:
                    kept.append([start, end])
        for start, end in kept:
            part = curve(start, end)
            for at, t in ((start, 0.), (end, 1.)):
                if at in at_side:
                    x, y, _ = plate.local(part.evaluate(t)).tolist()
                    if not plate.beside(at_side[at], x, y)[1] <= tolerance / 2:
                        raise GeometryError("the end of the line in the flat plate is not accurate enough")
            found.append(part)
    return found, certain


def _around_centre(h, local, plate, tolerance):
    """A box of parameters around the centre of the hyperbola, clear of all edges, or None. The two arms or the two branches
    in it are exact for the stored coordinates, so they are all there is, however close they pass."""
    heights, centre = local[:, 2], _centre(h)
    if centre is None or not all(0 < at < 1 for at in centre[:2]) \
            or abs(heights[0] - heights[1] + heights[2] - heights[3]) < 4e6 * tolerance:
        return None
    u, v = map(float, centre[:2])
    for half in (1 / 8, 1 / 32, 1 / 128):
        box = u - half, u + half, v - half, v + half
        if min(box) > 0 and max(box) < 1:
            corners = np.array([_bilinear(local, a, b)[:2] for a in box[:2] for b in box[2:]])
            low, high = corners.min(axis=0) - 2 * tolerance, corners.max(axis=0) + 2 * tolerance
            if not np.any(plate.near((low + high)[None] / 2, (high - low)[None] / 2)):
                return box
    return None


@_guarded
def warped_plate_lines(ring, domain, outlines, tolerance):
    """The curves in which a warped plate and a flat one cross, and None, or the reason why there may be more."""
    ring, plate = np.asarray(ring, dtype=float), _FlatPlate(domain, tolerance)
    _in_range(tolerance, ring, _side_lengths(ring))
    local, h = plate.local(ring), _exact_heights(ring, domain.support)
    net = np.concatenate((local[[0, 3, 1, 2]].reshape(1, 2, 2, 3), np.ones((1, 2, 2, 1))), axis=3)
    count = _transversal(net, np.ones((1, 4), dtype=bool), plate, tolerance, saddle=_around_centre(h, local, plate, tolerance))
    if count == 0 or count is None and _joined_only(outlines, local, plate, tolerance):
        return (), None
    if np.max(np.abs(local[:, 2])) <= SLOPE * np.linalg.norm(np.ptp(ring, axis=0)):
        return (), "they almost lie in one plane"
    curves, certain = _inside(_level_lines(ring, h, tolerance), plate, tolerance)
    for curve in curves:
        if not np.max(np.abs(plate.local(curve.evaluate(np.linspace(0., 1., 5)))[:, 2])) <= tolerance / 2:
            return (), "the line is not accurate enough"
    return tuple(curves), None if certain and count is not None else UNDECIDED


@_guarded
def warped_plate_touches(ring, vertices, domain, outlines, tolerance):
    """Whether a warped plate on one side of a flat one, for which the planner's rule has found no line, may touch it with
    a corner or a side. No, where such a corner is one of both plates in the model."""
    ring = np.asarray(ring, dtype=float)
    low = np.abs((ring - domain.support.origin) @ domain.support.normal) <= tolerance
    if not np.any(low) or any(low[k] and vertex in outlines[1][1] for k, vertex in enumerate(vertices)):
        return False
    plate = _FlatPlate(domain, tolerance)
    _in_range(tolerance, ring, _side_lengths(ring))
    points = plate.local(ring[low])[:, :2]
    if np.any(plate.near(points, np.full_like(points, 2 * tolerance)) | plate.holds(points)):
        return True
    sides = [(np.array((ring[k], (ring[k] + ring[k - 1]) / 2, ring[k - 1])), 1.) for k in range(4) if low[k] and low[k - 1]]
    curves, certain = _inside(sides, plate, tolerance)
    return bool(curves) or not certain


# --- a warped plate and a straight beam ------------------------------------------------------------------------

def _real_roots(a, b, c):
    """The real roots of ``a x^2 + b x + c``, without cancellation."""
    inner = b * b - 4 * a * c
    if inner < 0:
        return []
    q = -(b + math.copysign(math.sqrt(inner), b)) / 2
    return sorted({root for top, bottom in ((q, a), (c, q)) if bottom for root in (top / bottom,) if math.isfinite(root)})


def _projected_roots(ring, tolerance):
    """The parameters where a bilinear map of the plane is zero, each with its uncertainty, or None if the map comes
    within ``tolerance`` of zero anywhere else in the unit square, or without a clear root. u is eliminated: the
    cross product of ``p + v b`` and ``a + v c`` is quadratic in v, and at most ``tolerance |a + v c|`` near a zero."""
    cross = lambda x, y: float(x[0] * y[1] - x[1] * y[0])
    size = float(np.max(np.abs(ring)))
    p, a, b, c = ring[0], ring[1] - ring[0], ring[3] - ring[0], ring[0] - ring[1] + ring[2] - ring[3]
    second, first, zeroth = cross(b, c), cross(p, c) + cross(b, a), cross(p, a)
    edge, band = 1e-3, 2 * tolerance * 1.01 * max(np.linalg.norm(a), np.linalg.norm(a + c)) + 1e-14 * size ** 2
    value = lambda v: (second * v + first) * v + zeroth
    marks = sorted({-edge, 1 + edge, *(v for shift in (-band, band) for v in _real_roots(second, first, zeroth + shift)
                                       if -edge < v < 1 + edge)})
    found = []
    for low, high in zip(marks, marks[1:]):
        if abs(value((low + high) / 2)) > band:
            continue
        if low == -edge and high < 0 or high == 1 + edge and low > 1:
            continue
        roots = [v for v in _real_roots(second, first, zeroth) if low <= v <= high]
        if high - low > SLOPE or len(roots) != 1 or value(low) * value(high) >= 0:
            return None
        v, along = roots[0], a + roots[0] * c
        square = float(along @ along)
        if square <= (tolerance / SLOPE) ** 2:
            return None
        u = -float((p + v * b) @ along) / square
        found.append((u, v, (2 * tolerance + (np.linalg.norm(b) + np.linalg.norm(c)) * (high - low)) / math.sqrt(square), high - low))
    return found


@_guarded
def warped_plate_hits(ring, curve, tolerance, own_side=None):
    """The contacts ``(parameter, position)`` of a straight axis with a warped plate, or a refusal. ``own_side`` is the
    number of the side of the plate that the axis is."""
    from .arrangement_geometry import LinePath
    if type(curve) is not LinePath:
        raise GeometryError("a warped plate has no qualified predicate for curved beams")
    ring, start, end = (np.asarray(item, dtype=float) for item in (ring, curve.start, curve.end))
    length = np.linalg.norm(end - start)
    _in_range(tolerance, np.vstack((ring, start, end)), [length, *_side_lengths(ring)])
    along = (end - start) / length
    side = np.eye(3)[int(np.argmin(np.abs(along)))]
    side = np.cross(along, side)
    side /= np.linalg.norm(side)
    flat = (ring - start) @ np.stack((side, np.cross(along, side))).T
    size = np.linalg.norm(np.ptp(ring, axis=0))
    rounding = 1e-15 * float(np.max(np.abs(ring - start)))
    if own_side is not None:                # seen along the axis: the lines of the plate that start on it leave it
        far = flat[[(own_side + 2) % 4, (own_side + 3) % 4]]
        step = far[1] - far[0]
        at = min(1., max(0., -float(far[0] @ step) / max(float(step @ step), 1e-300)))
        if np.linalg.norm(far[0] + at * step) <= SLOPE * size:
            raise GeometryError(UNDECIDED)
        return ()
    for order, swap in (((0, 1, 2, 3), False), ((0, 3, 2, 1), True)):
        roots = _projected_roots(flat[list(order)], tolerance)
        if roots is None:
            continue
        hits, clear = [], True
        for u, v, du, dv in roots:
            (u, du), (v, dv) = ((v, dv), (u, du)) if swap else ((u, du), (v, dv))
            place = _bilinear(ring, min(1., max(0., u)), min(1., max(0., v)))
            at = min(1., max(0., float((place - start) @ along / length)))
            away = np.linalg.norm(place - curve.evaluate(at))
            wrong = max(away, rounding) if 0 <= u <= 1 and 0 <= v <= 1 and 0 < at < 1 else rounding
            if away <= tolerance and wrong / tolerance * 2 * size * (du + dv) <= tolerance:
                hits.append((at, tuple(map(float, curve.evaluate(at)))))        # within the tolerance of a crossing or an edge
            elif away <= tolerance:
                clear = False
            elif away <= tolerance + 2 * size * (du + dv):
                clear = False
        if clear:
            return tuple(sorted(set(hits)))
    if _pushed_apart(np.concatenate((ring - start, ring - end)), 2 * tolerance) is not None:
        return ()                           # only the line beyond the beam is near
    for at, tip, other in ((0., start, end), (1., end, start)):
        corners = np.linalg.norm(ring - tip, axis=1)
        joints = [ring[[int(np.argmin(corners))]]] if corners.min() <= tolerance else [
            ring[[k, (k + 1) % 4]] for k in range(4) if not len(_others([tip], ring[[k, (k + 1) % 4]], tolerance))]
        for joint in joints:                # an end on the outline, and the rest of the beam leads away from the plate
            gap = _distance(tip, joint)     # they can cross up to gap / margin from the end: this may be half the tolerance
            margin = max(SLOPE, 2 * gap / tolerance)
            if margin < 1 and _meet_only_at(joint, _others(ring, joint, SLOPE * tolerance), [other], margin):
                return ((at, tuple(map(float, tip))),)
    raise GeometryError(UNDECIDED)


# --- a NURBS face and a flat plate -----------------------------------------------------------------------------

def _bezier_nets(surface, plate):
    """The patch as Bezier nets in the frame of ``plate``, and which of their sides are edges or creases."""
    from .nurbs import _scaled_weights
    controls = np.asarray(surface.controls, dtype=float)
    weights = np.ones(controls.shape[:2]) if surface.weights is None else _scaled_weights(surface.weights)
    net = np.concatenate((plate.local(controls) * weights[..., None], weights[..., None]), axis=2)

    def spans(degree, knots, limits):
        low, high = sorted(limits)
        inner = sorted({low, high, *(knot for knot in knots if low < knot < high)})
        sharp = [knot in (low, high) or knots.count(knot) >= degree for knot in inner]
        return [(max(i for i, knot in enumerate(knots) if knot <= a), a, b, *ends)
                for a, b, ends in zip(inner, inner[1:], zip(sharp, sharp[1:]))]

    def piece(rows, degree, knots, span, low, high):        # the blossom at low..low, high..high (de Boor)
        out = []
        for j in range(degree + 1):
            d = list(rows[span - degree:span + 1])
            for r in range(1, degree + 1):
                at = high if r <= j else low
                for k in range(degree, r - 1, -1):
                    left, right = knots[span - degree + k], knots[span + 1 + k - r]
                    d[k] = d[k - 1] + (at - left) / (right - left) * (d[k] - d[k - 1])
            out.append(d[degree])
        return np.array(out)
    nets, sides = [], []
    for span, low, high, *first in spans(surface.degree_u, surface.knots_u, surface.u_range):
        rows = np.swapaxes(piece(net, surface.degree_u, surface.knots_u, span, low, high), 0, 1)
        for other, start, end, *second in spans(surface.degree_v, surface.knots_v, surface.v_range):
            nets.append(np.swapaxes(piece(rows, surface.degree_v, surface.knots_v, other, start, end), 0, 1))
            sides.append((*first, *second))
    return np.array(nets), np.array(sides, dtype=bool)


def _is_whole_patch(domain):
    """Whether the outline of a face runs along the edges of its patch: all of the patch is the face."""
    from .nurbs import CurveOnSurface
    if len(domain.boundaries) != 1:
        return False
    for side in domain.boundaries[0]:
        if not isinstance(side.curve, CurveOnSurface) or side.curve.support != domain.support:
            return False
        controls = np.asarray(side.curve.pcurve.controls)
        if not any(np.all(controls[:, axis] == at) for axis in (0, 1) for at in (0., 1.)):
            return False
    return True


@_guarded
def _patch_and_plate(patch, plate_domain, outlines, tolerance):
    """``(decided, reason)`` without the query: decided, there are no lines to show; else the reason why there may be more
    than the query finds, or None."""
    plate = _FlatPlate(plate_domain, tolerance)
    points = np.reshape(np.asarray(patch.support.controls, dtype=float), (-1, 3))
    _in_range(tolerance, np.vstack((points, plate.world)), [np.linalg.norm(np.ptp(points, axis=0))])
    nets, sides = _bezier_nets(patch.support, plate)
    controls, whole = (nets[..., :3] / nets[..., 3:]).reshape(-1, 3), _is_whole_patch(patch)
    count = _transversal(nets, sides, plate, tolerance, whole=whole)
    if count == 0 or count is None and _joined_only(outlines, controls, plate, tolerance):
        return True, None
    if np.max(np.abs(controls[:, 2])) <= SLOPE * np.linalg.norm(np.ptp(controls, axis=0)):
        return True, "they almost lie in one plane"
    if count is not None:
        return False, None
    return False, UNDECIDED if whole else "the NURBS face is only a part of its patch; there may be more lines"


def nurbs_face_lines(pair_model, domains, outlines, tolerance):
    """The curves in which a NURBS face and a flat plate cross, and None, or the reason why there may be more.

    ``pair_model()`` gives a model of the two faces alone, which the query needs, and their handles."""
    from .intersections import query_intersection
    from .predicates import IntersectionKind
    decided, reason = _patch_and_plate(*domains, outlines, tolerance)
    if decided:
        return (), reason
    model, faces = pair_model()
    result = query_intersection(model, *faces)
    if not result.classified or result.kind not in (IntersectionKind.CROSS, IntersectionKind.DISJOINT):
        return (), "; ".join(map(str, result.diagnostics)) or UNDECIDED
    curves = tuple(component.analytic_curve for component in result.components)
    if any(curve is None for curve in curves):
        return (), UNDECIDED
    return curves, reason
