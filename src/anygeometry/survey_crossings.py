"""Crossings that only :func:`~anygeometry.survey_intersections` shows; the planner refuses them and does not use this.

* a warped four-point plate and a flat plate, in closed form;
* a warped four-point plate and a straight beam, in closed form;
* a NURBS face and a flat plate, by the owner's query of the two faces alone.

A pair may leave the refused ones only when nothing about it can change within the tolerance. :func:`_transversal`
decides that for two plates. It halves the patch until each piece is either farther than the tolerance from the plate,
or crosses it cleanly: surface and surface, an edge of the one and the surface of the other at more than ``SLOPE``, and no
corner, and no two edges, near each other. A contact that only just happens or just fails (a grazing plate, an edge that
stands on the other plate, a corner that touches it) never passes, so it stays refused. All bounds come from control
points, not from samples.
"""
from __future__ import annotations

import math

import numpy as np

from .errors import GeometryError

#: Sine of the smallest angle that counts as a crossing. A line is then known within ``tolerance / SLOPE``.
SLOPE = 1e-4
_PIECES, _LEVELS, _CHUNK = 4096, 48, math.pi / 32
_KNOTS = (0., 0., 0., 1., 1., 1.)
UNDECIDED = "they meet at a corner or an edge, or almost touch"


def _exact_enough(points, tolerance):
    """Coordinates so large that their rounding comes near the tolerance prove nothing."""
    if not np.max(np.abs(points)) * 1e-15 <= tolerance:
        raise GeometryError("the coordinates are too large for the tolerance")


class _FlatPlate:
    """A flat plate in the frame of its plane: its sides as straight chords ``p``-``q`` with a distance ``pad`` that
    holds the side, and ``turn``, the sine of the largest angle between the side and its chord."""

    def __init__(self, domain):
        from .arrangement_geometry import EllipticArc, LinePath
        from .surfaces import Plane
        if not isinstance(domain.support, Plane):
            raise GeometryError("the other face is no flat plate")
        normal = np.asarray(domain.support.normal, dtype=float)
        first = np.asarray(domain.support.u_vector, dtype=float)
        first = first - (first @ normal) * normal
        first /= np.linalg.norm(first)
        self.origin = np.asarray(domain.support.origin, dtype=float)
        self.frame = np.stack((first, np.cross(normal, first), normal))
        self.sides = [side.curve for loop in domain.boundaries for side in loop]
        chords, corners, hull = [], [], []
        for curve in self.sides:
            stations, pad, turn = (0., 1.), 0., 0.
            if isinstance(curve, EllipticArc):
                count = math.ceil(abs(curve.sweep_angle) / _CHUNK)
                step = abs(curve.sweep_angle) / count
                bend = np.linalg.norm(curve.u_vector) + np.linalg.norm(curve.v_vector)       # of the second derivative
                stations, pad = np.linspace(0., 1., count + 1), bend * step ** 2 / 8
            points = self.local(curve.evaluate(np.asarray(stations, dtype=float)))
            if isinstance(curve, EllipticArc):
                turn = bend * step ** 2 / 2 / max(float(np.min(np.linalg.norm(np.diff(points, axis=0), axis=1))), 1e-300)
            if not isinstance(curve, (EllipticArc, LinePath)):
                low, high = curve.bounds()
                pad, turn = float(np.linalg.norm(np.asarray(high) - low)), math.inf        # never crossed cleanly
            chords += [(*p[:2], *q[:2], pad, turn) for p, q in zip(points, points[1:])]
            corners += [points[0][:2], points[-1][:2]]
            if isinstance(curve, LinePath):
                hull += [points[0], points[-1]]
            else:
                hull += list(self.local(_box_corners(*curve.bounds())))
        chords = np.array(chords, dtype=float)
        self.p, self.q, self.pad, self.turn = chords[:, :2], chords[:, 2:4], chords[:, 4], chords[:, 5]
        self.half, self.middle = (self.q - self.p) / 2, (self.q + self.p) / 2
        self.long = np.linalg.norm(self.half, axis=1)
        self.along = self.half / np.maximum(self.long, 1e-300)[:, None]
        self.corners, self.hull = np.array(corners), np.array(hull)
        self.world = np.vstack((self.origin, self.origin + self.hull @ self.frame))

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
    ``saddle`` is a box of parameters in which the lines are known to be all there is."""
    crossing, places = 0, np.tile((0., 1., 0., 1.), (len(nets), 1))
    pad = 2 * tolerance
    for _ in range(_LEVELS):
        points = nets[..., :3] / nets[..., 3:]
        low, high = points.min(axis=(1, 2)) - pad, points.max(axis=(1, 2)) + pad
        keep = np.flatnonzero((low[:, 2] <= 0) & (high[:, 2] >= 0))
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
            balls.append((mean, np.linalg.norm(step - mean[:, None], axis=2).max(axis=1) + radius * weight))
        (du, ru), (dv, rv) = balls
        nu, nv = np.linalg.norm(du, axis=1), np.linalg.norm(dv, axis=1)
        normal, slack = np.cross(du, dv), nu * rv + nv * ru + ru * rv
        least = SLOPE * (np.linalg.norm(normal, axis=1) + slack) + slack
        level = np.hypot(normal[:, 0], normal[:, 1])
        clean = level > least
        clean &= ~(sides[:, 0] | sides[:, 1]) | (np.abs(dv[:, 2]) - rv > SLOPE * (nv + rv))
        clean &= ~(sides[:, 2] | sides[:, 3]) | (np.abs(du[:, 2]) - ru > SLOPE * (nu + ru))
        clean &= ~((sides[:, 0] | sides[:, 1]) & (sides[:, 2] | sides[:, 3]))
        with np.errstate(invalid="ignore"):
            across = np.abs(normal[:, :2] @ plate.along.T)
            steep = across > least[:, None] + (level + slack)[:, None] * plate.turn[None]     # a side turns in the plane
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


def _meet_only_at(joint, first, second):
    """Whether the hulls of two sets of points, each with the one or two points ``joint``, meet at those alone: a plane
    through ``joint`` has the other points of the one on this side and those of the other on that side."""
    joint, vectors = np.asarray(joint, dtype=float), []
    for points, sign in ((first, 1.), (second, -1.)):
        away = np.asarray(points, dtype=float) - joint[0]
        reach = np.linalg.norm(away, axis=1).max()
        if len(joint) == 2:
            along = joint[1] - joint[0]
            along = along / np.linalg.norm(along)
            away = away - np.outer(away @ along, along)
        vectors.append(sign * away / max(reach, 1e-300))
    return _pushed_apart(np.concatenate(vectors), SLOPE) is not None


def _others(points, joint, tolerance):
    """``points`` without those on the point or segment ``joint``."""
    points, start, along = np.asarray(points, dtype=float), np.asarray(joint[0]), np.asarray(joint[-1]) - joint[0]
    at = np.clip((points - start) @ along / max(along @ along, 1e-300), 0., 1.)
    return points[np.linalg.norm(points - start - at[:, None] * along, axis=1) > tolerance]


def _joined_only(outlines, patch, plate, tolerance):
    """Whether a patch and a plate that share one straight edge or one corner in the model meet nowhere else.

    ``patch`` holds its control points in the frame of the plate, ``outlines`` the edges and corners of both faces in the
    model: ``(edge -> its two vertices, vertex -> position)``."""
    (edges, corners), (others, more) = outlines
    shared, common = edges.keys() & others.keys(), corners.keys() & more.keys()
    if not (len(common) == 1 and not shared or len(shared) == 1 and set(edges[next(iter(shared))]) == common):
        return False
    joint = plate.local([corners[vertex] for vertex in sorted(common)])
    hulls = [_others(points, joint, tolerance) for points in (patch, plate.hull)]     # a curved edge leaves points beside it
    return all(len(points) for points in hulls) and _meet_only_at(joint, *hulls)


# --- a warped plate and a flat plate ---------------------------------------------------------------------------

def _bilinear(ring, u, v):
    return (1 - u) * (1 - v) * ring[0] + u * (1 - v) * ring[1] + u * v * ring[2] + (1 - u) * v * ring[3]


def _level_lines(ring, heights, tolerance):
    """The lines ``height = 0`` of a bilinear plate, as rational quadratic controls ``(points, middle weight)``.

    ``height`` is bilinear in (u, v): a hyperbola with axes parallel to u and v, whose arms are lines of the plate. One
    piece of it is a conic in space, with the end points ``S(u0, v0)``, ``S(u1, v1)`` and the middle control point
    ``(S(u1, v0) + r S(u0, v1)) / (1 + r)``, where r is the ratio of the distances to an arm."""
    h, twist = heights, heights[0] - heights[1] + heights[2] - heights[3]
    height = lambda u, v: float(_bilinear(h, u, v))
    if twist:
        centre = -(h[3] - h[0]) / twist, -(h[1] - h[0]) / twist
        arms = [((at, 0.), (at, 1.)) if axis == 0 else ((0., at), (1., at)) for axis, at in enumerate(centre) if 0 <= at <= 1]
        if arms and all(abs(height(*end)) <= tolerance / 2 for arm in arms for end in arm):
            ends = [[_bilinear(ring, *end) for end in arm] for arm in arms]
            return [(np.array((a, (a + b) / 2, b)), 1.) for a, b in ends]
    positive, hits = h >= 0, {}
    for side, (start, along) in enumerate((((0., 0.), (1., 0.)), ((1., 0.), (0., 1.)), ((1., 1.), (-1., 0.)), ((0., 1.), (0., -1.)))):
        a, b = h[side], h[(side + 1) % 4]
        if positive[side] != positive[(side + 1) % 4]:
            hits[side] = tuple(s + a / (a - b) * d for s, d in zip(start, along))
    if len(hits) == 4:                      # the centre lies inside: it is joined to two corners, the others are cut off
        joined = height(*centre) >= 0
        pairs = [(hits[(corner - 1) % 4], hits[corner]) for corner in range(4) if positive[corner] != joined]
    else:
        pairs = [tuple(hits.values())] if hits else []
    found = []
    for (u0, v0), (u1, v1) in pairs:
        over_u = [(1 - u) * (h[3] - h[0]) + u * (h[2] - h[1]) for u in (u0, u1)]
        over_v = [(1 - v) * (h[1] - h[0]) + v * (h[2] - h[3]) for v in (v1, v0)]
        start, end = max((over_u, over_v), key=lambda pair: min(map(abs, pair)))
        ratio = end / start if start else 0.
        if not 1e-12 < ratio < 1e12:
            raise GeometryError(UNDECIDED)
        count = max(1, math.ceil(abs(math.log(ratio, 4)) - 1e-9))              # even pieces, so that a viewer can sample them
        step = ratio ** (1 / count)
        share = lambda k, q: k / count if abs(q - 1) < 1e-9 else (q ** k - 1) / (q ** count - 1)
        uv = [(u0 + (u1 - u0) * share(k, step), v0 + (v1 - v0) * share(k, 1 / step)) for k in range(count + 1)]
        for (a, b), (c, d) in zip(uv, uv[1:]):
            middle = (_bilinear(ring, c, b) + step * _bilinear(ring, a, d)) / (1 + step)
            found.append((np.array((_bilinear(ring, a, b), middle, _bilinear(ring, c, d))), (1 + step) / (2 * math.sqrt(step))))
    return found


def _inside(points, weight, plate, domain, tolerance):
    """The parts of one piece that lie in the plate, as curves."""
    from .arrangement_geometry import EllipticArc, LinePath
    from .nurbs import NurbsCurve
    if np.linalg.norm(points[2] - points[0]) <= tolerance:
        return []
    straight = np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])) \
        <= 1e-3 * tolerance * np.linalg.norm(points[2] - points[0])

    def part(low, high):
        if straight:
            return LinePath(tuple(map(float, points[0])), tuple(map(float, points[2]))).subcurve(low, high)
        return NurbsCurve(2, _KNOTS, tuple(tuple(map(float, point)) for point in points), (1., float(weight), 1.), (low, high))
    local = plate.local(np.array((points[0], (points[0] + points[2]) / 2, points[2])) if straight else points)[:, :2]
    weights = np.array((1., 1. if straight else weight, 1.))
    a, b, c = np.column_stack((local * weights[:, None], weights))
    power = np.array((a, 2 * (b - a), a - 2 * b + c)).T[:, ::-1]                # x w, y w, w; highest power first
    cuts = [0., 1.]
    for curve in plate.sides:
        if isinstance(curve, LinePath):
            p, q = plate.local((curve.start, curve.end))[:, :2]
            values = (q[0] - p[0]) * (power[1] - p[1] * power[2]) - (q[1] - p[1]) * (power[0] - p[0] * power[2])
        elif isinstance(curve, EllipticArc):
            centre = plate.local(curve.center)[:2]
            axes = np.array((curve.u_vector, curve.v_vector)) @ plate.frame[:2].T
            x, y = np.linalg.solve(axes.T, power[:2] - np.outer(centre, power[2]))
            values = np.convolve(x, x) + np.convolve(y, y) - np.convolve(power[2], power[2])
        else:
            raise GeometryError("the outline of the flat plate has a curve that is not supported here")
        large = np.flatnonzero(np.abs(values) > 1e-13 * np.max(np.abs(values)))  # a leading rounding error spoils the roots
        roots, slope = np.roots(values[large[0]:]) if len(large) else np.empty(0), np.polyder(values)
        for root in roots[np.abs(roots.imag) <= 1e-6].real:
            steep = np.polyval(slope, root)
            root = root - np.polyval(values, root) / steep if steep else root
            if 0. < root < 1.:
                cuts.append(float(root))                                        # more cuts than needed do no harm
    cuts, kept = sorted(cuts), []
    whole = part(0., 1.)
    for low, high in zip(cuts, cuts[1:]):
        if high - low <= 1e-12:
            continue
        held = {bool(domain.contains(whole, low + (high - low) * at, tolerance)) for at in (.5, .25, .75)}
        if len(held) > 1:
            raise GeometryError("the end of the line in the flat plate is not certain")
        if held.pop():
            if kept and low - kept[-1][1] <= 1e-12:
                kept[-1][1] = high
            else:
                kept.append([low, high])
    size = np.linalg.norm(points[1] - points[0]) + np.linalg.norm(points[2] - points[1])
    return [part(low, high) for low, high in kept if (high - low) * size > tolerance]


def _around_centre(heights, local, plate, tolerance):
    """A box of parameters around the centre of the hyperbola, clear of all edges. Its arms cross there, or the two
    branches pass each other; both have been calculated, and the height changes too fast for anything else to be near."""
    twist = heights[0] - heights[1] + heights[2] - heights[3]
    if abs(twist) < 4e6 * tolerance:
        return None
    u, v = -(heights[3] - heights[0]) / twist, -(heights[1] - heights[0]) / twist
    for half in (1 / 8, 1 / 32, 1 / 128):
        box = u - half, u + half, v - half, v + half
        if min(box) > 0 and max(box) < 1:
            corners = np.array([_bilinear(local, a, b)[:2] for a in box[:2] for b in box[2:]])
            low, high = corners.min(axis=0) - 2 * tolerance, corners.max(axis=0) + 2 * tolerance
            if not np.any(plate.near((low + high)[None] / 2, (high - low)[None] / 2)):
                return box
    return None


def warped_plate_lines(ring, domain, outlines, tolerance):
    """The curves in which a warped plate and a flat one cross, and None, or the reason why there may be more."""
    ring, plate = np.asarray(ring, dtype=float), _FlatPlate(domain)
    _exact_enough(np.vstack((ring, plate.world)), tolerance)
    local = plate.local(ring)
    net = np.concatenate((local[[0, 3, 1, 2]].reshape(1, 2, 2, 3), np.ones((1, 2, 2, 1))), axis=3)
    count = _transversal(net, np.ones((1, 4), dtype=bool), plate, tolerance,
                         saddle=_around_centre(local[:, 2], local, plate, tolerance))
    if count == 0 or count is None and _joined_only(outlines, local, plate, tolerance):
        return (), None
    if np.max(np.abs(local[:, 2])) <= SLOPE * np.linalg.norm(np.ptp(ring, axis=0)):
        return (), "they almost lie in one plane"
    curves = [curve for points, weight in _level_lines(ring, local[:, 2], tolerance)
              for curve in _inside(points, weight, plate, domain, tolerance)]
    for curve in curves:
        if np.max(np.abs(plate.local(curve.evaluate(np.linspace(0., 1., 5)))[:, 2])) > tolerance:
            return (), "the line is not accurate enough"
    return tuple(curves), UNDECIDED if count is None else None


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
    p, a, b, c = ring[0], ring[1] - ring[0], ring[3] - ring[0], ring[0] - ring[1] + ring[2] - ring[3]
    second, first, zeroth = cross(b, c), cross(p, c) + cross(b, a), cross(p, a)
    edge, band = 1e-3, 2 * tolerance * 1.01 * max(np.linalg.norm(a), np.linalg.norm(a + c))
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


def warped_plate_hits(ring, curve, tolerance, own_side=None):
    """The contacts ``(parameter, position)`` of a straight axis with a warped plate, or a refusal. ``own_side`` is the
    number of the side of the plate that the axis is."""
    from .arrangement_geometry import LinePath
    if type(curve) is not LinePath:
        raise GeometryError("a warped plate has no qualified predicate for curved beams")
    ring, start, end = (np.asarray(item, dtype=float) for item in (ring, curve.start, curve.end))
    _exact_enough(np.vstack((ring, start, end)), tolerance)
    length = np.linalg.norm(end - start)
    if length <= tolerance / SLOPE:
        raise GeometryError(UNDECIDED)
    along = (end - start) / length
    side = np.eye(3)[int(np.argmin(np.abs(along)))]
    side = np.cross(along, side)
    side /= np.linalg.norm(side)
    flat = (ring - start) @ np.stack((side, np.cross(along, side))).T
    size = np.linalg.norm(np.ptp(ring, axis=0))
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
            if away <= tolerance:
                hits.append((at, tuple(map(float, curve.evaluate(at)))))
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
            if _meet_only_at(joint, _others(ring, joint, tolerance), [other]):
                return ((at, tuple(map(float, tip))),)
    raise GeometryError(UNDECIDED)


# --- a NURBS face and a flat plate -----------------------------------------------------------------------------

def _bezier_nets(surface, plate):
    """The patch as Bezier nets in the frame of ``plate``, and which of their sides are edges or creases."""
    controls = np.asarray(surface.controls, dtype=float)
    weights = np.ones(controls.shape[:2]) if surface.weights is None else np.asarray(surface.weights, dtype=float)
    net = np.concatenate((plate.local(controls) * weights[..., None], weights[..., None]), axis=2) / weights.max()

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


def nurbs_face_lines(pair_model, domains, outlines, tolerance):
    """The curves in which a NURBS face and a flat plate cross, and None, or the reason why there may be more.

    ``pair_model()`` gives a model of the two faces alone, which the query needs, and their handles."""
    from .intersections import query_intersection
    from .predicates import IntersectionKind
    patch, plate = domains[0], _FlatPlate(domains[1])
    _exact_enough(np.vstack((np.reshape(patch.support.controls, (-1, 3)), plate.world)), tolerance)
    nets, sides = _bezier_nets(patch.support, plate)
    controls = (nets[..., :3] / nets[..., 3:]).reshape(-1, 3)
    whole = _is_whole_patch(patch)
    count = _transversal(nets, sides, plate, tolerance, whole=whole)
    if count == 0 or count is None and _joined_only(outlines, controls, plate, tolerance):
        return (), None
    if np.max(np.abs(controls[:, 2])) <= SLOPE * np.linalg.norm(np.ptp(controls, axis=0)):
        return (), "they almost lie in one plane"
    model, faces = pair_model()
    result = query_intersection(model, *faces)
    if not result.classified or result.kind not in (IntersectionKind.CROSS, IntersectionKind.DISJOINT):
        return (), "; ".join(map(str, result.diagnostics)) or UNDECIDED
    curves = tuple(component.analytic_curve for component in result.components)
    if any(curve is None for curve in curves):
        return (), UNDECIDED
    if not whole and count is None:
        return curves, "the NURBS face is only a part of its patch; there may be more lines"
    return curves, UNDECIDED if count is None else None
