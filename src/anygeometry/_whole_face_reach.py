"""Where a whole face can be, for the faces that their edges do not enclose.

On a plane, a cylinder, an open ruled or an extruded surface every point of a trimmed face lies on a straight line inside
the face between two points of its boundary, so a box or hull of the edges holds the face. That is not so for a NURBS
surface, which can bulge past its edges, nor for a cone face with the apex inside its trim, nor for a face on a surface
that goes round when its trim is a single rim that goes round too: the lines then end nowhere. This module knows those
three (:func:`bulging_body` returns ``None`` for every other face) and proves, with a fixed work limit, that such a face
keeps a distance from something else. Faces on a closed ruled surface or between four curves, which no plan accepts, are
judged by :func:`ruled_body` and by :func:`coons_body` in the strict audit, :func:`coons_extent` in the volume cut.

A face is held by convex cells: a NURBS face by the control nets of its Bezier pieces over the chart box of its trim
(positive weights), halved where that is needed; a face with a single rim by its whole stored support, see
:func:`beyond_edges`, on a cone by the hulls of the apex with one piece of an edge or an end each; everything else by the
hull of its edges. When a proof fails with that, a face counts without what the hull adds, so that it can go round the other
one or have an opening round it: a flat face see :func:`_material`, one on a surface with straight lines :func:`_strips`, a
NURBS face :func:`_trimmed`, a warped plate :func:`_warped`, a bent edge :func:`edge_body`. Two cells are
apart when all points of one lie beyond all points of the other along some direction. The search is float64 and only
proposes directions; each decision counts an outward bound of every rounding error (of the knot insertion, the halving,
the projection and the products). The only answers are "proved apart" and "not proved".

Known limits. A model may hold edges that lie off their surface by the effective surface residual of its tolerance (by
default 1e-8 m, or 1e-12 of the size of the face where that is more). A face taken as enclosed is held by its edges alone,
so its surface can be that much outside, twice that in the middle of a flat four-sided patch with sampled sides; that is
not counted. What a profile closes within a thousand tolerances counts as a point of it. A flat four-sided patch with straight
sides whose samples are uneven can go beyond its outline: :func:`clear` looks at that only beside a face that is held by more
than its edges, and :func:`unproved_contacts` never does, as the planner takes such a patch for its outline.
"""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import numpy as np

from .arrangement_geometry import BezierPath, LinePath, freeze_edge
from .errors import GeometryError
from .exact_curves import EllipticArc
from .extrusions import EllipseDirectrix
from .nurbs import CurveOnSurface, NurbsCurve, NurbsSurface, _knot_interval
from .surfaces import Cone, CoonsSurface, Cylinder, ExtrudedSurface, Plane, RuledSurface

#: Cell pairs examined for one pair of faces, after a look at the boxes of their first cells; then the pair counts as
#: not proved apart. A pair that cannot be proved takes about 0.2 s.
WORK_LIMIT = 32768
_FIRST_LIMIT = 1 << 22
_KEPT = 4096                                            # halves of cells kept for the next neighbour
_EPS = 2.0 ** -52
_AXES = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))      # a tuple: the planning capture refuses arrays here
_ARC_STEP = math.pi / 32
_FINE = 64                                              # pieces of an edge for a finer hull
_ROUNDS = 12
_LEAST = 1e-140                                         # directions shorter than that are not used: their squares vanish
_CORNER = 1000.                                         # tolerances round a common corner that count as the joint
_QUICK = 512                                            # cell pairs for the hull of a flat face that has less material
_FEW = 1024                                             # parts of a flat face that need no more work than its hull
_TURN = 64                                              # strips of a curved panel per quarter turn; four times as many per spline
_NARROW = 1e-6                                          # half width of the strip at a corner, in radians or profiles, or more
_ASIDE = .3                                             # which line of a strip is looked at: not the middle, where corners are
_THIN = 1e-12                                           # an edge that near to the border of its chart box leaves nothing to cut off
_GRID = 16                                              # cells each way of a trimmed face on a NURBS surface
_PATCH = 32                                             # cells each way of a patch between four curves
_STRIPS = 1 << 16                                       # parts of edges between two corners of a flat face
_CLOSEST = 64                                           # pairs of cells that no halving helps, looked at one by one
_CHUNK = 256


class Body:
    """Convex cells that hold a face (or an edge, or a box): ``points`` ``(cells, corners, 3)``, each within ``error``
    of an exact corner in every coordinate; ``directions``, and per cell ``across`` and ``ways`` ``(cells, n, 3)``, are
    worth trying for a separating plane."""

    def __init__(self, points, error=0., directions=(), across=None, finer=None, ways=None):
        self.across, self.beyond, self.ways = across, None, ways
        self._finer = finer                                                     # makes the same with more pieces of the edges
        self.first = len(points)                                                # later cells are halves of these
        self.points, self.directions = np.asarray(points, dtype=float), tuple(directions)
        self.scale = float(np.max(np.abs(self.points)))
        self.error = float(error) + 16 * _EPS * self.scale + _LEAST ** 2
        self.usable = math.isfinite(self.scale) and math.isfinite(self.error)
        self.material = None                                                    # makes the same of less, see ``parts``
        self.strict = False                                                     # what is not apart from this is not apart

    @property
    def box(self):
        return self.points.min(axis=(0, 1)) - self.error, self.points.max(axis=(0, 1)) + self.error

    divisible = False

    def normals(self, cells):
        if self.ways is not None:
            return self.ways[cells]
        return np.zeros((len(cells), 1, 3)) if self.across is None else self.across[cells, None]

    def sizes(self, cells):
        return np.zeros(len(cells))

    def halves(self, cells):
        return None

    def forget(self):
        """Drop the halves kept from earlier proofs when they have become many."""

    def finer(self):
        """The same body, held more tightly where that is possible."""
        if callable(self._finer):
            self._finer = self._finer()
        return self._finer or self

    def parts(self, other=None):
        """The same face or edge without what the first body adds to it: openings and notches of a flat face, what the hull of a
        bent edge or a curved panel spans, the chart of a NURBS face outside its trim; as needed for a proof against ``other``.
        The body itself where there is no such thing or it cannot be told."""
        return self.material and self.material(other and other.box) or self


class _NurbsBody(Body):
    """The Bezier pieces of a NURBS surface over a box of its chart."""

    divisible = True

    def __init__(self, surface, chart_box, cuts=None, extra=0.):
        weights = np.ones((len(surface.controls), len(surface.controls[0]))) if surface.weights is None else (
            np.asarray(surface.weights) / np.max(surface.weights))
        # Relative to the middle: the errors below belong to the size of the surface, not to its place.
        controls = np.asarray(surface.controls)
        self.middle = (controls.min(axis=(0, 1)) + controls.max(axis=(0, 1))) / 2
        net = np.concatenate(((controls - self.middle) * weights[..., None], weights[..., None]), axis=-1)
        lines = []
        largest, passes = float(np.max(np.abs(net))), 1          # of all controls: those cut off are rounded first
        for axis, (degree, knots, chart_range) in enumerate((
                (surface.degree_u, surface.knots_u, surface.u_range), (surface.degree_v, surface.knots_v, surface.v_range))):
            low, high = _knot_interval(*chart_box[axis], chart_range)
            low = max(knots[degree], math.nextafter(float(low), -math.inf))
            high = min(knots[-degree - 1], math.nextafter(float(high), math.inf))
            inner = cuts[0][axis] if cuts else ()
            net, inserted = _bezier_spans(np.moveaxis(net, 2 * axis, 0), knots, degree, low, high, inner)
            lines.append(np.unique([low, high, *(value for value in (*knots, *inner) if low < value < high)]))
            net = np.moveaxis(net, (0, 1), (2 * axis, 2 * axis + 1))
            passes += inserted
        self.grid = np.moveaxis(net, 2, 1)
        if cuts:
            self.grid = self.grid[_kept(cuts[1], *lines)]
        self.grid = self.grid.reshape(-1, surface.degree_u + 1, surface.degree_v + 1, 4)
        # Each insertion pass is one convex combination, with a rounded ratio, of rounded values.
        self.net_error = 16 * _EPS * passes * largest + extra
        self.children = np.full(len(self.grid), -1)
        self._publish(None)
        self._start = self.net_error, self.lowest, self.error

    def forget(self):
        if len(self.points) - self.first > _KEPT:
            self.grid, self.points = self.grid[:self.first].copy(), self.points[:self.first].copy()
            self.children = np.full(self.first, -1)
            self.net_error, self.lowest, self.error = self._start

    def _publish(self, new):
        """Project the cells (all, or ``new`` added ones) and bound the error of every projected corner."""
        grid = self.grid if new is None else new
        lowest = float(np.min(grid[..., 3])) - self.net_error
        self.lowest = lowest if new is None else min(self.lowest, lowest)
        with np.errstate(all="ignore"):
            points = (grid[..., :3] / grid[..., 3:]).reshape(len(grid), -1, 3)
        if new is None:
            self.local = float(np.max(np.abs(points)))
            super().__init__(points + self.middle)
            self.scale = max(self.scale, float(np.max(np.abs(self.middle))))
        else:
            self.points = np.concatenate((self.points, points + self.middle))
        self.error = (self.net_error * (1 + self.local) / self.lowest * (1 + 1e-9) + 64 * _EPS * (self.scale + self.local)
                      if self.lowest > 0 else math.inf)
        self.usable = math.isfinite(self.scale) and math.isfinite(self.error)

    def _nets(self, cells):
        return self.points[cells].reshape(len(cells), *self.grid.shape[1:3], 3)

    def normals(self, cells):
        net = self._nets(cells)
        return np.cross(net[:, -1, 0] - net[:, 0, -1], net[:, -1, -1] - net[:, 0, 0])[:, None]

    def _spreads(self, cells):
        net = self._nets(cells)
        return np.stack((np.ptp(net, axis=1).max(axis=(1, 2)), np.ptp(net, axis=2).max(axis=(1, 2))), axis=1)

    def sizes(self, cells):
        return self._spreads(cells).max(axis=1)

    def halves(self, cells):
        """The number of the first of the two halves of every cell (the second one follows it)."""
        wanted = np.unique(cells[self.children[cells] < 0])
        if len(wanted):
            axes = np.argmax(self._spreads(wanted), axis=1)
            for axis in (0, 1):
                chosen = wanted[axes == axis]
                if not len(chosen):
                    continue
                rows = np.moveaxis(self.grid[chosen], axis + 1, 0)
                left, right = [rows[0]], [rows[-1]]
                while len(rows) > 1:
                    rows = (rows[1:] + rows[:-1]) / 2
                    left.append(rows[0])
                    right.append(rows[-1])
                both = np.stack((np.array(left), np.array(right[::-1])), axis=2)       # (p + 1, cells, 2, q + 1, 4)
                both = np.moveaxis(both.reshape(len(left), 2 * len(chosen), *both.shape[3:]), 0, axis + 1)
                self.children[chosen] = len(self.grid) + 2 * np.arange(len(chosen))
                self.children = np.concatenate((self.children, np.full(len(both), -1)))
                self.grid = np.concatenate((self.grid, both))
                # One level of halving averages degree times; counted for every cell, also for those of another level.
                self.net_error += 2 * _EPS * len(left) * float(np.max(np.abs(both)))
                self._publish(both)
        return self.children[cells]


def _bezier_spans(net, knots, degree, low, high, inner=()):
    """Bernstein nets ``(spans, degree + 1, ...)`` over ``[low, high]``, divided at the ``inner`` places too, by knot insertion
    along the first axis, and the number of insertions."""
    knots, inserted = list(knots), 0
    for value in sorted({low, high, *(knot for knot in (*knots, *inner) if low < knot < high)}):
        for _ in range(degree - knots.count(value)):
            span = max(i for i, knot in enumerate(knots) if knot <= value)
            repeated = knots.count(value)
            rows = []
            for i in range(span - degree + 1, span - repeated + 1):
                ratio = (value - knots[i]) / (knots[i + degree] - knots[i])
                rows.append((1 - ratio) * net[i - 1] + ratio * net[i])
            net = np.concatenate((net[:span - degree + 1], np.array(rows), net[span - repeated:]))
            knots.insert(span + 1, value)
            inserted += 1
    spans = [(a, b) for a, b in zip(sorted(set(knots)), sorted(set(knots))[1:]) if low <= a and b <= high]
    last = {a: max(i for i, knot in enumerate(knots) if knot <= a) for a, _b in spans}
    return np.array([net[last[a] - degree:last[a] + 1] for a, _b in spans]), inserted


def _pieces(curve, count=1):
    """``(start, end, corners)`` of ``count`` pieces of a curve (of an arc: per quarter turn, 16 or more): each piece lies in the
    hull of its corners, to within :func:`_hull_error` and one rounding."""
    if isinstance(curve, LinePath):
        return [(curve.start, curve.end, (curve.start, curve.end))]
    if isinstance(curve, EllipticArc):
        count = max(1, math.ceil(abs(curve.sweep_angle) * max(count / (math.pi / 2), 1 / _ARC_STEP) - 1e-9))
        half = curve.sweep_angle / count / 2
        center, u, v = (np.asarray(item, dtype=float) for item in (curve.center, curve.u_vector, curve.v_vector))
        at = curve.start_angle + half * np.arange(2 * count + 1)
        reach = np.where(np.arange(2 * count + 1) % 2, 1 / math.cos(half), 1.)      # where the tangents of the ends meet
        points = center + (reach * np.cos(at))[:, None] * u + (reach * np.sin(at))[:, None] * v
        return [(points[i], points[i + 2], points[i:i + 3]) for i in range(0, 2 * count, 2)]
    if count == 1 and isinstance(curve, (BezierPath, NurbsCurve)):                  # NurbsCurve: positive weights
        return [(curve.evaluate(0.), curve.evaluate(1.), curve.controls)]           # it can be a part of its controls
    count, found = max(count, 8), []
    if isinstance(curve, BezierPath):
        marks, origin = np.linspace(0., 1., count + 1), np.asarray(curve.controls[0], dtype=float)
        return [(corners[0], corners[-1], corners) for corners in _parts(curve.controls - origin, marks[:-1], marks[1:]) + origin]
    for i in range(count):
        ends = i / count, (i + 1) / count
        if isinstance(curve, NurbsCurve):
            corners = [tuple(map(float, point)) for point in curve._active_controls(*ends)]
        elif _has_controls(curve):                          # along the lines of its surface
            corners = [tuple(map(float, point)) for point in curve._iso_hull(*ends)]
        else:
            low, high = curve.bounds(*ends)
            corners = [[(low, high)[j >> k & 1][k] for k in range(3)] for j in range(8)]
        found.append((*(curve.evaluate(end) for end in ends), corners))
    return found


def _parts(controls, low, high):
    """The controls ``(n, controls, 3)`` of ``n`` parts of a Bezier curve."""
    return np.stack([_blended(controls, [high if i < after else low for i in range(len(controls) - 1)])
                     for after in range(len(controls))], axis=1)


def _blended(controls, at):
    """De Casteljau's scheme with another parameter in each step."""
    rows = np.broadcast_to(np.asarray(controls)[:, None], (len(controls), len(at[0]), 3))
    for place in at:
        rows = (1 - place)[:, None] * rows[:-1] + place[:, None] * rows[1:]
    return rows[0]


def beyond_edges(support, loops, tolerance, *, boxed=True, corners=()):
    """``(ends, tip)``: what holds a face together with its edges when they do not enclose it; ``None`` when they do.

    A cylinder and a cone go round, and so do an extruded surface and a ruled one with parallel lines where the profile comes
    back to a place, at its ends or between them, whatever part of it the surface is stored with. A rim that goes round
    encloses nothing without its partner, and the kernel does not say on which side of it the face lies. So when an odd number
    of loops goes round, the face is held by the whole stored support (of a profile the part that is closed): its ``ends``
    (curves) and the ``tip`` of a cone. A cone that is stored up to its tip is different: on that side the rims are the whole border of the face, on
    the other side the end of the stored cone would have to be an edge too. So the edges and the tip hold it. One that is
    stored less far can close at its tip as well: its ends and the tip, past the stored height, hold it.
    What cannot be decided counts as odd, held by all of it; when the edges of a cone face then reach as far as the tip,
    one passes there, and the tip is enough.

    ``loops``: per loop its ``(curve, forward)``. ``tolerance``: two places of a profile that are no further apart are one.
    ``boxed``: ``None`` too when that is undecided and the world box of the edges holds the whole face anyway. ``corners``:
    where a neighbour may start; the ends are divided there, so that the hull of their pieces touches the wall there."""
    found = _closed_support(support, tolerance)
    if found is None:
        return None
    centres, frame, ends, tip, _part = found
    odd = _odd_loops(loops, centres, frame) if centres else None
    if odd is False:
        return None
    if odd and tip is not None and 0. in (support.radius_start, support.radius_end):
        return (), tip
    ends = ends(corners)
    if odd is None:
        low, high = _curves_box([curve for loop in loops for curve, _forward in loop])
        for part in ((), ends) if tip is not None else (ends,):
            a, b = _curves_box(part, tip)
            if np.all(a >= low - tolerance) and np.all(b <= high + tolerance):
                return None if boxed else (part, tip)
    return ends, tip


def _curves_box(curves, tip=None):
    boxes = [curve.bounds() for curve in curves] + ([] if tip is None else [(tip, tip)])
    return np.min([low for low, _ in boxes], axis=0), np.max([high for _, high in boxes], axis=0)


def _closed_support(support, tolerance):
    """``(centres, frame, ends(), tip, part)`` of a support that goes round, else ``None``: seen along its axis or its lines
    (``frame``: two directions across them) a loop that goes round it goes round one of the ``centres`` (none: not known).
    ``part``: the two places of a profile between which it does, ``None`` for all of it.

    The range that an extruded surface is stored with does not count: the model takes a face anywhere on the profile."""
    if isinstance(support, (Cylinder, Cone)):
        frame, tip = np.array((support.radial_direction, support.circumferential_direction)), None
        radii = (support.radius,) * 2 if isinstance(support, Cylinder) else (support.radius_start, support.radius_end)
        if radii[0] != radii[1]:
            # A trim may go on past the stored height, where the radius shrinks at the same rate.
            start = Fraction(float(radii[0]))
            along = Fraction(float(support.height)) * start / (start - Fraction(float(radii[1])))
            tip = np.array([float(Fraction(float(a)) + along * Fraction(float(b))) for a, b in zip(support.origin, support.axis)])
        return [support.origin], frame, lambda corners: [
            part for radius, way in zip(radii, (0., support.height)) if radius
            for part in _quarters(support.origin + way * support.axis, *(radius * frame), corners)], tip, None
    if not isinstance(support, (ExtrudedSurface, RuledSurface)):
        return None
    ruled = isinstance(support, RuledSurface)                                   # the caller has found its lines parallel
    line = np.sum(support.second_boundary - support.first_boundary, axis=0) if ruled else np.asarray(support.vector)
    first = np.cross(line, np.eye(3)[np.argmin(np.abs(line))])
    frame = np.array([way / np.linalg.norm(way) for way in (first, np.cross(line, first))])
    if ruled:
        rail = support.first_boundary[np.any(np.diff(support.first_boundary, axis=0, prepend=np.inf), axis=1)]
        rail = rail if len(rail) > 1 else np.repeat(rail, 2, axis=0)
        sides = [[LinePath(tuple(a), tuple(b)) for a, b in zip(side, side[1:]) if np.any(a != b)]
                 for side in (support.first_boundary, support.second_boundary)]

        def points(a, b):
            ends = [rail[i] + (mark - i) * (rail[i + 1] - rail[i]) for mark in (a, b) for i in (min(int(mark), len(rail) - 2),)]
            return np.array([ends[0], *rail[int(a) + 1:math.ceil(b)], ends[1]])
        found = _closed_parts(np.stack((rail[:-1], rail[1:]), axis=1), points, lambda a, b: [
            LinePath(tuple(p), tuple(q)) for some in (points(a, b),) for p, q in zip(some, some[1:])], frame, tolerance)
        return None if found == ([], None) else (found[0], frame, lambda _corners: sides[0] + sides[1], None, None)
    profile, rises = support.directrix, [way * line for way in support.v_range]
    if isinstance(profile, EllipseDirectrix):
        return [np.asarray(profile.center)], frame, lambda corners: [part for rise in rises for part in _quarters(
            np.asarray(profile.center) + rise, profile.u_vector, profile.v_vector, corners, line)], None, None
    controls, marks = np.asarray(profile.controls), np.linspace(0., 1., _FINE + 1)

    def piece(curve, a, b):
        return curve if (a, b) == (0., 1.) else curve.subcurve(a, b)
    centres, part = _closed_parts(
        _parts(controls - controls[0], marks[:-1], marks[1:]) + controls[0], lambda a, b: profile.point(np.linspace(a / _FINE, b / _FINE, 65)),
        lambda a, b: [piece(BezierPath(profile.controls), a / _FINE, b / _FINE)], frame, tolerance)
    if part is None:
        return None
    part = part[0] / _FINE, part[1] / _FINE
    return centres, frame, lambda corners: [some for rise in rises for some in _divided(piece(BezierPath(tuple(map(
        tuple, controls + rise))), *part), corners, frame)], None, None if part == (0., 1.) else part


def _closed_parts(pieces, points, curves, frame, tolerance):
    """``(centres, part)`` of a profile, given by the Bezier controls ``(n, k, 3)`` of its pieces and counted in them: the two
    places between which it is closed, ``None`` when it comes back to no place, and :func:`_centres`. ``points(a, b)``,
    ``curves(a, b)``: the profile between two places.

    Two places on pieces that go on in one direction are different, and so are two in boxes that are apart. All other pairs of
    pieces are halved down to twice the ``tolerance``, as far as an edge can be off both; what is left then is one place, what is left of too many is not told apart."""
    flat = (pieces - pieces[0, 0]) @ frame.T
    near, count = max(2 * tolerance, 64 * _EPS * float(np.max(np.abs(pieces)))), len(flat)
    if _one_way(np.diff(flat, axis=1).reshape(1, -1, 2))[0]:
        return [], None
    low, high = flat.min(axis=1), flat.max(axis=1)
    pairs = [(rows + start, others) for start in range(0, count, _FINE) for rows, others in [np.nonzero(np.all(
        (low[start:start + _FINE, None] <= high + near) & (high[start:start + _FINE, None] >= low - near), axis=2))]]
    one, two = (np.concatenate(some) for some in zip(*pairs))
    one, two = one[one <= two], two[one <= two]
    first, second, a, b, width = flat[one], flat[two], one.astype(float), two.astype(float), 1.
    for _ in range(48):
        beside = np.flatnonzero(b - a <= width)                                 # the same piece, or the next one
        gone = beside[_one_way(np.concatenate((np.diff(first[beside], axis=1), np.diff(second[beside], axis=1)), axis=1))]
        first, second, a, b = (np.delete(some, gone, axis=0) for some in (first, second, a, b))
        if not len(a):
            return [], None
        if max(np.max(np.ptp(first, axis=1)), np.max(np.ptp(second, axis=1))) <= near:
            break
        if 4 * len(a) > _STRIPS:
            return [], (0., float(count))
        width /= 2
        halves = [_two_halves(some) for some in (first, second)]
        first, second = (np.concatenate([halves[k][pick[k]] for pick in ((0, 0), (0, 1), (1, 0), (1, 1))]) for k in (0, 1))
        a, b = np.concatenate((a, a, a + width, a + width)), np.concatenate((b, b + width, b, b + width))
        met = (a <= b) & np.all((first.min(axis=1) <= second.max(axis=1) + near) & (first.max(axis=1) >= second.min(axis=1) - near), axis=1)
        first, second, a, b = first[met], second[met], a[met], b[met]
    groups = [np.arange(len(a))]                                                # what hangs together is one place
    for marks in (a, b, a, b):
        groups = [group[order][some] for group in groups for order in [np.argsort(marks[group])] for some in np.split(
            np.arange(len(group)), np.flatnonzero(np.diff(marks[group][order]) > 1.5 * width) + 1)]
    # Not told apart, as anywhere at a corner: places so near to each other along the profile.
    joint = lambda a, b: a == b or bool(np.max(np.ptp(points(min(a, b), max(a, b)), axis=0)) <= _CORNER * near)
    parts = []
    for low, high in sorted((float(a[group].min()), float(b[group].max()) + width) for group in groups):
        same = next((i for i, part in enumerate(parts) if joint(part[0], low) and joint(part[1], high)), None)
        if same is not None:
            parts[same] = parts[same][0], max(parts[same][1], high)
        elif not joint(low, high):
            parts.append((low, high))
    if not parts:
        return [], None
    marks = [mark for part in parts for mark in part]
    # Most of a part can go round another one too: then the places are found in what it has besides that.
    rests = [np.concatenate([points(*pair) for pair in ((a, c), (d, b)) if pair[0] < pair[1]])
             for a, b in parts for c, d in parts if (a, b) != (c, d) and a <= c and d <= b]
    return _centres(rests, [(points(*part), curves(*part)) for part in parts], frame), (min(marks), max(marks))


def _one_way(steps):
    """Per row, whether some steps ``(n, k, 2)`` go on in one direction, with some room: less than half a turn between them."""
    size = np.sum(steps ** 2, axis=2)
    ahead = steps[np.arange(len(steps)), np.argmax(size, axis=1)][:, None]
    turn = np.arctan2(ahead[..., 0] * steps[..., 1] - ahead[..., 1] * steps[..., 0], np.sum(ahead * steps, axis=2))
    return (np.ptp(turn, axis=1) < 3.) & (np.max(size, axis=1) > 0)


def _two_halves(controls):
    """The controls ``(n, k, 2)`` of the first and of the second half of some Bezier curves."""
    rows, left, right = controls, [controls[:, 0]], [controls[:, -1]]
    while rows.shape[1] > 1:
        rows = (rows[:, 1:] + rows[:, :-1]) / 2
        left.append(rows[:, 0]), right.append(rows[:, -1])
    return np.stack(left, axis=1), np.stack(right[::-1], axis=1)


def _centres(rests, parts, frame):
    """Places of which every loop on a profile that does not close in its chart goes round one; none when that is not known.
    Such a loop is a sum of the closed ``parts``, given as points and curves, so that holds when these go round the places in
    independent ways. Proposed are the middle of each part, or of one of the ``rests``, and for a hollow one the middle of three
    points in a row (at an ear of the polygon it is inside), those first that are farthest from the profile."""
    origin, proposed = parts[0][0][0], []
    for points in (*(points for points, _curves in parts), *rests):
        flat = points - origin
        ears = (flat[:-2] + flat[1:-1] + flat[2:]) / 3
        proposed.extend((flat.mean(axis=0), *ears[::max(1, len(ears) // _FINE)]))
    around, room = [], np.full(len(proposed), np.inf)
    seen = np.array(proposed) @ frame.T
    for points, _curves in parts:
        start = ((points - origin) @ frame.T)[None] - seen[:, None]
        end = np.roll(start, -1, axis=1)
        step = end - start
        along = np.clip(-np.sum(start * step, axis=2) / np.maximum(np.sum(step ** 2, axis=2), _LEAST), 0., 1.)
        room = np.minimum(room, np.min(np.linalg.norm(start + along[..., None] * step, axis=2), axis=1))
        around.append(np.rint(np.sum(np.arctan2(start[..., 0] * end[..., 1] - start[..., 1] * end[..., 0], np.sum(
            start * end, axis=2)), axis=1) / math.tau))
    places, rows, known, failed = [], [], {}, {}
    for i in np.argsort(-room, kind="stable").tolist():
        guess = tuple(float(turns[i]) for turns in around)
        if guess not in known:                                                  # whether it tells more than the places so far
            known[guess] = np.linalg.matrix_rank([*rows, guess]) > len(rows)
        if not known[guess]:
            continue
        found = [[_turn(curve, origin + proposed[i], frame) for curve in curves] for _points, curves in parts]
        if any(None in one for one in found) or tuple(float(round(sum(one) / math.tau)) for one in found) != guess:
            failed[guess] = failed.get(guess, 0) + 1                            # the others are nearer still
            known[guess] = failed[guess] < 16
            continue
        places.append(origin + proposed[i]), rows.append(guess)
        if len(rows) == len(parts):
            return places
        known = {}
    return []


def _quarters(centre, u, v, corners=(), line=None):
    """An ellipse in arcs of a quarter at most, divided at the ``corners``, which can lie off its plane along ``line`` (or
    square to it)."""
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    ways = [way / np.max(np.abs(way)) for way in (u, v, np.ones(3) if line is None else line)]
    ways[2] = np.cross(*ways[:2]) if line is None else ways[2]
    marks = []
    for corner in corners:                                                      # only proposals: any division holds the ellipse
        off = np.asarray(corner) - centre
        off = off / (float(np.max(np.abs(off))) or 1.)
        if not np.all(np.isfinite((*ways, off))):
            continue
        along, up, _off = np.linalg.lstsq(np.array(ways).T, off, rcond=None)[0]
        marks.append(math.atan2(up / np.max(np.abs(v)), along / np.max(np.abs(u))) % math.tau)
    marks = [mark for mark, before in zip(sorted(marks), [-1., *sorted(marks)]) if mark - before > 1e-9] or [0.]
    arcs = []
    for mark, after in zip(marks, [*marks[1:], marks[0] + math.tau]):
        count = max(1, math.ceil((after - mark) / (math.pi / 2) - 1e-9))
        arcs.extend((mark + i * (after - mark) / count, (after - mark) / count) for i in range(count))
    return [EllipticArc(tuple(centre), tuple(u), tuple(v), start, sweep) for start, sweep in arcs]


def _divided(curve, corners, frame):
    """A profile divided where it comes nearest to each of the ``corners``, seen along its lines."""
    marks = []
    for corner in corners:
        marks.append(_nearest(curve, corner, frame))
    marks = [0., *(mark for mark, before in zip(sorted(marks), [0., *sorted(marks)]) if mark - before > 1e-9 and mark < 1 - 1e-9), 1.]
    return [curve] if len(marks) == 2 else [curve.subcurve(a, b) for a, b in zip(marks, marks[1:])]


def _odd_loops(loops, centres, frame):
    """Whether an odd number of loops goes round one of the ``centres``; ``None`` when that cannot be told."""
    per = [None if None in round_ else sum(round_) % 2 == 1
           for round_ in zip(*(_goes_round(loop, centres, frame) for loop in loops))]
    return True if True in per else None if None in per else False


def _goes_round(loop, centres, frame):
    """Per centre whether one loop goes round it; ``None`` when that cannot be told."""
    corners = np.concatenate([corners for curve, _forward in loop for _a, _b, corners in _pieces(curve)])[None]
    moved = max(float(np.max(np.abs(frame) @ _corner_moves(curve))) for curve, _forward in loop)
    found = []
    for centre in centres:
        turns = [0.] if _one_side(corners, centre, frame, moved) else [_turn(curve, centre, frame) for curve, _forward in loop]
        found.append(None if None in turns else round(sum(
            turn if forward else -turn for turn, (_curve, forward) in zip(turns, loop)) / math.tau) != 0)
    return found


def _one_side(corners, origin, frame, moved):
    """Whether, seen along the axis, the corners ``(n, k, 3)`` of each of ``n`` pieces lie on one side of it."""
    off = corners - origin
    flat = off @ frame.T
    length = np.linalg.norm(flat, axis=2, keepdims=True)
    middle = np.sum(flat / np.where(length > 0, length, 1.), axis=1, keepdims=True)
    least = (64 * _EPS * np.max(np.abs(off), axis=(1, 2)) + 4 * moved) * np.linalg.norm(middle, axis=(1, 2))
    return bool(np.all(np.min(np.sum(flat * middle, axis=2), axis=1) > least))


def _turn(curve, origin, frame):
    """The angle a curve goes round an axis; ``None`` when it passes too near to tell."""
    if isinstance(curve, EllipticArc):                      # from the axis on, so that a far place costs no digits
        curve, origin = replace(curve, center=tuple(np.asarray(curve.center) - origin), reversal_of=None), np.zeros(3)
    for count in (1, 16, 256):
        starts, ends, corners = zip(*_pieces(curve, count))
        most = max(map(len, corners))
        corners = np.array([[*part, *[part[-1]] * (most - len(part))] for part in corners], dtype=float)
        if _one_side(corners, origin, frame, float(np.max(np.abs(frame) @ _corner_moves(curve)))):
            a, b = ((np.asarray(points, dtype=float) - origin) @ frame.T for points in (starts, ends))
            return float(np.sum(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.sum(a * b, axis=1))))
    return None


def ruled(surface):
    """Whether a NURBS surface is straight in one chart direction, so that the edges of a face on it enclose it."""
    return (surface.degree_u == 1 and len(surface.controls) == 2
            or surface.degree_v == 1 and len(surface.controls[0]) == 2)


def nurbs_body(support, loops):
    """The :class:`Body` of a face on a NURBS surface."""
    from .nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
    curves = [curve.for_support(support) if isinstance(curve, NurbsSurfaceIntersectionCurve) else curve
              for loop in loops for curve, _forward in loop]
    boxes = [curve.chart_bounds() if hasattr(curve, "chart_bounds") else curve.pcurve.bounds() for curve in curves]
    low = np.clip(np.min([box[0] for box in boxes], axis=0), 0., 1.)
    high = np.clip(np.max([box[1] for box in boxes], axis=0), 0., 1.)
    chart = tuple((float(a), float(b)) for a, b in zip(low, high))
    body, made = _NurbsBody(support, chart), []

    def material(_box):
        if not made:
            made.append(_trimmed(support, loops, chart))
        return made[0]
    if all(type(curve) is CurveOnSurface for curve in curves) and (len(loops) > 1 or not all(
            np.any(box[1] <= low + _THIN) or np.any(box[0] >= high - _THIN) for box in boxes)):
        body.material = material
    return body


def _trimmed(support, loops, chart):
    """The same body without the cells of a grid in the chart that lie outside the trim.

    Everything is counted in the knots of the surface. A piece of an edge has a box there that holds it, also where it is
    evaluated in floating point; so has a gap between two of them. The ends of these boxes are lines of the grid: then an edge along
    a line of the surface has narrow cells of its own, which count, and the cells on its two sides end beside it."""
    ranges = np.array((support.u_range, support.v_range), dtype=float)
    start, width, slack = ranges[:, 0], ranges[:, 1] - ranges[:, 0], 8 * _EPS * np.max(np.abs(ranges), axis=1)
    pieces, ends = [], []
    for number, loop in enumerate(loops):
        found = []
        for curve, forward in loop:
            pcurve, count = curve.pcurve, 1 if curve._iso_fixed() is not None else 2 * _GRID
            marks = [i / count for i in range(count + 1)]
            part = [np.array((*pair, *pcurve.bounds(a, b))) for pair, a, b in zip(
                np.lib.stride_tricks.sliding_window_view(start + pcurve.evaluate(marks) * width, 2, axis=0).transpose(0, 2, 1), marks, marks[1:])]
            for piece in part:                                                  # its two ends, its box
                piece[2:] = start + piece[2:] * width
                piece[2:] = np.min(piece, axis=0) - slack, np.max(piece, axis=0) + slack
            ends.append((np.min(part, axis=(0, 1)), np.max(part, axis=(0, 1))))
            found.extend(part if forward else [piece[[1, 0, 2, 3]] for piece in reversed(part)])
        for piece, after in zip(found, [*found[1:], found[0]]):
            gap = piece[1], after[0]
            if np.any(np.abs(gap[1] - gap[0]) > 1e-6 * np.abs(width)):
                return None                                                     # not closed in the chart
            pieces.append((number, *piece))
            if np.any(gap[0] != gap[1]):
                pieces.append((number, *gap, np.minimum(*gap) - slack, np.maximum(*gap) + slack))
    cuts = []
    for axis, (low, high) in enumerate(chart):
        own = sorted({float(end[axis]) for pair in ends for end in pair}) if len(ends) <= _FINE else []
        lines = start[axis] + np.linspace(low, high, _GRID + 1)[1:-1] * width[axis]
        cuts.append([*own, *(float(line) for line in lines if all(abs(line - one) > 1e-3 * abs(width[axis]) for one in own))])
    body = _NurbsBody(support, chart, (cuts, pieces))
    body.strict = True
    return body


def _kept(pieces, u, v):
    """Which cells between the lines ``u`` and ``v`` of a grid a trimmed face can reach: those that a piece of an edge comes into,
    and of the others those that the edges go round, all of a cell or nothing. ``pieces``: ``(loop, start, end, low, high)``, each
    from where the one before ends, all of it in its box. No number is rounded here: what is left out is outside, however narrow."""
    loop, starts, ends, lows, highs = (np.array(part) for part in zip(*pieces))
    middle = [(line[:-1] + line[1:]) / 2 for line in (u, v)]
    thin = [(line[:-1] >= half) | (half >= line[1:]) for line, half in zip((u, v), middle)]        # no number between its lines
    met = thin[0][:, None] | thin[1]
    for low, high in zip(lows, highs):
        met |= np.outer((u[:-1] < high[0]) & (u[1:] > low[0]), (v[:-1] < high[1]) & (v[1:] > low[1]))
    # A piece at the height of the middle of a cell that it does not come into passes on one side of it, as its two ends do.
    before, after = (middle[1][:, None] < end[:, 1] for end in (starts, ends))
    way = before.astype(int) - after                                            # (cells along v, pieces)
    beyond = middle[0][:, None] < lows[:, 0]                                    # (cells along u, pieces)
    turns = np.stack([np.einsum("up,vp->uv", beyond & (loop == one), way) for one in range(int(loop.max()) + 1)])
    kept = met | (turns.sum(axis=0) % 2 != 0) | (turns[0] != 0) & ~np.any(turns[1:], axis=0)
    return kept if np.any(kept) else ~kept


def bulging_body(support, loops, tolerance, *, boxed=True, fine=1):
    """The :class:`Body` of a face that its edges need not enclose; ``None`` for every other face. ``boxed``: see
    :func:`beyond_edges`; false for a caller who does not use the world box of the edges."""
    if isinstance(support, NurbsSurface):
        return None if ruled(support) else nurbs_body(support, loops)
    corners = {tuple(map(float, curve.evaluate(0. if forward else 1.))) for loop in loops for curve, forward in loop}
    found = beyond_edges(support, loops, tolerance, boxed=boxed, corners=sorted(corners) if len(corners) <= _FINE else ())
    if found is None:
        return None
    curves, apex = [*(curve for loop in loops for curve, _forward in loop), *found[0]], found[1]
    if apex is None:
        return _with_strips(curves_body(curves, support), support, loops, tolerance, _Lines(support).ends)
    finer = None if fine > 1 else lambda: bulging_body(support, loops, tolerance, boxed=boxed, fine=4)
    # The straight line from the apex through a point of the face ends on an edge, or on an end of the stored cone.
    pieces = [piece for curve in curves
              for piece in _pieces(curve, fine * (64 if isinstance(curve, EllipticArc) else 16))]
    cells = [[tuple(apex), *map(tuple, corners)] for _start, _end, corners in pieces]
    most = max(map(len, cells))
    across = np.array([np.cross(np.subtract(end, start), np.subtract(apex, start)) for start, end, _corners in pieces])
    body = Body([cell + [cell[-1]] * (most - len(cell)) for cell in cells], _hull_error(curves), (tuple(support.axis),), across, finer)
    if len(loops) > 1:                                                          # with openings, which these cells fill
        chart = _Lines(support)
        tip = -1 / chart.taper
        body = _with_strips(body, support, loops, tolerance, (min(tip, chart.ends[0]), max(tip, chart.ends[1])) if found[0] else (
            tip, -math.inf) if tip < 0 else (math.inf, tip))
    return body


def whole_box(support, loops, tolerance):
    """The box of what :func:`beyond_edges` finds, else ``None``."""
    found = beyond_edges(support, loops, tolerance)
    return None if found is None else _curves_box(*found)


def clear(model, keys, distance):
    """Whether two entities ``(kind, id)`` that a caller has found disjoint can be left at that: they are proved apart as a
    whole, or neither is a face that :func:`beyond_edges` or :func:`ruled_body` holds by more than its edges."""
    bodies, whole, edges = [], False, []
    for kind, item in keys:
        if kind == "vertex":
            bodies.append(Body([[model.vertex_position(item)]]))
        elif kind == "edge":
            bodies.append(edge_body(freeze_edge(model, item)))
        else:
            body, past = face_body(model, item, distance)
            bodies.append(body)
            whole = whole or past
        face = model.faces[item] if kind == "face" else None
        edges.append([use.edge for loop in (face.loop, *face.holes) for use in loop] if face else [item] if kind == "edge" else [])
    if None in bodies:                                                          # a patch without a box
        return not whole
    return not whole or apart(*bodies, distance) or apart_but_joined(
        *bodies, distance, _joined(*edges, lambda edge: model.edges[edge], lambda edge: freeze_edge(model, edge)))


def face_body(model, face_id, distance):
    """The :class:`Body` of a model face, ``None`` for a patch that has none, and whether it holds the face by more than its edges
    and is no NURBS surface. ``distance``: how far the edges may be off the surface."""
    face = model.faces[face_id]
    if isinstance(_support(face), CoonsSurface):
        flat = _flat_patch(model, face_id, distance)
        return (flat_body(flat[0], model_loops(model, face), flat[1]) if flat else coons_body(model, face)), False
    surface, loops = face.surface, model_loops(model, face)
    body = (ruled_body if isinstance(surface, RuledSurface) else bulging_body)(surface, loops, distance)
    whole = body is not None and not isinstance(surface, NurbsSurface)
    if body is None and isinstance(surface, (Cylinder, Cone, ExtrudedSurface)):
        body = bulging_body(surface, loops, distance, boxed=False)              # when only the box of the edges is sure to hold it
    return body or edges_body(surface, loops, distance), whole


def ruled_body(surface, loops, tolerance):
    """The whole :class:`Body` of a sampled ruled surface when a face on it can end on something else than its edges,
    else ``None``. ``tolerance``: see :func:`beyond_edges`.

    Every line of a face ends on its edges when the loops are closed on the surface too, not only in space. That is so in
    a plane, along parallel lines (as on an extruded surface) between the edges that :func:`beyond_edges` finds to enclose the
    face, and where no point of the surface is met twice. The last is proved in a
    plane ``(g, h)``: a map of a convex region whose derivative has a positive definite symmetric part takes no value
    twice. A closed surface, one with a tip or a ridge, or one that meets itself fails."""
    first, second = (np.asarray(side, dtype=float) for side in (surface.first_boundary, surface.second_boundary))
    points = np.concatenate((first, second))
    points = points - points[0]
    points = points - points.mean(axis=0)                                       # no rounding of a far place is left
    size = float(np.max(np.abs(points)))
    far = _EPS * np.maximum(np.max(np.abs(first), axis=0), np.max(np.abs(second), axis=0))
    small = 1e-12 * size + 16 * float(np.max(far))
    lines, steps = second - first, (np.diff(first, axis=0), np.diff(second, axis=0))
    way = lines.sum(axis=0) / (np.linalg.norm(lines.sum(axis=0)) or 1.)
    lengths = lines @ way
    parallel = np.all(lengths > 0) and np.max(np.abs(lines - lengths[:, None] * way)) <= small
    if parallel and beyond_edges(surface, loops, max(small, tolerance), boxed=False) is None:
        return None
    normal = np.linalg.svd(points, full_matrices=False)[2][2]
    if not parallel and np.max(np.abs(points @ normal)) <= 1e-12 * size + 2 * float(np.abs(normal) @ far):
        return None
    g = np.sum(steps[0] + steps[1], axis=0)
    g = g / (np.linalg.norm(g) or 1.)
    h = lines.mean(axis=0) - (lines.mean(axis=0) @ g) * g
    h = h / (np.linalg.norm(h) or 1.)
    scale = np.linalg.norm(lines, axis=1).mean() / (np.linalg.norm(steps[0] + steps[1], axis=1).mean() / 2 or 1.)
    holds = True
    for step in steps:                                                          # linear in both, so the ends decide
        for line in (lines[:-1], lines[1:]):
            a, d, off = scale * (step @ g), line @ h, (scale * (step @ h) + line @ g) / 2
            margin = 1e-9 * (np.abs(a) + np.abs(d) + np.abs(off)) + 8 * scale * small
            holds = holds and np.all((a > margin) & (d > margin)) and np.all((a - margin) * (d - margin) > (np.abs(off) + margin) ** 2)
    if holds:
        return None
    return Body(np.stack((first[:-1], first[1:], second[:-1], second[1:]), axis=1))


def curves_body(curves, support=None, fine=False):
    """The hull of some curves: of the edges of a face on ``support``, or of one edge. ``fine``: of many pieces, where the
    corners of a few pieces stand out too far for a proof."""
    directions = []
    if isinstance(support, Plane):
        normal = np.asarray(support.normal)
        lines = [np.cross(normal, np.subtract(curve.end, curve.start)) for curve in curves if isinstance(curve, LinePath)]
        directions = [tuple(normal), *(tuple(line) for line in lines[:16])]
    elif isinstance(support, (Cylinder, Cone)):
        directions = [tuple(support.axis)]
    bent, points, off = not fine and any(not isinstance(curve, LinePath) for curve in curves), [], 0.
    for curve in curves:
        pieces, more = _laid_pieces(curve, support, _FINE if fine else 1)
        points.extend(corner for _start, _end, corners in pieces for corner in corners)
        off = max(off, more)
    return Body([points], _hull_error(curves) + off, directions,
                finer=(lambda: curves_body(curves, support, True)) if bent else None)


def _laid_pieces(curve, support, count):
    """:func:`_pieces` of an edge of a face on ``support``, and how much further than :func:`_hull_error` they can be off."""
    pieces = _pieces(curve, count)
    if not isinstance(support, Plane) or _has_controls(curve):
        return pieces, 0.
    # The curve lies in the plane, the corners of its boxes do not: they are laid on it. What its ends are off counts.
    origin, normal = np.asarray(support.origin, dtype=float), np.asarray(support.normal)
    laid = [np.subtract(corners, np.outer(np.subtract(corners, origin) @ normal, normal)) for _start, _end, corners in pieces]
    ends = np.array([end for piece in pieces for end in piece[:2]], dtype=float)
    return [(start, end, corners) for (start, end, _), corners in zip(pieces, laid)], (
        2 * float(np.max(np.abs((ends - origin) @ normal))) + 32 * _EPS * float(max(np.max(np.abs(origin)), np.max(np.abs(laid)))))


def edge_body(curve):
    """The :class:`Body` of one edge: a hull and, when a proof fails with that, the hulls of its pieces."""
    body = curves_body([curve])
    if not isinstance(curve, LinePath):
        made = []

        def material(_box):
            if not made:
                made.append(_cells([corners for _start, _end, corners in _pieces(curve, _FINE)], _hull_error([curve])))
            return made[0]
        body.material = material
    return body


def _cells(cells, error, directions=(), ways=None):
    most = max(map(len, cells))
    return Body([[*cell, *[cell[-1]] * (most - len(cell))] for cell in cells], error, directions, ways=ways)


def edges_body(support, loops, distance=0.):
    """The :class:`Body` of a face that its edges enclose: the hull of them and, when a proof fails with that, its material.
    ``distance``: how far the edges may be off the surface."""
    if isinstance(support, Plane):
        return flat_body(support, loops)
    if isinstance(support, NurbsSurface):
        return nurbs_body(support, loops)
    curves = [curve for loop in loops for curve, _forward in loop]
    body = curves_body(curves, support)
    if isinstance(support, RuledSurface):
        body.material = lambda _box: _ruled_cells(support, _curves_box(curves), distance)
        return body
    return _with_strips(body, support, loops, distance) if isinstance(support, (Cylinder, Cone, ExtrudedSurface)) else body


def _ruled_cells(surface, box, distance):
    """A sampled ruled surface between its samples, as far as the box of the edges goes that enclose a face on it. An opening
    counts as filled."""
    first, second = (np.asarray(side, dtype=float) for side in (surface.first_boundary, surface.second_boundary))
    error = distance + 16 * _EPS * float(max(np.max(np.abs(first)), np.max(np.abs(second))))
    (low, high), points = box, np.concatenate((first, second))
    past = np.any(points < low - error) or np.any(points > high + error)
    lines = np.linspace(0., 1., _GRID + 1 if past else 2)[:, None, None]
    rows = (1 - lines) * first + lines * second
    cells = np.stack((rows[:-1, :-1], rows[:-1, 1:], rows[1:, :-1], rows[1:, 1:]), axis=2).reshape(-1, 4, 3)
    cells = cells[np.all((cells.min(axis=1) <= high + error) & (cells.max(axis=1) >= low - error), axis=1)]
    if not len(cells):
        return None
    body = Body(cells, ways=np.cross(cells[:, 3] - cells[:, 0], cells[:, 2] - cells[:, 1])[:, None])
    body.strict = True
    return body


def corners_body(corners):
    """The :class:`Body` of a warped plate between four straight sides, and its material: halves of it, as far as is needed."""
    return _warped(Body([corners]), corners)


def _warped(body, corners):
    made, error = [], body.error

    def material(_box):
        if not made:
            a, b, c, d = (tuple(map(float, corner)) for corner in corners)
            made.append(_NurbsBody(NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), ((a, d), (b, c))),
                                   ((0., 1.), (0., 1.)), extra=error))
            made[0].strict = True
        return made[0]
    body.material = material
    return body


def flat_body(support, loops, off=0.):
    """The :class:`Body` of a face on a plane: the hull of its edges and, when a proof fails with that, its material only
    (:func:`_material`). ``off``: how far a place of the face can be from where it would be in the plane, per coordinate."""
    boxes = [[curve.bounds() for curve, _forward in loop] for loop in loops]
    around = [(np.min([low for low, _ in part], axis=0), np.max([high for _, high in part], axis=0)) for part in boxes]
    # An opening is inside the outline: its corners, which can be many, add nothing to the hull.
    body = curves_body([curve for loop, (low, high) in zip(loops, around)
                        if loop is loops[0] or np.any(low < around[0][0]) or np.any(high > around[0][1])
                        for curve, _forward in loop], support)
    body.error += 4 * off                                                       # it counts twice at the edge of an opening
    if len(loops) > 1 or body._finer is not None or not _convex(loops[0], support.normal):
        made = {}

        def material(box):
            def meets(low, high):
                return box is None or bool(np.all(low <= box[1]) and np.all(high >= box[0]))
            near = tuple(tuple(meets(*one) for one in part) if not number or meets(*around[number]) else None
                         for number, part in enumerate(boxes))
            if near not in made:
                made[near] = _material(support, loops, near)
                if made[near] is not None:
                    made[near].error += 4 * off
            return made[near]
        body.material = material
    return body


def _convex(loop, normal):
    """Whether straight edges in a row, each as the loop goes along it, seem to turn one way: then the hull is the face and
    nothing is left out."""
    ways = np.array([np.subtract(*(line.end, line.start)[::1 if forward else -1]) for line, forward in loop])
    turns = np.cross(ways, np.roll(ways, -1, axis=0)) @ np.asarray(normal)
    return bool(np.all(turns >= 0) or np.all(turns <= 0))


def _material(support, loops, near):
    """The flat material of a face without its openings and notches, in convex cells; ``None`` when that cannot be decided.
    ``near``: per loop which of its edges are near what is asked about, the others are taken in larger pieces; ``None`` for an
    opening that is not, which stays filled.

    A point that no piece of an edge has in its hull is as often gone round by the edges as by the polygons through the
    ends of the pieces, for each piece can be drawn straight inside its hull. So the cells are these hulls and the parts of
    the polygons: seen along the axis nearest to the normal, strips between the corners, in each the trapezoids that the
    outer polygon goes round and no other, joined where the next strip goes on between the same two edges. No order of two
    edges in a strip is taken from a rounded number, so no sliver is lost, only the corners of the trapezoids are rounded."""
    ends, others, ways, cells, error = [], [], [], [], 0.
    drop = int(np.argmax(np.abs(support.normal)))
    x, y = (axis for axis in range(3) if axis != drop)
    for number, loop in enumerate(loops):
        if near[number] is None:
            continue
        pieces = []
        for (curve, forward), close in zip(loop, near[number]):
            found, off = _laid_pieces(curve, support, _FINE if close else 1)
            error = max(error, 4 * (_hull_error([curve]) + off))                # 4: seen along the axis, not the normal
            pieces.extend(found if forward else [(end, start, corners) for start, end, corners in reversed(found)])
        starts = np.array([start for start, _end, _corners in pieces], dtype=float)
        after = np.roll(starts, -1, axis=0)
        gaps = np.abs(after - np.array([end for _start, end, _corners in pieces], dtype=float))
        if not np.max(gaps) <= 1e-6 * float(np.max(np.ptp(starts, axis=0))):
            return None                                                         # not a closed loop
        cells.extend([*corners, start, end] for (_s, _e, corners), start, end in zip(pieces, starts, after))
        ends.append(starts), others.append(after), ways.extend((number, i) for i in range(len(pieces)))
    a, b, loop_of = np.concatenate(ends), np.concatenate(others), [number for number, _i in ways]
    back = a[:, x] > b[:, x]
    a[back], b[back] = b[back], a[back].copy()
    lines = np.unique(a[:, x])
    lines = np.unique(np.concatenate((lines, b[:, x])))
    first, last = np.searchsorted(lines, a[:, x]), np.searchsorted(lines, b[:, x])
    spans = last - first
    if not 0 < spans.sum() <= _STRIPS:
        return None
    edge = np.repeat(np.arange(len(a)), spans)
    strip = first[edge] + np.arange(len(edge)) - np.repeat(np.cumsum(spans) - spans, spans)

    def at(line):                                       # the edges on a line: exact at their ends
        share = (line - a[edge, x]) / (b[edge, x] - a[edge, x])
        points = a[edge] + share[:, None] * (b[edge] - a[edge])
        points[share == 0], points[share == 1] = a[edge][share == 0], b[edge][share == 1]
        points[:, x] = line
        exact = (line == a[edge, x]) | (line == b[edge, x])
        return points, np.where(exact, 0., 16 * _EPS * (np.abs(a[edge, y]) + np.abs(b[edge, y])) + _LEAST ** 2)
    (left, left_error), (right, right_error) = at(lines[strip]), at(lines[strip + 1])
    order = np.lexsort((left[:, y] + right[:, y], strip))
    for points, off, line in ((left, left_error, strip), (right, right_error, strip + 1)):
        low, high = order[:-1], order[1:]
        rise = points[high, y] - points[low, y]
        doubt = (strip[low] == strip[high]) & ~(rise >= 2 * (off[low] + off[high]))
        for i in np.flatnonzero(doubt).tolist():
            if off[low[i]] == 0 == off[high[i]]:
                return None                                                     # they cross
            one, two = (_height(a[edge[k]], b[edge[k]], lines[line[k]], x, y) for k in (low[i], high[i]))
            if one > two:
                return None
    trapezoids, open_, turns, now = [], {}, {}, -1
    order, strips, numbers, back = order.tolist(), strip.tolist(), edge.tolist(), back.tolist()
    for place, above in zip(order, [*order[1:], None]):
        if strips[place] != now:
            now, turns, odd = strips[place], {}, False
        number = loop_of[numbers[place]]
        turns[number] = turns.get(number, 0) + (-1 if back[numbers[place]] else 1)
        odd = not odd
        if above is None or strips[above] != now:
            if any(turns.values()):
                return None                                                     # a loop that does not close
            continue
        if odd or turns.get(0) and not any(turn for number, turn in turns.items() if number):
            pair = numbers[place], numbers[above]
            found = open_.get(pair)
            if found is not None and found[1] == now - 1:
                found[0][2:], found[1] = [right[place], right[above]], now
            else:
                open_[pair] = found = [[left[place], left[above], right[place], right[above]], now]
                trapezoids.append(found[0])
    cells += trapezoids
    sides = np.array([(np.subtract(cell[-1], cell[-2]),) * 2 for cell in cells[:len(a)]] + [
        (np.subtract(cell[2], cell[0]), np.subtract(cell[3], cell[1])) for cell in trapezoids])
    return _cells(cells, error + 16 * _EPS * float(max(np.max(np.abs(a)), np.max(np.abs(b)))), (tuple(support.normal),),
                  np.cross(np.asarray(support.normal), sides))


def _height(a, b, line, x, y):
    """Where the straight line from ``a`` to ``b`` is at ``line``, exactly."""
    a, b, line = [Fraction(float(value)) for value in (a[x], a[y])], [Fraction(float(value)) for value in (b[x], b[y])], Fraction(float(line))
    return a[1] + (line - a[0]) / (b[0] - a[0]) * (b[1] - a[1])


class _Lines:
    """A cylinder, a cone or an extruded surface, seen along its straight lines: a point is ``base + height * line`` plus what its
    place in the profile gives, on a cone ``1 + taper * height`` times that. A round profile is the unit circle here."""

    def __init__(self, support):
        self.taper, self.controls = 0., None
        if isinstance(support, ExtrudedSurface):
            self.line, self.ends = np.asarray(support.vector, dtype=float), tuple(sorted(support.v_range))
            profile = support.directrix
            if not isinstance(profile, EllipseDirectrix):
                self.base = np.asarray(profile.controls[0], dtype=float)
                self.controls = np.asarray(profile.controls, dtype=float) - self.base
                first = np.cross(self.line, np.eye(3)[np.argmin(np.abs(self.line))])
                self.frame = np.array([way / np.linalg.norm(way) for way in (first, np.cross(self.line, first))])
                # Of the measures of the height the one that changes least along the profile.
                along = self.line / (self.line @ self.line)
                self.rise = along - np.linalg.lstsq(self.controls @ self.frame.T, self.controls @ along, rcond=None)[0] @ self.frame
                return
            self.base, across = np.asarray(profile.center, dtype=float), (profile.u_vector, profile.v_vector)
        else:
            radii = (support.radius,) * 2 if isinstance(support, Cylinder) else (support.radius_start, support.radius_end)
            wide = max(radii)
            self.line, self.base = support.axis, support.origin + (support.height if radii[0] < wide else 0.) * support.axis
            self.ends = tuple(sorted((-support.height, 0.) if radii[0] < wide else (0., support.height)))
            self.taper = (radii[1] - radii[0]) / wide / support.height
            across = wide * support.radial_direction, wide * support.circumferential_direction
        self.across = np.asarray(across, dtype=float)
        ways = np.column_stack((*self.across, self.line))
        self.inverse = np.linalg.inv(ways)
        self.loss = float(np.max(np.sum(np.abs(self.inverse @ ways - np.eye(3)) + 8 * _EPS * (np.abs(self.inverse) @ np.abs(ways)), axis=1)))

    def seen(self, points, moved):
        """``(places, heights, place error, height error)`` of points that are off by at most ``moved``; ``None`` where a cone
        has come to its apex."""
        off = points - self.base
        moved = moved + 4 * _EPS * float(max(np.max(np.abs(points)), np.max(np.abs(self.base))))
        if self.controls is not None:
            reach = 16 * _EPS * float(np.max(np.abs(off)))
            return off @ self.frame.T, off @ self.rise, 2 * moved + reach, float(np.sum(np.abs(self.rise))) * (moved + reach)
        local = off @ self.inverse.T
        slip = np.sum(np.abs(self.inverse), axis=1) * moved + self.loss * float(np.max(np.abs(local)))
        ratio = 1. + self.taper * local[..., 2]
        least = float(np.min(ratio)) - abs(self.taper) * slip[2] - 8 * _EPS
        if not least > 1e-6:
            return None
        places = local[..., :2] / ratio[..., None]
        size = float(np.max(np.abs(places)))
        return places, local[..., 2], (max(slip[:2]) + size * (abs(self.taper) * slip[2] + 16 * _EPS)) / least, slip[2]

    def strips(self, corners, places, off, count, more=()):
        """``(marks, profile, line)``: where the strips end, per strip the places whose hull holds its part of the profile, and the
        place of one line in it. At the ``corners`` of the face, seen at ``places`` that are ``off`` by so much, there are very
        narrow strips, and at ``more`` places of the profile. ``None`` when that leaves no room for others: a round profile is held
        for a quarter turn at most."""
        narrow = max(_NARROW, 64 * off / (1. if self.controls is None else float(np.max(np.ptp(self.controls, axis=0)))))
        if self.controls is None:
            at = np.sort(np.arctan2(places[:, 1], places[:, 0]))
            start, turn = at[0] - narrow, math.tau
        else:
            curve = BezierPath(tuple(map(tuple, self.controls)))
            at = np.sort([*more, *(_nearest(curve, place - self.base, self.frame) for place in corners)])
            start, turn, at = 0., 1., np.concatenate(((0.,), at, (1.,)))
        marks = [start]
        for low, high in zip(at, (*at[1:], at[0] + turn)):
            low, high = low + narrow, high - narrow
            if low > marks[-1] and high - low > narrow:
                marks.extend(np.linspace(low, high, 1 + math.ceil((high - low) / turn * 4 * count)))
        marks = np.array([*(mark for mark in marks if mark < start + turn), start + turn])
        if self.controls is None and np.max(np.diff(marks)) > math.pi / 2:
            return None                                                         # the tangents at its ends meet far off, or behind it
        line = marks[:-1] + _ASIDE * (marks[1:] - marks[:-1])
        if self.controls is None:
            half, middle = (marks[1:] - marks[:-1]) / 2, (marks[:-1] + marks[1:]) / 2
            round_ = lambda at, reach=1.: np.stack((np.cos(at), np.sin(at)), axis=1) * np.reshape(reach, (-1, 1))
            return marks, np.stack((round_(marks[:-1]), round_(middle, 1 / np.cos(half)), round_(marks[1:])), axis=1), round_(line)
        return marks, _parts(self.controls, marks[:-1], marks[1:]), _blended(self.controls, [line] * (len(self.controls) - 1))

    def cells(self, profile, low, high):
        """The hulls of strips between two heights each, how far their corners can be off, and a direction across each."""
        size = max(float(np.max(np.abs(low))), float(np.max(np.abs(high))))
        error = 16 * _EPS * size * float(np.max(np.abs(self.line)))
        if self.controls is None:
            across = profile @ self.across
            error += 256 * _EPS * float(np.max(np.sum(np.abs(self.across), axis=0))) * (1 + abs(self.taper) * size)
        else:
            across = profile
            error += 16 * _EPS * len(self.controls) * float(np.max(np.abs(self.controls)))
        ends = [self.base + (1 + self.taper * way)[:, None, None] * across + way[:, None, None] * self.line for way in (low, high)]
        lines = self.line + self.taper * across[:, across.shape[1] // 2]
        return np.concatenate(ends, axis=1), error, np.cross(lines, across[:, -1] - across[:, 0])[:, None]


def _nearest(curve, corner, frame):
    """Where a profile comes nearest to a place, seen along its lines."""
    low, high = 0., 1.
    for _ in range(8):
        at = np.linspace(low, high, 257)
        best = at[np.argmin(np.linalg.norm((curve.evaluate(at) - corner) @ frame.T, axis=1))]
        low, high = max(0., best - (high - low) / 128), min(1., best + (high - low) / 128)
    return float(best)


def _with_strips(body, support, loops, moved, whole=None):
    """The same body, which has the strips of :func:`_strips` for its material. ``whole``: the heights between which a face counts
    that its edges do not enclose."""
    boxes, made, round_, part = [_curves_box([curve for curve, _forward in loop]) for loop in loops], {}, [], []

    def material(box):
        if not round_:
            found = _closed_support(support, moved)
            around = [[False]] * len(loops) if found is None else [_goes_round(loop, *found[:2]) or [None] for loop in loops]
            round_.extend(True if True in one else None if None in one else False for one in around)
            part.append(found and found[4])
        near = tuple(not number or turns is not False or box is None
                     or bool(np.all(low <= box[1]) and np.all(high >= box[0]))
                     for number, (turns, (low, high)) in enumerate(zip(round_, boxes)))
        if not any(turns is False for turns, close in zip(round_, near) if close) and body.across is not None:
            return None                                                         # a cone: its own cells say as much
        if near not in made:
            made[near] = _strips(support, [(loop, turns) for loop, turns, close in zip(loops, round_, near) if close], moved, whole,
                                 closed=part[0])
        return made[near]
    body.material = material
    return body


def _strips(support, loops, moved, whole=None, count=_TURN, closed=None):
    """The material of a face on a cylinder, a cone or an extruded surface, in narrow strips along the lines of the surface; ``None``
    when that cannot be decided. ``loops``: each with whether it goes round. ``closed``: the ``part`` of :func:`_closed_support`;
    what edges do not enclose is there, everywhere else a line ends on them.

    A strip holds the surface over a part of the profile. Where no piece of an edge comes into it, the face fills all of it or
    nothing; where some do, that is so between the heights that they reach. On one line of the surface the edges that cross it
    tell which: that is looked at on one of them, and only when each piece there is seen to pass or not to pass; else it counts
    as filled. An enclosed face ends on edges along every line, so it is between the lowest and the highest of them."""
    asked, given, closed = loops, moved, None if whole is None else closed
    chart, pieces, loop_of, corners, gap = _Lines(support), [], [], [], 0.
    openings = {number for number, (_loop, turns) in enumerate(loops) if turns is False}
    if whole is not None and 0 in openings:                                     # the first loop is the outline, not an opening
        openings = set()
    floor, roof = (math.inf, -math.inf) if whole is None else whole
    if whole is not None and not openings:                                      # filled, as far as an edge or the surface goes
        curves = [curve for loop, _turns in loops for curve, _forward in loop]
        found = chart.seen(np.array([corner for curve in curves for _s, _e, hull in _pieces(curve) for corner in hull], dtype=float),
                           moved + _hull_error(curves))
        if found is None:
            return None
        floor, roof = min(floor, float(found[1].min()) - found[3]), max(roof, float(found[1].max()) + found[3])
        loops = loops if closed else []
        if chart.controls is not None:
            rises = np.sum(np.abs(chart.rise)) * 64 * _EPS * np.max(np.abs(chart.controls)) + np.array((0., np.ptp(chart.controls @ chart.rise)))
            floor, roof = floor - rises[1], roof + rises[1]
    for number, (loop, _turns) in enumerate(loops):
        found = []
        for curve, forward in loop:
            part = _pieces(curve, count)
            found.extend(part if forward else [(end, start, hull) for start, end, hull in reversed(part)])
            corners.append(found[-1][1])
        for (_start, end, _hull), (start, _end, _next) in zip(found, [*found[1:], found[0]]):
            gap = max(gap, float(np.max(np.abs(np.subtract(start, end)))))
        pieces.extend(found), loop_of.extend([number] * len(found))
    if pieces:
        moved = moved + gap + _hull_error([curve for loop, _turns in loops for curve, _forward in loop])
        most = max(len(hull) for _start, _end, hull in pieces)
        hulls = np.array([[start, end, *hull, *[hull[-1]] * (most - len(hull))] for start, end, hull in pieces], dtype=float)
        found = chart.seen(hulls, moved)
        if found is None:
            return None
        places, heights, off, rise = found
        low, high = heights.min(axis=1) - rise, heights.max(axis=1) + rise
        ends = chart.seen(np.array(corners if len(corners) <= _FINE else corners[:1], dtype=float), moved)
    else:
        places = np.zeros((0, 2, 2))
        ends, corners, off = (np.array([[1., 0.]]),), [], 0.
    laid = chart.strips(corners if len(corners) <= _FINE else [], ends[0], off, count, closed or ())
    if laid is None:
        return None
    marks, profile, middle = laid
    shift = np.zeros((2, len(middle)))
    if chart.controls is not None:
        seen, rises = profile @ chart.frame.T, profile @ chart.rise
        slack = 64 * _EPS * float(np.sum(np.abs(chart.rise)) * np.max(np.abs(chart.controls)))
        shift = np.stack((rises.min(axis=1) - slack, rises.max(axis=1) + slack))
    if pieces:
        strip, piece, sure, side = (_round_pairs(marks, middle, places, off) if chart.controls is None else
                                    _profile_pairs(seen, middle @ chart.frame.T, places, off))
        if strip is None:
            return None
        low, high = low[piece] - shift[1, strip], high[piece] - shift[0, strip]
        order = np.lexsort((low, strip))
        rows = zip(*(part[order].tolist() for part in (strip, low, high, np.array(loop_of)[piece], sure, side)))
    else:
        rows = ()
    per = {}
    for number, *row in rows:
        per.setdefault(number, []).append(row)
    found = []
    for number in per if whole is None else range(len(middle)):
        rows = per.get(number, ())
        if closed and not (marks[number + 1] > closed[0] and marks[number] < closed[1]):
            if rows:
                found.append((number, rows[0][0], max(row[1] for row in rows)))
            continue
        start = end = min(floor, rows[0][0] if rows else math.inf)
        turns = [0] * len(loops)
        for _low, _high, loop, _sure, way in rows:
            turns[loop] += way
        sure = all(row[3] for row in rows) and not any(turns[loop] for loop in openings) and (whole is not None or sum(turns) % 2 == 0)
        turns = [0] * len(loops)
        for bottom, top, loop, _sure, way in rows:
            if bottom > end:
                if sure and (any(turns[one] for one in openings) if whole is not None else
                             sum(turns) % 2 == 0 and not (turns[0] and not any(turns[1:]))):
                    found.append((number, start, end))
                    start = bottom
            end = max(end, top)
            turns[loop] += way
        end = max(end, roof)
        if start <= end:
            found.append((number, start, end))
    if not found:
        return None
    number, low, high = (np.array(part) for part in zip(*found))
    if chart.taper and min(np.min(1 + chart.taper * low), np.min(1 + chart.taper * high)) < -1e-9:
        return None
    points, error, ways = chart.cells(profile[number], low, high)
    body = Body(points, error, (tuple(chart.line),), ways=ways, finer=(
        lambda: _strips(support, asked, given, whole, 4 * count, closed)) if count == _TURN else None)
    body.strict = True
    return body


def _round_pairs(marks, middle, places, off):
    """``(strip, piece, sure, side)`` for every piece that can come into a strip of a round surface: whether it is certain on which
    sides of the line looked at its ends are, and 1 or -1 when it passes that line forward or back."""
    first = places[:, :1]
    turn = np.arctan2(first[..., 0] * places[..., 1] - first[..., 1] * places[..., 0], np.sum(first * places, axis=2))
    nearest = float(np.min(np.linalg.norm(places, axis=2))) - 2 * off
    if not nearest > .1 or not np.max(np.abs(turn)) < 1.5:
        return None, None, None, None
    slack, start = 4 * off / nearest + 64 * _EPS, np.arctan2(first[:, 0, 1], first[:, 0, 0])
    low = np.mod(start + turn.min(axis=1) - slack - marks[0], math.tau) + marks[0]
    high = low + np.ptp(turn, axis=1) + 2 * slack
    count, over = len(marks) - 1, high > marks[-1]
    a = np.searchsorted(marks, low - 64 * _EPS, "left") - 1
    b = np.where(over, count, 0) + np.searchsorted(marks, high + 64 * _EPS - np.where(over, math.tau, 0.), "right") - 1
    spans = b - a + 1
    piece = np.repeat(np.arange(len(a)), spans)
    strip = (a[piece] + np.arange(len(piece)) - np.repeat(np.cumsum(spans) - spans, spans)) % count
    line, near = middle[strip], places[piece]
    along = np.einsum("nki,ni->nk", near, line)
    across = line[:, :1] * near[:, :2, 1] - line[:, 1:] * near[:, :2, 0]
    return strip, piece, *_sides(across, 4 * off + 64 * _EPS, np.all(along > 4 * off, axis=1))


def _sides(across, margin, sure):
    before, after = np.all(across[:, :1] < 0, axis=1), np.all(across[:, 1:] < 0, axis=1)
    return sure & np.all(np.abs(across) > margin, axis=1), np.where(before == after, 0, np.where(before, 1, -1))


def _profile_pairs(profile, middle, places, off):
    """The same for a profile that is not round. A piece is certain when the profile goes on in one direction through all the
    strips that the piece can come into."""
    chords = profile[:, -1] - profile[:, 0]
    chords = chords / np.maximum(np.linalg.norm(chords, axis=1), _LEAST)[:, None]
    margin = 4 * off + 64 * _EPS * float(max(np.max(np.abs(profile)), np.max(np.abs(places))))
    met = np.ones((len(profile), len(places)), dtype=bool)
    for ways in (chords, np.stack((-chords[:, 1], chords[:, 0]), axis=1)):
        own = np.einsum("ski,si->sk", profile, ways)
        for i in range(0, len(profile), _CHUNK):
            other = np.einsum("pki,si->spk", places, ways[i:i + _CHUNK])
            met[i:i + _CHUNK] &= (other.min(axis=2) <= own[i:i + _CHUNK].max(axis=1)[:, None] + margin) & (
                other.max(axis=2) >= own[i:i + _CHUNK].min(axis=1)[:, None] - margin)
    strip, piece = np.nonzero(met)
    count, steps = np.arange(len(profile)), np.diff(profile, axis=1)
    on = np.min(np.einsum("ski,ni->nsk", steps, chords), axis=2) > margin / 4
    right = np.min(np.where(~on & (count >= count[:, None]), count, len(profile)), axis=1)
    left = np.max(np.where(~on & (count <= count[:, None]), count, -1), axis=1)
    lowest, highest = np.argmax(met, axis=0), len(profile) - 1 - np.argmax(met[::-1], axis=0)
    across = np.einsum("nki,ni->nk", places[piece, :2] - middle[strip][:, None], chords[strip])
    return strip, piece, *_sides(across, margin, (left[strip] < lowest[piece]) & (highest[piece] < right[strip]))


def _has_controls(curve):
    """Whether :func:`_pieces` has corners close to the curve; else it takes the boxes of its parts."""
    return isinstance(curve, (LinePath, EllipticArc, BezierPath, NurbsCurve)) or (
        isinstance(curve, CurveOnSurface) and curve._iso_world() is not None)


def _hull_error(curves):
    """How far the corners of :func:`_pieces` can be off: of arcs by the rounding of the angles, and of sums in which the
    centre and the radii can cancel; of parts of a Bezier curve by the divisions that give them, four at most; of a line of a
    NURBS surface by the evaluation of the surface."""
    return max((float(np.max(_corner_moves(curve))) for curve in curves), default=0.)


def _corner_moves(curve):
    """The same per coordinate."""
    if isinstance(curve, BezierPath):
        return 16 * _EPS * (len(curve.controls) * np.ptp(curve.controls, axis=0) + np.max(np.abs(curve.controls), axis=0))
    if isinstance(curve, CurveOnSurface) and curve._iso_world() is not None:
        return curve._float_margin()
    if not isinstance(curve, EllipticArc):
        return np.zeros(3)
    return (8 * _EPS * (abs(curve.start_angle) + abs(curve.sweep_angle) + 4) * (np.abs(curve.u_vector) + np.abs(curve.v_vector))
            + 16 * _EPS * np.abs(curve.center))


def apart(first, second, distance, poll=lambda: None):
    """Whether two bodies are proved to be more than ``distance`` apart."""
    if first.material is not None or second.material is not None:
        if _apart(first, second, distance, poll, _QUICK):
            return True
        parts = first.parts(second), second.parts(first)
        if parts[0] is not first or parts[1] is not second:
            finer = tuple(one.finer() for one in parts)
            if _apart(*parts, distance, poll) or (finer[0] is not parts[0] or finer[1] is not parts[1]) and _apart(
                    *finer, distance, poll):
                return True
            if all(part.strict or part.first <= _FEW for part, one in zip(parts, (first, second)) if part is not one):
                return False                                                    # the hulls hold more, and say no more
    if _apart(first, second, distance, poll):
        return True
    finer = first.finer(), second.finer()
    return (finer[0] is not first or finer[1] is not second) and _apart(*finer, distance, poll)


def _joined(edges, others, stored, curve):
    """The places of the corners that two sets of edges have in common; ``stored(edge)`` has its ``start`` and ``end``."""
    own, places = {vertex for edge in edges for vertex in (stored(edge).start, stored(edge).end)}, {}
    for edge in others:
        for vertex, at in ((stored(edge).start, 0.), (stored(edge).end, 1.)):
            if vertex in own and vertex not in places:
                places[vertex] = np.asarray(curve(edge).evaluate(at), dtype=float)
    return list(places.values())


def apart_but_joined(first, second, distance, corners, poll=lambda: None):
    """The same for two bodies that are joined at ``corners``, for one that is a single hull or flat: with each corner cut
    off, at most ``_CORNER`` times ``distance`` away from it. What meets nearer than that to a common corner counts as the
    joint."""
    if not 0 < len(corners) <= 4:
        return False
    hulls = [(body.points.shape[0] * body.points.shape[1], turned, body, other)
             for turned, (one, other) in enumerate(((first, second), (second, first)))
             if len(one.points) == 1 and not one.divisible for body in dict.fromkeys((one, one.finer(), one.parts(other)))]
    return any(_apart_beyond(corners, body, other, distance, poll) for *_order, body, other in sorted(
        hulls, key=lambda item: item[:2]))                                      # the one with the fewest corners says most


def _apart_beyond(corners, body, other, distance, poll):
    if body.usable:
        cells, error = list(body.points), body.error
        for corner in corners:
            error += distance + body.error                                      # the points left out here lie as near as that
            left = []
            for points in cells:
                away = np.linalg.norm(points - corner, axis=1)
                rest = points[away > distance + body.error]
                # The hull of all points is what the corner cuts off and the hull of the others with these.
                left.append(points if len(rest) == len(points) else np.concatenate(
                    (rest, corner + min(1., _CORNER * distance / np.max(away)) * (rest - corner))) if len(rest) else rest)
            cells = [points for points in left if len(points)]                  # one that is gone is the joint
        if not cells:
            return False
        return apart(other, _cells(cells, error, body.directions), distance, poll)
    return False


def _apart(first, second, distance, poll, limit=WORK_LIMIT):
    if not (first.usable and second.usable):
        return False
    first.forget(), second.forget()
    with np.errstate(over="ignore"):                                            # a difference too large to hold is a large one
        return _halved_apart(first, second, distance, poll, limit)


def _halved_apart(first, second, distance, poll, limit):
    reach = distance * (1 + 1e-12) + first.error + second.error + 16 * _EPS * (first.scale + second.scale)
    (low, high), (from_, to) = (
        (body.points[:body.first].min(axis=1), body.points[:body.first].max(axis=1)) for body in (first, second))
    ones = np.flatnonzero(~np.any((from_.min(axis=0) - high > reach) | (low - to.max(axis=0) > reach), axis=1))
    if not len(ones):
        return True
    twos = np.flatnonzero(~np.any((low[ones].min(axis=0) - to > reach) | (from_ - high[ones].max(axis=0) > reach), axis=1))
    if not (first.divisible or second.divisible):               # two convex things, mostly: one plane between them
        hulls = [Body(body.points.reshape(1, -1, 3), body.error) for body in (first, second)]
        if _apart_as_they_are(*hulls, np.zeros(1, dtype=int), np.zeros(1, dtype=int), distance):
            return True
        twos = _near_all(second, hulls[0], twos, distance)      # and one between a part and all of the other
        if not len(twos):
            return True
        ones = _near_all(first, hulls[1], ones, distance)
        if not len(ones):
            return True
    met, looks = [], 0
    for start in range(0, len(ones), 64):                                       # neighbours in the chart, mostly
        own = ones[start:start + 64]
        near = twos[~np.any((low[own].min(axis=0) - to[twos] > reach) | (from_[twos] - high[own].max(axis=0) > reach), axis=1)]
        looks += len(twos) + len(own) * len(near)
        if looks > _FIRST_LIMIT:
            return False
        a, b = np.nonzero(~np.any((from_[None, near] - high[own, None] > reach) | (low[own, None] - to[None, near] > reach),
                                  axis=2))
        met.append((own[a], near[b]))
    one, two = (np.concatenate(part) for part in zip(*met))
    fixed = np.array([*_AXES, *first.directions, *second.directions])
    fixed = fixed[np.linalg.norm(fixed, axis=1) > 0]
    work = 0
    while len(one):
        work += len(one)
        if work > limit:
            return False
        one, two = _not_beyond(first, second, one, two, distance)
        two, one = _not_beyond(second, first, two, one, distance)
        if not len(one):
            return True
        left = []
        for start in range(0, len(one), _CHUNK):
            poll()
            a, b = one[start:start + _CHUNK], two[start:start + _CHUNK]
            open_ = ~_separated(first, second, a, b, np.broadcast_to(fixed, (len(a), *fixed.shape)), distance)
            a, b = a[open_], b[open_]
            if len(a):
                open_ = ~_separated(first, second, a, b, np.concatenate((first.normals(a), second.normals(b)), axis=1), distance)
                a, b = a[open_], b[open_]
            if len(a):
                open_ = ~_separated(first, second, a, b, _nearest_directions(first, second, a, b), distance)
                left.append((a[open_], b[open_]))
        if not left:
            return True
        one, two = (np.concatenate(part) for part in zip(*left))
        if len(one):                                    # what is left, along the shortest way between all of it
            way = _shortest_way(first.points[np.unique(one)].reshape(-1, 3), second.points[np.unique(two)].reshape(-1, 3))
            open_ = np.concatenate([~_separated(first, second, a, b, np.broadcast_to(way, (len(a), 1, 3)), distance) for a, b in (
                (one[i:i + _CHUNK], two[i:i + _CHUNK]) for i in range(0, len(one), _CHUNK))])
            one, two = one[open_], two[open_]
        if not len(one):
            return True
        if not (first.divisible or second.divisible):
            return _apart_as_they_are(first, second, one, two, distance)
        a_size, b_size = first.sizes(one), second.sizes(two)
        if np.any(np.maximum(a_size, b_size) <= max(distance, 0.)):
            return False                                # cells of that size are too near: no halving helps
        split_first = a_size >= b_size
        parts = []
        for body, cells, other, chosen, turned in ((first, one, two, split_first, False), (second, two, one, ~split_first, True)):
            if not np.any(chosen):
                continue
            children = body.halves(cells[chosen])
            if children is None or not body.usable:
                return False
            pair = np.concatenate((children, children + 1)), np.concatenate((other[chosen],) * 2)
            parts.append(pair[::-1] if turned else pair)
        one, two = (np.concatenate(part) for part in zip(*parts))
    return True


def _not_beyond(body, other, cells, others, distance):
    """The pairs that are left when the cells of ``other`` that lie beyond all of ``body`` along one of its ``across``, as
    outside the tangent planes of a cone, are dropped."""
    if body.across is None or not len(cells):
        return cells, others
    with np.errstate(all="ignore"):
        if body.beyond is None:
            ways = np.concatenate((body.across, -body.across))
            body.beyond = ways, np.max(body.points.reshape(-1, 3) @ ways.T, axis=0)
        ways, farthest = body.beyond
        size = np.abs(ways).sum(axis=1)
        needed = (distance * np.linalg.norm(ways, axis=1) * (1 + 1e-12)
                  + size * (body.error + other.error + 16 * _EPS * (body.scale + other.scale)) + _LEAST ** 2)
        asked, clear = np.unique(others), []
        for i in range(0, len(asked), 64):
            along = other.points[asked[i:i + 64]] @ ways.T
            clear.append(np.any((along.min(axis=1) - farthest > needed) & (size > _LEAST)
                                & np.isfinite(along).all(axis=1) & np.isfinite(farthest), axis=1))
        clear = np.concatenate(clear)
        keep = ~np.isin(others, asked[clear])
        return cells[keep], others[keep]


def _near_all(body, other, cells, distance):
    """Those ``cells`` of ``body`` that are not proved apart from the one cell of ``other``; it stops at the first one that the
    shortest way does not prove apart."""
    if len(body.points) == 1 or not len(cells) or body.across is not None:      # those of a cone have few neighbours
        return cells

    corners = np.unique(other.points[0], axis=0).T

    def open_along(cells, ways):                        # one way for all cells, or some for each
        with np.errstate(all="ignore"):
            p = np.einsum("nki,ndi->ndk", body.points[cells], np.broadcast_to(ways, (len(cells), *ways.shape[1:])))
            q = ways @ corners
            return cells[~_decided(body, other, ways, distance, np.stack(np.broadcast_arrays(
                p.min(axis=2), p.max(axis=2), q.min(axis=2), q.max(axis=2))))]
    cells = np.concatenate([open_along(part, body.normals(part)) for part in (
        cells[i:i + _CHUNK] for i in range(0, len(cells), _CHUNK))])
    for _ in range(4 * _CLOSEST):
        if not len(cells):
            break
        middle = len(cells) // 2                        # its shortest way does for some of its neighbours too
        left = open_along(cells, _shortest_way(body.points[cells[middle]], corners.T)[None, None])
        if cells[middle] in left:
            break
        cells = left
    return cells


def _apart_as_they_are(first, second, one, two, distance):
    """The same for cells that cannot be halved: each pair along the shortest way between the two."""
    return len(one) <= _CLOSEST and all(_separated(
        first, second, one[i:i + 1], two[i:i + 1],
        _shortest_way(first.points[one[i]], second.points[two[i]])[None, None], distance)[0] for i in range(len(one)))


def _shortest_way(p, q):
    """From the hull of ``p`` to that of ``q``, as good as float64 gives it (Wolfe's method): the point nearest to the origin
    in the hull of the differences, held by at most four of them. Zero when a difference is not a number any more."""
    with np.errstate(all="ignore"):
        corners, shares = np.array([q[0] - p[0]]), np.ones(1)
        way = corners[0]
        for _ in range(_CLOSEST):
            new = q[np.argmin(q @ way)] - p[np.argmax(p @ way)]
            if not np.all(np.isfinite((way, new))):
                return np.zeros(3)
            if way @ way - way @ new <= 1e-14 * (way @ way) or np.any(np.all(corners == new, axis=1)):
                break
            corners, shares = np.concatenate((corners, new[None])), np.append(shares, 0.)
            while True:
                even = corners / (float(np.max(np.abs(corners))) or 1.)
                equations = np.block([[even @ even.T, np.ones((len(corners), 1))],
                                      [np.ones((1, len(corners))), np.zeros((1, 1))]])
                wanted = np.linalg.lstsq(equations, np.append(np.zeros(len(corners)), 1.), rcond=None)[0][:-1]
                if np.all(wanted > 1e-12):
                    shares = wanted
                    break
                low = wanted <= 1e-12
                falls = np.where(shares - wanted > 0, shares - wanted, 1.)
                shares = shares + min(1., float(np.min((shares / falls)[low]))) * (wanted - shares)
                keep = shares > 1e-12
                keep[np.flatnonzero(low)[np.argmin((shares / falls)[low])]] = False
                if not np.any(keep):
                    return way
                corners, shares = corners[keep], shares[keep] / shares[keep].sum()
            way = shares @ corners
        return way


def _separated(first, second, a, b, directions, distance):
    """Per pair, whether one of its ``directions`` ``(pairs, n, 3)`` proves the cells more than ``distance`` apart."""
    with np.errstate(all="ignore"):
        p = np.einsum("nki,ndi->ndk", first.points[a], directions)
        q = np.einsum("nki,ndi->ndk", second.points[b], directions)
        return _decided(first, second, directions, distance, np.stack((
            p.min(axis=2), p.max(axis=2), q.min(axis=2), q.max(axis=2))))


def _decided(first, second, directions, distance, ends):
    """The same, given how far the cells reach along the directions: ``(low, high)`` of the first, then of the second."""
    with np.errstate(all="ignore"):
        gap = np.maximum(ends[2] - ends[1], ends[0] - ends[3])
        size = np.abs(directions).sum(axis=2)
        needed = (distance * np.linalg.norm(directions, axis=2) * (1 + 1e-12)
                  + size * (first.error + second.error + 16 * _EPS * (first.scale + second.scale)) + _LEAST ** 2)
        # What vanishes in a product is below 1e-300; a sum that has overflowed once says nothing.
        return np.any((gap > needed) & (size > _LEAST) & np.isfinite(ends).all(axis=0), axis=1)


def _nearest_directions(first, second, a, b):
    """Per pair a direction ``(pairs, 1, 3)`` along the shortest way between the two hulls (Gilbert's iteration)."""
    p, q, rows = first.points[a], second.points[b], np.arange(len(a))
    way = q.mean(axis=1) - p.mean(axis=1)
    best, found = np.full(len(a), -np.inf), way
    with np.errstate(all="ignore"):
        for _ in range(_ROUNDS):
            along_p, along_q = np.einsum("nki,ni->nk", p, way), np.einsum("nki,ni->nk", q, way)
            far, near = along_p.argmax(axis=1), along_q.argmin(axis=1)
            gap = (along_q[rows, near] - along_p[rows, far]) / np.linalg.norm(way, axis=1)
            better = gap > best
            best, found = np.where(better, gap, best), np.where(better[:, None], way, found)
            step = q[rows, near] - p[rows, far] - way
            length = np.einsum("ni,ni->n", step, step)
            share = np.where(length > 0, -np.einsum("ni,ni->n", way, step) / np.where(length > 0, length, 1.), 0.)
            way = way + np.clip(share, 0., 1.)[:, None] * step
    return np.where(np.isfinite(found), found, 0.)[:, None, :]


def model_loops(model, face):
    """The loops of a model face, as ``(curve, forward)``; refused for a face trimmed by surface intersection curves,
    which the callers refuse, or leave undecided, before."""
    from .nurbs_intersection_faces import require_not_curve_trimmed
    require_not_curve_trimmed(model, face, "a hull of the face")
    return [[(freeze_edge(model, use.edge), use.forward) for use in loop] for loop in (face.loop, *face.holes)]


def _support(face):
    """The surface of a face; one with four sides and no surface of its own is evaluated as the patch between them."""
    return CoonsSurface() if face.surface is None and len(face.corners) == 4 else face.surface


def _flat_patch(model, face_id, distance):
    """``(plane, off)`` of a four-sided face with straight sides and a convex outline that is flat, as the planner takes it, and that
    :func:`uneven` finds at most ``distance`` off the even patch between its corners, which is its outline; else ``None``."""
    from .intersections import _qualified_face_plane
    face = model.faces[face_id]
    if not all(isinstance(freeze_edge(model, use.edge), LinePath) for loop in (face.loop, *face.holes) for use in loop):
        return None
    try:
        plane = _qualified_face_plane(model, face_id)
    except GeometryError:
        return None
    off = uneven(model, face)
    return (plane, off) if off <= distance and _convex(
        [(freeze_edge(model, use.edge), use.forward) for use in face.loop], plane.normal) else None


def uneven(model, face):
    """How far, per coordinate, a four-sided Coons face with straight edges can be at most from the patch that runs evenly between
    its four corners: that one lies in the hull of them, but a side that is run through unevenly, or that is not straight, can
    carry the face beyond its outline. Infinite for a face without four sides."""
    if len(face.corners) != 4:
        return math.inf
    surface, ring = _support(face), np.array([model.vertex_position(model.oriented_start_vertex(side[0])) for side in face.sides()])
    if surface.has_boundaries:
        sides = [np.asarray(side) for side in (surface.bottom, surface.right, surface.top, surface.left)]
        own = np.array((sides[0][0], sides[0][-1], sides[2][-1], sides[2][0]))
        joints = np.array((sides[3][0], sides[1][0], sides[1][-1], sides[3][-1]))
        moved = min(float(np.max(np.abs(np.roll(some, k, axis=0) - ring))) for some in (own, own[::-1]) for k in range(4)) + (
            2 * float(np.max(np.abs(joints - own))))
        runs = [(side, np.linspace(0., 1., len(side))) for side in sides]
    else:
        moved, runs = 0., []
        for uses in face.sides():
            _curves, stops = _run(model, uses)
            runs.append((np.array([model.vertex_position(vertex) for vertex in (
                model.oriented_start_vertex(uses[0]), *map(model.oriented_end_vertex, uses))], dtype=float), stops))
    off = [float(np.max(np.abs(points - (1 - at)[:, None] * points[0] - at[:, None] * points[-1]))) if len(points) > 2 else 0.
           for points, at in runs]
    return max(off[0], off[2]) + max(off[1], off[3]) + moved


def coons_body(model, face):
    """The :class:`Body` of a four-sided Coons face; ``None`` when there is none.

    The point at ``(u, v)`` is ``(1-v) b(u) + v t(u) + (1-u) l(v) + u r(v)`` less the same of the four corners. In a cell
    where no side has a corner, with the chords of the sides for the sides that is a bilinear patch, in the hull of its
    corners. The face is no further from it than the larger of ``b`` and ``t`` is off its chord there and the larger of
    ``l`` and ``r``."""
    surface = _support(face)
    if surface.has_boundaries:
        across, along = (np.linspace(0., 1., _PATCH + 1),) * 2
        sides = [_sampled_chords(np.asarray(side), marks) for side, marks in (
            (surface.bottom, across), (surface.top, across), (surface.left, along), (surface.right, along))]
    elif len(face.corners) == 4:
        bottom, right, top, left = face.sides()
        runs = [_run(model, uses) for uses in (bottom, _turned(top), _turned(left), right)]
        across, along = (np.unique(np.concatenate((one[1], other[1], np.linspace(0., 1., _PATCH + 1)))) if len(one[0]) + len(
            other[0]) > 2 or not all(isinstance(curve, LinePath) for curve, _f in one[0] + other[0]) else np.array((0., 1.))
            for one, other in (runs[:2], runs[2:]))
        if len(across) * len(along) > _STRIPS:
            return None
        sides = [_chords(*run, marks) for run, marks in zip(runs, (across, across, along, along))]
    else:
        return None
    (b, _, _), (t, _, _), (l, _, _), (r, _, _) = sides                          # (cells, 2 ends, 3)
    corners = np.array([[b[0, 0], t[0, 0]], [b[-1, 1], t[-1, 1]]])              # at u, v
    others = np.array([[l[0, 0], l[-1, 1]], [r[0, 0], r[-1, 1]]])
    cells = []
    for x in (0, 1):
        for y in (0, 1):
            u, v = across[x:len(across) - 1 + x, None, None], along[None, y:len(along) - 1 + y, None]
            cells.append((1 - v) * b[:, None, x] + v * t[:, None, x] + (1 - u) * l[None, :, y] + u * r[None, :, y]
                         - (1 - u) * ((1 - v) * corners[0, 0] + v * corners[0, 1]) - u * ((1 - v) * corners[1, 0] + v * corners[1, 1]))
    points = np.stack([cell.reshape(-1, 3) for cell in cells], axis=1)
    off = sum(max(float(np.max(one[1])), float(np.max(other[1]))) for one, other in (sides[:2], sides[2:]))
    size = max(float(np.max(np.abs(side[0]))) for side in sides)
    error = off + 2 * max(side[2] for side in sides) + float(np.max(np.abs(corners - others))) + 64 * _EPS * size
    body = Body(points, error, ways=np.cross(points[:, 3] - points[:, 0], points[:, 2] - points[:, 1])[:, None])
    return _warped(body, points[0, [0, 2, 3, 1]]) if len(points) == 1 else body


def _turned(uses):
    return tuple((use.edge, not use.forward) for use in reversed(uses))


def _run(model, uses):
    """The curves ``(curve, forward)`` of a side and where they end along it: the surface runs through them at one speed."""
    uses = [use if isinstance(use, tuple) else (use.edge, use.forward) for use in uses]
    lengths = np.cumsum([0., *(model.edge_length(edge) for edge, _forward in uses)])
    return [(freeze_edge(model, edge), forward) for edge, forward in uses], lengths / lengths[-1]


def _chords(curves, stops, marks):
    """``(ends, off, error)`` of a side between ``marks``, where its curves end or closer: the two ends of each part, how
    far it is off its chord there per coordinate, and how far the ends can be wrong."""
    ends, off, error = np.zeros((len(marks) - 1, 2, 3)), np.zeros((len(marks) - 1, 3)), 0.
    which = np.clip(np.searchsorted(stops, (marks[1:] + marks[:-1]) / 2) - 1, 0, len(curves) - 1)
    for number, (curve, forward) in enumerate(curves):
        parts = np.flatnonzero(which == number)
        if not len(parts):
            continue
        at = np.clip((np.stack((marks[parts], marks[parts + 1]), axis=1) - stops[number]) / (stops[number + 1] - stops[number]), 0., 1.)
        at = at if forward else 1. - at
        ends[parts] = np.array([[curve.evaluate(float(place)) for place in pair] for pair in at], dtype=float)
        slip = 16 * _EPS / (stops[number + 1] - stops[number])                  # of the place along the curve
        step = np.abs(at[:, 1] - at[:, 0])[:, None] + 2 * slip
        bends = _bends(curve)
        if bends is None:                                                       # both the part and its chord are in its box
            for part, pair in zip(parts, at):
                low, high = curve.bounds(max(0., float(min(pair)) - slip), min(1., float(max(pair)) + slip))
                off[part] = np.asarray(high) - np.asarray(low)
        else:                                                                   # at most h^2/8 of the second derivative
            speed, bend = bends
            off[parts] = step ** 2 / 8 * bend
            error = max(error, slip * float(np.max(speed)))
        error = max(error, _hull_error([curve]))
    return ends, off, error


def _bends(curve):
    """How large the first and the second derivative of a curve get at most, per coordinate; ``None`` when not known."""
    if isinstance(curve, LinePath):
        return np.abs(np.subtract(curve.end, curve.start)), np.zeros(3)
    if isinstance(curve, EllipticArc):
        size = np.abs(curve.u_vector) + np.abs(curve.v_vector)
        return abs(curve.sweep_angle) * size, curve.sweep_angle ** 2 * size
    if isinstance(curve, BezierPath) and len(curve.controls) > 1:
        steps = np.diff(np.asarray(curve.controls, dtype=float), axis=0)
        degree, turns = len(steps), np.diff(steps, axis=0)
        return degree * np.max(np.abs(steps), axis=0), degree * (degree - 1) * np.max(np.abs(turns), axis=0, initial=0.)
    return None


def _sampled_chords(points, marks):
    """The same of a side given by equally spaced samples, straight between them."""
    share = np.linspace(0., 1., len(points))
    values = np.stack([np.interp(marks, share, points[:, k]) for k in range(3)], axis=1)
    ends, off = np.stack((values[:-1], values[1:]), axis=1), np.zeros((len(marks) - 1, 3))
    for part in (np.clip(np.searchsorted(marks, share, side) - 1, 0, len(marks) - 2) for side in ("left", "right")):
        at = ((share - marks[part]) / (marks[part + 1] - marks[part]))[:, None]
        np.maximum.at(off, part, np.abs(points - (1 - at) * ends[part, 0] - at * ends[part, 1]))
    return ends, off, 0.


def coons_extent(model, face, local):
    """A box ``(low, high)`` in the coordinates ``local`` (a rigid map of points) of a four-sided Coons face; ``None``
    when there is none.

    With ``b, t, l, r`` the sides, the point at ``(u, v)`` is ``(1-v) b(u) + v t(u) + (1-u) l'(v) + u r'(v)``, where
    ``l'`` and ``r'`` are what ``l`` and ``r`` are off their chords. So the box of ``b`` and ``t`` grown by those holds
    the face, and so does the one with the two pairs of sides changed. Straight sides are nowhere off their chords. The
    chords end at the corners of ``b`` and ``t``; where two sides meet with a gap, that much is added."""
    surface = _support(face)
    if surface.has_boundaries:
        sides = [_sampled_side(local(np.asarray(side))) for side in (
            surface.bottom, surface.right, surface.top[::-1], surface.left[::-1])]
    elif len(face.corners) == 4:
        sides = [_side(model, side, local) for side in face.sides()]
    else:
        return None
    gap = max(float(np.max(np.abs(sides[i][2][1] - sides[(i + 1) % 4][2][0]))) for i in range(4))
    boxes = []
    for one, other in ((0, 1), (1, 0)):
        low, high = (pick([sides[one][0][k], sides[one + 2][0][k]], axis=0) for k, pick in enumerate((np.min, np.max)))
        off_low, off_high = (pick([sides[other][1][k], sides[other + 2][1][k]], axis=0)
                             for k, pick in enumerate((np.min, np.max)))
        boxes.append((low + np.minimum(off_low, 0.) - gap, high + np.maximum(off_high, 0.) + gap))
    margin = 64 * _EPS * max(float(np.max(np.abs(box))) for box in boxes)
    return np.maximum(boxes[0][0], boxes[1][0]) - margin, np.minimum(boxes[0][1], boxes[1][1]) + margin


def _sampled_side(points):
    """``(box, off, ends)`` of a side given by equally spaced samples: its box, the box of what it is off its chord, and
    its two ends."""
    return _side_boxes([(points, np.linspace(0., 1., len(points)), 0.)], points[0], points[-1])


def _side_boxes(parts, start, end):
    low, high, off_low, off_high = [], [], [], []
    for points, share, slack in parts:
        off = points - ((1 - share[:, None]) * start + share[:, None] * end)
        for values, item in ((low, points.min(axis=0) - slack), (high, points.max(axis=0) + slack),
                             (off_low, off.min(axis=0) - slack), (off_high, off.max(axis=0) + slack)):
            values.append(item)
    return ((np.min(low, axis=0), np.max(high, axis=0)), (np.min(off_low, axis=0), np.max(off_high, axis=0)), (start, end))


def _side(model, uses, local):
    """The same of a side of one or more edges, which the surface runs through at one speed (``_chain_eval``)."""
    lengths = [model.edge_length(use.edge) for use in uses]
    marks = np.concatenate(([0.], np.cumsum(lengths))) / sum(lengths)
    parts, ends = [], []
    for use, first, last in zip(uses, marks, marks[1:]):
        curve = freeze_edge(model, use.edge)
        if not use.forward:
            first, last = last, first
        for points, at, slack in _side_parts(curve):
            parts.append((local(np.asarray(points, dtype=float)), (1 - at) * first + at * last, slack))
        ends.extend(local(np.array([curve.evaluate(end) for end in ((0., 1.) if use.forward else (1., 0.))], dtype=float)))
    return _side_boxes(parts, ends[0], ends[-1])


def _side_parts(curve):
    """``(points, at, slack)`` per part of a curve: with ``chord`` any linear function, ``curve(t) - chord(t)`` lies in
    the box of ``points - chord(at)`` grown by ``slack``."""
    if isinstance(curve, LinePath):
        return [((curve.start, curve.end), np.array((0., 1.)), 0.)]
    if isinstance(curve, BezierPath):                              # less a linear function it is a Bezier curve too
        return [(curve.controls, np.linspace(0., 1., len(curve.controls)), 0.)]
    if isinstance(curve, EllipticArc):
        # Between two samples a curve is off its chord by at most h^2/8 of its second derivative.
        slack = 2 * _hull_error([curve]) + (curve.sweep_angle / 64) ** 2 / 8 * float(
            np.linalg.norm(curve.u_vector) + np.linalg.norm(curve.v_vector))
        return [(curve.evaluate(np.linspace(0., 1., 65)), np.linspace(0., 1., 65), slack)]
    parts = []
    for i in range(32):
        low, high = curve.bounds(i / 32, (i + 1) / 32)
        corners = [[(low, high)[j >> k & 1][k] for k in range(3)] for j in range(8)]
        parts.append((corners * 2, np.repeat((i / 32, (i + 1) / 32), 8), 0.))
    return parts


def _loops(domain):
    return [[(path.curve, True) for path in loop] for loop in domain.boundaries]


def unproved_contacts(domains, corners, boxes, axes, tolerance, *, faces=True, near=lambda: None,
                      poll=lambda: None, nurbs=True, settled=(), stored=None):
    """The contacts that a look at the edge boxes alone would miss and that no proof excludes, as operand pairs.
    A face that one rim does not enclose is proved apart from every neighbour and beam, also where the edge boxes meet:
    the caller's predicates can count its whole surface as outside.

    ``domains``: face -> ``MaterialDomain``. ``corners``: face -> the corners of a bilinear plate. ``boxes``: face -> the
    box of its edges. ``axes()`` gives edge -> its curve, for the beams. Nothing is done unless a face can bulge. A pair of
    faces whose edge boxes meet is left to the caller, who examines it anyway; so is a beam at a NURBS face, which
    ``edge_clear_of_face`` decides from the whole face. ``near()`` is told of every pair that goes to a proof; a pair whose
    whole boxes are apart, or whose edge boxes meet, costs nothing: the caller has counted it. ``nurbs``: false for a
    caller who looks at those itself, then only their pairs with a face that one rim does not enclose are looked at.
    ``settled``: groups of faces between which the caller has proved, and counted, every pair. ``stored(edge)``, for corners
    in common: the edge of the model and its curve from start to end."""
    with np.errstate(over="ignore"):                    # infinite then, as with the caller
        length = {face: float(np.linalg.norm(high - low)) for face, (low, high) in boxes.items()}
    def limit(*extents):
        extent = max((value for value in extents if math.isfinite(value)), default=0.)
        return max(tolerance.effective_length(extent), tolerance.effective_surface_residual(extent))
    bulging = {}
    for face, domain in sorted(domains.items(), key=lambda item: isinstance(item[1].support, NurbsSurface)):
        if isinstance(domain.support, Plane):
            continue
        if not nurbs and isinstance(domain.support, NurbsSurface) and not bulging:
            break
        body = bulging_body(domain.support, _loops(domain), limit(length[face]))
        if body is not None:
            bulging[face] = body
    if not bulging:
        return
    order = sorted(boxes)
    whole = {}
    for face in order:
        low, high = boxes[face]
        if face in bulging:
            box = bulging[face].box
            low, high = (np.minimum(low, box[0]), np.maximum(high, box[1])) if bulging[face].usable else (
                np.full(3, -np.inf), np.full(3, np.inf))
        whole[face] = low, high

    extent = {face: float(np.linalg.norm(high - low)) for face, (low, high) in whole.items()}
    lows, highs = (np.array([whole[face][side] for face in order]) for side in (0, 1))
    widest = limit(*extent.values())
    hulls = {}

    def body(face):
        if face in bulging:
            return bulging[face]
        if face not in hulls:
            domain = domains.get(face)
            if domain is None:
                hulls[face] = corners_body(corners[face])
            else:                                       # the box of the edges can hold the apex of a cone, their hull not
                hulls[face] = bulging_body(domain.support, _loops(domain), limit(length[face]),
                                           boxed=False) or edges_body(
                                               domain.support, _loops(domain), limit(extent[face]))
        return hulls[face]
    rimmed = {face for face in bulging if not isinstance(domains[face].support, NurbsSurface)}

    def edges_of(face):
        return [path.source_edge for loop in domains[face].boundaries for path in loop if path.source_edge is not None]

    def joined(face, others):
        if stored is None or face not in rimmed:
            return []
        return _joined(edges_of(face), others,
                       lambda edge: stored(edge)[0], lambda edge: stored(edge)[1])

    for face in sorted(bulging) if faces else ():
        low, high = whole[face]
        for place in np.flatnonzero(~(np.any(high < lows - widest, axis=1) | np.any(highs < low - widest, axis=1))).tolist():
            other = order[place]
            if other == face or other in bulging and other < face or any(face in group and other in group for group in settled):
                continue
            reach = tolerance.effective_length(max(length[face], length[other]))
            (a, b), (c, d) = boxes[face], boxes[other]
            if not (face in rimmed or other in rimmed or nurbs and (np.any(b < c - reach) or np.any(d < a - reach))):
                continue                                            # the caller's own candidate
            allowed = limit(extent[face], extent[other])
            if np.any(high < lows[place] - allowed) or np.any(highs[place] < low - allowed):
                continue
            if np.any(b < c - reach) or np.any(d < a - reach):      # else the caller has charged it
                near()
            if not apart(body(face), body(other), allowed, poll) and not (other in domains and apart_but_joined(
                    body(face), body(other), allowed, joined(
                        face, edges_of(other)), poll)):
                yield ("face", face), ("face", other)
    curves = axes() if rimmed else {}
    for face in sorted(rimmed):
        low, high = whole[face]
        own = {path.source_edge for loop in domains[face].boundaries for path in loop}
        for edge, curve in curves.items():
            (a, b), (c, d) = boxes[face], curve.bounds()
            size = float(np.linalg.norm(d - c))
            reach, allowed = tolerance.effective_length(max(length[face], size)), limit(extent[face], size)
            if edge in own or np.any(high < c - allowed) or np.any(d < low - allowed):
                continue
            if np.any(b < c - reach) or np.any(d < a - reach):
                near()
            held = edge_body(curve)
            if not apart(bulging[face], held, allowed, poll) and not apart_but_joined(
                    bulging[face], held, allowed, joined(face, [edge]), poll):
                yield ("face", face), ("edge", edge)


def refusal(first, second, several=True):
    """What to tell about a pair of :func:`unproved_contacts`."""
    (_, face), (kind, other) = first, second
    return (f"{kind}:{other} meets the interior of the curved face:{face}, away from its edges, or comes too near to be "
            "proved apart from it; a crossing in the interior of a curved face is not supported"
            + (" together with other operands" if several else " for this pair"))
