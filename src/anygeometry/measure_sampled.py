"""Sampled distance and normal for ``editing.measure``, where :mod:`anygeometry.measure_exact` does not apply.

The answers are honest but not proved, and the caller marks them as
approximate. Every point used lies on the entity as the model evaluates it; on
a face it is on a boundary edge, or inside the trim *as sampled*: polygons in
the plane of a flat face, and those of :meth:`GeometryModel.face_trim_loops_uv`
on any other. The distance is that between two
such points. The real one can always be smaller. Between vertices and edges whose
curve is what defines them it is normally too large, as both points are on them;
a point on a face is inside its trim only as far as that was sampled, so there the
real distance can also be larger; the note says so. A part of a trim that is
narrower than the samples can be missed. What lies between a curved edge and
the side of the polygon that stands for it is left out: nothing cut away is
taken for the face there, and a point of the face there is measured to the edge.

Several of the nearest samples are refined by samples around them, ever closer, so that a
gap between smooth entities comes out far better than the first grid. The
caller gives the two in one order, whichever way they were asked for.

A face without a stored surface is where its own edges put it, whatever display
map it has: that is taken away, in a copy of the model, before the face is
sampled. The points of a face with a stored surface are evaluated by its display map.

A face whose sampled trim does not run along its edges, or holds no point, or
whose display map leaves its stored surface, and an intersection curve that
leaves the two surfaces it is the cut of, are
refused with a :class:`~anygeometry.errors.GeometryError`: no number could be
trusted at all.
"""

from __future__ import annotations

import numpy as np

from .curves import Arc, LineRange, Spline, Straight
from .errors import GeometryError
from .exact_curves import EllipticArc
from .measure_exact import NotExact, _shape_points, stored_shape
from .model import NoLocalInverseError
from .nurbs import NurbsCurve
from .rational_conic_span import RationalConicSpan
from .nurbs_intersection_faces import require_not_curve_trimmed
from .surfaces import Cone, CoonsSurface, Cylinder, Plane, RuledSurface

_GRID = 24          # samples each way over a face
_EPS = float(np.finfo(float).eps)
_ROUNDS = 26        # refinements, each with half the step of the one before
_FIRST = 6          # of them for every start, the rest for the best ones
_STARTS = 8         # pairs of samples to start from: that many with a face's inside, and as many more
_LAST = 3           # the best ones
_EACH = 3           # starts for one pair of parts
_APART = 4.0        # steps between two of them
_STENCIL = np.linspace(-1.0, 1.0, 5)
_TRIM_SAMPLES = 33  # per curved edge, of the coarser of two polygons,
_FLAT_SAMPLES = 65  # and in the plane of a flat face
_FLAT = 1e-6        # of a face's size: edges as near a plane as this can be sampled in it
_CLOSE = 1e-9       # the model's own normal is kept, bit for bit, where it is as near as this to the surface's
_DEFINED = (Straight, LineRange, Arc, Spline, EllipticArc, RationalConicSpan, NurbsCurve)      # curves that are what they evaluate to
_AROUND = 0.25      # of its size: a display map that turns over as near a point, and
_LEVEL = 1e-5       # as little above or below it, leaves the side of the face uncertain there
_TRUE = 1e-6        # of an entity's size: how near its own surfaces a sample must be


class _Point:
    def __init__(self, point):
        self.point = np.asarray(point, dtype=float)[None]

    def sample(self):
        return np.zeros((1, 1)), self.point

    def step(self):
        return np.zeros(1)

    def around(self, _at, _step):
        return self.sample()

    def confirm(self, _at):
        """Raise where the point found is not one of the entity; the samples were checked, not those between."""


class _Edge:
    def __init__(self, geometry, edge_id, count=65):
        self.geometry, self.edge_id = geometry, edge_id
        breaks = getattr(geometry.edges[edge_id].curve, "breakpoints", None)
        breaks = np.asarray(() if breaks is None else tuple(breaks()), dtype=float)
        self.t = np.linspace(0.0, 1.0, count)
        if 0 < len(breaks) <= 4000:                 # also the narrow spans
            spans = np.unique(np.concatenate(((0.0, 1.0), breaks)))
            inner = spans[:-1, None] + np.diff(spans)[:, None] * np.asarray((0.25, 0.5, 0.75) if len(spans) <= 200 else (0.5,))
            self.t = np.unique(np.concatenate((self.t, spans, inner.ravel())))
        self.width = 1.0 / (count - 1)
        self.confirm(self.t)

    def confirm(self, at):
        """An intersection curve is only as good as its evaluation: some come out far off their own surfaces."""

        checked = getattr(self.geometry.edges[self.edge_id].curve, "evaluate_checked", None)
        if checked is None:
            return
        size = float(np.linalg.norm(np.ptp(self._at(self.t)[1], axis=0)))
        try:
            checked(at, max(self.geometry.tolerance.length, _TRUE * size))
        except GeometryError as error:
            raise GeometryError(f"edge {self.edge_id} leaves the surfaces it is the intersection of ({error})") from error

    def _at(self, t):
        points = np.asarray(self.geometry.sample_edge(self.edge_id, t), dtype=float).reshape(-1, 3)
        return t[:, None], points

    def sample(self):
        return self._at(self.t)

    def step(self):
        return np.asarray((self.width,))

    def around(self, at, step):
        return self._at(np.unique(np.clip(at[0] + step[0] * _STENCIL, 0.0, 1.0)))


class _Inside:
    """The inside of a face, in its own ``(u, v)`` coordinates."""

    surface, limit = None, 0.0      # the stored surface, where a display map stands in for it
    shown = None                    # the model with the face's display map, where that was taken away
    outline = None                  # the same face in its plane, where it is nearly flat

    def __init__(self, geometry, face_id):
        self.geometry, self.face_id = geometry, face_id
        self._read()

    def _read(self):
        geometry, face_id = self.geometry, self.face_id
        coarse, self.loops = ([np.asarray(loop, dtype=float) for loop in geometry.face_trim_loops_uv(face_id, curve_samples=n)]
                              for n in (_TRIM_SAMPLES, 2 * _TRIM_SAMPLES - 1))
        if any(len(loop) < 2 or not np.all(np.isfinite(loop)) for loop in self.loops):
            raise GeometryError(f"the trim of face {face_id} cannot be read in its own coordinates")
        self.low, self.high = self.loops[0].min(axis=0), self.loops[0].max(axis=0)
        self._read_bands(coarse)

    def _read_bands(self, coarse):
        """How far the real edge can be off each side: the finer polygon is about four times as near as the coarse one."""

        self.unit = np.where(self.high > self.low, self.high - self.low, 1.0)
        self.bands = []
        for rough, loop in zip(coarse, self.loops):
            off = _to_sides(loop / self.unit, rough / self.unit)
            self.bands.append(0.5 * np.maximum(off, np.roll(off, -1)))

    def points(self, uv):
        return np.asarray(self.geometry.evaluate_face_many(self.face_id, uv), dtype=float).reshape(-1, 3)

    def _kept(self, uv):
        """The points inside the polygons, without those between a side and the edge it stands for."""

        uv = uv[self._holds(uv)]
        if self.outline is not None and len(uv):
            uv = uv[self.outline._holds(self.outline.chart(self.points(uv)))]  # noqa: SLF001
        return uv

    def _holds(self, uv):
        inside = _within(uv, self.loops[0])
        for hole in self.loops[1:]:
            inside &= ~_within(uv, hole)
        for loop, band in zip(self.loops, self.bands):
            bent, left = band > 1e-12, np.flatnonzero(inside)
            if len(left) and np.any(bent):
                inside[left] = _to_sides(uv[left] / self.unit, loop / self.unit, bent, band[bent]) > 0.0
        return inside

    def grid(self):
        for count in (_GRID, 5 * _GRID):            # the finer one for a trim that is narrow in its own box
            u, v = (self.low[k] + (np.arange(count) + 0.5) / count * (self.high[k] - self.low[k]) for k in (0, 1))
            uv = self._kept(np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2))
            if len(uv):
                return uv
        # Also a tube or a cone's tip between closed rings, whose loops hold no area in the (u, v) square.
        raise GeometryError(f"no point inside the trim of face {self.face_id} could be sampled")

    def require_loops_on(self, lines):
        """The polygons must run along the edges, and so must the sides between their corners."""

        extent = float(np.linalg.norm(np.ptp(np.vstack(lines), axis=0)))
        start = np.vstack(self.loops)
        end = np.vstack([np.roll(loop, -1, axis=0) for loop in self.loops])
        first, last = self.points(start), self.points(end)
        ok = _off_lines(first, lines) <= 1e-3 * extent
        limit = 0.25 * np.linalg.norm(last - first, axis=1) + 1e-6 * extent
        for t in (0.25, 0.5, 0.75):                 # a loop that goes round the surface jumps back across it
            away = self.points((1.0 - t) * start + t * end) - ((1.0 - t) * first + t * last)
            ok = ok and bool(np.all(np.linalg.norm(away, axis=1) <= limit))
        # And the other way round: a short bend of an edge, between the corners of its polygon, must not be lost.
        steps = np.linspace(0.0, 1.0, 9)[:-1, None]
        round_ = [self.points(np.vstack([(1.0 - steps) * a + steps * b for a, b in zip(loop, np.roll(loop, -1, axis=0))]))
                  for loop in self.loops]
        ok = ok and _off_lines(np.vstack(lines), [np.vstack((line, line[:1])) for line in round_]) <= 1e-3 * extent
        if not ok:
            raise GeometryError(f"the trim of face {self.face_id}, read in its own coordinates, "
                                "does not follow its edges")

    def require_map_on_surface(self):
        """Where a display map is set, its samples must lie on the stored surface: that is the face."""

        face = self.geometry.faces[self.face_id]
        surface = face.surface
        if (face.parameterization is None or surface is None or surface is face.parameterization
                or isinstance(surface, CoonsSurface) and not surface.has_boundaries):
            return
        uv = self.grid()
        self.surface, self.limit = surface, _TRUE * float(np.linalg.norm(np.ptp(self.points(uv), axis=0)))
        self.confirm(uv)

    def confirm(self, at):
        if self.surface is not None and not _off_surface(self.surface, self.points(at.reshape(-1, 2)), self.limit) <= self.limit:
            raise GeometryError(f"the display map of face {self.face_id} could not be shown to follow its surface")

    def keep_to(self, plane):
        """The map between the edges of a notched plate can lie over the notch, and turn over to come back: those points are left out."""

        self.outline = plane
        self.grid()

    def doubts(self):
        """What is to be said of the points: with a stored surface and a display map of its own, they are evaluated by that."""

        return [] if self.surface is None else [
            f"it can be on the display map of face {self.face_id}, which was only found to be within a millionth of the face's size "
            "from its surface"]

    def normal(self, at):
        """The unit normal, in the direction of the model's own, and what is to be said of its side."""

        shown = self._read_normal(at)
        if self.surface is None:
            return self._facing(shown, at)
        self.confirm(at)
        normal, doubts = self._towards(shown, _surface_normal(self.surface, self.points(at[None]), self.limit))
        return normal, doubts or self._sided()

    def _read_normal(self, at):
        u, v = map(float, at)
        try:
            shown = self.geometry.face_normal(self.face_id, u, v)
        except GeometryError:           # far off, the differences it is read by are lost
            shown = np.zeros(3)
        if not abs(float(np.linalg.norm(shown)) - 1.0) <= 1e-9:
            shown = self.geometry.face_normal_many(self.face_id, ((u, v),))[0]
        if not abs(float(np.linalg.norm(shown)) - 1.0) <= 1e-9:
            raise GeometryError(f"the numbers of face {self.face_id} are too large or too small to compute a normal with")
        return shown

    def _facing(self, normal, at):
        """Also without its display map a face has the side the model shows: that of the display map where it is nearest."""

        if self.shown is None or self.shown.faces[self.face_id].parameterization is None:
            return normal, self._folded(at, normal)
        point, whole = _Point(self.points(at[None])[0]), _Whole(self.shown, self.face_id)
        samples = whole.sample()
        nearest = [_Pair(distance, point, np.zeros(1), point.point[0], whole, samples[0][j], samples[1][j])
                   for distance, _i, j in _starts(np.zeros((1, 1)), point.point, point.step(), *samples, whole.step())]
        for pair in nearest:
            pair.refine(_ROUNDS)
        nearest.sort(key=lambda pair: pair.distance)
        side, sure = 1.0, False
        for k, pair in enumerate(nearest):
            turned = self._turned(pair.at_b[None], normal)
            if len(turned) and abs(turned[0]) >= 0.5:
                side, sure = float(np.copysign(1.0, turned[0])), k == 0
                break
        # A map that turns over near by can pass the point twice, or have a strip there that was not found.
        away, extent = samples[1] - point.point, float(np.linalg.norm(np.ptp(samples[1], axis=0)))
        on = [pair.at_b for pair in nearest if pair.distance <= max(_CLOSE * extent, nearest[0].distance)]
        beside = ((np.linalg.norm(away, axis=1) <= _AROUND * extent + nearest[0].distance)
                  & (np.abs(away @ normal) <= _LEVEL * extent + nearest[0].distance))
        sure = sure and bool(np.all(side * self._turned(np.vstack((on, samples[0][beside])), normal) >= -_CLOSE))
        return side * normal, self._sided() if sure else self._unsided()

    def _folded(self, at, normal):
        """What to say where the face's own map turns over just beside the point ``(u, v)`` its side is read at."""

        beside = np.clip(at + 1e-3 * np.stack(np.meshgrid(_STENCIL, _STENCIL, indexing="ij"), axis=-1).reshape(-1, 2), 0.0, 1.0)
        return [] if np.all(self._turned(beside, normal) >= -_CLOSE) else self._unsided()

    def _turned(self, uv, normal):
        """How far the display map is turned to a direction: 1 along it, -1 against it. Left out where it has no normal."""

        try:
            own = np.cross(*self.shown.face_derivatives_many(self.face_id, uv))
        except GeometryError:
            return np.full(len(uv), np.nan)
        length = np.linalg.norm(own, axis=1)
        return own[length > 0.0] @ normal / length[length > 0.0]

    def _sided(self):
        return [f"its side is that of the display map of face {self.face_id} as far as that was sampled"]

    def _unsided(self):
        shown = self.geometry if self.shown is None else self.shown
        name = "own (u, v) map" if shown.faces[self.face_id].parameterization is None else "display map"
        return [f"its side is uncertain: the {name} of face {self.face_id} turns over or does not run along the face there"]

    def _towards(self, shown, true):
        """A display map can lie on a surface and still not run along it."""

        turned = float(true @ shown)
        true = np.copysign(1.0, turned) * true
        return (shown if float(np.linalg.norm(true - shown)) <= _CLOSE else true), [] if abs(turned) >= 0.5 else self._unsided()

    def sample(self):
        uv = self.grid()
        return uv, self.points(uv)

    def step(self):
        return (self.high - self.low) / _GRID

    def around(self, at, step):
        offsets = np.stack(np.meshgrid(_STENCIL, _STENCIL, indexing="ij"), axis=-1).reshape(-1, 2)
        uv = self._kept(at + step * offsets)
        uv = np.vstack((at[None], uv))
        return uv, self.points(uv)


class _Whole(_Inside):
    """The whole of a face's map, whatever its trim."""

    def _read(self):
        self.low, self.high = np.zeros(2), np.ones(2)

    def _kept(self, uv):
        return uv[np.all((uv >= 0.0) & (uv <= 1.0), axis=1)]

    def grid(self):
        shown = self.geometry.faces[self.face_id].parameterization
        return np.stack(np.meshgrid(*(_stations(shown, way) for way in "uv"), indexing="ij"), axis=-1).reshape(-1, 2)

    def step(self):
        return np.full(2, 0.2 / _GRID)


def _stations(surface, way):
    """Samples along one way of a map, also in the narrow spans of a NURBS surface."""

    t = np.linspace(0.0, 1.0, 5 * _GRID + 1)
    knots = np.asarray(getattr(surface, f"knots_{way}", ()), dtype=float)
    if len(knots):
        low, high = getattr(surface, f"{way}_range")
        knots = (knots - low) / (high - low)
        spans = np.unique(np.concatenate(((0.0, 1.0), knots[(knots > 0.0) & (knots < 1.0)])))
        if len(spans) <= 100:
            t = np.unique(np.concatenate((t, spans, (spans[:-1, None] + np.diff(spans)[:, None] * np.asarray((0.25, 0.5, 0.75))).ravel())))
    return t


class _InPlane(_Inside):
    """The inside of a flat face, along two directions of its plane and in parts of its size."""

    def __init__(self, geometry, face_id, origin, axes, size, coarse, loops):
        self.geometry, self.face_id, self.origin, self.axes, self.size = geometry, face_id, origin, axes, size
        self.shown = geometry
        self.loops = [self.chart(loop) for loop in loops]
        self.low, self.high = self.loops[0].min(axis=0), self.loops[0].max(axis=0)
        self._read_bands([self.chart(loop) for loop in coarse])

    def points(self, uv):
        return self.origin + self.size * uv @ self.axes

    def chart(self, points):
        return (points - self.origin) @ self.axes.T / self.size

    def normal(self, at):
        true = np.cross(*self.axes)
        if not abs(float(np.linalg.norm(true)) - 1.0) <= 1e-9:
            raise GeometryError(f"the numbers of face {self.face_id} are too large or too small to compute a normal with")
        try:                    # the model's own numbers where they are right
            true, doubts = self._towards(self._read_normal((0.5, 0.5)), true)
            doubts = doubts or self._folded(np.asarray((0.5, 0.5)), true)
        except GeometryError:
            doubts = self._unsided()
        # The side is that of the display map at the point.
        return (true, doubts) if self.shown.faces[self.face_id].parameterization is None else self._facing(true, at)


def _in_plane(geometry, face_id):
    """The face as an :class:`_InPlane` and whether it is flat to rounding, or ``None`` where it is not flat."""

    face = geometry.faces[face_id]
    require_not_curve_trimmed(geometry, face, "a measurement")
    shape = stored_shape(face)
    coarse, loops = [], []
    for loop in (face.loop, *face.holes):
        lines = []
        for use in loop:
            straight = geometry.edges[use.edge].curve is None
            line = (geometry.sample_edge(use.edge, np.asarray((0.0, 1.0))) if straight
                    else _Edge(geometry, use.edge, 2 * _FLAT_SAMPLES - 1).sample()[1])
            lines.append(line[:-1] if use.forward else line[:0:-1])
        loops.append(np.vstack(lines))
        coarse.append(np.vstack([line[::2] for line in lines]))
    every = np.vstack(loops)
    origin = every.mean(axis=0)
    size = float(np.linalg.norm(np.ptp(every, axis=0)))
    if not isinstance(shape, Plane):
        axes = np.linalg.svd(every - origin, full_matrices=False)[2]
        off = float(np.max(np.abs((every - origin) @ axes[2])))
        if shape is not None:           # as good as flat, or not at all
            try:
                hull, factor = _shape_points(face_id, shape)
            except NotExact:
                return None
            off = max(off, factor * float(np.max(np.abs((hull - origin) @ axes[2]))))
        flat = off <= 64.0 * _EPS * (size + float(np.max(np.abs(every))))
    else:
        first = np.asarray(shape.u_vector, dtype=float)
        normal = np.cross(first, shape.v_vector)
        first, normal = first / np.linalg.norm(first), normal / np.linalg.norm(normal)
        axes = np.stack((first, np.cross(normal, first), normal))
        origin = origin - float((origin - np.asarray(shape.origin, dtype=float)) @ normal) * normal
        off, flat = float(np.max(np.abs((every - origin) @ normal))), True
    if not off <= _FLAT * size:
        return None
    return _InPlane(geometry, face_id, origin, axes[:2], size, coarse, loops), flat


def _off_surface(surface, points, limit) -> float:
    """The largest distance from the points to a stored surface; ``inf`` where that cannot be told."""

    if isinstance(surface, Plane):
        normal = np.cross(surface.u_vector, surface.v_vector)
        away = (points - np.asarray(surface.origin, dtype=float)) @ (normal / np.linalg.norm(normal))
    elif isinstance(surface, (Cylinder, Cone)):
        cone = isinstance(surface, Cone)
        offset = points - np.asarray(surface.origin, dtype=float)
        z = offset @ np.asarray(surface.axis, dtype=float)
        r0 = float(surface.radius_start if cone else surface.radius)
        slope = (float(surface.radius_end) - r0) / float(surface.height) if cone else 0.0
        away = np.linalg.norm(offset - z[:, None] * np.asarray(surface.axis, dtype=float), axis=1) - (r0 + slope * z)
    elif isinstance(surface, (RuledSurface, CoonsSurface)):
        from .face_measures import _chart_on

        return limit if _chart_on(surface, points, limit) is not None else np.inf
    else:
        return np.inf
    return float(np.max(np.abs(away)))


def _within(points, polygon):
    """Which points are inside a polygon, by parity.

    The model's own test also takes what is near a side, and nearer the shorter the side is: millimetres into a
    small hole of a large plate. The edges are sampled themselves, so nothing is needed on them.
    """

    a, b = polygon, np.roll(polygon, -1, axis=0)
    rise = b[:, 1] - a[:, 1]
    slope = (b[:, 0] - a[:, 0]) / np.where(rise != 0.0, rise, 1.0)
    inside = []
    for part in np.array_split(points, 1 + len(points) * len(polygon) // 200_000):
        x, y = part[:, :1], part[:, 1:]
        crosses = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < a[:, 0] + (y - a[:, 1]) * slope)
        inside.append(np.count_nonzero(crosses, axis=1) % 2 == 1)
    return np.concatenate(inside)


def _to_sides(points, polygon, which=slice(None), less=0.0):
    """The distance from each point to the nearest side of a polygon, each side as near as ``less`` more."""

    start, step = polygon[which], (np.roll(polygon, -1, axis=0) - polygon)[which]
    length = np.sum(step * step, axis=1)
    length = np.where(length > 0.0, length, 1.0)
    found = []
    for part in np.array_split(points, 1 + len(points) * len(start) // 200_000):
        offset = part[:, None, :] - start[None]
        t = np.clip(np.sum(offset * step[None], axis=2) / length, 0.0, 1.0)
        found.append((np.linalg.norm(offset - t[..., None] * step[None], axis=2) - less).min(axis=1))
    return np.concatenate(found)


def _off_lines(points, lines):
    """The largest distance from the points to the polylines."""

    start = np.vstack([line[:-1] for line in lines])
    step = np.vstack([line[1:] for line in lines]) - start
    length = np.sum(step * step, axis=1)
    length = np.where(length > 0.0, length, 1.0)
    worst = 0.0
    for part in np.array_split(points, 1 + len(points) * len(start) // 200_000):
        offset = part[:, None, :] - start[None]
        t = np.clip(np.sum(offset * step[None], axis=2) / length, 0.0, 1.0)
        worst = max(worst, float(np.linalg.norm(offset - t[..., None] * step[None], axis=2).min(axis=1).max()))
    return worst


def _surface_normal(surface, point, limit):
    """The unit normal of a stored surface that :func:`_off_surface` can read, at one point ``(1, 3)`` of it."""

    if isinstance(surface, (Cylinder, Cone)):
        axis = np.asarray(surface.axis, dtype=float)
        out = point[0] - np.asarray(surface.origin, dtype=float)
        out = out - float(out @ axis) * axis
        rise = float(surface.radius_end) - float(surface.radius_start) if isinstance(surface, Cone) else 0.0
        normal = float(surface.height) * out / np.linalg.norm(out) - rise * axis
    elif isinstance(surface, Plane):
        normal = np.cross(surface.u_vector, surface.v_vector)
    else:
        from .face_measures import _chart_on
        from .model import _surface_derivatives_many

        du, dv = _surface_derivatives_many(surface, _chart_on(surface, point, limit))
        normal = np.cross(du[0], dv[0])
    return normal / np.linalg.norm(normal)


def _face_parts(geometry, face_id):
    face = geometry.faces[face_id]
    require_not_curve_trimmed(geometry, face, "a measurement")
    ids = list(dict.fromkeys(use.edge for loop in (face.loop, *face.holes) for use in loop))
    count = 65 if len(ids) <= 8 else 33 if len(ids) <= 32 else 17
    edges = [_Edge(geometry, item, count) for item in ids]
    plane = _in_plane(geometry, face_id)
    if plane is not None and plane[1]:
        return [plane[0], *edges]
    shown = geometry
    if face.parameterization is not None and stored_shape(face) is None:
        geometry = geometry.clone(include_features=False)       # the edges are the face: without the map it is only shown on
        geometry.set_face_parameterization(face_id, None)
    try:
        try:
            inside = _Inside(geometry, face_id)
        except NoLocalInverseError:
            stored = stored_shape(face)
            if geometry.faces[face_id].parameterization is None or stored is None or stored is face.parameterization:
                raise
            geometry = geometry.clone(include_features=False)   # the trim is read on the stored surface, which is the face
            geometry.set_face_parameterization(face_id, None)
            inside = _Inside(geometry, face_id)
        inside.shown = shown
        inside.require_loops_on([edge.sample()[1] for edge in edges])
        inside.require_map_on_surface()
        if plane is not None:
            inside.keep_to(plane[0])
    except GeometryError:
        if plane is None:
            raise
        inside = plane[0]           # a slight warp, and no map of the model's follows the edges
    return [inside, *edges]


def _parts(geometry, reference):
    if reference.kind == "vertex":
        return [_Point(geometry.vertex_position(reference.id))]
    if reference.kind == "edge":
        return [_Edge(geometry, reference.id)]
    return _face_parts(geometry, reference.id)


def _apart(a, b, large):
    """The distances from each of ``a`` to each of ``b``; where a square is too large or too small, in parts of the largest."""

    away = a[:, None, :] - b[None, :, :]
    if not large:
        plain = np.linalg.norm(away, axis=2)
        if not np.min(plain) < 1e-150:
            return plain
    size = np.max(np.abs(away), axis=2)
    return np.linalg.norm(away / np.where(size > 0.0, size, 1.0)[..., None], axis=2) * size


def _large(a, b):
    return not max(float(np.max(np.abs(a))), float(np.max(np.abs(b)))) < 1e140


def _nearest(a, b):
    """``(distance, index in a, index in b)``."""

    best, large = (np.inf, 0, 0), _large(a, b)
    for start in range(0, len(a), 256):
        away = _apart(a[start:start + 256], b, large)
        k = int(np.argmin(away))
        i, j = divmod(k, len(b))
        if away[i, j] < best[0]:
            best = (float(away[i, j]), start + i, j)
    return best


def _starts(at_a, a, step_a, at_b, b, step_b):
    """``(distance, i, j)`` of the nearest samples, and of others that are not beside them."""

    rows, columns = (np.full(len(a), np.inf), np.zeros(len(a), int)), (np.full(len(b), np.inf), np.zeros(len(b), int))
    large = _large(a, b)
    for start in range(0, len(a), 256):
        away = _apart(a[start:start + 256], b, large)
        j = np.argmin(away, axis=1)
        rows[0][start:start + 256], rows[1][start:start + 256] = away[np.arange(len(away)), j], j
        i = np.argmin(away, axis=0)
        least = away[i, np.arange(len(b))]
        closer = least < columns[0]
        columns[0][closer], columns[1][closer] = least[closer], start + i[closer]
    distance = np.concatenate((rows[0], columns[0]))
    i = np.concatenate((np.arange(len(a)), columns[1]))
    j = np.concatenate((rows[1], np.arange(len(b))))
    found = []
    while len(distance) and len(found) < _EACH:
        k = int(np.argmin(distance))
        found.append((float(distance[k]), int(i[k]), int(j[k])))
        beside = (np.all(np.abs(at_a[i] - at_a[i[k]]) <= _APART * step_a, axis=1)
                  & np.all(np.abs(at_b[j] - at_b[j[k]]) <= _APART * step_b, axis=1))
        distance, i, j = distance[~beside], i[~beside], j[~beside]
    return found


def sampled_distance(geometry, first, second):
    """``((point on first, point on second), note)``: the nearest pair of samples found, and what is known of it."""

    sides = [[(part, *part.sample()) for part in _parts(geometry, reference)] for reference in (first, second)]
    starts = []
    for a, at_a, points_a in sides[0]:
        for b, at_b, points_b in sides[1]:
            face = isinstance(a, _Inside) or isinstance(b, _Inside)
            for rank, (distance, i, j) in enumerate(_starts(at_a, points_a, a.step(), at_b, points_b, b.step())):
                # A face's samples are farther apart than an edge's: its nearest ones are not left out for that.
                starts.append((rank or not face, distance, len(starts),
                               _Pair(distance, a, at_a[i], points_a[i], b, at_b[j], points_b[j])))
    starts.sort(key=lambda item: item[:3])
    chosen = starts[:_STARTS] + sorted(starts[_STARTS:], key=lambda item: item[1:3])[:_STARTS]
    pairs = [item[3] for item in chosen]
    for pair in pairs:
        pair.refine(_FIRST)
    pairs = sorted(pairs, key=lambda pair: pair.distance)[:_LAST]
    for pair in pairs:
        pair.refine(_ROUNDS - _FIRST)
    best = min(pairs, key=lambda pair: pair.distance, default=None)
    if best is None or not np.isfinite(best.distance):
        raise GeometryError("no finite point of them could be sampled")
    best.a.confirm(best.at_a)
    best.b.confirm(best.at_b)
    return (best.p, best.q), _note(geometry, {first: best.a, second: best.b})


def _note(geometry, parts):
    """What is known of the number, and no more: whether the two points are on the entities, never how far off it is."""

    doubts = []
    for reference, part in parts.items():
        if reference.kind == "face":
            doubts.append(f"the point on face {reference.id} is inside its trim only as far as the trim was sampled")
            doubts += part.doubts() if isinstance(part, _Inside) else []        # an edge is where it is
        elif reference.kind == "edge" and not isinstance(geometry.edges[reference.id].curve, _DEFINED):
            doubts.append(f"the point on edge {reference.id} is on it only as well as its curve can be evaluated")
    known = "this is the distance between the nearest sampled points"
    if doubts:
        return "; ".join((known, *doubts, "the real distance can be smaller or larger"))
    return f"{known}; both are on the entities, the real distance can be smaller"


class _Pair:
    """Two samples, brought nearer to each other round by round."""

    def __init__(self, distance, a, at_a, p, b, at_b, q):
        self.distance, self.a, self.at_a, self.p, self.b, self.at_b, self.q = distance, a, at_a, p, b, at_b, q
        self.step_a, self.step_b = a.step(), b.step()

    def refine(self, rounds):
        for _ in range(rounds):
            near_a, points_a = self.a.around(self.at_a, self.step_a)
            near_b, points_b = self.b.around(self.at_b, self.step_b)
            closer, i, j = _nearest(points_a, points_b)
            if closer < self.distance:
                self.distance, self.at_a, self.p = closer, near_a[i], points_a[i]
                self.at_b, self.q = near_b[j], points_b[j]
            self.step_a, self.step_b = 0.5 * self.step_a, 0.5 * self.step_b


def sampled_normal(geometry, face_id):
    """``((unit normal, point), note)`` at the ``(u, v)`` middle or, where that is off the sampled trim, well inside it."""

    inside = _face_parts(geometry, face_id)[0]
    flat = isinstance(inside, _InPlane)
    at = np.asarray((0.5, 0.5))
    if flat:
        at = inside.chart(np.asarray(geometry.face_point(face_id, 0.5, 0.5), dtype=float))
    moved = not len(inside._kept(at[None]))  # noqa: SLF001
    if moved:
        at = _deepest(inside)
    found, reason = [], None
    for part in (inside, inside.outline):
        # Of a nearly flat face also in its plane: its map can have no normal there, or another side up than at its middle.
        if part is not None and (moved or not found):
            try:
                found.append(part.normal(at if part is inside else part.chart(inside.points(at[None]))[0]))
            except GeometryError as error:
                reason = reason or error
    if not found:
        raise reason
    normal, doubts = found[0] if float(found[0][0] @ found[-1][0]) > 0.0 else found[-1]
    known = "the point it is taken at is inside the trim only as far as the trim was sampled"
    return (normal, inside.points(at[None])[0]), "; ".join((known, *inside.doubts(), *doubts))


def _deepest(inside):
    """The grid point farthest from the sampled trim."""

    uv = inside.grid()
    size = np.where(inside.high > inside.low, inside.high - inside.low, 1.0)
    rows = [np.vstack((loop, loop[:1])) / size for loop in inside.loops]
    start, step = np.vstack([row[:-1] for row in rows]), np.vstack([np.diff(row, axis=0) for row in rows])
    length = np.sum(step * step, axis=1)
    offset = (uv / size)[:, None, :] - start[None]
    t = np.clip(np.sum(offset * step, axis=2) / np.where(length > 0.0, length, 1.0), 0.0, 1.0)
    return uv[int(np.argmax(np.linalg.norm(offset - t[..., None] * step, axis=2).min(axis=1)))]


__all__ = ["sampled_distance", "sampled_normal"]
