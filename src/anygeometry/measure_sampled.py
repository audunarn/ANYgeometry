"""Sampled distance and normal for ``editing.measure``, where :mod:`anygeometry.measure_exact` does not apply.

The answers are honest but not proved, and the caller marks them as
approximate. Every point used lies on the entity as the model evaluates it; on
a face it is on a boundary edge, or inside the trim *as sampled*: polygons in
the plane of a flat face, and those of :meth:`GeometryModel.face_trim_loops_uv`
on any other. The distance is that between two
such points. It is therefore normally too large, and a part of a trim that is
narrower than the samples can be missed.

The nearest samples are refined by samples around them, ever closer, so that a
gap between smooth entities comes out far better than the first grid.

A face whose sampled trim does not run along its edges, or holds no point, is
refused with a :class:`~anygeometry.errors.GeometryError`: no number could be
trusted at all.
"""

from __future__ import annotations

import numpy as np

from .errors import GeometryError
from .measure_exact import flat_shape
from .surfaces import Plane

_GRID = 24          # samples each way over a face
_ROUNDS = 26        # refinements, each with half the step of the one before
_STARTS = 4         # pairs of parts that are refined
_STENCIL = np.linspace(-1.0, 1.0, 5)
_TRIM_SAMPLES = 33  # per curved edge
_FLAT = 1e-6        # of a face's size: edges as near a plane as this are sampled in it


class _Point:
    def __init__(self, point):
        self.point = np.asarray(point, dtype=float)[None]

    def sample(self):
        return np.zeros((1, 1)), self.point

    def step(self):
        return np.zeros(1)

    def around(self, _at, _step):
        return self.sample()


class _Edge:
    def __init__(self, geometry, edge_id, count=65):
        self.geometry, self.edge_id = geometry, edge_id
        breaks = getattr(geometry.edges[edge_id].curve, "breakpoints", None)
        breaks = np.asarray(() if breaks is None else tuple(breaks()), dtype=float)
        self.t = np.linspace(0.0, 1.0, count)
        if 0 < len(breaks) <= 200:                  # also the narrow spans
            spans = np.unique(np.concatenate(((0.0, 1.0), breaks)))
            inner = spans[:-1, None] + np.diff(spans)[:, None] * np.asarray((0.25, 0.5, 0.75))
            self.t = np.unique(np.concatenate((self.t, spans, inner.ravel())))
        self.width = 1.0 / (count - 1)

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

    def __init__(self, geometry, face_id):
        self.geometry, self.face_id = geometry, face_id
        self._read()

    def _read(self):
        geometry, face_id = self.geometry, self.face_id
        self.loops = [np.asarray(loop, dtype=float)
                      for loop in geometry.face_trim_loops_uv(face_id, curve_samples=_TRIM_SAMPLES)]
        if any(len(loop) < 2 or not np.all(np.isfinite(loop)) for loop in self.loops):
            raise GeometryError(f"the trim of face {face_id} cannot be read in its own coordinates")
        self.low, self.high = self.loops[0].min(axis=0), self.loops[0].max(axis=0)

    def points(self, uv):
        return np.asarray(self.geometry.evaluate_face_many(self.face_id, uv), dtype=float).reshape(-1, 3)

    def _kept(self, uv):
        return uv[self.geometry._points_in_face_trim(uv, tuple(self.loops))]  # noqa: SLF001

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
        ok = _off_lines(first, lines) <= 5e-3 * extent
        limit = 0.25 * np.linalg.norm(last - first, axis=1) + 1e-6 * extent
        for t in (0.25, 0.5, 0.75):                 # a loop that goes round the surface jumps back across it
            away = self.points((1.0 - t) * start + t * end) - ((1.0 - t) * first + t * last)
            ok = ok and bool(np.all(np.linalg.norm(away, axis=1) <= limit))
        if not ok:
            raise GeometryError(f"the trim of face {self.face_id}, read in its own coordinates, "
                                "does not follow its edges")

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


class _InPlane(_Inside):
    """The inside of a flat face, along two directions of its plane and in parts of its size.

    The polygon test counts what is within 1e-10 of a side as inside.
    """

    def __init__(self, geometry, face_id, origin, axes, size, loops):
        self.geometry, self.face_id, self.origin, self.axes, self.size = geometry, face_id, origin, axes, size
        self.loops = [self.chart(loop) for loop in loops]
        self.low, self.high = self.loops[0].min(axis=0), self.loops[0].max(axis=0)

    def points(self, uv):
        return self.origin + self.size * uv @ self.axes

    def chart(self, points):
        return (points - self.origin) @ self.axes.T / self.size


def _in_plane(geometry, face_id):
    """The face as an :class:`_InPlane`, or ``None`` where it is not flat."""

    face = geometry.faces[face_id]
    shape = flat_shape(face)
    if not (shape is None or isinstance(shape, Plane)):
        return None
    loops = []
    for loop in (face.loop, *face.holes):
        points = []
        for use in loop:
            line = _Edge(geometry, use.edge, _TRIM_SAMPLES).sample()[1]
            points.append(line[:-1] if use.forward else line[:0:-1])
        loops.append(np.vstack(points))
    every = np.vstack(loops)
    origin = every.mean(axis=0)
    axes = np.linalg.svd(every - origin, full_matrices=False)[2]
    size = float(np.linalg.norm(np.ptp(every, axis=0)))
    if not np.max(np.abs((every - origin) @ axes[2])) <= _FLAT * size:
        return None
    return _InPlane(geometry, face_id, origin, axes[:2], size, loops)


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


def _face_parts(geometry, face_id):
    face = geometry.faces[face_id]
    ids = list(dict.fromkeys(use.edge for loop in (face.loop, *face.holes) for use in loop))
    count = 65 if len(ids) <= 8 else 33 if len(ids) <= 32 else 17
    edges = [_Edge(geometry, item, count) for item in ids]
    inside = _in_plane(geometry, face_id)
    if inside is None:
        inside = _Inside(geometry, face_id)
        inside.require_loops_on([edge.sample()[1] for edge in edges])
    return [inside, *edges]


def _parts(geometry, reference):
    if reference.kind == "vertex":
        return [_Point(geometry.vertex_position(reference.id))]
    if reference.kind == "edge":
        return [_Edge(geometry, reference.id)]
    return _face_parts(geometry, reference.id)


def _nearest(a, b):
    """``(distance, index in a, index in b)``."""

    best = (np.inf, 0, 0)
    for start in range(0, len(a), 256):
        away = np.linalg.norm(a[start:start + 256, None, :] - b[None, :, :], axis=2)
        k = int(np.argmin(away))
        i, j = divmod(k, len(b))
        if away[i, j] < best[0]:
            best = (float(away[i, j]), start + i, j)
    return best


def sampled_distance(geometry, first, second):
    """``(point on first, point on second)``: the nearest pair of samples found."""

    sides = [[(part, *part.sample()) for part in _parts(geometry, reference)] for reference in (first, second)]
    starts = []
    for a, at_a, points_a in sides[0]:
        for b, at_b, points_b in sides[1]:
            if len(points_a) and len(points_b):
                distance, i, j = _nearest(points_a, points_b)
                starts.append((distance, len(starts), a, at_a[i], points_a[i], b, at_b[j], points_b[j]))
    best = None
    for distance, _order, a, at_a, p, b, at_b, q in sorted(starts, key=lambda item: item[:2])[:_STARTS]:
        step_a, step_b = a.step(), b.step()
        for _ in range(_ROUNDS):
            near_a, points_a = a.around(at_a, step_a)
            near_b, points_b = b.around(at_b, step_b)
            closer, i, j = _nearest(points_a, points_b)
            if closer < distance:
                distance, at_a, p, at_b, q = closer, near_a[i], points_a[i], near_b[j], points_b[j]
            step_a, step_b = 0.5 * step_a, 0.5 * step_b
        if best is None or distance < best[0]:
            best = (distance, p, q)
    if best is None or not np.isfinite(best[0]):
        raise GeometryError("no finite point of them could be sampled")
    return best[1], best[2]


def sampled_normal(geometry, face_id):
    """``(unit normal, point)`` at the ``(u, v)`` middle or, where that is off the sampled trim, well inside it."""

    inside = _face_parts(geometry, face_id)[0]
    flat = isinstance(inside, _InPlane)
    at = np.asarray((0.5, 0.5))
    if flat:
        at = inside.chart(np.asarray(geometry.face_point(face_id, 0.5, 0.5), dtype=float))
    if not len(inside._kept(at[None])):  # noqa: SLF001
        at = _deepest(inside)
    if flat:
        return geometry.face_normal(face_id, 0.5, 0.5), inside.points(at[None])[0]
    u, v = float(at[0]), float(at[1])
    return geometry.face_normal(face_id, u, v), geometry.face_point(face_id, u, v)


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
